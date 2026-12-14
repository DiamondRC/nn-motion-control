"""plant.modal: the modal stage with the deployed loop's timing."""

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from nn_motion_control.control.hardware import SensorModel
from nn_motion_control.data.normalize import NormStats
from nn_motion_control.plant.modal import (
    LoopTiming,
    ModalStage,
    load_modal_plant,
    loop_frf,
)
from nn_motion_control.plant.plant import Plant, RolloutLayout

DATA = Path(__file__).parent / "data" / "modal_plant"


class _Still(nn.Module):
    def forward(self, window):
        return window.new_zeros(window.shape[0], 3)


def _base() -> Plant:
    # Per axis: position, velocity, command (axis-major), unit stats.
    layout = RolloutLayout(
        pos_cols=[0, 3, 6], vel_cols=[1, 4, 7], dac_cols=[2, 5, 8], n_features=9
    )
    ones = torch.ones(9)
    stats = NormStats(mean=torch.zeros(9), std=ones, normalizable=ones.bool())
    target = NormStats(
        mean=torch.zeros(3),
        std=torch.ones(3),
        normalizable=torch.ones(3).bool(),
    )
    return Plant(_Still(), stats, target, layout, device="cpu")


def _window(position, command, b=1, width=8):
    w = torch.zeros(b, 9, width)
    for a in range(3):
        w[:, 3 * a, :] = position[a]
        w[:, 3 * a + 2, :] = command[a]
    return w


class _Replay:
    """A policy that plays fixed commands and keeps what it was shown."""

    def __init__(self, commands: torch.Tensor):
        self.commands = commands
        self.seen: list[torch.Tensor] = []
        self.k = 0

    def __call__(self, p, v, r, rv):
        self.seen.append(p.detach().clone())
        out = self.commands[:, self.k, :]
        self.k += 1
        return out


def test_timing_pattern():
    t = LoopTiming.from_toml(DATA / "timing.toml")
    assert t.pattern_ticks() == 200
    off = t.sample_offsets()
    assert off.shape == (200,)
    # A report every 66 µs: each 100 µs tick holds one, never before the
    # command lands.
    assert off.min() > t.compute_s and off.max() <= t.tick_s + 1e-12
    assert 20e-6 < t.mean_age_s() < 40e-6


def test_reproduces_janus_vector():
    """The rollout's readings and tick positions are janus's simulate_ticks
    for the same commands (complex128: the reference is float64)."""

    v = np.load(DATA / "vector.npz")
    cmd = torch.tensor(v["command"], dtype=torch.float64)
    n = len(cmd)
    plant = load_modal_plant(_base(), DATA, phase=0, dtype=torch.complex128)
    policy = _Replay(cmd[None])
    warm = _window([0.0] * 3, [0.0] * 3).double()
    pos, dac = plant.closed_loop_rollout(warm, torch.zeros(1, n, 3), policy, n)
    seen = torch.stack(policy.seen, dim=1)[0].numpy()  # [n, 3]
    # The policy at tick k saw the report janus records at tick k.
    np.testing.assert_allclose(seen[1:], v["sampled_nm"][1:], atol=1e-6)
    np.testing.assert_allclose(
        pos[0, :-1].numpy(), v["at_tick_nm"][1:], atol=1e-6
    )
    assert torch.equal(dac[0], cmd)


def test_hold_is_still_and_offset_kept():
    plant = load_modal_plant(_base(), DATA, phase="random")
    u0 = [120.0, -340.0, 55.0]
    p0 = [1000.0, -2500.0, 400.0]
    warm = _window(p0, u0, b=4)
    hold = torch.tensor(u0).expand(4, 5000, 3)
    pos, _ = plant.closed_loop_rollout(
        warm, torch.zeros(4, 5000, 3), _Replay(hold), 5000
    )
    assert torch.equal(pos, torch.tensor(p0).expand(4, 5000, 3))


def test_dc_gain_matches_frf():
    stage = ModalStage.load(DATA / "model.npz")
    np.testing.assert_allclose(
        stage.frf(np.array([1e-4]))[0].real,
        stage.dc_gain(),
        rtol=1e-6,
        atol=1e-6,
    )
    # The deltabot's diagonals: about 0.9-1.1 µm per count.
    assert np.all(
        (np.diag(stage.dc_gain()) > 800) & (np.diag(stage.dc_gain()) < 1200)
    )


def test_loop_frf_adds_the_timing():
    stage = ModalStage.load(DATA / "model.npz")
    t = LoopTiming.from_toml(DATA / "timing.toml")
    f = np.array([10.0, 200.0, 1000.0])
    ratio = loop_frf(stage, t, f) / stage.frf(f)
    lag = -np.angle(ratio[:, 0, 0])
    expected = 2 * np.pi * f * (t.tick_s / 2 + t.compute_s + t.mean_age_s())
    np.testing.assert_allclose(lag, expected, rtol=1e-6)


def test_gradients_flow_through_rollout_and_sensor():
    plant = load_modal_plant(_base(), DATA)
    kp = torch.tensor(-0.3, requires_grad=True)

    def policy(p, v, r, rv):
        return kp * (p - r)  # negative: the stage's gain is positive

    ref = torch.full((2, 200, 3), 50.0)
    pos, _ = plant.closed_loop_rollout(
        _window([0.0] * 3, [0.0] * 3, b=2),
        ref,
        policy,
        200,
        sensor=SensorModel(0.256),
        row_grad_bound=1e3,
    )
    loss = (pos - ref).pow(2).mean()
    loss.backward()
    assert kp.grad is not None and torch.isfinite(kp.grad)


def test_open_loop_rollout_refused():
    plant = load_modal_plant(_base(), DATA)
    with pytest.raises(NotImplementedError):
        plant.roll_forward(None, None, 1)
