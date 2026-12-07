"""
deploy.fixed_point: the integer controller the FPGA runs.
"""

import json
import math

import pytest
import torch

from nn_motion_control.control.controller import (
    ControllerNet,
    FeatureSpec,
    NNPolicy,
)
from nn_motion_control.control.resource import QuantSpec
from nn_motion_control.deploy.fixed_point import (
    CMD_FRAC,
    INPUT_FEATURES,
    POS_FRAC,
    RAW_FRAC,
    TANH_FRAC,
    TANH_RANGE,
    TAP_FRAC,
    FixedPointController,
    FixedPointPolicy,
    Scale,
    initial_state,
    round_shift,
    step,
    tanh_fixed,
    tanh_table,
    to_fixed,
)

AXES = 3
LAMBDAS = [0.95, 0.98, 0.99]
INTEGRAL_GAIN = 0.01
INTEGRAL_LIMIT = 5000.0
ERROR_CLIP = 50_000.0
SAFE = torch.tensor([[-1286.0, 1271.0], [-2062.0, 1054.0], [-1336.0, 1520.0]])
HIDDEN = 8
# Hidden activation range the synthetic net is quantised for.
HIDDEN_AMAX = 20.0
# One tick of the integer controller agrees with the float one to within
# the arithmetic's rounding, far under a DAC count.
TICK_TOLERANCE = 0.1


def _checkpoint(tmp_path) -> tuple[str, NNPolicy]:
    torch.manual_seed(3)
    slots = len(INPUT_FEATURES) + len(LAMBDAS) + 1
    mean = torch.randn(AXES * slots) * 2.0
    std = torch.rand(AXES * slots) * 200.0 + 50.0
    quant = [QuantSpec(16, 48), QuantSpec(16, 24)]
    net = ControllerNet(
        AXES * slots,
        AXES,
        [HIDDEN],
        quant,
        feat_mean=mean,
        feat_std=std,
        integral_out=torch.tensor([0.02, 0.03, 0.025]),
        hold_gain=torch.eye(AXES) * 1e-3 + 1e-5,
    )
    with torch.no_grad():
        net.linears[-1].weight.mul_(0.05)
    net.get_buffer("act_amax")[1] = HIDDEN_AMAX
    net.eval()
    policy = NNPolicy(
        net,
        FeatureSpec(INPUT_FEATURES),
        SAFE,
        AXES,
        integral_lambdas=LAMBDAS,
        error_clip=ERROR_CLIP,
        integral_gain=INTEGRAL_GAIN,
        integral_limit=INTEGRAL_LIMIT,
    )
    path = tmp_path / "ctrl.pth"
    torch.save(
        {
            "features": list(INPUT_FEATURES),
            "hold_feedforward": True,
            "integral_gain": INTEGRAL_GAIN,
            "integral_limit": INTEGRAL_LIMIT,
            "integral_lambdas": LAMBDAS,
            "error_clip": ERROR_CLIP,
            "axes": ["x", "y", "z"],
            "servo_rate_hz": 10_000.0,
            "safe_range": SAFE,
            "quant": [
                {"weight_bits": q.weight_bits, "act_bits": q.act_bits}
                for q in quant
            ],
            "model_state_dict": net.state_dict(),
        },
        path,
    )

    return str(path), policy


def test_round_shift_rounds_half_away_from_zero():
    x = torch.tensor([5, 6, 7, -5, -6, -7])
    assert round_shift(x, 1).tolist() == [3, 3, 4, -3, -3, -4]
    assert round_shift(torch.tensor([3]), -2).tolist() == [12]
    shifts = torch.tensor([1, 2, 1, 2, 1, 2])
    assert round_shift(x, shifts).tolist() == [3, 2, 4, -1, -3, -2]


@pytest.mark.parametrize("value", [3.05e-5, 0.32768, 3.0517, -0.75])
def test_scale_keeps_precision_in_its_multiplier(value):
    s = Scale.of(value)
    assert abs(s.mult) < 1 << 17
    assert s.mult * 2.0**-s.shift == pytest.approx(value, rel=2e-5)


def test_tanh_table_tracks_tanh_and_saturates():
    values, slopes = tanh_table()
    x = torch.linspace(-1.2 * TANH_RANGE, 1.2 * TANH_RANGE, 20001)
    got = tanh_fixed(to_fixed(x, RAW_FRAC), values, slopes)
    err = (got.double() / 2.0**TANH_FRAC - torch.tanh(x.double())).abs()
    assert float(err.max()) < 1e-5
    # Near zero the table is linear to well under a part in 1e4.
    small = to_fixed(torch.tensor([1e-4]), RAW_FRAC)
    ratio = float(tanh_fixed(small, values, slopes)) / float(small)
    assert ratio == pytest.approx(1.0, abs=1e-4)


def test_one_tick_matches_the_float_controller(tmp_path):
    path, policy = _checkpoint(tmp_path)
    ctrl = FixedPointController.from_checkpoint(path)
    torch.manual_seed(5)
    b = 16
    pos = torch.randn(b, AXES) * 3e5
    prev = pos - torch.randn(b, AXES) * 5.0
    ref = pos + torch.randn(b, AXES) * 50.0
    ref_prev = ref - torch.randn(b, AXES) * 2.0
    held = pos @ policy.net.hold_gain.T + torch.randn(b, AXES) * 5.0
    policy.reset(b, "cpu")
    policy.prime(held)
    with torch.no_grad():
        want = policy(pos, pos - prev, ref, ref - ref_prev)
    state = initial_state(
        ctrl,
        to_fixed(prev, POS_FRAC),
        to_fixed(ref_prev, POS_FRAC),
        to_fixed(held, CMD_FRAC),
    )
    dac, state = step(
        ctrl, state, to_fixed(pos, POS_FRAC), to_fixed(ref, POS_FRAC)
    )
    got = state.command.double() / 2.0**CMD_FRAC
    assert float((got - want.double()).abs().max()) < TICK_TOLERANCE
    assert torch.equal(dac, torch.round(got).long())


def test_error_memory_settles_to_the_error_and_clamps(tmp_path):
    path, _ = _checkpoint(tmp_path)
    ctrl = FixedPointController.from_checkpoint(path)
    pos = torch.zeros(1, AXES, dtype=torch.long)
    error_nm = 37
    ref = pos + (error_nm << POS_FRAC)
    state = initial_state(
        ctrl, pos, ref, torch.zeros(1, AXES, dtype=torch.long)
    )
    # Long enough for the slowest average to settle to its last count and
    # for the integral to reach its clamp.
    ticks = max(
        math.ceil(40 / (1 - max(LAMBDAS))),
        math.ceil(INTEGRAL_LIMIT / (INTEGRAL_GAIN * error_nm)) + 1,
    )

    for _ in range(ticks):
        _, state = step(ctrl, state, pos, ref)
    target = error_nm << TAP_FRAC
    # Rounding each tick stalls an average within half an LSB over its
    # gain of the error.
    band = torch.tensor([math.ceil(0.5 / (1 - lam)) for lam in LAMBDAS])
    short = (target - state.taps[..., :-1]).abs()
    assert bool((short <= band).all())
    assert int(state.taps[..., -1].max()) == ctrl.integral_limit


def test_policy_takes_over_from_the_held_command(tmp_path):
    path, _ = _checkpoint(tmp_path)
    policy = FixedPointPolicy(FixedPointController.from_checkpoint(path))
    policy.reset(2, "cpu")
    held = torch.tensor([[100.0, -200.0, 50.0], [0.0, 10.0, -10.0]])
    policy.prime(held)
    pos = torch.zeros(2, AXES)
    dac = policy(pos, torch.zeros_like(pos), pos, torch.zeros_like(pos))
    assert dac.shape == (2, AXES)
    assert torch.equal(dac, dac.round())


def _read_mem(path, bits):
    words = []

    for line in path.read_text().split():
        v = int(line, 16)
        words.append(v - (1 << bits) if v >> (bits - 1) else v)

    return torch.tensor(words)


def test_manifest_and_memories_round_trip(tmp_path):
    from nn_motion_control.deploy.export import write_manifest

    path, _ = _checkpoint(tmp_path)
    ctrl = FixedPointController.from_checkpoint(path)
    out = tmp_path / "fpga"
    manifest = write_manifest(ctrl, out, path)
    assert manifest["servo_rate_hz"] == ctrl.servo_rate_hz

    for i, layer in enumerate(manifest["layers"]):
        w = _read_mem(out / layer["weights_file"], layer["weight_bits"])
        b = _read_mem(out / layer["bias_file"], layer["bias_bits"])
        assert torch.equal(w.view_as(ctrl.weights[i]), ctrl.weights[i])
        assert torch.equal(b, ctrl.biases[i])
    tanh = manifest["widths"]["tanh"]
    assert torch.equal(
        _read_mem(out / manifest["tanh"]["values_file"], tanh), ctrl.tanh_values
    )
    loaded = json.loads((out / "manifest.json").read_text())
    assert loaded["inputs"]["mult"] == ctrl.input_mult.tolist()


def test_lane_banks_rebuild_every_layer(tmp_path):
    from nn_motion_control.deploy.hdl import lane_banks

    path, _ = _checkpoint(tmp_path)
    ctrl = FixedPointController.from_checkpoint(path)
    lanes = 3
    banks, bases = lane_banks(ctrl.weights, lanes)

    for w, base in zip(ctrl.weights, bases, strict=True):
        rows, cols = w.shape

        for r in range(rows):
            start = base + (r // lanes) * cols
            row = banks[r % lanes][start : start + cols]
            assert torch.equal(row, w[r])


def test_package_declares_every_constant(tmp_path):
    from nn_motion_control.deploy.hdl import PACKAGE, write_hdl

    path, _ = _checkpoint(tmp_path)
    ctrl = FixedPointController.from_checkpoint(path)
    out = tmp_path / "hdl"
    summary = write_hdl(ctrl, str(out), 4, path)
    text = (out / PACKAGE).read_text()
    assert "--  Author: richard.cunningham@diamond.ac.uk" in text
    for name in ("NN_LAYER_BASE", "NN_INPUT_MULT", "NN_HOLD_GAIN", "NN_DECAY"):
        assert f"constant {name}" in text
    assert len(list(out.glob("weights_lane*.mem"))) == 4
    assert summary["words"] <= summary["depth"]
