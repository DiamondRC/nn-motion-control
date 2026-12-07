"""
The hold feedforward: a fixed command per position unit added outside the
controller net, and the residual command input that goes with it.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from nn_motion_control.control.controller import (
    ControllerNet,
    FeatureSpec,
    NNPolicy,
)
from nn_motion_control.control.resource import QuantSpec
from nn_motion_control.plant.plant import Plant
from nn_motion_control.training.control_run import fit_hold_gain, warm_start

REPO = Path(__file__).resolve().parents[1]
QUANT = [QuantSpec(32, 48), QuantSpec(32, 32)]
SAFE = torch.tensor([[-100.0, 100.0], [-80.0, 120.0]])
GAIN = torch.tensor([[0.02, 0.001], [-0.002, 0.03]])
# Keeps a random net's term small, so the commands stay off the rails.
NET_SHRINK = 0.01
# Holds in the invariance test stay this far inside the safe range.
HOLD_BOUND = 20.0


def _policy(features, hold_gain=GAIN):
    torch.manual_seed(0)
    net = ControllerNet(2 * len(features), 2, [8], QUANT, hold_gain=hold_gain)

    return net, NNPolicy(net, FeatureSpec(features), SAFE, 2)


def test_assemble_gives_the_command_less_the_hold():
    spec = FeatureSpec(("error", "command_residual"))
    zero = torch.zeros(1, 2)
    command = torch.tensor([[5.0, -3.0]])
    hold = torch.tensor([[2.0, 1.0]])
    x = spec.assemble(zero, zero, zero, zero, command=command, hold=hold)
    assert torch.equal(x.reshape(2, 2)[:, 1], torch.tensor([3.0, -4.0]))
    with pytest.raises(ValueError, match="hold gain"):
        spec.assemble(zero, zero, zero, zero, command=command)
    with pytest.raises(ValueError, match="previous command"):
        spec.assemble(zero, zero, zero, zero, hold=hold)


def test_a_zero_net_holds_with_the_feedforward_alone():
    net, policy = _policy(("error",))
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
    ref = torch.tensor([[1000.0, -500.0], [1e5, 1e5]])
    zero = torch.zeros_like(ref)
    command, _ = policy.step(ref, zero, ref, zero, None, zero)
    expected = (ref @ GAIN.T).clamp(SAFE[:, 0], SAFE[:, 1])
    torch.testing.assert_close(command, expected)
    # The far row's hold is past the safe range on both axes.
    torch.testing.assert_close(command[1], SAFE[:, 1])


def test_relative_inputs_make_every_hold_the_same_loop():
    net, policy = _policy(("velocity", "error", "command_residual"))
    with torch.no_grad():
        net.linears[-1].weight.mul_(NET_SHRINK)
        net.linears[-1].bias.zero_()
    near = torch.tensor([[10.0, -20.0]])
    # Both holds and their sums stay inside the safe range.
    far = near + torch.tensor([[600.0, 400.0]])
    error = torch.tensor([[3.0, -7.0]])
    velocity = torch.tensor([[0.5, 0.2]])
    residual = torch.tensor([[1.5, -0.5]])
    out = []

    for ref in (near, far):
        hold = policy.hold_command(ref)
        assert hold is not None
        assert bool((hold.abs() < HOLD_BOUND).all())
        command, _ = policy.step(
            ref - error,
            velocity,
            ref,
            torch.zeros_like(ref),
            None,
            hold + residual,
        )
        assert bool((command.abs() < SAFE.abs().amin(dim=1)).all())
        out.append(command - hold)
    torch.testing.assert_close(out[0], out[1])


def test_hold_gain_round_trips_through_a_checkpoint(tmp_path):
    from nn_motion_control.control.config import (
        Controller,
        ControllerConfig,
        build_controller_net,
        save_controller_checkpoint,
    )

    config = _write_config(tmp_path, hold_feedforward=True)
    net = build_controller_net(config, hold_gain=torch.eye(3) * 0.01)
    ckpt = str(tmp_path / "ctrl.pth")
    save_controller_checkpoint(ckpt, net, config)
    loaded = Controller.from_checkpoint(ckpt)
    torch.testing.assert_close(
        cast(torch.Tensor, loaded.net.hold_gain), torch.eye(3) * 0.01
    )
    bundle = torch.load(ckpt, weights_only=False)
    del bundle["model_state_dict"]["hold_gain"]
    torch.save(bundle, ckpt)
    with pytest.raises(ValueError, match="no hold gain"):
        Controller.from_checkpoint(ckpt)
    sidecar = json.loads((tmp_path / "ctrl.export.json").read_text())
    assert sidecar["hold_feedforward"]["gain"][1][1] == pytest.approx(0.01)
    with pytest.raises(ValueError, match="hold gain"):
        build_controller_net(config)
    with pytest.raises(ValueError, match="hold_feedforward"):
        ControllerConfig(
            str(
                _write_config(
                    tmp_path, features=["error", "command_residual"]
                ).json_path
            )
        )


def test_fit_recovers_the_hold_gain_and_drops_the_offset():
    torch.manual_seed(1)
    position = torch.randn(400, 2) * 3e5
    command = position @ GAIN.T + torch.tensor([4.0, -2.0])
    frames = torch.cat([position, command], dim=1)
    plant = SimpleNamespace(
        seed_state=lambda w: (w[:, :2, -1], torch.zeros_like(w[:, :2, -1])),
        seed_command=lambda w: w[:, 2:, -1],
    )
    gain = fit_hold_gain(cast(Plant, plant), frames)
    torch.testing.assert_close(gain, GAIN, rtol=1e-5, atol=1e-8)


def test_warm_start_drops_inputs_and_carries_the_command(tmp_path):
    torch.manual_seed(0)
    # Off-zero normalisation, so dropping the position input must fold its
    # offset into the first bias.
    old = ControllerNet(
        3,
        1,
        [4],
        QUANT,
        feat_mean=torch.tensor([300.0, 0.0, 5.0]),
        feat_std=torch.tensor([50.0, 2.0, 10.0]),
    )
    bundle = {
        "artifact_type": "controller",
        "architecture": "mlp",
        "features": ["position", "error", "command"],
        "hidden": [4],
        "error_scale": None,
        "integral_lambdas": [],
        "quant": [{"weight_bits": 32, "act_bits": 48}] * 2,
        "safe_range": torch.tensor([[-1.0, 1.0]]),
        "plant_checkpoint": "plant.pth",
        "model_state_dict": old.state_dict(),
    }
    path = tmp_path / "ctrl.pth"
    torch.save(bundle, path)
    config = SimpleNamespace(
        architecture="mlp",
        axes=["x"],
        features=("error", "command_residual"),
        hidden=[4],
        error_scale=None,
        error_clip=None,
        integral_lambdas=[],
        integral_gain=None,
        quant=QUANT,
        safe_range=torch.tensor([[-1.0, 1.0]]),
        plant_checkpoint="plant.pth",
        hold_feedforward=True,
    )
    gain = torch.tensor([[0.25]])
    new = ControllerNet(2, 1, [4], QUANT, hold_gain=gain)
    warm_start(new, config, str(path))
    # The fitted gain survives a bundle saved without one.
    torch.testing.assert_close(cast(torch.Tensor, new.hold_gain), gain)
    old.eval()
    new.eval()
    x = torch.randn(5, 2)
    # The old net with its position input at zero is the new net.
    padded = torch.cat([torch.zeros(5, 1), x], dim=1)
    torch.testing.assert_close(new(x), old(padded))
    # Without the hold feedforward nothing may be dropped, and with it
    # only the absolute inputs.
    config.hold_feedforward = False
    with pytest.raises(ValueError, match="drop"):
        warm_start(new, config, str(path))
    config.hold_feedforward = True
    config.features = ("command_residual",)
    with pytest.raises(ValueError, match="drop"):
        warm_start(
            ControllerNet(1, 1, [4], QUANT, hold_gain=gain), config, str(path)
        )


def test_warm_start_refuses_to_lose_a_saved_hold(tmp_path):
    torch.manual_seed(0)
    old = ControllerNet(1, 1, [4], QUANT, hold_gain=torch.tensor([[0.25]]))
    bundle = {
        "artifact_type": "controller",
        "architecture": "mlp",
        "features": ["error"],
        "hidden": [4],
        "error_scale": None,
        "integral_lambdas": [],
        "quant": [{"weight_bits": 32, "act_bits": 48}] * 2,
        "safe_range": torch.tensor([[-1.0, 1.0]]),
        "plant_checkpoint": "plant.pth",
        "hold_feedforward": True,
        "model_state_dict": old.state_dict(),
    }
    path = tmp_path / "ctrl.pth"
    torch.save(bundle, path)
    config = SimpleNamespace(
        architecture="mlp",
        axes=["x"],
        features=("error",),
        hidden=[4],
        error_scale=None,
        error_clip=None,
        integral_lambdas=[],
        integral_gain=None,
        quant=QUANT,
        safe_range=torch.tensor([[-1.0, 1.0]]),
        plant_checkpoint="plant.pth",
        hold_feedforward=False,
    )
    with pytest.raises(ValueError, match="hold feedforward"):
        warm_start(ControllerNet(1, 1, [4], QUANT), config, str(path))


def test_a_command_on_the_rail_keeps_its_gradient():
    net, policy = _policy(("error",))
    with torch.no_grad():
        net.linears[-1].bias.fill_(1.0)  # a net term pushing up the rail
    ref = torch.tensor([[1e5, 1e5]])  # a hold past the safe range
    zero = torch.zeros_like(ref)
    command, _ = policy.step(ref - 1.0, zero, ref, zero, None, zero)
    torch.testing.assert_close(command.detach(), SAFE[:, 1][None])
    command.sum().backward()
    grad = net.linears[-1].weight.grad
    assert grad is not None and bool(grad.abs().sum() > 0)


def _write_config(tmp_path, features=None, **controller):
    from nn_motion_control.control.config import ControllerConfig

    path = tmp_path / f"ctrl_{len(list(tmp_path.glob('ctrl_*')))}.json"
    path.write_text(
        json.dumps(
            {
                "model_name": "ctrl",
                "system": str(REPO / "examples/deltabot/system.toml"),
                "run": {"out_dir": str(tmp_path)},
                "plant": {
                    "config": str(
                        REPO / "examples/deltabot/configs/plant_tcn.json"
                    ),
                    "checkpoint": str(tmp_path / "plant.pth"),
                },
                "controller": {
                    "features": features or ["error", "command"],
                    "hidden": [4],
                    "servo_rate_hz": 10000,
                    "batch_size": 32,
                    "learning_rate": 1e-3,
                    "quant": [
                        {"weight_bits": 16, "act_bits": 48},
                        {"weight_bits": 16, "act_bits": 16},
                    ],
                    **controller,
                },
            }
        )
    )

    return ControllerConfig(str(path))
