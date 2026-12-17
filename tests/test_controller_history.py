"""
The controller's decimated input history: lags, take-over, warm start and
linearisation.
"""

from types import SimpleNamespace

import pytest
import torch

from nn_motion_control.control.controller import (
    ControllerNet,
    FeatureSpec,
    NNPolicy,
)
from nn_motion_control.control.resource import QuantSpec
from nn_motion_control.control.stability import controller_response

QUANT = [QuantSpec(32, 48), QuantSpec(32, 32)]
SAFE = torch.tensor([[-5.0, 5.0], [-5.0, 5.0]])
FEATURES = ("velocity", "error")
LAMBDAS = [0.9]
TAPS, STRIDE = 3, 2
AXES = 2
PER_AXIS = len(FEATURES) + len(LAMBDAS)


def _policy(history_taps=TAPS, net=None):
    width = PER_AXIS + 2 * history_taps
    torch.manual_seed(0)
    net = net or ControllerNet(AXES * width, AXES, [8], QUANT)

    return NNPolicy(
        net,
        FeatureSpec(FEATURES),
        SAFE,
        AXES,
        integral_lambdas=LAMBDAS,
        history_taps=history_taps,
        history_stride=STRIDE,
    )


def _zero_history_net(plain: ControllerNet) -> ControllerNet:
    """
    'plain' widened with zero-weight history columns after each axis's own
    inputs.
    """

    wide = ControllerNet(AXES * (PER_AXIS + 2 * TAPS), AXES, [8], QUANT)
    state = plain.state_dict()
    weight = torch.zeros_like(wide.linears[0].weight)
    width = PER_AXIS + 2 * TAPS

    for a in range(AXES):
        weight[:, a * width : a * width + PER_AXIS] = state["linears.0.weight"][
            :, a * PER_AXIS : (a + 1) * PER_AXIS
        ]
    state = dict(state)
    state["linears.0.weight"] = weight

    for key in ("feat_mean", "feat_std"):
        merged = wide.state_dict()[key].clone()

        for a in range(AXES):
            merged[a * width : a * width + PER_AXIS] = plain.state_dict()[key][
                a * PER_AXIS : (a + 1) * PER_AXIS
            ]
        state[key] = merged
    wide.load_state_dict(state)

    return wide


def _roll(policy, positions, reference):
    policy.reset(positions.shape[0], "cpu")
    policy.prime(torch.full((positions.shape[0], AXES), 0.5))
    out, prev = [], positions[:, 0]

    for k in range(positions.shape[1]):
        p = positions[:, k]
        out.append(policy(p, p - prev, reference, torch.zeros_like(p)))
        prev = p

    return torch.stack(out, dim=1)


def test_zero_history_weights_match_the_plain_policy():
    torch.manual_seed(1)
    plain = _policy(history_taps=0)
    wide = _policy(net=_zero_history_net(plain.net))
    positions = torch.cumsum(torch.randn(4, 30, AXES), dim=1)
    reference = torch.randn(4, AXES)
    torch.testing.assert_close(
        _roll(wide, positions, reference), _roll(plain, positions, reference)
    )


def test_history_inputs_take_the_lagged_readings_and_commands():
    policy = _policy()
    seen = []
    forward = policy.net.forward
    policy.net.forward = lambda x: (seen.append(x.detach()), forward(x))[1]
    # A ramp: the reading k ticks ago is k ticks of slope behind.
    slope = torch.tensor([2.0, -3.0])
    positions = (torch.arange(20.0)[:, None] * slope)[None]
    commands = _roll(policy, positions, torch.zeros(1, AXES))
    width = PER_AXIS + 2 * TAPS
    x = seen[-1].reshape(1, AXES, width)
    k = positions.shape[1] - 1
    lags = torch.arange(1, TAPS + 1) * STRIDE

    for a in range(AXES):
        torch.testing.assert_close(
            x[0, a, PER_AXIS : PER_AXIS + TAPS], -slope[a] * lags.float()
        )
        expected = commands[0, k - lags, a] - commands[0, k - 1, a]
        torch.testing.assert_close(x[0, a, PER_AXIS + TAPS :], expected)


def test_history_starts_full_of_the_take_over():
    policy = _policy()
    seen = []
    forward = policy.net.forward
    policy.net.forward = lambda x: (seen.append(x.detach()), forward(x))[1]
    positions = torch.full((3, 1, AXES), 7.0)
    _roll(policy, positions, torch.zeros(3, AXES))
    x = seen[0].reshape(3, AXES, PER_AXIS + 2 * TAPS)
    # Every history input is zero at the first tick: a bumpless take-over.
    assert torch.equal(x[..., PER_AXIS:], torch.zeros(3, AXES, 2 * TAPS))


def test_controller_response_carries_the_history():
    torch.manual_seed(2)
    plain = _policy(history_taps=0)
    wide = _policy(net=_zero_history_net(plain.net))
    freqs = torch.tensor([10.0, 200.0])
    args = (
        torch.full((1, AXES), 3.0),
        torch.full((1, AXES), 0.5),
        freqs,
        10_000.0,
    )
    torch.testing.assert_close(
        controller_response(wide, *args), controller_response(plain, *args)
    )
    # Weights on the history change the response.
    with torch.no_grad():
        wide.net.linears[0].weight[:, PER_AXIS] = 1.0
    assert not torch.allclose(
        controller_response(wide, *args), controller_response(plain, *args)
    )


def test_warm_start_adds_the_history_at_zero_weight(tmp_path):
    from nn_motion_control.training.control_run import warm_start

    torch.manual_seed(3)
    old = ControllerNet(AXES * PER_AXIS, AXES, [8], QUANT)
    bundle = {
        "artifact_type": "controller",
        "architecture": "mlp",
        "features": list(FEATURES),
        "hidden": [8],
        "error_scale": None,
        "integral_lambdas": LAMBDAS,
        "quant": [
            {"weight_bits": 32, "act_bits": 48},
            {"weight_bits": 32, "act_bits": 32},
        ],
        "safe_range": SAFE,
        "plant_checkpoint": "plant.pth",
        "model_state_dict": old.state_dict(),
    }
    path = tmp_path / "ctrl.pth"
    torch.save(bundle, path)
    config = SimpleNamespace(
        architecture="mlp",
        axes=["x", "y"],
        features=FEATURES,
        hidden=[8],
        error_scale=None,
        error_clip=None,
        integral_lambdas=LAMBDAS,
        integral_gain=None,
        quant=QUANT,
        safe_range=SAFE,
        plant_checkpoint="plant.pth",
        history_taps=TAPS,
        history_stride=STRIDE,
    )
    new = ControllerNet(AXES * (PER_AXIS + 2 * TAPS), AXES, [8], QUANT)
    warm_start(new, config, str(path))
    old.eval()
    new.eval()
    x = torch.randn(5, AXES, PER_AXIS)
    wide = torch.cat([x, 9.0 * torch.randn(5, AXES, 2 * TAPS)], dim=-1)
    torch.testing.assert_close(new(wide.reshape(5, -1)), old(x.reshape(5, -1)))
    # A saved history of another shape is refused.
    torch.save(
        {**bundle, "history": {"taps": TAPS, "stride": STRIDE + 1}}, path
    )
    with pytest.raises(ValueError, match="history"):
        warm_start(new, config, str(path))


def test_a_held_over_row_keeps_its_history():
    policy = _policy()
    positions = torch.cumsum(torch.randn(2, 12, AXES), dim=1)
    _roll(policy, positions, torch.zeros(2, AXES))
    carried = policy.taps.detach().clone()
    policy.hold_over(carried[:1], torch.tensor([0]))
    seen = []
    forward = policy.net.forward
    policy.net.forward = lambda x: (seen.append(x.detach()), forward(x))[1]
    policy.reset(2, "cpu")
    policy.prime(torch.zeros(2, AXES))
    p = torch.full((2, AXES), 50.0)
    policy(p, torch.zeros_like(p), torch.zeros_like(p), torch.zeros_like(p))
    x = seen[0].reshape(2, AXES, PER_AXIS + 2 * TAPS)[..., PER_AXIS:]
    # The carried row reads its old lines, the fresh one starts at zero.
    assert bool((x[0] != 0).any())
    assert torch.equal(x[1], torch.zeros_like(x[1]))


def test_the_command_line_is_cut_with_the_fed_back_command():
    policy = _policy()
    p = torch.zeros(1, AXES, requires_grad=True)
    policy.reset(1, "cpu")
    policy.prime(torch.zeros(1, AXES))
    policy(p, p * 0, p * 0, p * 0)
    span = policy.history_span
    commands = policy.taps[..., policy.n_taps + span :]
    reads = policy.taps[..., policy.n_taps : policy.n_taps + span]
    # No gradient reaches the reading through the command line. The
    # reading line itself carries it.
    (through_commands,) = torch.autograd.grad(
        commands.sum(), p, retain_graph=True, allow_unused=True
    )
    assert through_commands is None or not bool(through_commands.any())
    (through_reads,) = torch.autograd.grad(reads.sum(), p)
    assert bool(through_reads.any())
