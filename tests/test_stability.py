"""
Closed-loop radius and the plant's one-step map.
"""

import numpy as np
import pytest
import torch
from tests.test_control_trainer import _dac_plant

from nn_motion_control.control.controller import (
    ControllerNet,
    FeatureSpec,
    NNPolicy,
    QuantSpec,
)
from nn_motion_control.control.stability import (
    closed_loop_radius,
    leading_magnitudes,
)

GAIN = 0.3
WINDOW = 4


def _policy():
    torch.manual_seed(0)
    net = ControllerNet(1, 1, [4], [QuantSpec(32, 48), QuantSpec(32, 32)])

    return NNPolicy(
        net, FeatureSpec(("error",)), torch.tensor([[-10.0, 10.0]]), 1
    )


def _seed(position=0.0, command=0.0):
    w = torch.zeros(1, 3, WINDOW)
    w[0, 0] = position
    w[0, 2] = command

    return w


def test_one_step_matches_the_rollout():
    plant = _dac_plant(GAIN)
    warmup = torch.randn(2, 3, WINDOW)
    commands = torch.randn(2, 5, 1)

    class Play:
        k = 0

        def __call__(self, p, v, r, rv):
            out = commands[:, Play.k]
            Play.k += 1

            return out

    pos, _ = plant.closed_loop_rollout(warmup, torch.zeros(2, 5, 1), Play(), 5)
    window = warmup

    for k in range(5):
        window = plant.one_step(window, commands[:, k])
        p, _ = plant.observe(window)
        torch.testing.assert_close(p, pos[:, k])


def test_radius_matches_the_loop_it_linearises():
    plant, policy = _dac_plant(GAIN), _policy()
    warmup = _seed()
    # The command's slope in the position at a hold: the loop is then
    # p' = p + g u_prev, u = -c p, whose characteristic is z^2 - z + g c.
    p = torch.zeros(1, 1, requires_grad=True)
    u, _ = policy.step(
        p,
        torch.zeros(1, 1),
        torch.zeros(1, 1),
        torch.zeros(1, 1),
        None,
        torch.zeros(1, 1),
    )
    c = -torch.autograd.grad(u.sum(), p)[0].item()
    expected = np.abs(np.roots([1.0, -1.0, GAIN * c])).max()
    radius = closed_loop_radius(plant, policy, warmup)
    assert abs(radius.item() - expected) < 1e-5


def test_radius_gradient_matches_a_finite_difference():
    plant, policy = _dac_plant(GAIN), _policy()
    weight = next(policy.net.parameters())
    radius = closed_loop_radius(plant, policy, _seed())
    radius.sum().backward()
    assert weight.grad is not None
    step = 1e-4 * weight.grad / weight.grad.norm()
    with torch.no_grad():
        weight += step
        moved = closed_loop_radius(plant, policy, _seed())
    predicted = (weight.grad * step).sum()
    assert torch.isclose(moved - radius.detach(), predicted, rtol=0.05)


def test_leading_magnitudes_match_the_eigenvalues():
    torch.manual_seed(1)
    m = torch.randn(12, 12) * 0.3
    mags = leading_magnitudes(m, modes=5)
    expected = torch.linalg.eigvals(m).abs().sort(descending=True).values[:5]
    torch.testing.assert_close(mags, expected)


def test_leading_magnitudes_gradient_matches_a_finite_difference():
    torch.manual_seed(2)
    base = torch.randn(10, 10, dtype=torch.float64) * 0.4
    direction = torch.randn(10, 10, dtype=torch.float64)
    m = base.clone().requires_grad_(True)
    leading_magnitudes(m, modes=4).sum().backward()
    assert m.grad is not None
    predicted = (m.grad * direction).sum()
    eps = 1e-6
    moved = leading_magnitudes(base + eps * direction, modes=4).sum()
    actual = (moved - leading_magnitudes(base, modes=4).sum()) / eps
    assert torch.isclose(actual, predicted, rtol=1e-3)


def _biased_policy():
    # u = 10 tanh(0.01 (e + 5) - 0.04) ~ 0.1 (e + 1): it settles where the
    # error is -1, one unit past its reference.
    policy = _policy()
    first, last = policy.net.linears[0], policy.net.linears[-1]
    with torch.no_grad():
        first.weight.zero_()
        first.bias.zero_()
        first.weight[0, 0] = 1.0
        first.bias[0] = 5.0
        last.weight.zero_()
        last.weight[0, 0] = 0.01
        last.bias.fill_(-0.04)

    return policy


def test_equilibrium_offset_predicts_where_the_hold_settles():
    from nn_motion_control.control.stability import closed_loop_analysis

    plant, policy = _dac_plant(GAIN), _biased_policy()
    warmup = _seed()
    magnitudes, offset = closed_loop_analysis(plant, policy, warmup)
    assert magnitudes[0, 0] < 1.0
    steps = 2000
    reference = torch.zeros(1, steps, 1)
    with torch.no_grad():
        pos, _ = plant.closed_loop_rollout(warmup, reference, policy, steps)
    settled = pos[0, -1, 0].item()
    assert abs(settled - 1.0) < 0.05
    assert abs(offset[0, 0].item() - settled) < 0.05 * abs(settled)


def test_equilibrium_offset_carries_a_gradient():
    from nn_motion_control.control.stability import closed_loop_analysis

    plant, policy = _dac_plant(GAIN), _biased_policy()
    _, offset = closed_loop_analysis(plant, policy, _seed())
    offset.abs().sum().backward()
    assert policy.net.linears[-1].bias.grad is not None
    assert policy.net.linears[-1].bias.grad.abs().sum() > 0


def _integral_policy(weight, limit, output=None):
    # The biased law of '_biased_policy' plus a true integral, entering the
    # first layer with 'weight' (at zero the net ignores it) and optionally
    # the output with gain 'output'.
    torch.manual_seed(0)
    net = ControllerNet(
        2,
        1,
        [4],
        [QuantSpec(32, 48), QuantSpec(32, 32)],
        integral_out=None if output is None else torch.tensor([output]),
    )
    policy = NNPolicy(
        net,
        FeatureSpec(("error",)),
        torch.tensor([[-10.0, 10.0]]),
        1,
        integral_gain=0.01,
        integral_limit=limit,
    )
    first, last = net.linears[0], net.linears[-1]
    with torch.no_grad():
        first.weight.zero_()
        first.bias.zero_()
        first.weight[0, 0] = 1.0
        first.weight[0, 1] = weight
        first.bias[0] = 5.0
        last.weight.zero_()
        last.weight[0, 0] = 0.01
        last.bias.fill_(-0.04)

    return policy


@pytest.mark.parametrize(
    "weight, limit, output",
    [
        (0.0, 100.0, None),  # ignored: settles one unit past, as without it
        (1.0, 100.0, None),  # used: the integral removes the offset
        (1.0, 0.5, None),  # saturated: held at its limit, part remains
        (0.0, 100.0, 0.5),  # the output path alone removes it
    ],
)
def test_equilibrium_offset_with_an_integral(weight, limit, output):
    from nn_motion_control.control.stability import closed_loop_analysis

    plant = _dac_plant(GAIN)
    policy = _integral_policy(weight, limit, output)
    magnitudes, offset = closed_loop_analysis(plant, policy, _seed())
    assert torch.isfinite(magnitudes).all()
    steps = 3000
    with torch.no_grad():
        pos, _ = plant.closed_loop_rollout(
            _seed(), torch.zeros(1, steps, 1), policy, steps
        )
    settled = pos[0, -1, 0].item()
    assert abs(offset[0, 0].item() - settled) < 0.05


def test_leading_magnitudes_leaves_its_input_untouched():
    # This build's CUDA eig of an adjoint view writes into the shared
    # storage, which corrupted the offset solve that follows.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    jacobian = torch.randn(30, 30, device=device)
    before = jacobian.clone()
    leading_magnitudes(jacobian, modes=4)
    assert torch.equal(jacobian, before)


def test_controller_response_of_a_pure_integral_path():
    from nn_motion_control.control.stability import controller_response

    # A net with no weights: the command is the integral path alone, u =
    # hi * k * sum / half with sum += g e, so C(z) = -hi k g / (half (1 -
    # z^-1)) per unit of position.
    k, g, lo, hi = 0.5, 0.01, -2.0, 6.0
    net = ControllerNet(
        2,
        1,
        [4],
        [QuantSpec(32, 48), QuantSpec(32, 32)],
        integral_out=torch.tensor([k]),
    )
    with torch.no_grad():
        for layer in net.linears:
            layer.weight.zero_()
            layer.bias.zero_()
    policy = NNPolicy(
        net,
        FeatureSpec(("error",)),
        torch.tensor([[lo, hi]]),
        1,
        integral_gain=g,
        integral_limit=1e6,
    )
    freqs = torch.tensor([10.0, 100.0, 1000.0])
    rate = 10_000.0
    c = controller_response(
        policy, torch.zeros(1, 1), torch.zeros(1, 1), freqs, rate
    )
    z1 = torch.exp(-2j * np.pi * freqs.double() / rate)
    expected = -hi * k * g / ((hi - lo) / 2 * (1 - z1))
    torch.testing.assert_close(
        c[:, 0, 0].to(torch.complex128), expected, rtol=1e-4, atol=0.0
    )


def test_controller_response_defaults_to_a_hold_and_moves_with_its_point():
    from nn_motion_control.control.stability import controller_response

    torch.manual_seed(0)
    net = ControllerNet(
        3, 1, [8], [QuantSpec(32, 48), QuantSpec(32, 32)]
    )  # fmt: skip
    policy = NNPolicy(
        net,
        FeatureSpec(("error", "velocity")),
        torch.tensor([[-5.0, 5.0]]),
        1,
        integral_lambdas=[0.9],
    )
    freqs = torch.tensor([10.0, 100.0])
    rate = 10_000.0
    p, u = torch.full((1, 1), 0.3), torch.full((1, 1), 0.1)
    hold = controller_response(policy, p, u, freqs, rate)
    spelled = controller_response(
        policy, p, u, freqs, rate,
        velocity=torch.zeros(1, 1), reference=p,
        reference_velocity=torch.zeros(1, 1), taps=torch.zeros(1, 1, 1),
    )  # fmt: skip
    torch.testing.assert_close(hold, spelled)
    # A point moving and lagging its reference sits elsewhere on the net.
    moving = controller_response(
        policy, p, u, freqs, rate,
        velocity=torch.full((1, 1), 2.0), reference=p + 3.0,
        reference_velocity=torch.full((1, 1), 2.0),
        taps=torch.full((1, 1, 1), 1.0),
    )  # fmt: skip
    assert not torch.allclose(hold, moving)


def test_sensitivity_peak_of_a_scalar_loop():
    from nn_motion_control.control.stability import sensitivity_peak_db

    h = torch.tensor([2.0, 1.0, 0.5], dtype=torch.complex64)[:, None, None]
    c = torch.tensor([-0.1, 0.4, -1.0], dtype=torch.complex64)[:, None, None]
    # S = 1 / (1 - H C): 1/1.2, 1/0.6, 1/1.5, so the peak is 1/0.6.
    peak = sensitivity_peak_db(c, h)
    assert float(peak) == pytest.approx(20 * np.log10(1 / 0.6), rel=1e-5)
