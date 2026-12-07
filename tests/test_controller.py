"""
control.controller: fake-quant, coupled MLP, BRAM export and the
DAC-clamping policy.
"""

import json

import pytest
import torch

from nn_motion_control.control.controller import (
    ControllerNet,
    FeatureSpec,
    NNPolicy,
    bounded_command,
    fake_quantize,
    quantize_to_int,
)
from nn_motion_control.control.resource import QuantSpec, score_controller


def _net(
    in_features=6, out_features=2, hidden=(8,), weight_bits=16, act_bits=16
):
    quant = [QuantSpec(weight_bits, 48)] + [
        QuantSpec(weight_bits, act_bits) for _ in hidden
    ]
    torch.manual_seed(0)
    return ControllerNet(in_features, out_features, list(hidden), quant)


def test_integral_policy_carries_and_resets_state():
    # 2 axes, 1 base feature + 2 integral taps -> 6 inputs.
    net = _net(in_features=2 * (1 + 2), out_features=2, hidden=(8,))
    pol = NNPolicy(
        net,
        FeatureSpec(("position",)),
        torch.tensor([[-1.0, 1.0]] * 2),
        2,
        integral_lambdas=[0.9, 0.99],
    )
    pos = torch.zeros(4, 2)
    ref = torch.full((4, 2), 5.0)
    z = torch.zeros(4, 2)
    pol.reset(4, "cpu")
    out = pol(pos, z, ref, z)
    assert out.shape == (4, 2)
    assert pol._s is not None and pol._s.shape == (4, 2, 2)
    # A constant error grows the EMA each step; reset returns it to zero.
    first = pol._s.clone()
    pol(pos, z, ref, z)
    assert (pol._s.abs() > first.abs()).all()
    pol.reset(4, "cpu")
    assert float(pol._s.abs().sum()) == 0.0


def test_integral_policy_rollout_is_differentiable():
    net = _net(in_features=1 * (1 + 1), out_features=1, hidden=(4,))
    pol = NNPolicy(
        net,
        FeatureSpec(("error",)),
        torch.tensor([[-1.0, 1.0]]),
        1,
        integral_lambdas=[0.95],
    )
    pol.reset(3, "cpu")
    ref = torch.randn(3, 1)
    pos = torch.zeros(3, 1, requires_grad=True)
    z = torch.zeros(3, 1)
    loss = torch.stack([pol(pos, z, ref, z) for _ in range(5)]).pow(2).mean()
    loss.backward()
    assert next(net.parameters()).grad is not None


def test_feature_assembly_is_axis_major():
    spec = FeatureSpec(("position", "velocity", "error"))
    pos = torch.tensor([[1.0, 2.0]])  # [B=1, A=2]
    vel = torch.tensor([[3.0, 4.0]])
    ref = torch.tensor([[10.0, 20.0]])
    x = spec.assemble(pos, vel, ref, torch.zeros_like(ref))
    # Axis-major: [x_pos, x_vel, x_err, y_pos, y_vel, y_err]; error = ref - pos.
    assert x.shape == (1, 6)
    assert torch.equal(x[0], torch.tensor([1.0, 3.0, 9.0, 2.0, 4.0, 18.0]))


def test_feedforward_features_assembled():
    spec = FeatureSpec(("reference_velocity", "velocity_error"))
    pos = torch.zeros(1, 1)
    vel = torch.tensor([[2.0]])
    ref = torch.zeros(1, 1)
    ref_v = torch.tensor([[5.0]])
    x = spec.assemble(pos, vel, ref, ref_v)  # [B=1, A*F=2]
    # reference_velocity = 5, velocity_error = ref_v - vel = 3.
    assert torch.equal(x[0], torch.tensor([5.0, 3.0]))


def test_feature_spec_rejects_unknown():
    with pytest.raises(ValueError, match="Unknown controller features"):
        FeatureSpec(("position", "acceleration"))


def test_controller_forward_shape():
    net = _net(in_features=6, out_features=2, hidden=(8, 8))
    out = net(torch.randn(5, 6))
    assert out.shape == (5, 2)


def test_fake_quantize_passthrough_and_grid():
    x = torch.randn(1000)
    # 32-bit (and wider) is a full-precision pass-through.
    assert torch.equal(fake_quantize(x, 32), x)
    # 4-bit lands every value on the symmetric integer grid.
    q = fake_quantize(x, 4)
    codes, scale = quantize_to_int(x, 4)
    assert torch.allclose(q, codes.to(x.dtype) * scale, atol=1e-6)
    assert (
        int(codes.abs().max()) <= (1 << 3) - 1
    )  # symmetric 4-bit -> |code| <= 7


def test_fake_quantize_straight_through_gradient():
    w = torch.randn(20, requires_grad=True)
    fake_quantize(w, 8).sum().backward()
    # STE routes a unit gradient straight through the rounding.
    assert w.grad is not None
    assert torch.allclose(w.grad, torch.ones_like(w))


def test_policy_bounds_to_safe_range():
    net = _net(in_features=6, out_features=2, hidden=(8,))
    with torch.no_grad():
        for param in net.parameters():  # push the tanh head into saturation
            param.mul_(1000.0)
    safe = torch.tensor([[-1.0, 1.0], [-2.0, 3.0]])
    policy = NNPolicy(
        net, FeatureSpec(("position", "velocity", "error")), safe, 2
    )
    dac = policy(
        torch.randn(7, 2),
        torch.randn(7, 2),
        torch.randn(7, 2),
        torch.randn(7, 2),
    )
    assert dac.shape == (7, 2)
    # tanh bounds the command inside the per-axis safe range.
    assert torch.all(dac[:, 0] >= -1.0) and torch.all(dac[:, 0] <= 1.0)
    assert torch.all(dac[:, 1] >= -2.0) and torch.all(dac[:, 1] <= 3.0)


def test_input_normalization_is_applied():
    net = _net(in_features=6, out_features=2, hidden=(8,))
    x = torch.randn(3, 6)
    base = net(x).clone()
    with torch.no_grad():
        net.get_buffer("feat_mean").add_(5.0)  # shift the input normalisation
    assert not torch.allclose(base, net(x))  # forward actually uses the buffer


def test_policy_is_differentiable_through_net():
    net = _net(in_features=6, out_features=2, hidden=(8,))
    safe = torch.tensor([[-1e6, 1e6], [-1e6, 1e6]])  # wide so nothing saturates
    policy = NNPolicy(
        net, FeatureSpec(("position", "velocity", "error")), safe, 2
    )
    dac = policy(
        torch.randn(4, 2),
        torch.randn(4, 2),
        torch.randn(4, 2),
        torch.randn(4, 2),
    )
    dac.pow(2).sum().backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert grads and any(g.abs().sum() > 0 for g in grads)


def test_policy_rejects_mismatched_shapes():
    net = _net(in_features=6, out_features=2, hidden=(8,))
    with pytest.raises(ValueError, match="axes\\*\\(features"):
        NNPolicy(
            net, FeatureSpec(("position",)), torch.zeros(2, 2), 2
        )  # 2*1 != 6
    with pytest.raises(ValueError, match="Safe_range must be"):
        NNPolicy(
            net,
            FeatureSpec(("position", "velocity", "error")),
            torch.zeros(3),
            2,
        )


ASYM_RANGE = torch.tensor([[-2062.0, 1054.0], [-1286.0, 1271.0]])


def test_zero_output_is_zero_command_on_an_asymmetric_range():
    # A zero tanh output is the stage at rest, not the range's midpoint.
    lo, hi = ASYM_RANGE[:, 0], ASYM_RANGE[:, 1]
    assert torch.equal(
        bounded_command(torch.zeros(1, 2), lo, hi), torch.zeros(1, 2)
    )
    # Each sign saturates at its own limit.
    rails = bounded_command(torch.tensor([[1.0, -1.0], [-1.0, 1.0]]), lo, hi)
    assert torch.equal(
        rails, torch.tensor([[1054.0, -1286.0], [-2062.0, 1271.0]])
    )


def test_policy_with_zeroed_output_commands_zero():
    net = _net(in_features=2, out_features=2, hidden=(4,))
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
    policy = NNPolicy(net, FeatureSpec(("error",)), ASYM_RANGE, 2)
    dac = policy(*(torch.randn(3, 2) for _ in range(4)))
    assert torch.equal(dac, torch.zeros(3, 2))


def test_safe_range_must_contain_zero():
    net = _net(in_features=2, out_features=2, hidden=(4,))
    with pytest.raises(ValueError, match="contain zero"):
        NNPolicy(
            net,
            FeatureSpec(("error",)),
            torch.tensor([[10.0, 20.0], [-5.0, 5.0]]),
            2,
        )


def test_resource_layers_feed_score_controller():
    net = _net(in_features=6, out_features=2, hidden=(8, 8))
    layers = net.resource_layers()
    assert [(la.in_features, la.out_features) for la in layers] == [
        (6, 8),
        (8, 8),
        (8, 2),
    ]
    report = score_controller(layers, servo_rate_hz=10_000)
    assert report.macs == 6 * 8 + 8 * 8 + 8 * 2
    assert layers[0].dsp_per_mac == 2  # wide 48-bit input layer


def test_bram_export_round_trips_json():
    net = _net(in_features=6, out_features=2, hidden=(8,), weight_bits=8)
    export = net.export_bram()
    blob = json.dumps(
        export.to_dict()
    )  # must be JSON-serialisable (no tensors)
    back = json.loads(blob)
    assert len(back["layers"]) == 2
    first = back["layers"][0]
    assert len(first["weight_codes"]) == 8  # out neurons of layer 0
    assert len(first["weight_codes"][0]) == 6  # in features
    assert (
        max(abs(c) for row in first["weight_codes"] for c in row)
        <= (1 << 7) - 1
    )


def test_per_row_fake_quantize_keeps_rows_independent():
    x = torch.tensor([[0.3, -0.7, 0.1], [0.2, 0.5, -0.4]])
    alone = fake_quantize(x[:1], 4, per_row=True)
    big = torch.cat([x[:1], 1e6 * x[1:]])
    assert torch.equal(fake_quantize(big, 4, per_row=True)[:1], alone)
    # A single row is the per-tensor result, the deployed behaviour.
    assert torch.equal(alone, fake_quantize(x[:1], 4))


def test_soft_clip_is_linear_inside_and_bounded_outside():
    from nn_motion_control.control.controller import soft_clip

    x = torch.tensor([1.0, -1.0, 1e6, -1e6])
    out = soft_clip(x, 100.0)
    assert torch.allclose(out[:2], x[:2], rtol=1e-4)
    assert out.abs().max() <= 100.0
    assert torch.equal(soft_clip(x, None), x)


def test_fixed_activation_scales_are_learnt_then_frozen_and_exported():
    torch.manual_seed(0)
    net = ControllerNet(3, 1, [8], [QuantSpec(16, 48), QuantSpec(16, 8)])
    assert not net.get_buffer("act_amax").any()  # unobserved, per-row
    net.train()
    net(torch.randn(64, 3))
    assert not net.get_buffer("act_amax").any()  # committed per batch
    net.commit_act_scales()
    amax = net.get_buffer("act_amax").clone()
    assert amax[0] == 0  # the wide input layer is not quantised
    assert amax[1] > 0
    # Frozen in eval: rows no longer change each other's scale.
    net.eval()
    x = torch.randn(4, 3)
    alone = net(x[:1])
    big = torch.cat([x[:1], 1e4 * x[1:]])
    assert torch.equal(net(big)[:1], alone)
    assert torch.equal(net.get_buffer("act_amax"), amax)
    layers = net.export_bram().layers
    assert layers[0].act_scale is None
    assert layers[1].act_scale == pytest.approx(
        float(net.act_scale(1)), rel=1e-6
    )


def test_fixed_activation_range_only_grows():
    torch.manual_seed(0)
    net = ControllerNet(3, 1, [8], [QuantSpec(16, 48), QuantSpec(16, 24)])
    net.train()
    net(10.0 * torch.randn(64, 3))
    net.commit_act_scales()
    wide = net.get_buffer("act_amax").clone()
    # Quieter batches afterwards must not shrink it into saturating the
    # larger inputs it has already seen.
    for _ in range(20):
        net(0.01 * torch.randn(64, 3))
        net.commit_act_scales()
    assert torch.equal(net.get_buffer("act_amax"), wide)


def test_integral_tap_sums_the_error_and_clamps_it():
    # 1 axis, 1 feature + one EMA tap + the integral.
    net = _net(in_features=3, out_features=1, hidden=(4,))
    pol = NNPolicy(
        net,
        FeatureSpec(("error",)),
        torch.tensor([[-1.0, 1.0]]),
        1,
        integral_lambdas=[0.9],
        integral_gain=0.5,
        integral_limit=4.0,
    )
    assert pol.n_taps == 2
    pos, z = torch.zeros(1, 1), torch.zeros(1, 1)
    ref = torch.ones(1, 1)
    pol.reset(1, "cpu")

    for _ in range(3):
        pol(pos, z, ref, z)
    s = pol._s
    assert s is not None
    # The EMA settles towards the error, the sum keeps adding gain * error.
    assert float(s[0, 0, 0]) == pytest.approx(1 - 0.9**3)
    assert float(s[0, 0, 1]) == pytest.approx(1.5)

    for _ in range(10):
        pol(pos, z, ref, z)
    assert float(pol._s[0, 0, 1]) == pytest.approx(4.0)  # anti-windup
    # With no error the sum holds still: a stationary loop has zero error.
    held = pol._s.clone()
    pol(pos, z, torch.zeros(1, 1), z)
    assert float(pol._s[0, 0, 1]) == pytest.approx(float(held[0, 0, 1]))


def test_integral_tap_settings_are_validated():
    net = _net(in_features=2, out_features=1, hidden=(4,))
    args = (net, FeatureSpec(("error",)), torch.tensor([[-1.0, 1.0]]), 1)
    with pytest.raises(ValueError, match="Integral_gain"):
        NNPolicy(*args, integral_gain=0.0)
    with pytest.raises(ValueError, match="Integral_limit"):
        NNPolicy(*args, integral_gain=0.1, integral_limit=-1.0)
    with pytest.raises(ValueError, match="go together"):
        NNPolicy(*args, integral_limit=1.0)
    with pytest.raises(ValueError, match="go together"):
        NNPolicy(*args, integral_gain=0.1)


def test_hold_over_starts_chosen_rows_from_given_taps():
    net = _net(in_features=2, out_features=1, hidden=(4,))
    pol = NNPolicy(
        net,
        FeatureSpec(("error",)),
        torch.tensor([[-1.0, 1.0]]),
        1,
        integral_gain=0.1,
        integral_limit=10.0,
    )
    pol.hold_over(torch.full((1, 1, 1), 3.0), torch.tensor([2]))
    pol.reset(4, "cpu")
    taps = pol.taps
    assert taps is not None
    assert taps.flatten().tolist() == [0.0, 0.0, 3.0, 0.0]
    # Once only: the next reset starts every row at rest.
    pol.reset(4, "cpu")
    assert float(pol.taps.abs().sum()) == 0.0


def test_bound_state_limits_the_gradient_through_the_taps():
    net = _net(in_features=2, out_features=1, hidden=(4,))
    pol = NNPolicy(
        net,
        FeatureSpec(("error",)),
        torch.tensor([[-1.0, 1.0]]),
        1,
        integral_gain=1.0,
        integral_limit=1e6,
    )
    pol.reset(2, "cpu")
    pos = torch.zeros(2, 1, requires_grad=True)
    z = torch.zeros(2, 1)
    pol(pos, z, torch.ones(2, 1), z)
    pol.bound_state(1e-3)
    # d(sum)/d(position) is -1 per row; bounded to norm 1e-3.
    (pol.taps.sum() * 1e3).backward()
    assert torch.allclose(pos.grad.abs(), torch.full((2, 1), 1e-3))


def test_integral_output_gain_adds_to_the_raw_output():
    quant = [QuantSpec(32, 48), QuantSpec(32, 32)]
    torch.manual_seed(0)
    plain = ControllerNet(2, 1, [4], quant)
    gained = ControllerNet(2, 1, [4], quant, integral_out=torch.tensor([3.0]))
    gained.load_state_dict(plain.state_dict(), strict=False)
    safe = torch.tensor([[-2.0, 6.0]])  # half range 4

    def policy(net):
        return NNPolicy(
            net,
            FeatureSpec(("error",)),
            safe,
            1,
            integral_gain=0.5,
            integral_limit=10.0,
        )

    taps = torch.full((1, 1, 1), 0.4)
    args = (torch.zeros(1, 1), torch.zeros(1, 1), torch.ones(1, 1))
    z = torch.zeros(1, 1)
    u0, s0 = policy(plain).step(*args, z, taps, z)
    u1, s1 = policy(gained).step(*args, z, taps, z)
    assert torch.equal(s0, s1)

    # Undo the bounding: the raw outputs differ by gain * sum / half range.
    def raw(u):
        return torch.atanh(torch.where(u >= 0, u / 6.0, u / 2.0))

    expected = 3.0 * float(s1[0, 0, -1]) / 4.0
    assert float((raw(u1) - raw(u0)).detach()) == pytest.approx(
        expected, rel=1e-2
    )


def test_a_bundle_without_the_integral_gain_loads_at_its_init():
    quant = [QuantSpec(32, 48), QuantSpec(32, 32)]
    old = ControllerNet(2, 1, [4], quant)
    new = ControllerNet(2, 1, [4], quant, integral_out=torch.tensor([0.02]))
    new.load_state_dict(old.state_dict())
    assert new.integral_out is not None
    assert float(new.integral_out.detach()[0]) == pytest.approx(0.02)
