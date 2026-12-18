"""
training.control: the closed-loop objective and policy-gradient trainer.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from nn_motion_control.control.controller import (
    ControllerNet,
    FeatureSpec,
    NNPolicy,
)
from nn_motion_control.control.resource import QuantSpec
from nn_motion_control.data.dataset import DatasetMetadata
from nn_motion_control.data.normalize import NormStats
from nn_motion_control.plant.plant import Plant, RolloutLayout
from nn_motion_control.training.control import (
    ControlTrainer,
    control_loss,
    growth_penalty,
    perturbation_growth,
)


class _DacDriven(nn.Module):
    """Toy plant whose position change is proportional to the applied DAC."""

    def __init__(self, gain: float = 1.0):
        super().__init__()
        self.gain = gain

    def forward(self, window):
        return (
            self.gain * window[:, 2:3, -1]
        )  # delta-position = gain * last DAC


def _dac_plant(gain: float = 1.0) -> Plant:
    layout = RolloutLayout(
        pos_cols=[0], vel_cols=[1], dac_cols=[2], n_features=3
    )
    ones = torch.ones(3)
    in_stats = NormStats(
        mean=torch.zeros(3), std=ones, normalizable=ones.bool()
    )
    t_stats = NormStats(
        mean=torch.zeros(1),
        std=torch.ones(1),
        normalizable=torch.ones(1).bool(),
    )
    return Plant(_DacDriven(gain), in_stats, t_stats, layout, device="cpu")


def _tiny_controller():
    torch.manual_seed(0)
    net = ControllerNet(1, 1, [4], [QuantSpec(32, 48), QuantSpec(32, 16)])
    policy = NNPolicy(
        net, FeatureSpec(("error",)), torch.tensor([[-10.0, 10.0]]), 1
    )
    return net, policy


def _step_to(origin, horizon, amplitude=1.0):
    target = origin + amplitude
    return target.unsqueeze(1).expand(-1, horizon, -1)


def test_control_loss_terms():
    ref = torch.zeros(2, 4, 1)
    # Effort penalises command magnitude; zero DAC -> zero effort.
    zero = control_loss(
        ref,
        ref,
        torch.zeros(2, 4, 1),
        tracking_weight=0.0,
        effort_weight=1.0,
        rate_weight=1.0,
    )
    assert torch.allclose(zero, torch.zeros(()))
    # A constant command has zero rate but nonzero effort.
    const = control_loss(
        ref,
        ref,
        torch.ones(2, 4, 1),
        tracking_weight=0.0,
        effort_weight=0.0,
        rate_weight=1.0,
    )
    assert torch.allclose(const, torch.zeros(()))
    effort = control_loss(
        ref,
        ref,
        torch.ones(2, 4, 1),
        tracking_weight=0.0,
        effort_weight=1.0,
        rate_weight=0.0,
    )
    assert torch.allclose(effort, torch.ones(()))


def test_huber_tames_the_tail():
    ref = torch.zeros(1, 1, 1)
    dac = torch.zeros(1, 1, 1)
    big = torch.full((1, 1, 1), 1000.0)  # a divergent-tail error
    mse = control_loss(
        big, ref, dac, tracking_weight=1.0, effort_weight=0.0, rate_weight=0.0
    )
    hub = control_loss(
        big,
        ref,
        dac,
        tracking_weight=1.0,
        effort_weight=0.0,
        rate_weight=0.0,
        huber_delta=100.0,
    )
    # Beyond delta Huber grows linearly: 100*(1000 - 50) = 95000, vs MSE 1e6.
    assert hub < mse
    assert torch.allclose(hub, torch.tensor(95000.0), rtol=1e-3)


def test_axis_weights_scale_per_axis_tracking():
    # Same per-axis error on 2 axes, weighting axis 0 up makes it
    # dominate the loss.
    pos = torch.tensor([[[1.0, 1.0]]])  # [B=1, H=1, A=2], error 1 on both axes
    ref = torch.zeros(1, 1, 2)
    dac = torch.zeros(1, 1, 2)
    uniform = control_loss(
        pos, ref, dac, tracking_weight=1.0, effort_weight=0.0, rate_weight=0.0
    )
    weighted = control_loss(
        pos,
        ref,
        dac,
        tracking_weight=1.0,
        effort_weight=0.0,
        rate_weight=0.0,
        axis_weights=torch.tensor([3.0, 1.0]),
    )
    # per-axis err^2 mean: uniform (1+1)/2=1; weighted (3+1)/2=2.
    assert torch.allclose(uniform, torch.tensor(1.0))
    assert torch.allclose(weighted, torch.tensor(2.0))


def test_feature_stats_covers_all_allowed_features():
    # Guard against drift between ALLOWED_FEATURES and
    # Plant.feature_stats' table.
    from nn_motion_control.control.resource import ALLOWED_FEATURES

    mean, std = _dac_plant().feature_stats(ALLOWED_FEATURES)
    assert mean.shape == (1, len(ALLOWED_FEATURES))
    assert std.shape == (1, len(ALLOWED_FEATURES))


def test_velocity_tracking_term():
    # positions step by 2/step, demanded velocity 2 -> zero velocity
    # error.
    pos = torch.tensor([[[0.0], [2.0], [4.0], [6.0]]])  # [B=1, H=4, A=1]
    ref = pos.clone()
    dac = torch.zeros(1, 4, 1)
    demand = torch.full((1, 4, 1), 2.0)  # matches the achieved per-step motion
    matched = control_loss(
        pos,
        ref,
        dac,
        tracking_weight=0.0,
        effort_weight=0.0,
        rate_weight=0.0,
        velocity_weight=1.0,
        reference_velocity=demand,
    )
    assert torch.allclose(matched, torch.zeros(()))  # achieved == demanded
    mismatched = control_loss(
        pos,
        ref,
        dac,
        tracking_weight=0.0,
        effort_weight=0.0,
        rate_weight=0.0,
        velocity_weight=1.0,
        reference_velocity=torch.zeros(1, 4, 1),
    )
    assert mismatched > matched  # demanding zero velocity while moving costs


def test_tracking_term_rewards_closeness():
    ref = torch.ones(2, 4, 1)
    dac = torch.zeros(2, 4, 1)
    near = control_loss(
        0.9 * ref,
        ref,
        dac,
        tracking_weight=1.0,
        effort_weight=0.0,
        rate_weight=0.0,
    )
    far = control_loss(
        0.1 * ref,
        ref,
        dac,
        tracking_weight=1.0,
        effort_weight=0.0,
        rate_weight=0.0,
    )
    assert near < far


def test_policy_gradient_reduces_tracking():
    plant = _dac_plant(1.0)
    # Behind the plant's one-step command delay, error alone overshoots an
    # integrator, so the controller also sees velocity to damp it.
    torch.manual_seed(0)
    net = ControllerNet(2, 1, [8], [QuantSpec(32, 48), QuantSpec(32, 16)])
    policy = NNPolicy(
        net,
        FeatureSpec(("error", "velocity")),
        torch.tensor([[-10.0, 10.0]]),
        1,
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.05)
    b, w, h = 8, 4, 12
    warmup = torch.zeros(b, 3, w)

    losses = []

    for _ in range(200):
        origin, _ = plant.seed_state(warmup)
        ref = _step_to(origin, h)
        positions, dacs = plant.closed_loop_rollout(warmup, ref, policy, h)
        loss = control_loss(
            positions,
            ref,
            dacs,
            tracking_weight=1.0,
            effort_weight=0.0,
            rate_weight=0.0,
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0] * 0.5  # tracking loss falls substantially
    origin, _ = plant.seed_state(warmup)
    ref = _step_to(origin, h)
    positions, dacs = plant.closed_loop_rollout(warmup, ref, policy, h)
    assert (
        positions[:, -1, :] - ref[:, -1, :]
    ).abs().mean() < 0.3  # settles near target
    assert dacs.abs().max() <= 10.0 + 1e-4  # stays inside the safe range


class _StubScaler:
    """Minimal GradScaler stand-in (this test never runs the training step)."""

    def __init__(self, device, enabled):
        pass


def _fake_node_info() -> DatasetMetadata:
    ones = torch.ones(1)
    return DatasetMetadata(
        input_labels=np.array(["x_pos"]),
        target_labels=np.array(["x_dac"]),
        input_denorm_params={"mean": {"x_pos": 0.0}, "std": {"x_pos": 1.0}},
        target_denorm_params={"mean": {"x_dac": 0.0}, "std": {"x_dac": 1.0}},
        loss_weights=ones,
        input_stats=NormStats(torch.zeros(1), ones, ones.bool()),
        target_stats=NormStats(torch.zeros(1), ones, ones.bool()),
    )


def test_control_trainer_forward_loss_is_differentiable(tmp_path):
    plant = _dac_plant(1.0)
    net, policy = _tiny_controller()
    b, w, h = 4, 4, 5
    batch = (torch.zeros(b, 3, w), torch.zeros(b, h, 1), torch.zeros(b, h, 1))
    trainer = ControlTrainer(
        plant,
        net,
        policy,
        controller_config=None,
        reference_gen=lambda origin, horizon, generator=None: (
            _step_to(origin, horizon),
            torch.zeros_like(_step_to(origin, horizon)),
        ),
        max_horizon=h,
        curriculum_start=h,
        curriculum_ramp=0,
        train_loader=[batch],
        val_loader=[batch],
        device="cpu",
        scaler_class=_StubScaler,
        optimizer_class=torch.optim.Adam,
        criterion_class=nn.MSELoss,
        node_info=_fake_node_info(),
        max_epochs=1,
        learning_rate=1e-3,
        min_delta=0.0,
        patience=1,
        model_name="ctrl_smoke",
        save_path=str(tmp_path / "ctrl.pth"),
        logging=False,
        accumulation_steps=1,
        training_dtype=torch.float32,
        window_size=w,
        seed=0,
    )
    trainer._on_epoch_start(0)
    loss = trainer._forward_loss(batch)
    assert loss.ndim == 0 and loss.requires_grad
    loss.backward()
    assert net.linears[0].weight.grad is not None
    # The plant was frozen when the trainer took ownership of it.
    assert all(not p.requires_grad for p in plant.model.parameters())


def _make_trainer(
    tmp_path,
    *,
    reference_gen=None,
    axis_weights=None,
    max_horizon=6,
    val_horizon=None,
    val_loader=None,
    **extra,
):
    plant = _dac_plant(1.0)
    net, policy = _tiny_controller()

    def _default_gen(origin, horizon, generator=None):
        pos = _step_to(origin, horizon)
        return pos, torch.zeros_like(pos)

    return ControlTrainer(
        plant,
        net,
        policy,
        controller_config=None,
        reference_gen=reference_gen or _default_gen,
        max_horizon=max_horizon,
        val_horizon=val_horizon,
        curriculum_start=max_horizon,
        curriculum_ramp=0,
        axis_weights=axis_weights,
        train_loader=[],
        val_loader=val_loader or [],
        device="cpu",
        scaler_class=_StubScaler,
        optimizer_class=torch.optim.Adam,
        criterion_class=nn.MSELoss,
        node_info=_fake_node_info(),
        max_epochs=1,
        learning_rate=1e-3,
        min_delta=0.0,
        patience=1,
        model_name="ctrl",
        save_path=str(tmp_path / "ctrl.pth"),
        logging=False,
        accumulation_steps=1,
        training_dtype=torch.float32,
        window_size=4,
        seed=0,
        **extra,
    )


def test_control_trainer_normalises_axis_weights(tmp_path):
    # Like RolloutTrainer, a focus vector is normalised to mean 1 so
    # it rebalances axes without changing the overall loss magnitude
    # the early-stopping threshold sees.
    trainer = _make_trainer(tmp_path, axis_weights=[3.0, 1.0, 1.0])
    assert torch.allclose(trainer.axis_weights.mean(), torch.tensor(1.0))
    assert torch.allclose(trainer.axis_weights, torch.tensor([1.8, 0.6, 0.6]))


def test_validation_references_differ_across_batches(tmp_path):
    # The per-epoch validation generator must advance across batches
    # (diverse refs), not be reseeded per batch (which would collapse
    # every batch to the same reference).
    def stochastic_ref(origin, horizon, generator=None):
        target = origin + torch.rand(
            origin.shape, generator=generator, device=origin.device
        )
        pos = target.unsqueeze(1).expand(-1, horizon, -1)
        return pos, torch.zeros_like(pos)

    trainer = _make_trainer(tmp_path, reference_gen=stochastic_ref)
    trainer.model.eval()  # validation path -> uses self._val_gen
    trainer._on_epoch_start(0)
    batch = (torch.zeros(4, 3, 4), torch.zeros(4, 6, 1), torch.zeros(4, 6, 1))

    trainer._val_gen = torch.Generator(device="cpu").manual_seed(0)
    l1 = trainer._forward_loss(batch).item()
    l2 = trainer._forward_loss(batch).item()
    assert l1 != l2  # generator advanced -> different references across batches

    # Reseeding at the start of a validation epoch reproduces the
    # sequence (comparable).
    trainer._val_gen = torch.Generator(device="cpu").manual_seed(0)
    assert trainer._forward_loss(batch).item() == pytest.approx(l1)


# The helper trains in float32, which CPU autocast declines (and warns).
@pytest.mark.filterwarnings("ignore:In CPU autocast")
def test_validation_runs_at_the_validation_horizon(tmp_path):
    # Early stopping must see the long horizon, while training resumes at
    # its own curriculum horizon afterwards.
    seen = []

    def recording_ref(origin, horizon, generator=None):
        seen.append(horizon)
        pos = _step_to(origin, horizon)
        return pos, torch.zeros_like(pos)

    batch = (torch.zeros(4, 3, 4), torch.zeros(4, 6, 1), torch.zeros(4, 6, 1))
    trainer = _make_trainer(
        tmp_path,
        reference_gen=recording_ref,
        max_horizon=6,
        val_horizon=20,
        val_loader=[batch],
    )
    trainer._on_epoch_start(0)
    trainer._validate_epoch()
    assert seen == [20]
    assert trainer._cur_h == 6


def test_perturbation_growth_reads_decay_and_amplification():
    h = 40
    t = torch.arange(h, dtype=torch.float32)[None, :, None]
    nominal = torch.zeros(2, h, 1)
    decaying = 10.0 * torch.exp(-t / 5.0).expand(2, h, 1)
    growing = 10.0 * torch.exp(t / 10.0).expand(2, h, 1)
    assert (perturbation_growth(nominal, decaying, 10.0, 0.5) < 0.1).all()
    assert (perturbation_growth(nominal, growing, 10.0, 0.5) > 1.0).all()
    # The penalty stays modest however hard a rollout diverges.
    huge = perturbation_growth(nominal, 1e6 * growing, 10.0, 0.5)
    assert growth_penalty(huge) < 100.0


def test_growth_penalty_spares_decaying_perturbations():
    # A stable loop that has not yet removed the perturbation (growth below
    # one) costs nothing, only amplification is penalised.
    assert growth_penalty(torch.tensor([0.2, 0.9, 1.0])) == 0.0
    assert growth_penalty(torch.tensor([2.0])) > 0.0


def test_growth_term_is_gated_folded_and_training_only(tmp_path, monkeypatch):
    import nn_motion_control.training.control as ctl

    b, h = 4, 6
    batch = (torch.zeros(b, 3, 4), torch.zeros(b, h, 1), torch.zeros(b, h, 1))
    plain = _make_trainer(tmp_path)
    gated = _make_trainer(tmp_path, growth_weight=2.0, growth_min_horizon=h + 1)
    grown = _make_trainer(tmp_path, growth_weight=2.0, growth_min_horizon=h)

    for t in (gated, grown):
        t.model.load_state_dict(plain.model.state_dict())

    for t in (plain, gated, grown):
        t._on_epoch_start(0)
        t.model.train()
    base = plain._forward_loss(batch)
    # Below the minimum horizon the penalty is off entirely.
    assert torch.isclose(gated._forward_loss(batch), base)
    # Above it the term is added, its gradient reaching the controller.
    monkeypatch.setattr(ctl, "growth_penalty", lambda g: g.mean() + 1.0)
    loss = grown._forward_loss(batch)
    assert loss > base + 2.0 * 1.0 - 1e-4
    loss.backward()
    assert grown.model.linears[0].weight.grad is not None
    # Validation scores tracking alone, so runs stay comparable. The nets
    # are synced first: each learnt its own activation ranges in training.
    grown.model.load_state_dict(plain.model.state_dict())
    grown.model.eval()
    plain.model.eval()
    with torch.no_grad():
        assert torch.isclose(
            grown._forward_loss(batch), plain._forward_loss(batch)
        )


def test_growth_settings_are_range_checked(tmp_path):
    with pytest.raises(ValueError, match="growth_perturb"):
        _make_trainer(tmp_path, growth_weight=1.0, growth_perturb=0.0)
    with pytest.raises(ValueError, match="growth_tail"):
        _make_trainer(tmp_path, growth_weight=1.0, growth_tail=0.0)


def test_row_cap_drops_diverged_rows_in_training_only(tmp_path):
    t = _make_trainer(tmp_path, row_error_cap=5.0)
    pos = torch.zeros(3, 4, 1)
    ref = torch.zeros(3, 4, 1)
    pos[1] = 100.0  # one row far off its reference
    t.model.train()
    assert t._tracked_rows(pos, ref).tolist() == [True, False, True]
    # Validation scores every row.
    t.model.eval()
    assert t._tracked_rows(pos, ref).all()
    # A row that diverges only at the end is caught by its tail.
    late = torch.zeros(1, 8, 1)
    late[0, -1] = 100.0
    t.model.train()
    assert not t._tracked_rows(late, torch.zeros_like(late)).any()
    with pytest.raises(ValueError, match="Row_error_cap"):
        _make_trainer(tmp_path, row_error_cap=0.0)


def test_projected_growth_catches_a_slow_mode_the_end_ratio_misses():
    from nn_motion_control.training.control import projected_growth

    h, perturb = 400, 10.0
    t = torch.arange(h, dtype=torch.float32)[None, :, None]
    nominal = torch.zeros(1, h, 1)
    # A fast decay to 3 nm under a slow mode growing with a 3000-step
    # e-fold: it ends below the 10 nm it started at, yet it is unstable.
    slow = 7.0 * torch.exp(-t / 10.0) + 0.5 * torch.exp(t / 3000.0)
    assert perturbation_growth(nominal, slow, perturb, 0.5).item() < 1.0
    projected = projected_growth(nominal, slow, perturb, project_steps=10_000)
    assert projected.item() > 1.0
    # A decaying gap, or one sunk into the numerical floor, reads as none.
    fading = 10.0 * torch.exp(-t / 100.0)
    assert projected_growth(nominal, fading, perturb, 10_000).item() < 1.0
    floor = torch.full((1, h, 1), 1e-3)
    assert projected_growth(nominal, floor, perturb, 10_000).item() == 0.0


def test_an_all_diverged_batch_is_not_trained_on(tmp_path):
    # With every row past the cap the loss is non-finite, so the trainer
    # skips the step instead of following exploding gradients.
    b, h = 4, 6
    batch = (torch.zeros(b, 3, 4), torch.zeros(b, h, 1), torch.zeros(b, h, 1))
    t = _make_trainer(tmp_path, row_error_cap=1e-9)
    t._on_epoch_start(0)
    t.model.train()
    assert not torch.isfinite(t._forward_loss(batch))


def test_growth_pairs_follow_their_base_rows(tmp_path, monkeypatch):
    import nn_motion_control.training.control as ctl

    b, h = 4, 6
    batch = (torch.zeros(b, 3, 4), torch.zeros(b, h, 1), torch.zeros(b, h, 1))
    t = _make_trainer(
        tmp_path, growth_weight=1.0, growth_min_horizon=h, growth_fraction=0.5
    )
    seen = []

    def growth(nominal, perturbed, *_):
        seen.append(nominal.shape[0])
        return torch.ones(nominal.shape[0])

    monkeypatch.setattr(ctl, "perturbation_growth", growth)
    t._on_epoch_start(0)
    t.model.train()
    # The first base row diverged, so only the second pair is judged.
    keep = torch.tensor([False, True, True, True])
    monkeypatch.setattr(t, "_tracked_rows", lambda *_: keep)
    t._forward_loss(batch)
    assert seen == [1]
    # With every paired base row dropped the term is skipped, not NaN.
    keep = torch.tensor([False, False, True, True])
    monkeypatch.setattr(t, "_tracked_rows", lambda *_: keep)
    assert torch.isfinite(t._forward_loss(batch))
    assert seen == [1]


def test_warm_start_loads_a_matching_controller_and_refuses_others(tmp_path):
    from types import SimpleNamespace

    from nn_motion_control.control.resource import QuantSpec
    from nn_motion_control.training.control_run import warm_start

    net, _ = _tiny_controller()
    config = SimpleNamespace(
        architecture="mlp",
        features=("position",),
        hidden=[4],
        error_scale=None,
        error_clip=None,
        integral_lambdas=[],
        integral_gain=None,
        quant=[QuantSpec(16, 16), QuantSpec(16, 16)],
        safe_range=torch.tensor([[-1.0, 1.0]]),
        plant_checkpoint="plant.pth",
    )
    saved = {k: v.clone() for k, v in net.state_dict().items()}
    bundle = {
        "schema_version": 2,
        "artifact_type": "controller",
        "architecture": "mlp",
        "features": ["position"],
        "hidden": [4],
        "error_scale": None,
        "integral_lambdas": [],
        "quant": [{"weight_bits": 16, "act_bits": 16}] * 2,
        "safe_range": torch.tensor([[-1.0, 1.0]]),
        "plant_checkpoint": "plant.pth",
        "model_state_dict": saved,
    }
    path = tmp_path / "ctrl.pth"
    torch.save(bundle, path)
    fresh, _ = _tiny_controller()
    with torch.no_grad():
        for p in fresh.parameters():
            p.add_(1.0)  # genuinely different weights before the warm start
    warm_start(fresh, config, str(path))
    assert all(
        torch.equal(a, b)
        for a, b in zip(
            fresh.state_dict().values(), saved.values(), strict=True
        )
    )
    # Retraining at other widths is a valid start, and a bundle saved before
    # the fixed activation scales loads with none observed.
    old = {k: v for k, v in saved.items() if k != "act_amax"}
    wider = [{"weight_bits": 16, "act_bits": 24}] * 2
    torch.save({**bundle, "quant": wider, "model_state_dict": old}, path)
    warm_start(fresh, config, str(path))
    assert not fresh.get_buffer("act_amax").any()
    # A checkpoint trained on another plant is refused.
    torch.save({**bundle, "plant_checkpoint": "other.pth"}, path)
    with pytest.raises(ValueError, match="warm-start"):
        warm_start(fresh, config, str(path))


def test_command_feature_feeds_back_the_last_command_primed_from_the_seed():
    plant = _dac_plant(1.0)
    torch.manual_seed(0)
    net = ControllerNet(2, 1, [4], [QuantSpec(32, 48), QuantSpec(32, 16)])
    policy = NNPolicy(
        net,
        FeatureSpec(("error", "command")),
        torch.tensor([[-10.0, 10.0]]),
        1,
    )
    seen = []
    forward = net.forward

    def spy(x):
        seen.append(x[:, 1].clone())  # the command column

        return forward(x)

    net.forward = spy
    warmup = torch.zeros(2, 3, 4)
    warmup[:, 2, -1] = torch.tensor([3.0, -2.0])  # the commands holding them
    origin, _ = plant.seed_state(warmup)
    ref = _step_to(origin, 3)
    with torch.no_grad():
        _, dacs = plant.closed_loop_rollout(warmup, ref, policy, 3)
    assert torch.equal(seen[0], torch.tensor([3.0, -2.0]))
    assert torch.allclose(seen[1], dacs[:, 0, 0])
    assert torch.allclose(seen[2], dacs[:, 1, 0])
    with pytest.raises(ValueError, match="previous command"):
        FeatureSpec(("command",)).assemble(*[torch.zeros(1, 1)] * 4)


def test_warm_start_adds_an_input_at_zero_weight(tmp_path):
    from types import SimpleNamespace

    from nn_motion_control.control.resource import QuantSpec
    from nn_motion_control.training.control_run import warm_start

    quant = [QuantSpec(16, 48), QuantSpec(16, 16)]
    torch.manual_seed(0)
    old = ControllerNet(2, 1, [4], quant)  # features (error,) + one tap
    bundle = {
        "artifact_type": "controller",
        "architecture": "mlp",
        "features": ["error"],
        "hidden": [4],
        "error_scale": None,
        "integral_lambdas": [0.9],
        "quant": [{"weight_bits": 16, "act_bits": 48}] * 2,
        "safe_range": torch.tensor([[-1.0, 1.0]]),
        "plant_checkpoint": "plant.pth",
        "model_state_dict": old.state_dict(),
    }
    path = tmp_path / "ctrl.pth"
    torch.save(bundle, path)
    config = SimpleNamespace(
        architecture="mlp",
        axes=["x"],
        features=("error", "command"),
        hidden=[4],
        error_scale=None,
        error_clip=None,
        integral_lambdas=[0.9],
        integral_gain=None,
        quant=quant,
        safe_range=torch.tensor([[-1.0, 1.0]]),
        plant_checkpoint="plant.pth",
    )
    new = ControllerNet(3, 1, [4], quant)  # error, command, tap
    if torch.cuda.is_available():
        # The checkpoint loads on the CPU, the net may live on the GPU.
        new.cuda()
        warm_start(new, config, str(path))
        new.cpu()
    warm_start(new, config, str(path))
    old.eval()
    new.eval()
    x = torch.randn(5, 2)
    wide = torch.stack([x[:, 0], 7.0 * torch.randn(5), x[:, 1]], dim=1)
    assert torch.allclose(new(wide), old(x))
    # Reordering the saved features is refused.
    config.features = ("command", "error")
    torch.save({**bundle, "features": ["error", "command"]}, path)
    with pytest.raises(ValueError, match="warm-start"):
        warm_start(new, config, str(path))


def test_seed_curriculum_widens_the_training_seeds(tmp_path):
    from nn_motion_control.data.device_loader import RolloutWindowLoader

    w = 4
    inputs = torch.zeros(60, 3)
    inputs[:, 0] = torch.arange(60.0) * 10.0  # seed offset grows with row
    starts = torch.arange(0, 50, 5)
    loader = RolloutWindowLoader(
        inputs, starts, w, 2, batch_size=4, pos_cols=[0], dac_cols=[2]
    )
    t = _make_trainer(tmp_path, seed_curriculum=(100.0, 2))
    t.train_loader = loader
    t._on_epoch_start(0)
    assert len(loader.dataset) == 2  # last frames 30, 80 in, 130 out
    t._on_epoch_start(1)
    assert 2 < len(loader.dataset) < len(starts)
    t._on_epoch_start(2)
    assert len(loader.dataset) == len(starts)
    with pytest.raises(ValueError, match="Seed_curriculum"):
        _make_trainer(tmp_path, seed_curriculum=(0.0, 2))


def test_command_feedback_gradient_is_cut_by_default():
    torch.manual_seed(0)
    net = ControllerNet(2, 1, [4], [QuantSpec(32, 48), QuantSpec(32, 32)])

    def policy(steps):
        return NNPolicy(
            net,
            FeatureSpec(("error", "command")),
            torch.tensor([[-10.0, 10.0]]),
            1,
            command_backprop_steps=steps,
        )

    def fed_back_grad(p):
        p.reset(1, "cpu")
        pos = torch.zeros(1, 1)
        first = p(pos, pos, torch.ones(1, 1), pos)
        second = p(pos, pos, torch.ones(1, 1), pos)

        return torch.autograd.grad(second.sum(), first, allow_unused=True)[0]

    assert fed_back_grad(policy(0)) is None
    assert fed_back_grad(policy(4)) is not None


def test_log_tracking_loss_weighs_every_scale_alike():
    def cost(err):
        ref = torch.zeros(1, 4, 1)

        return control_loss(
            ref + err,
            ref,
            torch.zeros(1, 4, 1),
            tracking_weight=1.0,
            effort_weight=0.0,
            rate_weight=0.0,
            tracking_scale=1.0,
        )

    # A tenfold error costs about the same small or large.
    small = cost(100.0) - cost(10.0)
    large = cost(1e5) - cost(1e4)
    assert torch.isclose(small, large, rtol=0.01)
    # The gradient of a large error falls off instead of growing.
    err = torch.tensor([10.0, 1e4], requires_grad=True)
    pos = err[None, :, None]
    control_loss(
        pos,
        torch.zeros_like(pos),
        torch.zeros_like(pos),
        tracking_weight=1.0,
        effort_weight=0.0,
        rate_weight=0.0,
        tracking_scale=1.0,
    ).backward()
    assert err.grad is not None and err.grad[1] < err.grad[0]


def test_band_command_rms_sees_only_the_ringing_band():
    from nn_motion_control.training.control import band_command_rms

    rate, n = 10_000.0, 2000
    t = torch.arange(n) / rate
    ring = 3.0 * torch.sin(2 * math.pi * 200.0 * t)
    # A ramp (a move's hold command) and the encoder alias line do not
    # count.
    alias = 50.0 * torch.sin(2 * math.pi * 4850.0 * t)
    ramp = 0.1 * torch.arange(n)
    dacs = torch.stack([ring + alias + ramp, alias], dim=-1)[None]
    got = band_command_rms(dacs.double(), rate, (150.0, 250.0))
    assert float(got) == pytest.approx(3.0 / math.sqrt(2), rel=0.02)


def test_command_activity_flags_a_limit_cycle():
    from nn_motion_control.training.control import command_activity

    t = torch.arange(1000) / 10_000.0
    slow = torch.sin(2 * math.pi * 50.0 * t)
    ring = torch.sin(2 * math.pi * 800.0 * t)
    dacs = torch.stack([slow, ring], dim=0)[:, :, None] * 300.0
    std, share = command_activity(dacs, 10_000.0, 200.0)
    assert torch.allclose(
        std, torch.full((2,), 300.0 / math.sqrt(2)), rtol=0.05
    )
    assert share[0] < 0.05 and share[1] > 0.95


def _toy_val_loader():
    from nn_motion_control.data.device_loader import RolloutWindowLoader

    inputs = torch.zeros(400, 3)
    starts = torch.arange(0, 300, 5)
    return RolloutWindowLoader(
        inputs, starts, 4, 2, batch_size=8, pos_cols=[0], dac_cols=[2]
    )


class _Proportional:
    # Gain 0.5 is well inside stability for an integrator behind the
    # plant's one-step command delay (gain 1 would be marginal).
    def __call__(self, position, velocity, reference, reference_velocity):
        return (0.5 * (reference - position)).clamp(-10.0, 10.0)


def test_preflight_degenerate_check_passes_a_working_controller(tmp_path):
    from nn_motion_control.training import preflight as pf

    t = _make_trainer(tmp_path, val_loader=_toy_val_loader())
    t.policy = _Proportional()
    config = SimpleNamespace(
        axes=["x"], safe_range=torch.tensor([[-10.0, 10.0]]), seed=0
    )
    measured = SimpleNamespace(gain=np.ones(1))
    check = pf.check_degenerate(t, config, None, measured)
    assert check.status == pf.PASS


def test_preflight_degenerate_check_fails_a_loss_that_rewards_freezing(
    tmp_path,
):
    from nn_motion_control.training import preflight as pf

    # Tracking barely counts and any command change is expensive: a frozen
    # controller then scores as well as a working one.
    t = _make_trainer(
        tmp_path,
        val_loader=_toy_val_loader(),
        tracking_weight=1e-9,
        rate_weight=1.0,
    )
    t.policy = _Proportional()
    config = SimpleNamespace(
        axes=["x"], safe_range=torch.tensor([[-10.0, 10.0]]), seed=0
    )
    measured = SimpleNamespace(gain=np.ones(1))
    check = pf.check_degenerate(t, config, None, measured)
    assert check.status == pf.FAIL


def test_a_command_acts_a_step_after_the_position_it_was_decided_from():
    # Rows pair each position with the command issued a step earlier, so
    # the first position after the seed follows the seed's own command.
    plant = _dac_plant(1.0)

    class Constant:
        def __call__(self, position, velocity, reference, reference_velocity):
            return torch.full_like(position, 5.0)

    warmup = torch.zeros(1, 3, 4)
    ref = torch.zeros(1, 3, 1)
    with torch.no_grad():
        pos, dacs = plant.closed_loop_rollout(warmup, ref, Constant(), 3)
    assert pos[0, :, 0].tolist() == [0.0, 5.0, 10.0]
    assert dacs[0, :, 0].tolist() == [5.0, 5.0, 5.0]


def test_stability_term_is_training_only_and_reaches_the_controller(
    tmp_path, monkeypatch
):
    import nn_motion_control.training.control as ctl

    b, h = 4, 6
    batch = (torch.zeros(b, 3, 4), torch.zeros(b, h, 1), torch.zeros(b, h, 1))
    plain = _make_trainer(tmp_path)
    stable = _make_trainer(tmp_path, stability_weight=3.0)
    stable.model.load_state_dict(plain.model.state_dict())
    # A radius past the threshold by one margin costs the weight.
    margin = 1.0 - stable.stability_radius

    def unstable(plant, policy, warmup, modes):
        weight = policy.net.linears[0].weight
        # One mode one margin past the threshold, the rest well inside it.
        mags = torch.zeros(warmup.shape[0], modes)
        mags[:, 0] = 1.0

        return mags + 0.0 * weight.sum()

    monkeypatch.setattr(
        ctl,
        "closed_loop_analysis",
        lambda *a: (unstable(*a), torch.zeros(a[2].shape[0], 1)),
    )

    for t in (plain, stable):
        t._on_epoch_start(0)
        t.model.train()
    base = plain._forward_loss(batch)
    loss = stable._forward_loss(batch)
    excess = (1.0 - stable.stability_radius) / margin
    assert torch.isclose(loss, base + 3.0 * excess**2, rtol=1e-4)
    loss.backward()
    assert stable.model.linears[0].weight.grad is not None
    stable.model.eval()
    plain.model.eval()
    stable.model.load_state_dict(plain.model.state_dict())
    with torch.no_grad():
        assert torch.isclose(
            stable._forward_loss(batch), plain._forward_loss(batch)
        )


def test_stability_settings_are_range_checked(tmp_path):
    for bad in (
        {"stability_weight": -1.0},
        {"stability_rows": 0},
        {"stability_radius": 1.0},
    ):
        with pytest.raises(ValueError, match="Stability"):
            _make_trainer(tmp_path, **bad)


def test_gated_curriculum_holds_until_the_loop_is_stable(tmp_path):
    t = _make_trainer(
        tmp_path,
        max_horizon=64,
        stability_weight=1.0,
        stability_gated_curriculum=True,
    )
    t.curriculum_start, t.curriculum_ramp = 8, 4
    t._on_epoch_start(0)
    first = t._cur_h
    t._gate_open = False  # the held-out loop is not yet stable: it holds
    t._on_epoch_start(1)
    assert t._cur_h == first
    t._gate_open = True  # stable: the stage advances
    t._on_epoch_start(2)
    assert t._cur_h > first


def test_relative_stability_term_scales_with_mean_tracking(
    tmp_path, monkeypatch
):
    import nn_motion_control.training.control as ctl

    b, h = 4, 6
    batch = (torch.zeros(b, 3, 4), torch.zeros(b, h, 1), torch.zeros(b, h, 1))
    plain = _make_trainer(tmp_path)
    rel = _make_trainer(tmp_path, stability_weight=2.0, stability_relative=True)
    rel.model.load_state_dict(plain.model.state_dict())

    def one_unstable(plant, policy, warmup, modes):
        mags = torch.zeros(warmup.shape[0], modes)
        mags[:, 0] = 1.0

        return mags

    monkeypatch.setattr(
        ctl,
        "closed_loop_analysis",
        lambda *a: (one_unstable(*a), torch.zeros(a[2].shape[0], 1)),
    )

    for t in (plain, rel):
        t._on_epoch_start(0)
        t.model.train()
    base = plain._forward_loss(batch)
    # The first batch seeds the running mean with its own tracking loss.
    assert torch.isclose(rel._forward_loss(batch), base * 3.0, rtol=1e-4)
    # A batch tracking far better is still held to the running mean.
    rel._tracking_mean = base.detach() * 100.0
    loss = rel._forward_loss(batch)
    mean = 0.99 * base * 100.0 + 0.01 * base
    assert torch.isclose(loss, base + 2.0 * mean, rtol=1e-4)


def test_gated_curriculum_needs_a_stability_weight(tmp_path):
    with pytest.raises(ValueError, match="Stability_gated_curriculum"):
        _make_trainer(tmp_path, stability_gated_curriculum=True)


def test_every_mode_past_the_radius_is_penalised(tmp_path, monkeypatch):
    import nn_motion_control.training.control as ctl

    b, h = 4, 6
    batch = (torch.zeros(b, 3, 4), torch.zeros(b, h, 1), torch.zeros(b, h, 1))
    plain = _make_trainer(tmp_path)
    two = _make_trainer(tmp_path, stability_weight=1.0, stability_modes=3)
    two.model.load_state_dict(plain.model.state_dict())

    def two_unstable(plant, policy, warmup, modes):
        mags = torch.zeros(warmup.shape[0], modes)
        mags[:, :2] = 1.0

        return mags

    monkeypatch.setattr(
        ctl,
        "closed_loop_analysis",
        lambda *a: (two_unstable(*a), torch.zeros(a[2].shape[0], 1)),
    )

    for t in (plain, two):
        t._on_epoch_start(0)
        t.model.train()
    base = plain._forward_loss(batch)
    # Two modes, each one margin past the radius, cost twice one mode.
    assert torch.isclose(two._forward_loss(batch), base + 2.0, rtol=1e-4)


def test_gated_curriculum_can_resume_at_a_later_stage(tmp_path):
    t = _make_trainer(
        tmp_path,
        max_horizon=64,
        stability_weight=1.0,
        stability_gated_curriculum=True,
        curriculum_start_stage=3,
    )
    t.curriculum_start, t.curriculum_ramp = 8, 4
    t._on_epoch_start(0)
    assert t._curriculum_stage == 3
    with pytest.raises(ValueError, match="Curriculum_start_stage"):
        _make_trainer(tmp_path, curriculum_start_stage=2)


def test_equilibrium_term_penalises_the_predicted_offset(tmp_path, monkeypatch):
    import nn_motion_control.training.control as ctl

    b, h = 4, 6
    batch = (torch.zeros(b, 3, 4), torch.zeros(b, h, 1), torch.zeros(b, h, 1))
    plain = _make_trainer(tmp_path)
    eq = _make_trainer(tmp_path, equilibrium_weight=2.0)
    eq.model.load_state_dict(plain.model.state_dict())

    def settled_off(plant, policy, warmup, modes):
        # Stable loops that settle 3 position units past the reference.
        rows = warmup.shape[0]

        return torch.full((rows, modes), 0.5), torch.full((rows, 1), 3.0)

    monkeypatch.setattr(ctl, "closed_loop_analysis", settled_off)

    for t in (plain, eq):
        t._on_epoch_start(0)
        t.model.train()
    base = plain._forward_loss(batch)
    # No Huber delta here, so the cost is the offset squared.
    assert torch.isclose(eq._forward_loss(batch), base + 2.0 * 9.0, rtol=1e-4)


def test_late_holds_continue_the_hold_they_were_cut_from(tmp_path):
    t = _make_trainer(tmp_path, late_hold_fraction=0.5, late_hold_steps=7)
    t.model.eval()
    warmup = torch.randn(4, 3, 4) * 0.1
    origin, _ = t.plant.seed_state(warmup)
    h = 6
    reference = torch.randn(4, h, 1)
    ref_v = torch.randn(4, h, 1)
    late, ref2, refv2, _ = t._late_holds(warmup, origin, reference, ref_v)
    # The late rows hold their seed position, the rest are untouched.
    assert torch.allclose(ref2[:2], origin[:2, None, :].expand(-1, h, -1))
    assert torch.equal(ref2[2:], reference[2:])
    assert bool((refv2[:2] == 0).all())
    # Rolling on from the late window matches one long hold.
    total = 7 + 5
    with torch.no_grad():
        hold = origin[:2, None, :].expand(-1, total, -1).contiguous()
        long, _ = t.plant.closed_loop_rollout(warmup[:2], hold, t.policy, total)
        on, _ = t.plant.closed_loop_rollout(
            late[:2], hold[:, :5].contiguous(), t.policy, 5
        )
    torch.testing.assert_close(on, long[:, 7:])


def test_late_hold_settings_are_checked(tmp_path):
    with pytest.raises(ValueError, match="Late_hold"):
        _make_trainer(tmp_path, late_hold_fraction=0.5)
    with pytest.raises(ValueError, match="Late_hold_fraction"):
        _make_trainer(tmp_path, late_hold_fraction=1.5, late_hold_steps=3)


def test_high_frequency_variance_counts_only_the_band_above_the_cutoff():
    from nn_motion_control.training.control import high_frequency_variance

    rate, n = 1000.0, 1000
    t = torch.arange(n) / rate
    slow = 3.0 * torch.sin(2 * torch.pi * 10.0 * t)
    fast = 2.0 * torch.sin(2 * torch.pi * 300.0 * t)
    dacs = (slow + fast)[None, :, None]
    # A sine of amplitude a has variance a^2 / 2: only the 300 Hz one counts.
    var = high_frequency_variance(dacs, rate, above_hz=200.0)
    assert torch.isclose(var, torch.tensor(2.0), rtol=1e-3)


def test_hf_term_is_training_only_and_needs_a_rate(tmp_path):
    b, h = 4, 6
    batch = (torch.zeros(b, 3, 4), torch.zeros(b, h, 1), torch.zeros(b, h, 1))
    plain = _make_trainer(tmp_path)
    hf = _make_trainer(tmp_path, hf_weight=5.0, servo_rate_hz=10.0)
    hf.model.load_state_dict(plain.model.state_dict())
    hf.model.eval()
    plain.model.eval()
    with torch.no_grad():
        assert torch.isclose(
            hf._forward_loss(batch), plain._forward_loss(batch)
        )
    with pytest.raises(ValueError, match="frequency penalties"):
        _make_trainer(tmp_path, hf_weight=1.0)


def test_gate_stays_shut_on_a_chattering_hold(tmp_path):
    t = _make_trainer(
        tmp_path,
        stability_weight=1.0,
        stability_gated_curriculum=True,
        gate_hold_error=10.0,
        gate_command_std=1.0,
    )
    # Stable and on target, but the command chatters: the gate holds.
    assert not t._gate_passes(0.5, 0.5, 0.0, 5.0)
    assert t._gate_passes(0.5, 0.5, 0.0, 0.5)
    assert not t._gate_passes(0.5, 0.5, 20.0, 0.5)
    assert not t._gate_passes(0.5, 1.5, 0.0, 0.5)
    with pytest.raises(ValueError, match="Gate_command_std"):
        _make_trainer(tmp_path, gate_command_std=1.0)


def test_relative_hf_term_scales_with_mean_tracking(tmp_path, monkeypatch):
    import nn_motion_control.training.control as ctl

    b, h = 4, 6
    batch = (torch.zeros(b, 3, 4), torch.zeros(b, h, 1), torch.zeros(b, h, 1))
    monkeypatch.setattr(
        ctl, "high_frequency_variance", lambda *a: torch.tensor(1.0)
    )
    plain = _make_trainer(tmp_path)
    rel = _make_trainer(
        tmp_path, hf_weight=2.0, hf_relative=True, servo_rate_hz=10.0
    )
    rel.model.load_state_dict(plain.model.state_dict())

    for t in (plain, rel):
        t._on_epoch_start(0)
        t.model.train()
    base = plain._forward_loss(batch)
    assert torch.isclose(rel._forward_loss(batch), base * 3.0, rtol=1e-4)


def test_hf_term_can_cover_holds_only(tmp_path, monkeypatch):
    import nn_motion_control.training.control as ctl

    b, h = 4, 6
    batch = (torch.zeros(b, 3, 4), torch.zeros(b, h, 1), torch.zeros(b, h, 1))
    seen = []

    def record(dacs, rate_hz, above_hz):
        seen.append(dacs.shape[0])

        return dacs.sum() * 0.0

    def two_holds(origin, horizon, generator=None):
        pos = origin[:, None, :].expand(-1, horizon, -1).clone()
        pos[2:, horizon // 2 :] += 1.0

        return pos, torch.zeros_like(pos)

    monkeypatch.setattr(ctl, "high_frequency_variance", record)
    t = _make_trainer(
        tmp_path,
        max_horizon=h,
        hf_weight=1.0,
        hf_holds_only=True,
        servo_rate_hz=10.0,
        reference_gen=two_holds,
    )
    t._on_epoch_start(0)
    t.model.train()
    t._forward_loss(batch)
    # Only the two rows whose reference never moves are penalised.
    assert seen == [2]


def test_hf_term_weights_moving_rows_apart(tmp_path, monkeypatch):
    import nn_motion_control.training.control as ctl

    b, h = 4, 6
    batch = (torch.zeros(b, 3, 4), torch.zeros(b, h, 1), torch.zeros(b, h, 1))
    seen = []

    def record(dacs, rate_hz, above_hz):
        seen.append(dacs.shape[0])

        return torch.ones(())

    def two_holds(origin, horizon, generator=None):
        pos = origin[:, None, :].expand(-1, horizon, -1).clone()
        pos[2:, horizon // 2 :] += 1.0

        return pos, torch.zeros_like(pos)

    monkeypatch.setattr(ctl, "high_frequency_variance", record)
    t = _make_trainer(
        tmp_path,
        max_horizon=h,
        hf_weight=1.0,
        hf_holds_only=True,
        hf_moving_weight=0.25,
        servo_rate_hz=10.0,
        reference_gen=two_holds,
    )
    t._on_epoch_start(0)
    t.model.train()
    t._forward_loss(batch)
    # Holds and moving rows are scored apart, each at its own weight.
    assert seen == [2, 2]
    assert torch.isclose(t._terms["hf"], torch.tensor(1.25))
    with pytest.raises(ValueError, match="hf_holds_only"):
        _make_trainer(tmp_path, hf_moving_weight=1.0, servo_rate_hz=10.0)


def test_warm_start_adds_the_integral_tap_at_zero_weight(tmp_path):
    from types import SimpleNamespace

    from nn_motion_control.control.resource import QuantSpec
    from nn_motion_control.training.control_run import warm_start

    quant = [QuantSpec(16, 48), QuantSpec(16, 16)]
    torch.manual_seed(0)
    old = ControllerNet(4, 2, [4], quant)  # 2 axes x (error, tap)
    bundle = {
        "artifact_type": "controller",
        "architecture": "mlp",
        "features": ["error"],
        "hidden": [4],
        "error_scale": None,
        "integral_lambdas": [0.9],
        "quant": [{"weight_bits": 16, "act_bits": 48}] * 2,
        "safe_range": torch.tensor([[-1.0, 1.0]] * 2),
        "plant_checkpoint": "plant.pth",
        "model_state_dict": old.state_dict(),
    }
    path = tmp_path / "ctrl.pth"
    torch.save(bundle, path)
    config = SimpleNamespace(
        architecture="mlp",
        axes=["x", "y"],
        features=("error",),
        hidden=[4],
        error_scale=None,
        error_clip=None,
        integral_lambdas=[0.9],
        integral_gain=0.01,
        quant=quant,
        safe_range=torch.tensor([[-1.0, 1.0]] * 2),
        plant_checkpoint="plant.pth",
    )
    new = ControllerNet(6, 2, [4], quant)  # 2 axes x (error, tap, integral)
    warm_start(new, config, str(path))
    old.eval()
    new.eval()
    x = torch.randn(5, 4)
    # Each axis's integral lands after its own taps, at zero weight.
    wide = torch.stack(
        [x[:, 0], x[:, 1], 9.0 * torch.randn(5), x[:, 2], x[:, 3]]
        + [9.0 * torch.randn(5)],
        dim=1,
    )
    assert torch.allclose(new(wide), old(x))
    # A saved integral of a different gain is refused.
    torch.save({**bundle, "integral_gain": 0.02}, path)
    with pytest.raises(ValueError, match="warm-start"):
        warm_start(new, config, str(path))


def _family_gated(tmp_path, factor=2.0, floor=0.0):
    # The settings' checks need a workspace reference: set them after.
    t = _make_trainer(
        tmp_path, stability_weight=1.0, stability_gated_curriculum=True
    )
    t.gate_family_factor, t.gate_family_floor = factor, floor

    return t


def test_family_gate_holds_a_stage_whose_moves_regress(tmp_path):
    t = _family_gated(tmp_path)
    # The first validation (the warm start) sets each family's best.
    assert t._families_hold({"hold": 100.0, "move": 1000.0})
    # Holds improve but moves are 3x their best: the gate stays shut.
    assert not t._families_hold({"hold": 50.0, "move": 3000.0})
    # Diverged rows count as infinite.
    assert not t._families_hold({"hold": 50.0, "move": math.inf})
    # A rejected epoch's numbers never become the bar.
    assert t._family_best == {"hold": 100.0, "move": 1000.0}
    assert t._families_hold({"hold": 150.0, "move": 1500.0})
    # A passed stage's improvements do, so the factor cannot compound.
    t._open_gate(True)
    assert t._family_best == {"hold": 100.0, "move": 1000.0}
    t._families_hold({"hold": 80.0, "move": 1900.0})
    t._open_gate(True)
    assert t._family_best == {"hold": 80.0, "move": 1000.0}


def test_family_gate_floor_frees_a_near_zero_best(tmp_path):
    t = _family_gated(tmp_path, floor=10.0)
    assert t._families_hold({"hold": 0.0})
    # 2 x 0 would lock the gate for good: the floor allows 0 + 10.
    assert t._families_hold({"hold": 9.0})
    assert not t._families_hold({"hold": 11.0})


def test_family_gate_settings_are_checked(tmp_path):
    with pytest.raises(ValueError, match="stability_gated_curriculum"):
        _make_trainer(tmp_path, gate_family_factor=2.0)
    gated = {"stability_weight": 1.0, "stability_gated_curriculum": True}
    with pytest.raises(ValueError, match=">= 1"):
        _make_trainer(tmp_path, gate_family_factor=0.5, **gated)
    # Only a workspace reference has families to gate on.
    with pytest.raises(ValueError, match="workspace reference"):
        _make_trainer(tmp_path, gate_family_factor=2.0, **gated)
    with pytest.raises(ValueError, match="Gate_family_floor"):
        _make_trainer(tmp_path, gate_family_floor=-1.0)


def test_family_gate_decides_after_validation(tmp_path, monkeypatch):
    from nn_motion_control.training.trainer import Trainer

    t = _family_gated(tmp_path)
    monkeypatch.setattr(Trainer, "_validate_epoch", lambda self: 0.0)
    scores = iter([{"move": 1000.0}, {"move": 3000.0}, {"move": 1500.0}])
    monkeypatch.setattr(t, "_log_val_families", lambda: next(scores))
    t._validate_epoch()  # the warm start: sets the best, decides nothing
    assert not t._gate_open

    for expected in (False, True):
        # Stable at holds every epoch, the family check decides.
        t._held_stable, t._gate_pending = True, True
        t._validate_epoch()
        assert t._gate_open is expected
        assert not t._gate_pending


def test_family_p95_counts_diverged_rows_as_infinite(tmp_path):
    t = _family_gated(tmp_path)
    n = 20
    rms = torch.cat([torch.ones(n - 3), torch.full((3,), math.inf)])
    zeros = torch.zeros(n)
    t._val_rows = [(rms, zeros.long(), zeros, zeros, zeros)]
    # 3 of 20 diverged is past the 95th percentile.
    assert t._log_val_families()["hold"] == math.inf


def test_late_holds_hand_their_integral_to_the_rollout(tmp_path):
    t = _make_trainer(
        tmp_path, late_hold_fraction=0.5, late_hold_steps=8, max_horizon=4
    )
    torch.manual_seed(0)
    net = ControllerNet(2, 1, [4], [QuantSpec(32, 48), QuantSpec(32, 16)])
    policy = NNPolicy(
        net,
        FeatureSpec(("error",)),
        torch.tensor([[-10.0, 10.0]]),
        1,
        integral_gain=0.1,
        integral_limit=100.0,
    )
    t.model, t.policy = net, policy
    handed = []
    original = policy.hold_over

    def record(taps, rows):
        handed.append((taps.clone(), rows.clone()))
        original(taps, rows)

    policy.hold_over = record
    b = 4
    warmup = torch.zeros(b, 3, 4)
    warmup[:, 0] = 2.0  # held off its reference: the integral builds up
    batch = (warmup, torch.zeros(b, 4, 1), torch.zeros(b, 4, 1))
    t._on_epoch_start(0)
    t.model.train()
    t._forward_loss(batch)
    assert len(handed) == 1
    taps, rows = handed[0]
    assert rows.tolist() == [0, 1]  # the late-hold half of the batch
    assert taps.shape == (2, 1, 1) and bool((taps != 0).all())


def test_late_holds_must_outlast_the_window(tmp_path):
    t = _make_trainer(
        tmp_path, late_hold_fraction=0.5, late_hold_steps=3, max_horizon=4
    )
    b = 4
    batch = (torch.zeros(b, 3, 4), torch.zeros(b, 4, 1), torch.zeros(b, 4, 1))
    t._on_epoch_start(0)
    t.model.train()
    with pytest.raises(ValueError, match="must exceed the plant window"):
        t._forward_loss(batch)


def test_rollback_restores_the_last_accepted_controller(tmp_path, monkeypatch):
    from nn_motion_control.training.trainer import Trainer

    t = _family_gated(tmp_path)
    t.rollback_factor = 5.0
    monkeypatch.setattr(Trainer, "_validate_epoch", lambda self: 0.0)
    scores = iter(
        [
            {"move": 1000.0},  # warm start: the snapshot
            {"move": 9000.0},  # collapsed (> 5x): roll back
            {"move": 3000.0},  # held (> 2x) but not collapsed: keep going
            {"move": 1200.0},  # accepted: the new snapshot
        ]
    )
    monkeypatch.setattr(t, "_log_val_families", lambda: next(scores))
    weight = t.model.linears[0].weight
    lr = t.optimizer.param_groups[0]["lr"]

    def epoch(held_stable=True):
        t._held_stable, t._gate_pending = held_stable, True
        t._validate_epoch()

    t._validate_epoch()
    saved = weight.detach().clone()
    with torch.no_grad():
        weight.add_(1.0)
    epoch()
    assert torch.equal(weight.detach(), saved)
    assert t.optimizer.param_groups[0]["lr"] == pytest.approx(0.5 * lr)
    assert t.rollbacks == 1
    with torch.no_grad():
        weight.add_(1.0)
    epoch()
    assert not torch.equal(weight.detach(), saved)  # no rollback
    assert t.rollbacks == 1
    epoch()
    assert t._gate_open
    snap = t._snapshot
    assert snap is not None
    assert torch.equal(snap["model"]["linears.0.weight"], weight.detach())


def test_rollback_settings_are_checked(tmp_path):
    gated = {"stability_weight": 1.0, "stability_gated_curriculum": True}
    with pytest.raises(ValueError, match="needs a gate_family_factor"):
        _make_trainer(tmp_path, rollback_factor=5.0, **gated)
    with pytest.raises(ValueError, match="Rollback_lr_factor"):
        _make_trainer(tmp_path, rollback_lr_factor=0.0)


def _robust_frf():
    return torch.tensor([10.0, 100.0]), torch.ones(
        2, 1, 1, dtype=torch.complex64
    )


def test_robust_term_penalises_only_the_peak_above_its_target(
    tmp_path, monkeypatch
):
    b, h = 4, 6
    batch = (torch.zeros(b, 3, 4), torch.zeros(b, h, 1), torch.zeros(b, h, 1))
    plain = _make_trainer(tmp_path)
    robust = _make_trainer(
        tmp_path,
        robust_frf=_robust_frf(),
        robust_weight=2.0,
        robust_peak_db=6.0,
        servo_rate_hz=10.0,
    )
    robust.model.load_state_dict(plain.model.state_dict())
    bias = robust.model.linears[-1].bias

    for t in (plain, robust):
        t._on_epoch_start(0)
        t.model.train()
    base = plain._forward_loss(batch)
    monkeypatch.setattr(robust, "_peaks_db", lambda w: torch.tensor([5.0]))
    assert torch.isclose(robust._forward_loss(batch), base, rtol=1e-5)
    monkeypatch.setattr(
        robust,
        "_peaks_db",
        lambda w: torch.tensor([9.0]) + (bias.sum() - bias.sum().detach()),
    )
    loss = robust._forward_loss(batch)
    # Three dB past the target: 2 x 3^2.
    # Each training pass commits activation ranges, moving the next slightly.
    assert torch.isclose(loss, base + 18.0, rtol=1e-3)
    loss.backward()
    assert bias.grad is not None and float(bias.grad.abs().sum()) > 0


def test_robust_term_also_checks_rows_still_moving(tmp_path, monkeypatch):
    import nn_motion_control.training.control as ctl

    b, h = 4, 6
    batch = (torch.zeros(b, 3, 4), torch.zeros(b, h, 1), torch.zeros(b, h, 1))
    fast = 2 * ctl.ROBUST_MOVING_MIN_SPEED

    def two_moving(origin, horizon, generator=None):
        # Rows 1 and 3 are still moving at the end, rows 0 and 2 hold.
        vel = torch.zeros(origin.shape[0], horizon, 1)
        vel[1::2] = fast
        pos = origin[:, None, :] + torch.cumsum(vel, 1)

        return pos, vel

    t = _make_trainer(
        tmp_path,
        robust_frf=_robust_frf(),
        robust_weight=2.0,
        robust_peak_db=6.0,
        robust_moving_rows=8,
        servo_rate_hz=10.0,
        reference_gen=two_moving,
    )
    monkeypatch.setattr(t, "_peaks_db", lambda w: torch.tensor([0.0]))
    seen = []

    def peak(response, frf):
        seen.append(response)
        # 9 dB, past the target by 3, and tied to the weights.
        return torch.tensor(9.0) + 0.0 * response.real.sum()

    monkeypatch.setattr(ctl, "sensitivity_peak_db", peak)
    t._on_epoch_start(0)
    t.model.train()
    t._forward_loss(batch)
    # Only the two moving rows are linearised, each past the target by 3 dB.
    assert len(seen) == 2
    assert torch.isclose(t._terms["robust_moving"], torch.tensor(18.0))
    # Its own weight, when given, replaces the holds' one.
    t.robust_moving_weight = 0.5
    t._terms["robust_moving"].zero_()
    seen.clear()
    t._forward_loss(batch)
    assert torch.isclose(t._terms["robust_moving"], torch.tensor(4.5))
    with pytest.raises(ValueError, match="needs the robustness term"):
        _make_trainer(tmp_path, robust_moving_rows=2)


def test_robust_gate_and_settings(tmp_path):
    t = _make_trainer(
        tmp_path,
        stability_weight=1.0,
        stability_gated_curriculum=True,
        robust_frf=_robust_frf(),
        gate_peak_sensitivity_db=6.0,
        servo_rate_hz=10.0,
    )
    assert t._gate_passes(0.5, 0.5, None, None, peak=5.0)
    assert not t._gate_passes(0.5, 0.5, None, None, peak=7.0)
    assert not t._gate_passes(0.5, 0.5, None, None)
    with pytest.raises(ValueError, match="measured FRF"):
        _make_trainer(tmp_path, robust_weight=1.0, servo_rate_hz=10.0)
    with pytest.raises(ValueError, match="servo rate"):
        _make_trainer(tmp_path, robust_weight=1.0, robust_frf=_robust_frf())


def test_gate_radius_is_apart_from_the_penalty_target(tmp_path):
    gated = {"stability_weight": 1.0, "stability_gated_curriculum": True}
    t = _make_trainer(
        tmp_path, stability_radius=0.9995, gate_radius=0.9997, **gated
    )
    assert t.stability_radius == 0.9995
    # A median the penalty still pushes on passes the looser gate.
    assert t._gate_passes(0.9996, 0.9999, None, None)
    assert not t._gate_passes(0.9998, 0.9999, None, None)
    # Without it the gate keeps the penalty's target.
    plain = _make_trainer(tmp_path, stability_radius=0.9995, **gated)
    assert not plain._gate_passes(0.9996, 0.9999, None, None)
    with pytest.raises(ValueError, match="Gate_radius"):
        _make_trainer(tmp_path, gate_radius=1.5, **gated)


def test_lr_warmup_ramps_and_restarts_after_a_rollback(tmp_path, monkeypatch):
    from nn_motion_control.training.trainer import Trainer

    t = _make_trainer(tmp_path, lr_warmup_steps=4)
    base = t.optimizer.param_groups[0]["lr"]
    seen = []
    monkeypatch.setattr(
        Trainer,
        "_optimizer_step",
        lambda self: seen.append(self.optimizer.param_groups[0]["lr"]),
    )

    for _ in range(6):
        t._optimizer_step()
    assert seen[0] == pytest.approx(0.05 * base)
    assert seen[:4] == sorted(seen[:4])
    assert seen[4:] == [pytest.approx(base)] * 2
    # A rollback halves the target and ramps up to it again.
    t._snapshot = {
        "model": t.model.state_dict(),
        "optimizer": t.optimizer.state_dict(),
    }
    t.rollback_factor = 5.0
    t._roll_back()
    seen.clear()
    for _ in range(5):
        t._optimizer_step()
    assert seen[0] == pytest.approx(0.05 * 0.5 * base)
    assert seen[-1] == pytest.approx(0.5 * base)
    with pytest.raises(ValueError, match="Lr_warmup_steps"):
        _make_trainer(tmp_path, lr_warmup_steps=-1)


def test_curriculum_is_done_at_the_last_of_its_schedules(tmp_path):
    trainer = _make_trainer(tmp_path)
    trainer.curriculum_ramp = 10
    trainer.seed_curriculum = (1000.0, 20)
    trainer.reference_gen = SimpleNamespace(curriculum_epochs=30)
    trainer._curriculum_stage = 29
    assert not trainer._curriculum_done()
    trainer._curriculum_stage = 30
    assert trainer._curriculum_done()


def test_early_stopping_waits_for_the_curriculum(tmp_path, monkeypatch):
    trainer = _make_trainer(tmp_path)
    epochs, done_from = 8, 5
    trainer.num_epochs = epochs
    trainer.patience = 2
    seen = []
    monkeypatch.setattr(trainer, "_on_epoch_start", seen.append)
    monkeypatch.setattr(trainer, "_train_epoch", lambda: 1.0)
    # A flat validation loss: only the first epoch improves on it.
    monkeypatch.setattr(trainer, "_validate_epoch", lambda: 1.0)
    monkeypatch.setattr(trainer, "_save_checkpoint", lambda: None)
    monkeypatch.setattr(
        trainer, "_curriculum_done", lambda: seen[-1] >= done_from
    )
    trainer.train()
    # Patience starts counting once the curriculum is done, at epoch 5.
    assert seen == list(range(done_from + trainer.patience))


def test_ring_term_prices_band_error_on_moving_rows(tmp_path, monkeypatch):
    import nn_motion_control.training.control as ctl

    b, h = 4, 6
    batch = (torch.zeros(b, 3, 4), torch.zeros(b, h, 1), torch.zeros(b, h, 1))
    seen = []

    def band(x, rate_hz, band_hz):
        seen.append((x.shape[0], band_hz))

        return torch.full((x.shape[0],), 2.0)

    def two_holds(origin, horizon, generator=None):
        pos = origin[:, None, :].expand(-1, horizon, -1).clone()
        pos[2:, horizon // 2 :] += 1.0

        return pos, torch.zeros_like(pos)

    monkeypatch.setattr(ctl, "band_command_rms", band)
    t = _make_trainer(
        tmp_path,
        max_horizon=h,
        ring_weight=0.5,
        servo_rate_hz=10.0,
        reference_gen=two_holds,
    )
    t._on_epoch_start(0)
    t.model.train()
    t._forward_loss(batch)
    # Only the two moving rows, in both bands: 0.5 x (2^2 + 2^2).
    assert seen == [(2, band) for band in ctl.RING_BANDS_HZ]
    assert torch.isclose(t._terms["ring"], torch.tensor(4.0))
    with pytest.raises(ValueError, match="Ring_weight"):
        _make_trainer(tmp_path, ring_weight=-1.0, servo_rate_hz=10.0)


def test_stability_every_runs_the_analysis_on_every_nth_batch(
    tmp_path, monkeypatch
):
    import nn_motion_control.training.control as ctl

    b, h = 4, 6
    batch = (torch.zeros(b, 3, 4), torch.zeros(b, h, 1), torch.zeros(b, h, 1))
    calls = []

    def analysis(plant, policy, warmup, modes):
        calls.append(1)
        mags = torch.zeros(warmup.shape[0], modes)
        mags[:, 0] = 1.0

        return mags, torch.zeros(warmup.shape[0], 1)

    monkeypatch.setattr(ctl, "closed_loop_analysis", analysis)
    t = _make_trainer(tmp_path, stability_weight=1.0, stability_every=3)
    t._on_epoch_start(0)
    t.model.train()
    margin = 1.0 - t.stability_radius
    once = ((1.0 - t.stability_radius) / margin) ** 2

    for _ in range(6):
        t._forward_loss(batch)
    # Two of six batches ran it, each scaled by three: the epoch's average
    # is as if every batch had.
    assert len(calls) == 2
    assert torch.isclose(
        t._terms["stability"], torch.tensor(6.0 * once), rtol=1e-3
    )
    with pytest.raises(ValueError, match="Stability_every"):
        _make_trainer(tmp_path, stability_every=0)


def test_ring_hold_term_prices_its_own_bands_on_held_rows(
    tmp_path, monkeypatch
):
    import nn_motion_control.training.control as ctl

    b, h = 4, 6
    batch = (torch.zeros(b, 3, 4), torch.zeros(b, h, 1), torch.zeros(b, h, 1))
    seen = []

    def band(x, rate_hz, band_hz):
        seen.append((x.shape[0], band_hz))

        return torch.full((x.shape[0],), 3.0)

    def two_holds(origin, horizon, generator=None):
        pos = origin[:, None, :].expand(-1, horizon, -1).clone()
        pos[2:, horizon // 2 :] += 1.0

        return pos, torch.zeros_like(pos)

    monkeypatch.setattr(ctl, "band_command_rms", band)
    t = _make_trainer(
        tmp_path,
        max_horizon=h,
        ring_hold_weight=2.0,
        ring_hold_bands_hz=[[55.0, 65.0]],
        servo_rate_hz=10.0,
        reference_gen=two_holds,
    )
    t._on_epoch_start(0)
    t.model.train()
    t._forward_loss(batch)
    # Only the two held rows, in the hold band: 2 x 3^2.
    assert seen == [(2, (55.0, 65.0))]
    assert torch.isclose(t._terms["ring_hold"], torch.tensor(18.0))


def test_training_rollouts_use_their_own_noise_models(tmp_path):
    marker = object()
    t = _make_trainer(tmp_path, train_sensor=marker)
    assert t.train_sensor is marker
    assert t.sensor is None
    plain = _make_trainer(tmp_path)
    assert plain.train_sensor is plain.sensor
