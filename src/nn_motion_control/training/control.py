"""
Policy-gradient controller training through a frozen differentiable plant.

The controller is trained by rolling the plant forward under the
controller's own DAC commands. The plant is frozen, only the controller
learns.

Supplies the objective and the per-batch rollout.
"""

from __future__ import annotations

import copy
import logging
import math
import os
from collections.abc import Callable, Sequence
from typing import cast

import torch
import torch.nn.functional as F  # noqa: N812

from nn_motion_control.control.config import (
    Controller,
    ControllerConfig,
    ControllerNetwork,
    ControllerPolicy,
    save_controller_checkpoint,
)
from nn_motion_control.control.controller import NNPolicy
from nn_motion_control.control.resource import score_controller
from nn_motion_control.control.stability import (
    DEFAULT_MODES,
    closed_loop_analysis,
    controller_response,
    sensitivity_peak_db,
    stationary_window,
)
from nn_motion_control.control.workspace import FAMILIES, WorkspaceReference
from nn_motion_control.data.device_loader import RolloutWindowLoader
from nn_motion_control.plant.plant import ControlPolicy, Plant
from nn_motion_control.training.rollout import (
    curriculum_horizon,
    normalise_axis_weights,
)
from nn_motion_control.training.rollout import (
    horizon_weights as horizon_weight_vector,
)
from nn_motion_control.training.trainer import Trainer

logger = logging.getLogger(__name__)

# A reference generator maps a physical origin [B, A],
# a horizon and an optional RNG to the PVT demand the controller tracks.
#
# The RNG seeds a reproducible draw for validation,
# training passes None (fresh draws).
#
# (position [B, H, A], velocity [B, H, A])

# Trajectory-growth defaults: a perturbation well above the float32 floor yet
# small against the error scale, rerun on a quarter of each batch and judged
# over the second half of the rollout.
DEFAULT_GROWTH_PERTURB = 10.0
DEFAULT_GROWTH_FRACTION = 0.25
DEFAULT_GROWTH_TAIL = 0.5
# Growth is only judged once the rollout spans the loop's slow dynamics:
# over a short horizon even a stable loop has not yet removed a perturbation.
DEFAULT_GROWTH_MIN_HORIZON = 500
# Seeds linearised per batch for the stability penalty, and the radius past
# which it starts: the PandA PID's loop sits at 0.9992 (slowest pole about
# 0.12 s at 10 kHz), so this leaves room for its integral time scale.
DEFAULT_STABILITY_ROWS = 4
DEFAULT_STABILITY_RADIUS = 0.9995
# The curriculum gate's held-out check: this many validation seeds within the
# seed curriculum's current radius, drawn from a pool spread over the set.
GATE_SEEDS = 16
GATE_POOL = 512
# The gate's hold check: a noise-free hold over the stage's horizon on the
# held-out seeds, its error read over the last share of it.
GATE_HOLD_TAIL = 0.1
# The relative penalty scales with a running mean of the tracking loss, slow
# enough that improving one batch's tracking cannot relax it.
STABILITY_TRACKING_DECAY = 0.99
# The high-frequency command penalty's default cutoff (Hz). The stage's 0.43
# ms loop delay caps a practical crossover near 200 Hz (the PandA PID crosses
# at 60-80 Hz, closed-loop bandwidth 120-140 Hz), so command energy above it
# is mostly chatter or amplified sensor noise. Matches the scorecard's "hf
# share".
DEFAULT_HF_CUTOFF_HZ = 200.0
# A rollback retries the stage at this share of the learning rate.
DEFAULT_ROLLBACK_LR_FACTOR = 0.5
# Peak sensitivity on the measured plant the robustness term allows (dB):
# about 6 dB keeps a loop's phase margin near 30 degrees.
DEFAULT_ROBUST_PEAK_DB = 6.0
# The warm-up's starting share of the learning rate.
WARMUP_START = 0.05
DEFAULT_ROBUST_ROWS = 4
# A row still moving faster than this at its end (position unit per tick)
# is a moving operating point for the robustness term.
ROBUST_MOVING_MIN_SPEED = 5.0
GAP_EPS = 1e-12
GROWTH_SEED_OFFSET = 1
# A late gap below this share of the perturbation is the numerical floor.
GROWTH_FLOOR_FRACTION = 0.05
# Cap on a projected log-growth, keeping exp() finite.
MAX_LOG_GROWTH = 20.0
# Validation's per-family report: the error is read over this final share
# of the horizon, and a row past VAL_DIVERGED (position unit) has diverged.
VAL_TAIL = 0.1
VAL_DIVERGED = 1000.0
VAL_PERCENTILE = 0.95
# Command energy above this frequency (Hz) marks a limit cycle or thrash.
VAL_THRASH_HZ = 200.0
# The stage's ringing band (Hz): the validation log reports each family's
# command content here. A whole-band measure on the deployed loop is
# dominated by the encoder's report-rate alias (about 4.85 kHz), which
# grows with speed and says nothing about the loop.
VAL_RING_BAND_HZ = (150.0, 250.0)
# The bands the ringing penalty prices on moving rows: the coupled x/z mode
# (about 70-80 Hz in closed loop) and the ~200 Hz ring.
RING_BANDS_HZ = ((70.0, 90.0), (150.0, 250.0))
# The band the ringing penalty prices on holds: the lightly damped y mode
# near 61 Hz, which holds under noise excite.
RING_HOLD_BANDS_HZ = ((50.0, 70.0),)
# The checkpoint consistency check holds this many validation seeds for
# this many steps, with the in-memory controller and with the saved one.
CHECK_ROWS = 64
CHECK_STEPS = 2000
PERCENT = 100.0

ReferenceGen = Callable[
    [torch.Tensor, int, "torch.Generator | None"],
    tuple[torch.Tensor, torch.Tensor],
]


def control_loss(
    positions: torch.Tensor,
    reference: torch.Tensor,
    dacs: torch.Tensor,
    *,
    tracking_weight: float,
    effort_weight: float,
    rate_weight: float,
    velocity_weight: float = 0.0,
    huber_delta: float = 0.0,
    reference_velocity: torch.Tensor | None = None,
    horizon_weights: torch.Tensor | None = None,
    axis_weights: torch.Tensor | None = None,
    tracking_scale: float = 0.0,
) -> torch.Tensor:
    """
    Closed-loop objective: a config-weighted sum of the control concerns.

    The concerns are:
     - Position tracking: horizon-and axis-weighted, Huber if huber_delta > 0
        so divergent rollouts do not dominate. A tracking_scale > 0 (position
        unit) takes log(1 + (error / scale)^2) instead: every tenfold of error
        costs alike at any scale, so nm holds weigh as much as mm moves, and
        the gradient of a large error falls as 1 / error.
     - Velocity tracking: achieved per-step motion vs the reference velocity.
     - Control effort: the command magnitude.
     - Command rate: the smoothness.

    Each is scaled by its weight, so a run dials its own priorities.
    horizon_weights [H] default to a uniform mean over horizon.
    """

    if tracking_scale > 0:
        err_el = torch.log1p(((positions - reference) / tracking_scale) ** 2)
    elif huber_delta > 0:
        err_el = F.huber_loss(
            positions, reference, reduction="none", delta=huber_delta
        )  # [B, H, A]
    else:
        err_el = (positions - reference) ** 2

    if axis_weights is not None:
        err_el = err_el * axis_weights

    per_step = err_el.mean(dim=(0, 2))  # [H]

    if horizon_weights is not None:
        tracking = (horizon_weights * per_step).sum()
    else:
        tracking = per_step.mean()

    effort = dacs.pow(2).mean()
    if dacs.shape[1] > 1:
        rate = (dacs[:, 1:, :] - dacs[:, :-1, :]).pow(2).mean()
    else:
        rate = dacs.new_zeros(())

    velocity = positions.new_zeros(())
    if (
        velocity_weight > 0
        and reference_velocity is not None
        and positions.shape[1] > 1
    ):
        vel_err = (
            positions[:, 1:, :] - positions[:, :-1, :]
        ) - reference_velocity[:, 1:, :]
        vel_sq = vel_err**2
        if axis_weights is not None:
            vel_sq = vel_sq * axis_weights
        velocity = vel_sq.mean()

    return (
        tracking_weight * tracking
        + velocity_weight * velocity
        + effort_weight * effort
        + rate_weight * rate
    )


def command_activity(
    dacs: torch.Tensor, rate_hz: float, above_hz: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Per row of 'dacs' [B, T, A]: the command's standard deviation and the
    share of its varying energy above 'above_hz', each the largest across
    axes.
    """

    varying = dacs - dacs.mean(dim=1, keepdim=True)
    power = torch.fft.rfft(varying, dim=1).abs().pow(2)  # [B, F, A]
    freqs = torch.fft.rfftfreq(dacs.shape[1], 1.0 / rate_hz).to(dacs.device)
    high = power[:, freqs > above_hz].sum(dim=1)
    share = high / power.sum(dim=1).clamp_min(GAP_EPS)

    return varying.std(dim=1).amax(dim=-1), share.amax(dim=-1)


def band_command_rms(
    dacs: torch.Tensor, rate_hz: float, band_hz: tuple[float, float]
) -> torch.Tensor:
    """
    Per row of 'dacs' [B, T, A]: the command's RMS inside 'band_hz' (Hz)
    after removing its linear trend (a move's hold command ramps with the
    position), the largest across axes.
    """

    n = torch.arange(dacs.shape[1], device=dacs.device, dtype=dacs.dtype)
    n = (n - n.mean())[None, :, None]
    varying = dacs - dacs.mean(dim=1, keepdim=True)
    slope = (varying * n).sum(dim=1, keepdim=True) / n.pow(2).sum()
    varying = varying - slope * n
    power = torch.fft.rfft(varying, dim=1).abs().pow(2)
    freqs = torch.fft.rfftfreq(dacs.shape[1], 1.0 / rate_hz).to(dacs.device)
    inside = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
    # One-sided spectrum to mean square, by Parseval.
    mean_square = 2.0 * power[:, inside].sum(dim=1) / dacs.shape[1] ** 2

    return mean_square.sqrt().amax(dim=-1)


def high_frequency_variance(
    dacs: torch.Tensor, rate_hz: float, above_hz: float
) -> torch.Tensor:
    """
    Mean over rows and axes of the command's variance above 'above_hz'
    (command unit squared), from 'dacs' [B, T, A] by Parseval. Unlike a
    step-to-step rate term, it prices a mid-band oscillation at its full
    size rather than by how far it moves in one step.
    """

    varying = dacs - dacs.mean(dim=1, keepdim=True)
    spectrum = torch.fft.rfft(varying, dim=1)
    freqs = torch.fft.rfftfreq(dacs.shape[1], 1.0 / rate_hz).to(dacs.device)
    # One-sided bins count twice, the DC and Nyquist bins once.
    weight = torch.full_like(freqs, 2.0)
    weight[0] = 1.0
    if dacs.shape[1] % 2 == 0:
        weight[-1] = 1.0
    keep = (freqs > above_hz).to(weight.dtype) * weight
    power = spectrum.abs().pow(2) * keep[None, :, None]

    return power.sum(dim=1).mean() / dacs.shape[1] ** 2


def perturbation_growth(
    nominal: torch.Tensor,
    perturbed: torch.Tensor,
    perturb: float,
    tail_fraction: float,
) -> torch.Tensor:
    """
    Per-rollout growth [B] of a perturbation along the closed loop.

    'nominal' and 'perturbed' are [B, H, A] positions from the same
    reference, the perturbed run started 'perturb' (position unit) away. The
    growth is the RMS gap over the last 'tail_fraction' of the horizon over
    the starting gap: below one a disturbance dies away, above one the loop
    amplifies it along the very trajectory it is tracking.
    """

    tail = max(1, int(round(nominal.shape[1] * tail_fraction)))
    gap = (perturbed[:, -tail:] - nominal[:, -tail:]).pow(2).mean(dim=(1, 2))

    # The eps keeps the square root's gradient finite at an exact zero gap.
    return (gap + GAP_EPS).sqrt() / perturb


def projected_growth(
    nominal: torch.Tensor,
    perturbed: torch.Tensor,
    perturb: float,
    project_steps: int,
) -> torch.Tensor:
    """
    Per-rollout growth [B] projected 'project_steps' ahead from the rate
    at which the gap changes between the last two quarters of the horizon.

    A slowly unstable mode can still end a short rollout below the size it
    started at, so the end-over-start growth misses it, the rate does not:
    the gap ratio r over a quarter of the horizon becomes r^(project_steps
    / quarter). Rows whose late gap has decayed into the numerical floor
    (GROWTH_FLOOR_FRACTION of the perturbation) read as no growth.
    """

    q = max(1, nominal.shape[1] // 4)
    gap = (perturbed - nominal).pow(2).mean(dim=2)  # [B, H]
    late = (gap[:, -q:].mean(dim=1) + GAP_EPS).sqrt()
    before = (gap[:, -2 * q : -q].mean(dim=1) + GAP_EPS).sqrt()
    ratio = late / before
    # The exponent is clamped so a fast blow-up stays finite in float32.
    growth = torch.exp(
        (torch.log(ratio) * project_steps / q).clamp(max=MAX_LOG_GROWTH)
    )
    live = late > GROWTH_FLOOR_FRACTION * perturb

    return torch.where(live, growth, torch.zeros_like(growth))


def growth_penalty(growth: torch.Tensor) -> torch.Tensor:
    """
    log(1 + relu(growth - 1)^2): zero while a perturbation dies away, so a
    stable but slow loop is not pushed toward a faster, higher-gain one,
    quadratic once it grows, and only logarithmic once it explodes, so a
    divergent rollout cannot swamp the tracking terms.
    """

    return torch.log1p(F.relu(growth - 1.0).pow(2)).mean()


class ControlTrainer(Trainer):
    """
    Train a controller by policy gradient through a frozen plant.
    """

    def __init__(
        self,
        plant: Plant,
        controller: ControllerNetwork,
        policy: ControllerPolicy,
        controller_config: ControllerConfig | None,
        reference_gen: ReferenceGen,
        *,
        max_horizon: int,
        val_horizon: int | None = None,
        curriculum_start: int = 8,
        curriculum_ramp: int = 20,
        tracking_weight: float = 1.0,
        effort_weight: float = 1e-3,
        rate_weight: float = 1e-3,
        velocity_weight: float = 0.0,
        huber_delta: float = 0.0,
        tracking_scale: float = 0.0,
        axis_weights: list[float] | None = None,
        hw_mode: str = "uniform",
        sensor=None,
        actuator=None,
        train_sensor=None,
        train_actuator=None,
        growth_weight: float = 0.0,
        growth_perturb: float = DEFAULT_GROWTH_PERTURB,
        growth_fraction: float = DEFAULT_GROWTH_FRACTION,
        growth_tail: float = DEFAULT_GROWTH_TAIL,
        growth_min_horizon: int = DEFAULT_GROWTH_MIN_HORIZON,
        row_error_cap: float | None = None,
        seed_curriculum: tuple[float, int] | None = None,
        row_grad_bound: float | None = None,
        growth_project_steps: int = 0,
        stability_weight: float = 0.0,
        stability_rows: int = DEFAULT_STABILITY_ROWS,
        stability_every: int = 1,
        stability_radius: float = DEFAULT_STABILITY_RADIUS,
        stability_plant: Plant | None = None,
        stability_relative: bool = False,
        stability_gated_curriculum: bool = False,
        stability_modes: int = DEFAULT_MODES,
        curriculum_start_stage: int = 0,
        gate_hold_error: float | None = None,
        equilibrium_weight: float = 0.0,
        late_hold_fraction: float = 0.0,
        late_hold_steps: int = 0,
        hf_weight: float = 0.0,
        hf_cutoff_hz: float = DEFAULT_HF_CUTOFF_HZ,
        hf_relative: bool = False,
        hf_holds_only: bool = False,
        hf_moving_weight: float = 0.0,
        ring_weight: float = 0.0,
        ring_bands_hz: Sequence[Sequence[float]] = RING_BANDS_HZ,
        ring_hold_weight: float = 0.0,
        ring_hold_bands_hz: Sequence[Sequence[float]] = RING_HOLD_BANDS_HZ,
        gate_command_std: float | None = None,
        servo_rate_hz: float | None = None,
        gate_family_factor: float | None = None,
        gate_family_floor: float = 0.0,
        rollback_factor: float | None = None,
        rollback_lr_factor: float = DEFAULT_ROLLBACK_LR_FACTOR,
        robust_frf: tuple[torch.Tensor, torch.Tensor] | None = None,
        robust_weight: float = 0.0,
        robust_peak_db: float = DEFAULT_ROBUST_PEAK_DB,
        robust_rows: int = DEFAULT_ROBUST_ROWS,
        robust_relative: bool = False,
        robust_moving_rows: int = 0,
        robust_moving_weight: float | None = None,
        gate_peak_sensitivity_db: float | None = None,
        gate_radius: float | None = None,
        lr_warmup_steps: int = 0,
        hold_scorer: Callable[[ControlPolicy], float] | None = None,
        **trainer_kwargs,
    ):
        super().__init__(model=controller, **trainer_kwargs)

        # Freeze the plant: it is the simulator, not a learner.
        plant.model.eval()

        for param in plant.model.parameters():
            param.requires_grad_(False)

        self.plant = plant
        self.policy = policy
        self.controller_config = controller_config
        self.reference_gen = reference_gen
        self.max_horizon = max_horizon
        # Validation may run past the training horizon: a slowly unstable
        # policy looks excellent over a short rollout, so early stopping
        # needs to see the horizon the controller will be deployed over.
        self.val_horizon = val_horizon or max_horizon
        self.curriculum_start = curriculum_start
        self.curriculum_ramp = curriculum_ramp
        self.tracking_weight = tracking_weight
        self.effort_weight = effort_weight
        self.rate_weight = rate_weight
        self.velocity_weight = velocity_weight
        self.huber_delta = huber_delta
        self.tracking_scale = tracking_scale
        self.sensor = sensor
        self.actuator = actuator
        # Training rollouts' own models (the measured noise on top), None
        # meaning the same as validation's.
        self.train_sensor = sensor if train_sensor is None else train_sensor
        self.train_actuator = (
            actuator if train_actuator is None else train_actuator
        )
        # Closed-loop stability along the tracked trajectory: a rerun of
        # part of the batch from a slightly offset start, penalised when
        # the offset grows (see perturbation_growth).
        if growth_weight < 0 or growth_perturb <= 0:
            raise ValueError(
                "Growth_weight must be >= 0 and growth_perturb > 0, got "
                f"{growth_weight} and {growth_perturb}"
            )
        if not (0 < growth_fraction <= 1 and 0 < growth_tail <= 1):
            raise ValueError(
                "Growth_fraction and growth_tail must lie in (0, 1], got "
                f"{growth_fraction} and {growth_tail}"
            )
        self.growth_weight = growth_weight
        self.growth_perturb = growth_perturb
        self.growth_fraction = growth_fraction
        self.growth_tail = growth_tail
        self.growth_min_horizon = growth_min_horizon
        # Steps ahead the late gap rate is projected over (0 disables it).
        self.growth_project_steps = growth_project_steps
        if row_error_cap is not None and row_error_cap <= 0:
            raise ValueError(f"Row_error_cap must be > 0, got {row_error_cap}")
        # A row whose largest error over the tail of the rollout passes this
        # (position unit) has diverged: its backpropagated gradient grows
        # with the divergence and would dominate the clipped step, so
        # training leaves it out of the tracking terms (the growth penalty
        # still sees it). The tail, not the whole row, so a late divergence
        # is caught.
        self.row_error_cap = row_error_cap
        # (start radius in the position unit, epochs): training seeds widen
        # from within 'start' of rest to the whole travel, geometrically.
        if seed_curriculum is not None and seed_curriculum[0] <= 0:
            raise ValueError("Seed_curriculum start must be > 0")
        self.seed_curriculum = seed_curriculum
        if row_grad_bound is not None and row_grad_bound <= 0:
            raise ValueError("Row_grad_bound must be > 0")
        self.row_grad_bound = row_grad_bound
        self._seed_offsets: torch.Tensor | None = None
        # Its own stream, so switching the penalty on leaves the training
        # references the same draws as a run without it.
        self._growth_gen = torch.Generator(device=self.device).manual_seed(
            self.seed + GROWTH_SEED_OFFSET
        )
        # Closed-loop stability at holds, from the loop's linearisation (see
        # 'closed_loop_radius'): a radius past 'stability_radius' is
        # penalised, measured in units of the margin left below 1.
        if stability_weight < 0:
            raise ValueError("Stability_weight must be >= 0")
        if stability_rows < 1:
            raise ValueError("Stability_rows must be >= 1")
        if not 0.0 < stability_radius < 1.0:
            raise ValueError("Stability_radius must lie in (0, 1)")
        self.stability_weight = stability_weight
        self.stability_rows = stability_rows
        # The loop's linearisation and its eigendecompositions cost more than
        # the rollout itself, and the radius drifts over epochs, not
        # batches: it may run on every Nth training batch only, its term
        # scaled by N so the average push is unchanged.
        if stability_every < 1:
            raise ValueError("Stability_every must be >= 1")
        self.stability_every = stability_every
        self._stability_count = 0
        self.stability_radius = stability_radius
        # Every one of the leading modes past the radius is penalised, not
        # just the largest, so pushing one down cannot let the next take over.
        if stability_modes < 1:
            raise ValueError("Stability_modes must be >= 1")
        self.stability_modes = stability_modes
        self.stability_plant = stability_plant or plant
        # Relative: the penalty scales with a running mean of the tracking
        # loss, so it keeps its weight as a longer horizon grows the tracking
        # term, but a batch cannot trade its stability for its own tracking.
        self.stability_relative = stability_relative
        self._tracking_mean: torch.Tensor | None = None
        # Gated: the curricula (horizon, reference amplitude, seeds) only
        # advance after an epoch whose loop was stable at the current stage,
        # so a longer horizon never meets a loop that is not yet stable.
        if stability_gated_curriculum and stability_weight <= 0:
            raise ValueError(
                "Stability_gated_curriculum needs a stability_weight > 0"
            )
        self.stability_gated_curriculum = stability_gated_curriculum
        # A warm start can resume the gated curriculum where its checkpoint
        # was verified stable, rather than relearning the first stages.
        if curriculum_start_stage < 0:
            raise ValueError("Curriculum_start_stage must be >= 0")
        if curriculum_start_stage and not stability_gated_curriculum:
            raise ValueError(
                "Curriculum_start_stage needs a stability_gated_curriculum"
            )
        self._stage = curriculum_start_stage
        # A loop can be stable to small disturbances yet drift or chatter at
        # large amplitude, so the gate can also require the held-out seeds to
        # hold: median tail error under this (position unit).
        if gate_hold_error is not None and gate_hold_error <= 0:
            raise ValueError("Gate_hold_error must be > 0")
        self.gate_hold_error = gate_hold_error
        # Static accuracy at holds: the loop's predicted steady-state offset
        # (see 'closed_loop_analysis'), Huber-penalised in the position unit
        # like tracking. A stable loop can still settle far from its
        # reference, and a short training horizon barely sees the drift.
        if equilibrium_weight < 0:
            raise ValueError("Equilibrium_weight must be >= 0")
        self.equilibrium_weight = equilibrium_weight
        # Late holds: a share of each training batch first holds, without
        # gradients, for 'late_hold_steps', then trains from where it drifted
        # to, still held at its original position. A short horizon otherwise
        # only ever sees a hold's first moments, before any drift.
        if not 0.0 <= late_hold_fraction <= 1.0:
            raise ValueError("Late_hold_fraction must lie in [0, 1]")
        if late_hold_fraction > 0 and late_hold_steps < 1:
            raise ValueError("Late_hold_fraction needs late_hold_steps >= 1")
        self.late_hold_fraction = late_hold_fraction
        self.late_hold_steps = late_hold_steps
        # Command energy above 'hf_cutoff_hz', which the stage cannot use
        # (its useful bandwidth ends near there), penalised as variance.
        if hf_weight < 0:
            raise ValueError("Hf_weight must be >= 0")
        self.hf_weight = hf_weight
        self.hf_cutoff_hz = hf_cutoff_hz
        # Relative, like the stability penalty: a fixed weight is swamped
        # once relative stability scales with a tracking loss that grows.
        self.hf_relative = hf_relative
        # Holds only: rows whose reference never moves, where a quiet
        # command is the right answer anyway. Over every row the cheapest way
        # to cut the term is to stop moving the command at all.
        self.hf_holds_only = hf_holds_only
        # With holds only, the moving rows' own weight: far below the
        # holds' one, it damps ringing during motion without the cheap way
        # out of freezing the command.
        if hf_moving_weight < 0:
            raise ValueError("Hf_moving_weight must be >= 0")
        if hf_moving_weight > 0 and not hf_holds_only:
            raise ValueError("Hf_moving_weight needs hf_holds_only")
        self.hf_moving_weight = hf_moving_weight
        # Ringing in position on the moving rows, in RING_BANDS_HZ: the
        # squared detrended band RMS (position unit) of each row's worst
        # axis, summed over the bands and averaged over rows of every
        # direction, so gain cannot hide in another band or direction.
        if ring_weight < 0:
            raise ValueError("Ring_weight must be >= 0")
        self.ring_weight = ring_weight
        self.ring_bands_hz = [(float(a), float(b)) for a, b in ring_bands_hz]
        # The same on hold rows, in their own bands: a hold rings only where
        # something excites it, so this wants training under measured noise.
        if ring_hold_weight < 0:
            raise ValueError("Ring_hold_weight must be >= 0")
        self.ring_hold_weight = ring_hold_weight
        self.ring_hold_bands_hz = [
            (float(a), float(b)) for a, b in ring_hold_bands_hz
        ]
        rate = servo_rate_hz or (
            controller_config.servo_rate_hz if controller_config else None
        )
        frequency_terms = (
            hf_weight,
            hf_moving_weight,
            ring_weight,
            ring_hold_weight,
        )
        if any(w > 0 for w in frequency_terms) and not rate:
            raise ValueError("The frequency penalties need the servo rate")
        self.servo_rate_hz = float(rate) if rate else None
        # The gate can also require the held-out holds to be quiet: median
        # command std under this (command unit), so the curriculum cannot
        # advance into chatter.
        if gate_command_std is not None and gate_command_std <= 0:
            raise ValueError("Gate_command_std must be > 0")
        if gate_command_std is not None and gate_hold_error is None:
            raise ValueError("Gate_command_std needs a gate_hold_error")
        self.gate_command_std = gate_command_std
        # The gate's hold checks cannot see a stage that breaks moves or
        # lines, so it can also require every reference family's validation
        # P95 tail error to stay within this factor (or, if larger, this
        # floor, position unit) of that family's best accepted P95: the
        # warm start's or a passed stage's, never a rejected epoch's. The
        # decision then waits for the epoch's validation.
        if gate_family_factor is not None and gate_family_factor < 1:
            raise ValueError("Gate_family_factor must be >= 1")
        if gate_family_factor is not None and not stability_gated_curriculum:
            raise ValueError(
                "Gate_family_factor needs a stability_gated_curriculum"
            )
        if gate_family_factor is not None and not isinstance(
            reference_gen, WorkspaceReference
        ):
            raise ValueError(
                "Gate_family_factor needs a workspace reference, the only "
                "kind with families"
            )
        if gate_family_floor < 0:
            raise ValueError("Gate_family_floor must be >= 0")
        self.gate_family_factor = gate_family_factor
        self.gate_family_floor = gate_family_floor
        # A stage can wreck a good controller within one epoch, which the
        # gate refuses but cannot undo. With a rollback factor, an epoch
        # whose family P95 passes this factor of its best accepted value
        # restores the last accepted controller and optimiser state and
        # retries the stage at the learning rate times 'rollback_lr_factor'.
        if rollback_factor is not None and rollback_factor < 1:
            raise ValueError("Rollback_factor must be >= 1")
        if rollback_factor is not None and gate_family_factor is None:
            raise ValueError("Rollback_factor needs a gate_family_factor")
        if not 0 < rollback_lr_factor <= 1:
            raise ValueError("Rollback_lr_factor must lie in (0, 1]")
        self.rollback_factor = rollback_factor
        self.rollback_lr_factor = rollback_lr_factor
        self._snapshot: dict | None = None
        self.rollbacks = 0
        # Robustness on the measured plant: the controller, linearised at a
        # hold, closed on the measured FRF ('robust_frf': lines [F] in Hz
        # and H [F, A, A], position per command). Its peak sensitivity above
        # 'robust_peak_db' is penalised, and the gate can require it under
        # 'gate_peak_sensitivity_db'. The learned plant cannot be trusted to
        # hold the margin a loop needs on the real stage, the measured FRF
        # can.
        robust = robust_weight > 0 or gate_peak_sensitivity_db is not None
        if robust_weight < 0:
            raise ValueError("Robust_weight must be >= 0")
        if robust_rows < 1:
            raise ValueError("Robust_rows must be >= 1")
        if robust and robust_frf is None:
            raise ValueError("The robustness term needs the measured FRF")
        if robust and not self.servo_rate_hz:
            raise ValueError("The robustness term needs the servo rate")
        self._robust_frf = robust_frf
        self.robust_weight = robust_weight
        self.robust_peak_db = robust_peak_db
        self.robust_rows = robust_rows
        self.robust_relative = robust_relative
        # The same check at moving operating points: the controller
        # linearised where up to this many rows still moving end their
        # rollout. A learned controller's local gain shifts with its speed
        # and direction, and holds alone never see it.
        if robust_moving_rows < 0:
            raise ValueError("Robust_moving_rows must be >= 0")
        if robust_moving_rows and not robust:
            raise ValueError("Robust_moving_rows needs the robustness term")
        self.robust_moving_rows = robust_moving_rows
        # Its own weight (the holds' by default): moving points start far
        # past the target, so at the holds' weight the term can swamp the
        # tracking it is meant to protect.
        moving_weight = robust_moving_weight
        if moving_weight is None:
            moving_weight = robust_weight
        if moving_weight < 0:
            raise ValueError("Robust_moving_weight must be >= 0")
        self.robust_moving_weight = moving_weight
        self.gate_peak_sensitivity_db = gate_peak_sensitivity_db
        # Scores the controller's noisy holds after the warm start and each
        # stable epoch, keeping the best as '<save path>_best_hold'.
        self.hold_scorer = hold_scorer
        self._best_hold: float | None = None
        # The gate's bound on the held-out median radius, apart from the
        # penalty's target: a true integral's slow mode sits near 1, so the
        # gate may need room the penalty should not give.
        if gate_radius is not None and not 0.0 < gate_radius < 1.0:
            raise ValueError("Gate_radius must lie in (0, 1)")
        self.gate_radius = (
            stability_radius if gate_radius is None else gate_radius
        )
        # A warm start's first steps at the full learning rate can throw a
        # long-horizon controller into collapse, so the rate ramps up from
        # WARMUP_START of itself over 'lr_warmup_steps' optimiser steps, at
        # the start of a run and again after every rollback.
        if lr_warmup_steps < 0:
            raise ValueError("Lr_warmup_steps must be >= 0")
        self.lr_warmup_steps = lr_warmup_steps
        self._warm_count = 0
        self._target_lrs: list[float] | None = None
        self._family_best: dict[str, float] = {}
        self._family_last: dict[str, float] = {}
        self._held_stable = False
        self._gate_pending = False
        self._curriculum_stage = 0
        self._last_radius: float | None = None
        self._gate_open = False
        self._seed_radius = math.inf
        self._terms = {
            "tracking": torch.zeros((), device=self.device),
            "growth": torch.zeros((), device=self.device),
            "dropped": torch.zeros((), device=self.device),
            "stability": torch.zeros((), device=self.device),
            "radius": torch.zeros((), device=self.device),
            "equilibrium": torch.zeros((), device=self.device),
            "offset": torch.zeros((), device=self.device),
            "hf": torch.zeros((), device=self.device),
            "ring": torch.zeros((), device=self.device),
            "ring_hold": torch.zeros((), device=self.device),
            "robust": torch.zeros((), device=self.device),
            "peak": torch.zeros((), device=self.device),
            "robust_moving": torch.zeros((), device=self.device),
            "peak_moving": torch.zeros((), device=self.device),
        }

        # Normalise to mean 1 (like RolloutTrainer) so a focus vector
        # such as [3, 1, 1] rebalances axes without changing the
        # overall tracking-loss magnitude the early-stopping threshold
        # sees.
        self.axis_weights = (
            normalise_axis_weights(axis_weights, self.device)
            if axis_weights is not None
            else None
        )
        self.hw_mode = hw_mode

        # Reproducible validation reference draws:
        # reseeded once per validation epoch (in _validate_epoch),
        # not per batch, so the batches within an epoch stay
        # diverse while the metric remains comparable across epochs.
        self._val_gen: torch.Generator | None = None
        self._epoch = 0
        # Validation rows' tail error and family, for the per-family report.
        self._val_rows: list[tuple[torch.Tensor, ...]] = []

        self._cur_h = curriculum_start
        self._weights = horizon_weight_vector(
            curriculum_start, hw_mode, device=self.device
        )
        self._resource_report = (
            score_controller(
                controller.resource_layers(), controller_config.servo_rate_hz
            ).as_dict()
            if controller_config is not None
            else None
        )

    def _on_epoch_start(self, epoch: int) -> None:
        self._epoch = epoch
        stage = epoch
        if self.stability_gated_curriculum:
            stable = self._gate_open
            if epoch > 0 and stable:
                self._stage += 1
            stage = self._stage
            logger.info(
                "Curriculum stage %d (%s)",
                stage,
                "advanced"
                if epoch > 0 and stable
                else "held: last epoch's loop not yet stable",
            )
        self._curriculum_stage = stage
        self._apply_seed_curriculum(stage)
        set_epoch = getattr(self.reference_gen, "set_epoch", None)
        if set_epoch is not None:
            set_epoch(stage)
        self._cur_h = curriculum_horizon(
            stage, self.curriculum_start, self.max_horizon, self.curriculum_ramp
        )
        self._weights = horizon_weight_vector(
            self._cur_h, self.hw_mode, device=self.device
        )

    def _forward_loss(self, batch):
        warmup = batch[0].to(self.device, non_blocking=True)

        # The reference is a target, not a learnable quantity -> no
        # grad from the seed.
        with torch.no_grad():
            origin, _ = self.plant.seed_state(warmup)

        # Training draws fresh random trajectories and validation reuses
        # the per-epoch generator => draws are reproducible across epochs
        # yet diverse across batches within an epoch (no-op for fixed kinds).
        gen = None if self.model.training else self._val_gen
        workspace = (
            self.reference_gen
            if isinstance(self.reference_gen, WorkspaceReference)
            else None
        )
        if workspace is not None:
            # The command already holding the seed sets the headroom the
            # reference may use.
            hold = self.plant.seed_command(warmup)
            reference, ref_v = workspace(origin, self._cur_h, gen, hold=hold)
        else:
            reference, ref_v = self.reference_gen(origin, self._cur_h, gen)
        b = warmup.shape[0]
        held = None
        if self.late_hold_fraction > 0 and self.model.training:
            warmup, reference, ref_v, held = self._late_holds(
                warmup, origin, reference, ref_v
            )
        growing = (
            self.growth_weight > 0
            and self.model.training
            and self._cur_h >= self.growth_min_horizon
        )
        if growing:
            # The perturbed rows ride in the same rollout as the nominal
            # ones, so no second sequential pass is needed.
            n = max(1, int(round(b * self.growth_fraction)))
            warmup = torch.cat([warmup, self._offset_rows(warmup[:n])])
            reference = torch.cat([reference, reference[:n]])
            ref_v = torch.cat([ref_v, ref_v[:n]])
        hold_over = getattr(self.policy, "hold_over", None)
        if held is not None and callable(hold_over):
            # The late holds continue with the error memory they built up,
            # and so do their perturbed pairs.
            k = held.shape[0]
            rows = torch.arange(k, device=held.device)
            pairs = warmup.shape[0] - b
            if pairs > 0:
                paired = torch.arange(min(k, pairs), device=held.device)
                rows = torch.cat([rows, b + paired])
                held = torch.cat([held, held[paired]])
            hold_over(held, rows)
        positions, dacs = self.plant.closed_loop_rollout(
            warmup,
            reference,
            self.policy,
            self._cur_h,
            reference_velocity=ref_v,
            sensor=self.train_sensor if self.model.training else self.sensor,
            actuator=(
                self.train_actuator if self.model.training else self.actuator
            ),
            row_grad_bound=self.row_grad_bound if self.model.training else None,
        )

        rows = self._tracked_rows(positions[:b], reference[:b])
        if not bool(rows.any()):
            if self.model.training:
                self._terms["dropped"] += 1.0
                discard = getattr(self.model, "discard_act_peaks", None)
                if discard is not None:
                    discard()
            # Every row has diverged: a non-finite loss makes the trainer
            # skip the step rather than train on exploding gradients.
            return positions.sum() * float("nan")
        loss = control_loss(
            positions[:b][rows],
            reference[:b][rows],
            dacs[:b][rows],
            tracking_weight=self.tracking_weight,
            effort_weight=self.effort_weight,
            rate_weight=self.rate_weight,
            velocity_weight=self.velocity_weight,
            huber_delta=self.huber_delta,
            tracking_scale=self.tracking_scale,
            reference_velocity=ref_v[:b][rows],
            horizon_weights=self._weights,
            axis_weights=self.axis_weights,
        )
        if self.model.training:
            self._terms["tracking"] += loss.detach().float()
            if (
                self.stability_relative
                or self.hf_relative
                or self.robust_relative
            ):
                d = STABILITY_TRACKING_DECAY
                self._tracking_mean = (
                    loss.detach()
                    if self._tracking_mean is None
                    else d * self._tracking_mean + (1.0 - d) * loss.detach()
                )
            self._terms["dropped"] += 1.0 - rows.float().mean()
            commit = getattr(self.model, "commit_act_scales", None)
            if commit is not None:
                commit()
        elif workspace is not None and workspace.last_families is not None:
            families = workspace.last_families
            tail = max(1, int(round(VAL_TAIL * positions.shape[1])))
            err = positions[:b, -tail:] - reference[:b, -tail:]
            rms = err.pow(2).mean(dim=1).sqrt().amax(dim=-1)
            std, thrash = command_activity(
                dacs[:b, -tail:], workspace.limits.rate_hz, VAL_THRASH_HZ
            )
            ring = band_command_rms(
                dacs[:b, -tail:], workspace.limits.rate_hz, VAL_RING_BAND_HZ
            )
            self._val_rows.append(
                (
                    rms.detach(),
                    families[:b],
                    std.detach(),
                    thrash.detach(),
                    ring.detach(),
                )
            )
        n = positions.shape[0] - b
        # Pairs follow their base row: a diverged pair would otherwise bring
        # back the gradients the row cap drops.
        pair = rows[:n]
        # A training term only: validation keeps scoring tracking alone, so
        # its metric stays comparable across runs.
        if growing and bool(pair.any()):
            growth = perturbation_growth(
                positions[:n][pair],
                positions[b:][pair],
                self.growth_perturb,
                self.growth_tail,
            )
            if self.growth_project_steps > 0:
                growth = torch.maximum(
                    growth,
                    projected_growth(
                        positions[:n][pair],
                        positions[b:][pair],
                        self.growth_perturb,
                        self.growth_project_steps,
                    ),
                )
            term = self.growth_weight * growth_penalty(growth)
            self._terms["growth"] += term.detach().float()
            loss = loss + term
        analyse = False
        if self.model.training:
            analyse = self._stability_count % self.stability_every == 0
            self._stability_count += 1
        if (
            (self.stability_weight > 0 or self.equilibrium_weight > 0)
            and analyse
            and isinstance(self.policy, NNPolicy)
        ):
            magnitudes, offsets = closed_loop_analysis(
                self.stability_plant,
                self.policy,
                warmup[: min(b, self.stability_rows)],
                self.stability_modes,
            )
            radius = magnitudes[:, 0]
            margin = 1.0 - self.stability_radius
            excess = torch.relu((magnitudes - self.stability_radius) / margin)
            term = self.stability_weight * excess.pow(2).sum(dim=1).mean()
            if self.stability_relative and self._tracking_mean is not None:
                term = term * self._tracking_mean
            # The offset only means something where the loop is stable.
            settled = radius.detach() < 1.0
            if self.equilibrium_weight > 0 and bool(settled.any()):
                kept = offsets[settled]
                if self.huber_delta > 0:
                    cost = F.huber_loss(
                        kept,
                        torch.zeros_like(kept),
                        delta=self.huber_delta,
                    )
                else:
                    cost = kept.pow(2).mean()
                eq = self.equilibrium_weight * cost
                self._terms["equilibrium"] += eq.detach().float()
                self._terms["offset"] += kept.detach().abs().mean().float()
                term = term + eq
            # Scaled up on the batches that run it, so its average over the
            # epoch (and the logged one) is as if it ran every batch.
            term = term * self.stability_every
            self._terms["stability"] += term.detach().float()
            self._terms["radius"] += (
                radius.detach().float().mean() * self.stability_every
            )
            loss = loss + term
        if (
            self.robust_weight > 0
            and self.model.training
            and isinstance(self.policy, NNPolicy)
        ):
            peaks = self._peaks_db(warmup[: min(b, self.robust_rows)])
            excess = torch.relu(peaks - self.robust_peak_db)
            term = self.robust_weight * excess.pow(2).mean()
            if self.robust_relative and self._tracking_mean is not None:
                term = term * self._tracking_mean
            self._terms["robust"] += term.detach().float()
            self._terms["peak"] += peaks.detach().float().mean()
            loss = loss + term
        moving = None
        if self.robust_moving_weight > 0 and self.model.training:
            moving = self._moving_peaks_db(ref_v[:b, -1], rows[:b])
        if moving is not None:
            excess = torch.relu(moving - self.robust_peak_db)
            term = self.robust_moving_weight * excess.pow(2).mean()
            if self.robust_relative and self._tracking_mean is not None:
                term = term * self._tracking_mean
            self._terms["robust_moving"] += term.detach().float()
            self._terms["peak_moving"] += moving.detach().float().mean()
            loss = loss + term
        # Added last, so the tracking log and running mean never see it.
        ring_terms = (
            ("ring", self.ring_weight, self.ring_bands_hz, False),
            ("ring_hold", self.ring_hold_weight, self.ring_hold_bands_hz, True),
        )

        for key, weight, bands, on_holds in ring_terms:
            if weight <= 0 or not self.model.training:
                continue
            ref = reference[:b]
            still = (ref == ref[:, :1]).flatten(1).all(dim=1)
            picked = rows & (still if on_holds else ~still)
            if not bool(picked.any()):
                continue
            err = ref[picked] - positions[:b][picked]
            rate = float(self.servo_rate_hz or 0)
            ring = sum(
                band_command_rms(err, rate, band).pow(2) for band in bands
            )
            term = weight * cast(torch.Tensor, ring).mean()
            self._terms[key] += term.detach().float()
            loss = loss + term
        groups = [(rows, self.hf_weight)]
        if self.hf_holds_only:
            ref = reference[:b]
            held = (ref == ref[:, :1]).flatten(1).all(dim=1)
            groups = [
                (rows & held, self.hf_weight),
                (rows & ~held, self.hf_moving_weight),
            ]

        for penalised, weight in groups:
            if weight <= 0 or not self.model.training:
                continue
            if not bool(penalised.any()):
                continue
            hf = weight * high_frequency_variance(
                dacs[:b][penalised],
                float(self.servo_rate_hz or 0),
                self.hf_cutoff_hz,
            )
            if self.hf_relative and self._tracking_mean is not None:
                hf = hf * self._tracking_mean
            self._terms["hf"] += hf.detach().float()
            loss = loss + hf

        return loss

    def _late_holds(
        self,
        warmup: torch.Tensor,
        origin: torch.Tensor,
        reference: torch.Tensor,
        ref_v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        Replace the first share of the batch with late holds: each row holds
        its seed position for 'late_hold_steps' without gradients, then
        starts from the window it ended on, still held at the seed position.
        Also returns the policy's error-memory taps at the end of the hold
        (None for a policy without them), for the rollout to continue from.
        """

        k = max(1, int(round(self.late_hold_fraction * warmup.shape[0])))
        steps = self.late_hold_steps
        width = warmup.shape[2]
        if steps <= width:
            raise ValueError(
                f"Late_hold_steps ({steps}) must exceed the plant window "
                f"({width}): the rollout continues from the hold's last window"
            )
        hold = origin[:k, None, :].expand(-1, steps, -1).contiguous()
        with torch.no_grad():
            pos, dac = self.plant.closed_loop_rollout(
                warmup[:k], hold, self.policy, steps
            )
            # Each step's position rides with the command decided at it, as
            # the rollout's own window does.
            tail = pos[:, -(width + 1) :]
            vel = tail[:, 1:] - tail[:, :-1]
            frames = self.plant.encode_inputs(tail[:, 1:], vel, dac[:, -width:])
            held = getattr(self.policy, "taps", None)
            held = None if held is None else held.detach().clone()
        warmup = warmup.clone()
        warmup[:k] = frames.transpose(1, 2).to(warmup.dtype)
        reference = reference.clone()
        reference[:k] = origin[:k, None, :].expand(-1, reference.shape[1], -1)
        ref_v = ref_v.clone()
        ref_v[:k] = 0.0

        return warmup, reference, ref_v, held

    def _tracked_rows(
        self, positions: torch.Tensor, reference: torch.Tensor
    ) -> torch.Tensor:
        """
        Mask [B] of the rows the tracking terms train on: every row in
        validation or without a cap, else those whose largest error over
        the last 'growth_tail' of the rollout stays within the cap.
        """

        keep = torch.ones(
            positions.shape[0], dtype=torch.bool, device=positions.device
        )
        if self.row_error_cap is None or not self.model.training:
            return keep
        tail = max(1, int(round(positions.shape[1] * self.growth_tail)))
        err = (positions[:, -tail:] - reference[:, -tail:]).detach().abs()

        return err.amax(dim=(1, 2)) <= self.row_error_cap

    def _offset_rows(self, warmup: torch.Tensor) -> torch.Tensor:
        """
        'warmup' rows with every axis's position offset by +-'growth_perturb'
        across the whole window, so the velocity history is unchanged.
        """

        pos_cols = torch.as_tensor(
            self.plant.layout.pos_cols, device=warmup.device
        )
        sign = torch.randint(
            0,
            2,
            (warmup.shape[0], len(pos_cols)),
            device=warmup.device,
            generator=self._growth_gen,
        )
        offset = (2 * sign - 1) * self.growth_perturb / self.plant.pos_std
        shifted = warmup.clone()
        shifted[:, pos_cols, :] += offset[:, :, None].to(shifted.dtype)

        return shifted

    def _train_epoch(self):
        for v in self._terms.values():
            v.zero_()
        mean = super()._train_epoch()
        n = max(len(self.train_loader), 1)
        if self.stability_weight > 0:
            self._last_radius = float(self._terms["radius"].item()) / n
        if self.stability_gated_curriculum:
            self._held_stable = self._held_out_stable()
            if self.gate_family_factor is None:
                self._open_gate(self._held_stable)
            else:
                self._gate_open = False
                self._gate_pending = True
        logger.info(
            "Train terms: tracking %.4g, growth %.4g, stability %.4g "
            "(radius %.6f; equilibrium %.4g, predicted offset %.4g), high "
            "frequency %.4g, robustness %.4g (peak sensitivity %.1f dB), "
            "moving robustness %.4g (peak %.1f dB), ringing %.4g, hold "
            "ringing %.4g, rows dropped as diverged %.1f%% (mean per batch, "
            "horizon %d, growth judged from %d)",
            float(self._terms["tracking"].item()) / n,
            float(self._terms["growth"].item()) / n,
            float(self._terms["stability"].item()) / n,
            float(self._terms["radius"].item()) / n,
            float(self._terms["equilibrium"].item()) / n,
            float(self._terms["offset"].item()) / n,
            float(self._terms["hf"].item()) / n,
            float(self._terms["robust"].item()) / n,
            float(self._terms["peak"].item()) / n,
            float(self._terms["robust_moving"].item()) / n,
            float(self._terms["peak_moving"].item()) / n,
            float(self._terms["ring"].item()) / n,
            float(self._terms["ring_hold"].item()) / n,
            PERCENT * float(self._terms["dropped"].item()) / n,
            self._cur_h,
            self.growth_min_horizon,
        )

        return mean

    def _curriculum_done(self) -> bool:
        """
        Whether the horizon, amplitude and seed curricula have all reached
        their last stage. Validation scores the final conditions throughout,
        so its loss can sit flat while a stage-gated curriculum still has
        stages to pass, and early stopping waits for the last one.
        """

        ends = [self.curriculum_ramp]
        if self.seed_curriculum is not None:
            ends.append(self.seed_curriculum[1])
        amplitude = getattr(self.reference_gen, "curriculum_epochs", None)
        if amplitude is not None:
            ends.append(amplitude)

        return self._curriculum_stage >= max(ends)

    def _validate_epoch(self):
        # Validate at the full validation horizon so early stopping
        # tracks end-to-end tracking.
        saved_h, saved_w = self._cur_h, self._weights
        self._cur_h = self.val_horizon
        self._weights = horizon_weight_vector(
            self.val_horizon, self.hw_mode, device=self.device
        )

        # Reseed the reference generator once per validation epoch:
        # the batches within this epoch advance the same generator
        # (diverse references) while every epoch sees the same
        # sequence (comparable early-stopping metric).
        self._val_gen = torch.Generator(device=self.device).manual_seed(
            self.seed
        )

        # Validation always scores the full reference distribution, so the
        # metric stays comparable while an amplitude curriculum widens.
        set_epoch = getattr(self.reference_gen, "set_epoch", None)
        if set_epoch is not None:
            set_epoch(None)
        self._val_rows = []

        try:
            loss = super()._validate_epoch()
            p95 = self._log_val_families()
            first = not self._family_best
            families_hold = self._families_hold(p95)
            if self._gate_pending:
                self._gate_pending = False
                self._open_gate(self._held_stable and families_hold)
            if self.rollback_factor is not None:
                if first or self._gate_open:
                    self._take_snapshot()
                elif self._collapsed(p95):
                    self._roll_back()
            warm = first and self.validate_first
            if self.hold_scorer is not None and (warm or self._gate_open):
                self._select_hold()

            return loss
        finally:
            self._cur_h, self._weights = saved_h, saved_w
            if set_epoch is not None:
                set_epoch(self._curriculum_stage)

    def _select_hold(self) -> None:
        scorer = cast(Callable[[ControlPolicy], float], self.hold_scorer)
        was_training = self.model.training
        self.model.eval()
        try:
            score = scorer(self.policy)
        finally:
            self.model.train(was_training)
        best = self._best_hold
        logger.info(
            "Noisy hold score at stage %d: %.3g (best so far %s)",
            self._curriculum_stage,
            score,
            "none" if best is None else f"{best:.3g}",
        )
        if best is not None and score >= best:
            return

        self._best_hold = score
        if self.controller_config is not None:
            root, ext = os.path.splitext(self.save_path)
            path = f"{root}_best_hold{ext}"
            save_controller_checkpoint(
                path, self.model, self.controller_config, self._resource_report
            )
            logger.info("Best noisy hold so far, saved %s", path)

    def _open_gate(self, open_: bool) -> None:
        self._gate_open = open_
        if open_:
            # The passed stage's tails become the bar where they improve on
            # it, so the factor cannot compound stage on stage.
            self._accept_families(self._family_last)
        if open_ and self.controller_config is not None:
            # Keep each stage's stable controller: a later stage may break
            # it, and the best-validation checkpoint is a different one.
            root, ext = os.path.splitext(self.save_path)
            path = f"{root}_stage{self._stage}{ext}"
            save_controller_checkpoint(
                path,
                self.model,
                self.controller_config,
                self._resource_report,
            )
            logger.info("Stable at stage %d, saved %s", self._stage, path)

    def _optimizer_step(self):
        if self.lr_warmup_steps > 0:
            if self._target_lrs is None:
                self._target_lrs = [
                    g["lr"] for g in self.optimizer.param_groups
                ]
            share = min(
                1.0,
                WARMUP_START
                + (1.0 - WARMUP_START)
                * self._warm_count
                / self.lr_warmup_steps,
            )
            for group, lr in zip(
                self.optimizer.param_groups, self._target_lrs, strict=True
            ):
                group["lr"] = lr * share
            self._warm_count += 1
        super()._optimizer_step()

    def _take_snapshot(self) -> None:
        self._snapshot = {
            "model": copy.deepcopy(self.model.state_dict()),
            "optimizer": copy.deepcopy(self.optimizer.state_dict()),
        }
        state = getattr(self.scaler, "state_dict", None)
        if callable(state):
            self._snapshot["scaler"] = copy.deepcopy(state())

    def _collapsed(self, p95: dict[str, float]) -> bool:
        factor = cast(float, self.rollback_factor)

        for name, value in p95.items():
            best = self._family_best.get(name)
            if best is None:
                continue
            if not value <= max(factor * best, best + self.gate_family_floor):
                return True

        return False

    def _roll_back(self) -> None:
        if self._snapshot is None:
            return
        self.model.load_state_dict(self._snapshot["model"])
        self.optimizer.load_state_dict(self._snapshot["optimizer"])
        if "scaler" in self._snapshot:
            self.scaler.load_state_dict(self._snapshot["scaler"])

        targets = self._target_lrs or [
            g["lr"] for g in self.optimizer.param_groups
        ]
        self._target_lrs = [lr * self.rollback_lr_factor for lr in targets]

        for group, lr in zip(
            self.optimizer.param_groups, self._target_lrs, strict=True
        ):
            group["lr"] = lr
        self._warm_count = 0
        self.rollbacks += 1
        logger.info(
            "Collapsed past %g x the best accepted P95: rolled back to the "
            "last accepted controller (rollback %d), learning rate now %.3g",
            self.rollback_factor,
            self.rollbacks,
            self.optimizer.param_groups[0]["lr"],
        )

    def _accept_families(self, p95: dict[str, float]) -> None:
        for name, value in p95.items():
            best = self._family_best.get(name)
            if math.isfinite(value) and (best is None or value < best):
                self._family_best[name] = value

    def _families_hold(self, p95: dict[str, float]) -> bool:
        """
        Whether every family's P95 tail error is within 'gate_family_factor'
        (or 'gate_family_floor' above) its best accepted P95. The first
        validation, the warm start's or the first epoch's, sets the bests.
        True without the factor, and for a family seen first.
        """

        self._family_last = dict(p95)
        if not self._family_best:
            self._accept_families(p95)

            return True
        factor = self.gate_family_factor
        if factor is None:
            return True
        failing = []

        for name, value in p95.items():
            best = self._family_best.get(name)
            if best is None:
                continue
            bound = max(factor * best, best + self.gate_family_floor)
            if not value <= bound:
                failing.append(f"{name} {value:.4g} vs bound {bound:.4g}")
        if failing:
            logger.info("Families past their bound: %s", ", ".join(failing))

        return not failing

    def _log_val_families(self) -> dict[str, float]:
        """
        Log the validation tail by family and return each family's P95 tail
        error, a diverged row counting as infinite.
        """

        if not self._val_rows:
            return {}

        rms, fam, std, thrash, ring = (
            torch.cat([row[k] for row in self._val_rows]).float().cpu()
            for k in range(5)
        )
        logger.info(
            "Validation tail by family: error median / P95 (nm), diverged "
            "rows, command std median (counts), share of command energy "
            "above %g Hz (median), command RMS in %g-%g Hz median / P95 "
            "(counts, detrended):",
            VAL_THRASH_HZ,
            *VAL_RING_BAND_HZ,
        )

        gate: dict[str, float] = {}

        for i, name in enumerate(FAMILIES):
            mask = fam == i
            sel = rms[mask]
            if sel.numel() == 0:
                continue
            finite = sel[torch.isfinite(sel)]
            # A diverged row counts as infinite, and the quantile of a set
            # holding infinities can itself come out NaN.
            gate[name] = float(
                torch.nan_to_num(
                    torch.nan_to_num(
                        sel, nan=math.inf, posinf=math.inf
                    ).quantile(VAL_PERCENTILE),
                    nan=math.inf,
                    posinf=math.inf,
                )
            )
            diverged = int((~torch.isfinite(sel) | (sel > VAL_DIVERGED)).sum())
            med, p95 = (
                (
                    float(finite.median()),
                    float(finite.quantile(VAL_PERCENTILE)),
                )
                if finite.numel()
                else (float("nan"), float("nan"))
            )
            logger.info(
                "  %-7s %5d rows  %10.3g / %10.3g  %3d diverged  "
                "std %7.3g  hf %4.2f  ring %6.3g / %6.3g",
                name,
                sel.numel(),
                med,
                p95,
                diverged,
                float(std[mask].nanmedian()),
                float(thrash[mask].nanmedian()),
                float(ring[mask].nanmedian()),
                float(
                    torch.nan_to_num(ring[mask], nan=math.inf).quantile(
                        VAL_PERCENTILE
                    )
                ),
            )

        return gate

    @property
    def curriculum_stage(self) -> int:
        """The gated curriculum's current stage (0 when ungated)."""

        return self._stage if self.stability_gated_curriculum else 0

    def _held_out_stable(self) -> bool:
        """
        Whether the epoch's final controller is stable at holds on held-out
        seeds within the current seed radius: the median radius under
        'stability_radius' and every one under 1. The training mean averages
        over weights still moving within the epoch, so it lags the result.
        """

        loader = self.val_loader
        if not isinstance(loader, RolloutWindowLoader) or not isinstance(
            self.policy, NNPolicy
        ):
            return False
        pool = loader.spread_warmups(GATE_POOL)
        with torch.no_grad():
            pos, _ = self.stability_plant.seed_state(pool)
            offset = pos.abs().amax(dim=1)
            inside = (offset <= self._seed_radius).nonzero().flatten()
            if inside.numel() == 0:
                inside = offset.argsort()
            pick = inside[
                torch.linspace(0, inside.numel() - 1, GATE_SEEDS)
                .round()
                .long()
                .unique()
                .to(inside.device)
            ]
            magnitudes, offsets = closed_loop_analysis(
                self.stability_plant, self.policy, pool[pick], modes=1
            )
            radii = magnitudes[:, 0]
            predicted = float(offsets.abs().amax(dim=-1).median())
        median = float(radii.median())
        largest = float(radii.max())
        hold = ""
        error = activity = None
        if self.gate_hold_error is not None:
            error, activity = self._held_out_hold(pool[pick])
            hold = (
                f", hold error median {error:.4g} (bound "
                f"{self.gate_hold_error:g}), command std {activity:.4g}"
                + (
                    f" (bound {self.gate_command_std:g})"
                    if self.gate_command_std is not None
                    else ""
                )
            )
        peak = None
        if self.gate_peak_sensitivity_db is not None:
            with torch.no_grad():
                peak = float(self._peaks_db(pool[pick]).max())
            hold += (
                f", peak sensitivity on the measured plant {peak:.1f} dB "
                f"(bound {self.gate_peak_sensitivity_db:g})"
            )
        stable = self._gate_passes(median, largest, error, activity, peak)
        logger.info(
            "Held-out loop at holds: radius median %.6f, max %.6f over %d "
            "seeds, predicted offset median %.4g%s (%s)",
            median,
            largest,
            radii.numel(),
            predicted,
            hold,
            "stable" if stable else "not yet stable",
        )

        return stable

    def _gate_passes(
        self,
        median: float,
        largest: float,
        error: float | None,
        activity: float | None,
        peak: float | None = None,
    ) -> bool:
        if not (median < self.gate_radius and largest < 1.0):
            return False
        if self.gate_peak_sensitivity_db is not None and not (
            peak is not None and peak <= self.gate_peak_sensitivity_db
        ):
            return False
        if self.gate_hold_error is not None and not (
            error is not None and error < self.gate_hold_error
        ):
            return False

        return self.gate_command_std is None or (
            activity is not None and activity < self.gate_command_std
        )

    def _moving_peaks_db(
        self, end_speed: torch.Tensor, tracked: torch.Tensor
    ) -> torch.Tensor | None:
        """
        Peak sensitivity (dB) [K] of the controller closed on the measured
        FRF, linearised at the last step of up to 'robust_moving_rows'
        'tracked' [B] rows (a diverged row's state would make it NaN) whose
        reference still moves at the end ('end_speed' [B, A], position unit
        per tick), or None when there are none.
        """

        policy = self.policy
        if not self.robust_moving_rows or not isinstance(policy, NNPolicy):
            return None
        inputs = policy.last_inputs
        if inputs is None:
            return None
        speed = end_speed.norm(dim=-1)
        rows = ((speed > ROBUST_MOVING_MIN_SPEED) & tracked).nonzero().flatten()
        rows = rows[: self.robust_moving_rows]
        if not rows.numel():
            return None
        freqs, frf = cast(tuple[torch.Tensor, torch.Tensor], self._robust_frf)
        position, velocity, reference, ref_v, taps, command = inputs
        peaks = []

        for r in rows.tolist():
            pick = slice(r, r + 1)
            response = controller_response(
                policy,
                cast(torch.Tensor, position)[pick],
                cast(torch.Tensor, command)[pick],
                freqs,
                cast(float, self.servo_rate_hz),
                velocity=cast(torch.Tensor, velocity)[pick],
                reference=cast(torch.Tensor, reference)[pick],
                reference_velocity=cast(torch.Tensor, ref_v)[pick],
                taps=None if taps is None else taps[pick],
            )
            peaks.append(sensitivity_peak_db(response, frf))

        return torch.stack(peaks)

    def _peaks_db(self, warmup: torch.Tensor) -> torch.Tensor:
        """
        Peak sensitivity (dB) [B] of the controller closed on the measured
        FRF, linearised at the hold each seed window ends on.
        """

        freqs, frf = cast(tuple[torch.Tensor, torch.Tensor], self._robust_frf)
        policy = cast(NNPolicy, self.policy)
        window = stationary_window(self.stability_plant, warmup)
        position, _ = self.stability_plant.observe(window)
        command = self.stability_plant.seed_command(window)
        peaks = []

        for b in range(warmup.shape[0]):
            response = controller_response(
                policy,
                position[b : b + 1],
                command[b : b + 1],
                freqs,
                cast(float, self.servo_rate_hz),
            )
            peaks.append(sensitivity_peak_db(response, frf))

        return torch.stack(peaks)

    def _held_out_hold(self, warmup: torch.Tensor) -> tuple[float, float]:
        """
        Median tail error and command std of a noise-free hold from each
        seed over the current stage's horizon (what training has taught it
        to hold for), on the stability plant, with the net on its fixed
        ranges.
        """

        steps = self._cur_h
        tail = max(1, int(round(GATE_HOLD_TAIL * steps)))
        with torch.no_grad():
            origin, _ = self.stability_plant.seed_state(warmup)
            reference = origin[:, None, :].expand(-1, steps, -1).contiguous()
            training = self.model.training
            self.model.eval()
            try:
                pos, dac = self.stability_plant.closed_loop_rollout(
                    warmup, reference, self.policy, steps
                )
            finally:
                self.model.train(training)
            err = (pos - reference)[:, -tail:].pow(2).mean(dim=1).sqrt()
            std = dac[:, -tail:].std(dim=1)

        return float(err.amax(dim=-1).median()), float(
            std.amax(dim=-1).median()
        )

    def _apply_seed_curriculum(self, epoch: int) -> None:
        loader = self.train_loader
        if self.seed_curriculum is None or not isinstance(
            loader, RolloutWindowLoader
        ):
            return

        if self._seed_offsets is None:
            frames = loader.last_frames()[:, :, None]
            pos, _ = self.plant.seed_state(frames)
            self._seed_offsets = pos.abs().amax(dim=1)
        start, epochs = self.seed_curriculum
        widest = float(self._seed_offsets.max())
        frac = min(1.0, epoch / max(epochs, 1))
        radius = start * (max(widest, start) / start) ** frac
        self._seed_radius = radius
        if radius >= widest:
            loader.restrict(None)
        else:
            loader.restrict(self._seed_offsets <= radius)
        logger.info(
            "Seed curriculum: %d of %d training seeds within %.0f of rest",
            len(loader.dataset),
            len(self._seed_offsets),
            radius,
        )

    def calibrate_activations(self) -> None:
        """
        Observe one training batch so the controller's fixed activation
        scales exist before the first validation of a warm start.
        """

        was_training = self.model.training
        self.model.train()

        with torch.no_grad():
            self._forward_loss(next(iter(self.train_loader)))
        self.model.train(was_training)

    def _save_checkpoint(self):
        if self.controller_config is None:
            raise ValueError(
                "Cannot save a controller checkpoint without a config"
            )

        save_controller_checkpoint(
            self.save_path,
            self.model,
            self.controller_config,
            self._resource_report,
        )
        self._check_saved()

    def _check_saved(self) -> None:
        """
        Hold validation seeds with the in-memory controller and with the
        one just saved, logging both, so a checkpoint that does not behave
        as validated shows at once.
        """

        if not isinstance(self.val_loader, RolloutWindowLoader):
            return

        warmup = self.val_loader.spread_warmups(CHECK_ROWS).to(self.device)
        origin, _ = self.plant.seed_state(warmup)
        hold = origin[:, None, :].expand(-1, CHECK_STEPS, -1).contiguous()
        saved = Controller.from_checkpoint(self.save_path, self.device)
        was_training = self.model.training
        self.model.eval()
        tails = []

        for policy in (self.policy, saved.policy):
            with torch.no_grad():
                pos, _ = self.plant.closed_loop_rollout(
                    warmup,
                    hold,
                    policy,
                    CHECK_STEPS,
                    sensor=self.sensor,
                    actuator=self.actuator,
                )
            tail = max(1, int(round(VAL_TAIL * CHECK_STEPS)))
            err = (pos[:, -tail:] - hold[:, -tail:]).pow(2).mean(1).sqrt()
            tails.append(float(err.amax(dim=-1).median()))
        self.model.train(was_training)
        logger.info(
            "Checkpoint check, hold tail error median: in memory %.3g nm, "
            "saved %.3g nm",
            *tails,
        )
