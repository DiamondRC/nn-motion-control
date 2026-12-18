"""
Orchestrate a controller training run: frozen plant plus
policy-gradient trainer.

Loads the referenced plant checkpoint (frozen), sources warmup
windows from the plant's dataset, builds the quantised controller and
its policy, trains it closed-loop against a generated reference, and
logs the FPGA resource cost of the result.
"""

from __future__ import annotations

import glob
import logging
import math
import os
import time
from datetime import datetime
from pathlib import Path
from typing import cast

import h5py
import numpy as np
import torch

from nn_motion_control.control.closed_loop import step_reference
from nn_motion_control.control.config import (
    ControllerConfig,
    build_actuator,
    build_controller_net,
    build_policy,
    build_sensor,
)
from nn_motion_control.control.disturbance import (
    CommandDisturbance,
    DisturbanceSpectrum,
    NoisySensor,
)
from nn_motion_control.control.pid import PidGains
from nn_motion_control.control.resource import score_controller
from nn_motion_control.control.trajectories import (
    build_family,
    morph_family,
    sample_mixed_reference,
    sequence_reference,
    spiral_family,
)
from nn_motion_control.control.workspace import (
    DEFAULT_MARGIN,
    HOLD_FRACTION,
    MeasuredStage,
    StageModel,
    WorkspaceLimits,
    WorkspaceReference,
)
from nn_motion_control.core.checkpoints import load_checkpoint_bundle
from nn_motion_control.core.config import RunConfiguration
from nn_motion_control.core.precision import strict_float32
from nn_motion_control.core.seeding import seed_everything
from nn_motion_control.data.device_loader import RolloutWindowLoader
from nn_motion_control.plant.modal import (
    LoopTiming,
    ModalStage,
    load_modal_plant,
    loop_frf,
)
from nn_motion_control.plant.plant import (
    Plant,
    RolloutLayout,
    rollout_splits_from_config,
)
from nn_motion_control.training.control import ControlTrainer
from nn_motion_control.training.hold_selection import HoldScorer, hold_seeds
from nn_motion_control.training.logging_setup import ModelLogger
from nn_motion_control.training.preflight import (
    FAIL,
    Check,
    PreflightError,
    run_preflight,
)
from nn_motion_control.training.trainer import config_overrides

logger = logging.getLogger(__name__)

CONTROL_DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}

PREFLIGHT_MODES = ("enforce", "warn", "off")

# Rollout horizon (steps) used when the config omits 'horizon'.
DEFAULT_HORIZON = 32
# Hold selection's defaults: seeds per side of rest, hold length (s), the
# distance from rest (position unit) that counts as far, and the noise seed.
HOLD_SELECTION_ROWS = 32
HOLD_SELECTION_SECONDS = 1.0
HOLD_SELECTION_RADIUS = 20_000.0
HOLD_SELECTION_SEED = 7026
# Largest condition number of the hold fit's design, columns scaled to unit
# spread, before the seeds are judged unable to determine the gain.
MAX_HOLD_FIT_CONDITION = 1e4


def make_reference_gen(
    spec: dict, device: str, limits: WorkspaceLimits | None = None
):
    """
    Build a PVT reference generator: (origin, horizon,
    generator=None) -> (pos, vel).

    Both are [B, H, A]; velocity is the demand's analytic derivative.
    'generator' (used only by the 'mixed' kind) seeds a reproducible
    draw for validation; the deterministic single-trajectory kinds
    ignore it.
    """

    kind = spec.get("kind", "step")
    if kind == "workspace":
        if limits is None:
            raise ValueError("A workspace reference needs the workspace limits")

        return WorkspaceReference(spec, limits)
    if kind == "step":
        amplitude = spec.get("amplitude", 0.0)
        step_at = int(spec.get("step_at", 0))
        amp: float | torch.Tensor
        if isinstance(amplitude, (list, tuple)):
            amp = torch.tensor(amplitude, dtype=torch.float32, device=device)
        else:
            amp = float(amplitude)

        def step_gen(origin, horizon, generator=None):
            pos = step_reference(origin, amp, horizon, step_at)
            return pos, torch.zeros_like(pos)

        return step_gen
    if kind == "spiral":
        radius = float(spec["radius"])
        angular = float(spec.get("angular_step", 0.1))
        z_rate = float(spec.get("z_rate", 0.0))
        xy = tuple(int(v) for v in spec.get("xy", (0, 1)))
        tilt = spec.get("tilt")
        radius_end = spec.get("radius_end")

        def spiral_gen(origin, horizon, generator=None):
            b = origin.shape[0]
            dev, dt = origin.device, origin.dtype
            k = torch.arange(horizon, device=dev, dtype=dt)

            def col(value):
                return torch.full((b,), value, device=dev, dtype=dt)

            tilt_x = tilt_y = None
            if tilt is not None:
                if isinstance(tilt, (tuple, list)):
                    t_min, t_max = float(tilt[0]), float(tilt[1])
                else:
                    t_min, t_max = 0.0, float(tilt)
                theta = t_min + (t_max - t_min) * torch.rand(
                    1, generator=generator, device=dev, dtype=dt
                )
                azimuth = (2.0 * math.pi) * torch.rand(
                    1, generator=generator, device=dev, dtype=dt
                )
                tilt_x = (theta * torch.sin(azimuth)).expand(b)
                tilt_y = (theta * torch.cos(azimuth)).expand(b)

            r_end = None if radius_end is None else col(float(radius_end))

            return spiral_family(
                origin,
                k,
                col(radius),
                col(angular),
                col(z_rate),
                xy,
                tilt_x=tilt_x,
                tilt_y=tilt_y,
                radius_end=r_end,
            )

        return spiral_gen
    if kind == "mixed":

        def mixed_gen(origin, horizon, generator=None):
            return sample_mixed_reference(origin, horizon, spec, generator)

        return mixed_gen
    if kind in ("line", "helix", "smooth"):

        def single_gen(origin, horizon, generator=None):
            k = torch.arange(horizon, device=origin.device, dtype=origin.dtype)
            return build_family(kind, origin, k, spec, generator)

        return single_gen
    if kind == "morph":
        from_name = str(spec.get("from", "spiral"))
        to_name = str(spec.get("to", "line"))

        def morph_gen(origin, horizon, generator=None):
            return morph_family(
                origin, horizon, from_name, to_name, spec, generator
            )

        return morph_gen
    if kind == "sequence":
        segments = [
            str(s) for s in spec.get("segments", ("spiral", "line", "step"))
        ]
        durations = spec.get("durations")

        def sequence_gen(origin, horizon, generator=None):
            return sequence_reference(
                origin, horizon, segments, spec, generator, durations
            )

        return sequence_gen
    raise ValueError(f"Unknown reference kind: {kind!r}")


# Trajectory shapes the track command can select with --shape; 'config'
# means keep the controller config's own reference block unchanged.
TRACK_SHAPES = (
    "config",
    "spiral",
    "helix",
    "line",
    "step",
    "smooth",
    "mixed",
    "morph",
    "sequence",
)

# Spiral/step/helix shapes for visualisation.
_SPIRAL_VIZ_RADIUS = 1000.0
_SPIRAL_VIZ_RADIUS_END = 0.0
_SPIRAL_VIZ_ANGULAR = 0.05
_SPIRAL_VIZ_TILT = (math.pi / 6, math.pi / 3)
_STEP_VIZ_AMPLITUDE = 800.0
_STEP_VIZ_AT = 8
_HELIX_VIZ_RADIUS = 1000.0
_HELIX_VIZ_ANGULAR = 0.03
_HELIX_VIZ_Z_RATE = 20.0


def shape_spec(shape: str) -> dict:
    """
    Reference spec for a named track shape.

    step and helix are deterministic (seed-independent); the spiral tilts
    to a seed-dependent orientation, and the remaining shapes draw
    randomised params, so all of those vary with the seed.
    """

    presets: dict[str, dict] = {
        "spiral": {
            "kind": "spiral",
            "radius": _SPIRAL_VIZ_RADIUS,
            "radius_end": _SPIRAL_VIZ_RADIUS_END,
            "angular_step": _SPIRAL_VIZ_ANGULAR,
            "tilt": _SPIRAL_VIZ_TILT,
        },
        "step": {
            "kind": "step",
            "amplitude": _STEP_VIZ_AMPLITUDE,
            "step_at": _STEP_VIZ_AT,
        },
        "helix": {
            "kind": "spiral",
            "radius": _HELIX_VIZ_RADIUS,
            "angular_step": _HELIX_VIZ_ANGULAR,
            "z_rate": _HELIX_VIZ_Z_RATE,
        },
        "line": {"kind": "line"},
        "smooth": {"kind": "smooth"},
        "mixed": {"kind": "mixed"},
        "morph": {"kind": "morph", "from": "spiral", "to": "line"},
        "sequence": {
            "kind": "sequence",
            "segments": ["spiral", "line", "step"],
        },
    }
    if shape not in presets:
        raise ValueError(f"Unknown track shape: {shape!r}")

    return presets[shape]


def warm_start(
    net: torch.nn.Module, config: ControllerConfig, path: str
) -> None:
    """
    Load a saved controller's weights into 'net' after checking it was the
    same controller for the same plant: architecture, layers, error scale,
    integrator taps and safe range. Quantisation widths and the error clip
    may change, since the weights are a valid start either way, and a
    change is logged. The config may add input features: their first-layer
    weights start at zero, so the net behaves as the saved one until
    training moves them. The feature normalisation travels with the
    weights, so the warm-started net keeps the scales it was trained with.
    The config may likewise add the true integral tap to a controller saved
    without one. With 'hold_feedforward' it may also drop the absolute
    inputs in DROPPABLE_FEATURES, the net then behaving as the saved one
    with them at rest, and replace 'command' with 'command_residual', which
    takes its weights: a net that holds by repeating its last command does
    the same about the hold.
    """

    bundle = load_checkpoint_bundle(path, "cpu", weights_only=False)
    expected = {
        "artifact_type": "controller",
        "architecture": config.architecture,
        "hidden": list(config.hidden),
        "error_scale": config.error_scale,
        "integral_lambdas": list(config.integral_lambdas),
        "safe_range": config.safe_range.cpu().tolist(),
        "plant_checkpoint": config.plant_checkpoint,
    }
    found = {k: bundle.get(k) for k in expected}
    if isinstance(found["safe_range"], torch.Tensor):
        found["safe_range"] = found["safe_range"].tolist()
    old_features = [str(f) for f in bundle.get("features", [])]
    renamed = _renamed_features(old_features, list(config.features))
    carried = [renamed.get(f, f) for f in old_features]
    added = [f for f in config.features if f not in carried]
    dropped = [
        f for f in old_features if renamed.get(f, f) not in config.features
    ]
    old_gain = bundle.get("integral_gain")
    adds_integral = old_gain is None and config.integral_gain is not None
    old_history = bundle.get("history") or {"taps": 0, "stride": 1}
    old_taps = int(old_history["taps"])
    new_taps = int(getattr(config, "history_taps", 0))
    new_stride = int(getattr(config, "history_stride", 1))
    if old_taps and (
        old_taps != new_taps or int(old_history["stride"]) != new_stride
    ):
        raise ValueError(
            f"Cannot warm-start from {path}: its history {old_history} "
            f"differs from the config's ({new_taps} taps, stride "
            f"{new_stride})"
        )
    adds_history = new_taps > old_taps
    hold = bool(getattr(config, "hold_feedforward", False))
    if bundle.get("hold_feedforward", False) and not hold:
        raise ValueError(
            f"Cannot warm-start from {path}: it has a hold feedforward the "
            "config does not ask for"
        )
    if dropped and (not hold or set(dropped) - set(DROPPABLE_FEATURES)):
        raise ValueError(
            f"Cannot warm-start from {path}: it would drop {dropped}, only "
            f"{list(DROPPABLE_FEATURES)} may go, and only with "
            "hold_feedforward"
        )
    if (
        found != expected
        or [f for f in config.features if f in carried]
        != [f for f in carried if f in config.features]
        or (old_gain is not None and old_gain != config.integral_gain)
    ):
        raise ValueError(
            f"Cannot warm-start from {path}: it is {found} with features "
            f"{old_features} and integral gain {old_gain}, the config asks "
            f"for {expected} with features {list(config.features)} and "
            f"integral gain {config.integral_gain}"
        )
    retrained = {
        "quant": (
            bundle.get("quant"),
            [
                {"weight_bits": q.weight_bits, "act_bits": q.act_bits}
                for q in config.quant
            ],
        ),
        "error_clip": (bundle.get("error_clip"), config.error_clip),
    }

    for key, (old, new) in retrained.items():
        if old != new:
            logger.info("Warm start changes %s from %s to %s", key, old, new)
    state = bundle["model_state_dict"]
    if "hold_gain" in state:
        logger.info(
            "Warm start keeps the saved hold gain %s over the fitted one",
            np.array2string(state["hold_gain"].cpu().numpy(), precision=6),
        )
    if added or dropped or renamed or adds_integral or adds_history:
        state = _widen_inputs(
            state,
            net.state_dict(),
            _input_slots(carried, config, old_gain is not None, old_taps),
            _input_slots(
                list(config.features),
                config,
                config.integral_gain is not None,
                new_taps,
            ),
        )
        logger.info(
            "Warm start adds input features %s%s%s at zero weight, drops %s "
            "and carries %s",
            added,
            " and the integral tap" if adds_integral else "",
            f" and {new_taps} history taps" if adds_history else "",
            dropped,
            renamed,
        )
    net.load_state_dict(state)
    logger.info("Warm-started the controller from %s", path)


def measured_frf(
    path: str, axes: tuple[str, ...], servo_rate_hz: float, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    The dataset's measured FRF lines below the servo Nyquist frequency [F]
    (Hz) and H [F, A, A] (position per command, output by driven axis).
    """

    with h5py.File(path, "r") as f:
        freqs = np.asarray(cast(h5py.Dataset, f[f"frf/{axes[0]}/freqs"])[()])
        h = np.stack(
            [
                np.asarray(cast(h5py.Dataset, f[f"frf/{a}/H"])[()]).T
                for a in axes
            ],
            axis=2,
        )
    keep = freqs < servo_rate_hz / 2

    return (
        torch.tensor(freqs[keep], dtype=torch.float32, device=device),
        torch.tensor(h[keep], dtype=torch.complex64, device=device),
    )


# Absolute inputs a warm start may drop once the hold feedforward carries
# the position-dependent command.
DROPPABLE_FEATURES = ("position", "reference")


def _renamed_features(old: list[str], new: list[str]) -> dict[str, str]:
    # The old command input carried onto the residual one.
    if "command" in old and "command_residual" in new and "command" not in new:
        return {"command": "command_residual"}

    return {}


def fit_hold_gain(plant: Plant, frames: torch.Tensor) -> torch.Tensor:
    """
    The hold feedforward [A, A], command per position unit, from the seed
    frames [N, F] the stage was holding still at: a least-squares fit of
    each held command to its position. The fit has an offset, dropped from
    the gain so a zero reference stays a zero command, and logged with the
    fit residual.
    """

    position, _ = plant.seed_state(frames[:, :, None])
    command = plant.seed_command(frames[:, :, None])
    design = torch.cat([position, torch.ones_like(position[:, :1])], dim=1)
    design, command = design.cpu().double(), command.cpu().double()
    spread = design[:, :-1].std(dim=0)
    scaled = design / torch.cat([spread, torch.ones(1, dtype=design.dtype)])
    condition = float(torch.linalg.cond(scaled))
    if not condition < MAX_HOLD_FIT_CONDITION:
        raise ValueError(
            f"The hold fit is degenerate (condition {condition:.3g}), the "
            f"seeds' position spread is {spread.tolist()}"
        )
    solution = torch.linalg.lstsq(design, command).solution  # [A + 1, A]
    residual = (design @ solution - command).pow(2).mean(dim=0).sqrt()
    gain = solution[:-1].T
    logger.info(
        "Hold feedforward from %d seeds (position spread %s, condition "
        "%.3g): gain %s per position unit, dropped offset %s, fit residual "
        "RMS %s (command units)",
        len(frames),
        np.array2string(spread.numpy(), precision=0),
        condition,
        np.array2string(gain.numpy(), precision=6),
        np.array2string(solution[-1].numpy(), precision=2),
        np.array2string(residual.numpy(), precision=2),
    )

    return gain.float()


def history_stats(
    plant: Plant,
    config: ControllerConfig,
    feat_mean: torch.Tensor,
    feat_std: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    The normalisation [A, F] with the history inputs appended: zero mean,
    the reading differences scaled by the per-tick velocity spread times
    their lag, the command differences by the command's spread.
    """

    (_, vel_s), (_, cmd_s) = (
        plant.feature_stats([name]) for name in ("velocity", "command_residual")
    )
    lags = torch.arange(1, config.history_taps + 1, device=vel_s.device)
    lags = (lags * config.history_stride).to(vel_s.dtype)
    reads = vel_s * lags[None, :]
    commands = cmd_s.expand(-1, config.history_taps)
    zeros = torch.zeros_like(reads)
    means = torch.cat([feat_mean, zeros, zeros], dim=1)
    stds = torch.cat([feat_std, reads, commands], dim=1)

    return means, stds


def _input_slots(
    features: list[str],
    config: ControllerConfig,
    integral: bool,
    history_taps: int = 0,
) -> list[str]:
    # Axis-major input layout: per axis its features, the EMA taps, the
    # integral, then the reading history and the command history.
    taps = [f"tap{i}" for i in range(len(config.integral_lambdas))]
    if integral:
        taps.append("integral")
    taps += [f"read{j}" for j in range(1, history_taps + 1)]
    taps += [f"command{j}" for j in range(1, history_taps + 1)]

    return [
        f"{axis}:{name}" for axis in config.axes for name in features + taps
    ]


def _widen_inputs(
    old: dict, fresh: dict, old_slots: list[str], new_slots: list[str]
) -> dict:
    """
    The saved state laid onto a new input layout: each saved input column
    moves to its slot, new slots take zero weight and the fresh net's
    normalisation. A saved column with no slot is dropped at a raw input of
    zero, its normalised offset folded into the first bias.
    """

    out = dict(old)
    dev = fresh["linears.0.weight"].device
    where = {slot: i for i, slot in enumerate(old_slots)}
    index = torch.tensor([where.get(s, -1) for s in new_slots], device=dev)
    known = index >= 0
    weight = torch.zeros_like(fresh["linears.0.weight"])
    weight[:, known] = old["linears.0.weight"].to(dev)[:, index[known]]
    out["linears.0.weight"] = weight
    kept = set(index[known].tolist())
    gone = [i for i in range(len(old_slots)) if i not in kept]
    if gone:
        cols = torch.tensor(gone, device=dev)
        w = old["linears.0.weight"].to(dev)[:, cols]
        at_zero = (
            -old["feat_mean"].to(dev)[cols] / old["feat_std"].to(dev)[cols]
        )
        out["linears.0.bias"] = old["linears.0.bias"].to(dev) + w @ at_zero

    for key in ("feat_mean", "feat_std"):
        merged = fresh[key].clone()
        merged[known] = old[key].to(dev)[index[known]]
        out[key] = merged

    return out


def reference_limits(
    config: ControllerConfig, plant_config: RunConfiguration, spec: dict
) -> WorkspaceLimits | None:
    """
    The travel box and command range a workspace reference may use, None
    for the other kinds.

    The box is the system's measured end-stops brought in by the spec's
    'margin' (position unit), cut to where the static holding command stays
    within HOLD_FRACTION of the DAC safe range (it binds before the stops on
    the PandA stage). The command range is the safe range, and the stage
    model is fitted to the plant dataset's FRF.
    """

    if spec.get("kind") != "workspace":
        return None
    limits = config.system.channel("position").limits
    if limits is None:
        raise ValueError("A workspace reference needs position limits")
    stops = torch.tensor(
        [limits[axis] for axis in config.axes], dtype=torch.float32
    )
    margin = float(spec.get("margin", DEFAULT_MARGIN))
    safe = config.safe_range
    stage = StageModel.from_dataset(
        plant_config.datafile_dir, tuple(config.axes)
    )
    holdable = HOLD_FRACTION * stage.gain[:, None] * safe

    return WorkspaceLimits(
        torch.maximum(stops[:, 0] + margin, holdable[:, 0]),
        torch.minimum(stops[:, 1] - margin, holdable[:, 1]),
        safe[:, 0],
        safe[:, 1],
        stage,
        config.servo_rate_hz,
    )


def control_dtype(train: dict) -> torch.dtype:
    name = str(train.get("training_dtype", "bfloat16"))
    if name not in CONTROL_DTYPES:
        raise ValueError(
            f"Controller training_dtype must be one of {list(CONTROL_DTYPES)}"
            f", got {name!r}"
        )

    return CONTROL_DTYPES[name]


class ControlRun:
    """
    Train a controller by policy gradient through a frozen plant, then
    report cost.
    """

    def __init__(self, controller_cfg_path: str, run_training: bool = True):
        """
        Build the run, pass preflight, then train unless 'run_training' is
        False (a preflight-only run). The config's training 'preflight' is
        "enforce" (default: a failed check stops the run), "warn" or "off".
        """

        self.config = ControllerConfig(controller_cfg_path)
        self._setup_logging()
        self._set_seed()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        plant = self._load_plant()
        full_plant = plant
        # The stability penalty linearises the loop on the plant's linear
        # path when it has one: cheap, and exactly a linear loop.
        stability_plant = (
            plant.linear_only()
            if getattr(plant.model, "linear_skip", None) is not None
            else plant
        )
        if self.config.training.get("linear_plant", False):
            # Train on the identified linear stage alone: rollouts are
            # cheap and their gradients do not compound chaotically.
            plant = stability_plant
        loaders = self._build_loaders()
        # Normalise the controller's raw physical inputs with the
        # plant's fitted stats.
        feat_mean, feat_std = plant.feature_stats(
            self.config.features,
            n_integral=self.config.n_taps,
            n_state=self.config.n_state,
            error_scale=self.config.error_scale,
        )
        if self.config.integral_limit is not None:
            # The integral spans +-its limit, not the error's scale: at the
            # error scale a wound-up sum would be hundreds of sigma and
            # swamp the first layer.
            column = len(self.config.features) + self.config.n_taps - 1
            feat_std = feat_std.clone()
            feat_std[:, column] = self.config.integral_limit
        if self.config.history_taps:
            feat_mean, feat_std = history_stats(
                plant, self.config, feat_mean, feat_std
            )
        hold_gain = None
        if self.config.hold_feedforward:
            if not isinstance(loaders.trn_loader, RolloutWindowLoader):
                raise ValueError("Hold_feedforward needs rollout seeds")
            hold_gain = fit_hold_gain(plant, loaders.trn_loader.last_frames())
        net = build_controller_net(
            self.config, feat_mean, feat_std, hold_gain
        ).to(self.device)
        if self.config.init_checkpoint:
            warm_start(net, self.config, self.config.init_checkpoint)
        policy = build_policy(self.config, net)
        sensor = build_sensor(self.config)
        actuator = build_actuator(self.config)
        train = self.config.training
        # Training rollouts may run under the stage's measured noise, so a
        # lightly damped mode the noise excites (the y mode at 61 Hz) shows
        # in the loss. Validation stays noise-free and comparable.
        train_sensor, train_actuator = sensor, actuator
        if train.get("noise_capture"):
            spectrum = DisturbanceSpectrum.from_capture(
                self.config.resolve_path(str(train["noise_capture"])),
                MeasuredStage.from_dataset(
                    self.plant_config.datafile_dir, tuple(self.config.axes)
                ),
                self.config.servo_rate_hz,
                len(self.config.axes),
            )
            train_actuator = CommandDisturbance(spectrum, inner=actuator)
            train_sensor = NoisySensor(spectrum.sensor_std, inner=sensor)
            logger.info(
                "Training rollouts run under the measured noise of %s",
                train["noise_capture"],
            )

        dtype = control_dtype(train)
        if dtype == torch.float32:
            strict_float32()
        horizon = int(train.get("horizon", DEFAULT_HORIZON))
        reference_gen = make_reference_gen(
            train.get("reference", {}), self.device, self.limits
        )
        # Loss and curriculum knobs the config may override
        overrides = config_overrides(
            train,
            {
                "curriculum_start": int,
                "curriculum_ramp": int,
                "val_horizon": int,
                "tracking_weight": float,
                "effort_weight": float,
                "rate_weight": float,
                "velocity_weight": float,
                "huber_delta": float,
                "tracking_scale": float,
                "axis_weights": list,
                "growth_weight": float,
                "growth_perturb": float,
                "growth_fraction": float,
                "growth_tail": float,
                "growth_min_horizon": int,
                "row_error_cap": float,
                "row_grad_bound": float,
                "stability_weight": float,
                "stability_rows": int,
                "stability_every": int,
                "stability_radius": float,
                "stability_relative": bool,
                "stability_gated_curriculum": bool,
                "stability_modes": int,
                "curriculum_start_stage": int,
                "gate_hold_error": float,
                "equilibrium_weight": float,
                "late_hold_fraction": float,
                "late_hold_steps": int,
                "hf_weight": float,
                "hf_relative": bool,
                "hf_holds_only": bool,
                "hf_moving_weight": float,
                "ring_weight": float,
                "ring_bands_hz": list,
                "ring_hold_weight": float,
                "ring_hold_bands_hz": list,
                "hf_cutoff_hz": float,
                "gate_command_std": float,
                "gate_family_factor": float,
                "gate_family_floor": float,
                "rollback_factor": float,
                "rollback_lr_factor": float,
                "robust_weight": float,
                "robust_peak_db": float,
                "robust_rows": int,
                "robust_moving_rows": int,
                "robust_moving_weight": float,
                "robust_relative": bool,
                "gate_peak_sensitivity_db": float,
                "gate_radius": float,
                "lr_warmup_steps": int,
            },
        )

        # Growth projection horizon is given in seconds, the trainer counts
        # steps.
        project_s = float(train.get("growth_project_s", 0.0))
        seeds = train.get("seed_curriculum")
        trainer = ControlTrainer(
            plant,
            net,
            policy,
            self.config,
            reference_gen,
            max_horizon=horizon,
            growth_project_steps=int(
                round(project_s * self.config.servo_rate_hz)
            ),
            sensor=sensor,
            actuator=actuator,
            train_sensor=train_sensor,
            train_actuator=train_actuator,
            stability_plant=stability_plant,
            hold_scorer=self._hold_scorer(full_plant, loaders.val_loader),
            robust_frf=(
                self._robust_frf()
                if float(train.get("robust_weight", 0.0)) > 0
                or train.get("gate_peak_sensitivity_db") is not None
                else None
            ),
            seed_curriculum=(
                None
                if seeds is None
                else (float(seeds["start"]), int(seeds["epochs"]))
            ),
            **overrides,
            train_loader=loaders.trn_loader,
            val_loader=loaders.val_loader,
            device=self.device,
            scaler_class=self.plant_config.grad_scaler,
            optimizer_class=getattr(torch.optim, self.config.optimiser),
            criterion_class=torch.nn.MSELoss,
            node_info=loaders.node_info,
            max_epochs=self.config.max_epochs,
            learning_rate=self.config.learning_rate,
            min_delta=self.config.min_delta,
            patience=self.config.patience,
            model_name=self.config.model_name,
            save_path=self.config.save_path,
            logging=True,
            accumulation_steps=1,
            # bfloat16 by default. Its 8-bit mantissa resolves the plant's
            # normalised position input only to tens of nm, so nm-level
            # control can ask for float32.
            training_dtype=dtype,
            # A warm start is scored before training so it sets the bar.
            validate_first=self.config.init_checkpoint is not None,
            window_size=self.plant_config.window_size,
            seed=self.config.seed,
        )
        if self.config.init_checkpoint:
            trainer.calibrate_activations()
        self.trainer = trainer
        self.preflight = self._preflight(trainer)
        if not run_training:
            return
        trainer.train()

        report = score_controller(
            net.resource_layers(), self.config.servo_rate_hz
        )

        for reason in report.reasons:
            self.logger.info("Resource: %s", reason)
        self.logger.info(
            (
                "Controller cost: params=%d, BRAM bits=%d, "
                "DSP-cycles=%d, max rate=%.0f Hz"
            ),
            report.params,
            report.bram_bits,
            report.dsp_cycles,
            report.max_servo_rate_hz,
        )
        self.logger.info("Run took %.1fs", time.perf_counter() - self._t0)

    def _preflight(self, trainer: ControlTrainer) -> list[Check]:
        mode = str(self.config.training.get("preflight", "enforce"))
        if mode not in PREFLIGHT_MODES:
            raise ValueError(f"Preflight must be one of {PREFLIGHT_MODES}")
        if mode == "off":
            return []
        manifest = self.config.training.get("pid_baseline")
        pid = (
            PidGains.from_manifest(self.config.resolve_path(manifest))
            if manifest
            else None
        )
        checks = run_preflight(
            trainer,
            self.config,
            self.plant_config.datafile_dir,
            pid,
            self.config.logging_dir,
        )
        failed = [c.name for c in checks if c.status == FAIL]
        if failed and mode == "enforce":
            raise PreflightError(
                f"Preflight failed: {failed}; see preflight.md in "
                f"{self.config.logging_dir}"
            )

        return checks

    def _setup_logging(self):
        self._t0 = time.perf_counter()
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        ModelLogger(self.config.logging_dir, timestamp)
        self.logger = logging.getLogger(os.path.basename(__file__))
        self.logger.info("Starting controller run: %s", self.config.model_name)

    def _set_seed(self):
        seed_everything(self.config.seed)

    def _load_plant(self) -> Plant:
        self.plant_config = RunConfiguration(self.config.plant_config_path)
        plant = Plant.from_checkpoint(
            self.plant_config, self.config.plant_checkpoint, self.device
        )
        if self.config.modal_plant is None:
            return plant
        logger.info(
            "Rolling out on the modal stage %s (the deployed timing)",
            self.config.modal_plant,
        )
        return cast(
            Plant,
            load_modal_plant(
                plant, self.config.modal_plant, phase=self.config.modal_phase
            ),
        )

    def _robust_frf(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        The plant the robustness term closes the controller on: the
        dataset's measured FRF, or with a modal plant its stage with the
        deployed timing (plant.modal.loop_frf) at the same lines, the
        measured one holding the identification's timing, not the loop's.
        """

        freqs, frf = measured_frf(
            self.plant_config.datafile_dir,
            tuple(self.config.axes),
            self.config.servo_rate_hz,
            self.device,
        )
        if self.config.modal_plant is None:
            return freqs, frf
        d = Path(self.config.modal_plant)
        h = loop_frf(
            ModalStage.load(d / "model.npz"),
            LoopTiming.from_toml(d / "timing.toml"),
            freqs.cpu().numpy(),
        )

        return freqs, torch.tensor(h, dtype=frf.dtype, device=frf.device)

    def _hold_scorer(self, plant: Plant, val_loader) -> HoldScorer | None:
        """
        The noisy-hold scorer the config's 'hold_selection' asks for, on the
        full plant (not the linear path training may use), or None.
        """

        spec = self.config.training.get("hold_selection")
        if spec is None:
            return None
        if not isinstance(val_loader, RolloutWindowLoader):
            raise ValueError("Hold selection needs rollout seeds")
        rows = int(spec.get("rows", HOLD_SELECTION_ROWS))
        seconds = float(spec.get("seconds", HOLD_SELECTION_SECONDS))
        warmups = hold_seeds(
            val_loader,
            plant,
            rows,
            float(spec.get("origin_radius", HOLD_SELECTION_RADIUS)),
        )
        spectrum = DisturbanceSpectrum.from_capture(
            self.config.resolve_path(str(spec["noise_capture"])),
            MeasuredStage.from_dataset(
                self.plant_config.datafile_dir, tuple(self.config.axes)
            ),
            self.config.servo_rate_hz,
            len(self.config.axes),
        )

        return HoldScorer(
            plant,
            warmups,
            int(round(seconds * self.config.servo_rate_hz)),
            spectrum,
            int(spec.get("seed", HOLD_SELECTION_SEED)),
        )

    def _build_loaders(self):
        layout = RolloutLayout.from_config(self.plant_config)
        train = self.config.training
        self.limits = reference_limits(
            self.config, self.plant_config, train.get("reference", {})
        )
        quiescence = train.get("seed_quiescence")
        if quiescence is not None and self.limits is not None:
            # Seeds outside the box would leave their references no room.
            box = torch.stack([self.limits.pos_lo, self.limits.pos_hi], 1)
            quiescence = {**quiescence, "bounds": box.tolist()}
        return rollout_splits_from_config(
            self.plant_config,
            layout,
            max_horizon=int(train.get("horizon", DEFAULT_HORIZON)),
            batch_size=self.config.batch_size,
            seed=self.config.seed,
            device=self.device,
            # Adjacent warmup windows overlap heavily; stride the
            # starts so an epoch is a representative subsample rather
            # than every window.
            train_start_stride=int(train.get("start_stride", 1)),
            val_start_stride=int(train.get("val_start_stride", 1)),
            # Seed the controller from quiescent relaxation holds (its
            # operating start), not the plant-ID excitation transients
            # that fill an arbitrary window.
            quiescent_seed=quiescence,
            # Additionally seed from recorded closed-loop captures, the
            # mid-scan operating states the open-loop ID set never visits.
            capture_seed=self._capture_seed(train.get("seed_captures")),
        )

    def _capture_seed(self, spec: dict | None) -> dict | None:
        """
        Resolve a capture-seed spec's glob into concrete capture paths.
        """

        if not spec:
            return None

        pattern = self.config.resolve_path(str(spec["glob"]))
        paths = sorted(glob.glob(pattern, recursive=True))
        if not paths:
            raise ValueError(f"No captures matched: {pattern}")
        limit = int(spec.get("max_files", len(paths)))

        return {**spec, "paths": paths[:limit]}
