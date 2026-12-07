"""
Forward-dynamics plant: wrap a one-step model and roll it forward over a
horizon.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from nn_motion_control.core.checkpoints import load_checkpoint_bundle
from nn_motion_control.core.config import RunConfiguration
from nn_motion_control.data.loaders import AllDataInfo, build_rollout_splits
from nn_motion_control.data.normalize import NormStats
from nn_motion_control.models.builder import build_model
from nn_motion_control.plant.rollout import (
    DecoupledStepper,
    RecurrentStepper,
    RolloutStepper,
    StreamingConvStepper,
    WindowedStepper,
    bound_row_gradient,
)

# A control policy maps the current physical state (position, velocity) and
# the demand (reference position, reference velocity), to a DAC voltage.
# The reference velocity is the PVT feedforward term.
ControlPolicy = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor
]


# Sensor resolution is declared in metres, captures are read in nm.
NM_PER_M = 1e9


@dataclass(frozen=True)
class RolloutLayout:
    """
    Which input columns hold position / velocity / command, derived per axis.
    """

    pos_cols: list[int]  # position columns (one per axis)
    vel_cols: list[int]  # order-1 derived velocity columns
    dac_cols: list[int]  # command columns (exogenous)
    n_features: int

    @classmethod
    def from_config(cls, config: RunConfiguration) -> RolloutLayout:
        system = config.system
        in_names = config.input_channels
        axes = system.axes
        n_in = len(in_names)

        commands = [n for n in in_names if system.channel(n).kind == "command"]
        if len(commands) != 1:
            raise NotImplementedError(
                f"Rollout supports exactly one command channel, "
                f"found {commands}"
            )
        if len(config.target_channels) != 1:
            # TODO - velocity prediction
            raise NotImplementedError(
                "Rollout supports predicting one state channel (position), "
                f"found targets {config.target_channels}"
            )
        pos_name = config.target_channels[0]
        if system.channel(pos_name).kind != "measured":
            raise NotImplementedError(
                f"Predicted channel '{pos_name}' must be a measured state"
            )
        vel_name = next(
            (
                n
                for n in in_names
                if system.channel(n).kind == "derived"
                and system.channel(n).order == 1
                and system.channel(n).source == pos_name
            ),
            None,
        )

        def cols(name: str) -> list[int]:
            j = in_names.index(name)
            return [a * n_in + j for a in range(len(axes))]

        pos_cols = cols(pos_name)
        dac_cols = cols(commands[0])
        vel_cols = cols(vel_name) if vel_name is not None else []

        covered = set(pos_cols) | set(vel_cols) | set(dac_cols)
        if covered != set(range(n_in * len(axes))):
            raise NotImplementedError(
                "Rollout only supports position/order-1-velocity/command "
                f"inputs, config inputs {in_names} have an unsupported channel"
            )

        return cls(pos_cols, vel_cols, dac_cols, n_in * len(axes))


def rollout_splits_from_config(
    config: RunConfiguration,
    layout: RolloutLayout,
    *,
    max_horizon: int,
    batch_size: int,
    device: str,
    training_dtype: torch.dtype = torch.float32,
    seed: int = 42,
    train_start_stride: int = 1,
    val_start_stride: int = 1,
    drop_last: bool = False,
    quiescent_seed: Mapping[str, float] | None = None,
    capture_seed: Mapping[str, Any] | None = None,
    small_signal: Mapping[str, Any] | None = None,
) -> AllDataInfo:
    """
    Build rollout splits, sourcing the dataset and column layout from a run
    config.

    A 'quiescent_seed' speed given per second ('max_speed_per_s') is
    converted to the per-step speed the filter compares, using the
    system's data rate, so one threshold means the same at any rate.
    """

    if capture_seed is not None:
        # The capture reader needs the system's axes, sensor resolution and
        # rate (a dataset older than schema v3 does not record its rate).
        position = config.system.channel(config.target_channels[0])
        grids = set((position.resolution or {}).values())
        if len(grids) != 1:
            raise ValueError(
                f"Capture seeding needs one position resolution, got {grids}"
            )
        capture_seed = {
            "axes": list(config.system.axes),
            "resolution_nm": float(grids.pop()) * NM_PER_M,
            "rate_hz": config.system.data_rate_hz,
            **capture_seed,
        }
    if quiescent_seed is not None and "max_speed_per_s" in quiescent_seed:
        rate = config.system.data_rate_hz
        if not rate:
            raise ValueError(
                "Max_speed_per_s needs the system's data_rate_hz to convert"
            )
        quiescent_seed = {
            **quiescent_seed,
            "max_speed": float(quiescent_seed["max_speed_per_s"]) / rate,
        }

    return build_rollout_splits(
        h5_path=config.datafile_dir,
        allowed_inputs=config.input_params,
        allowed_targets=config.target_params,
        window_size=config.window_size,
        max_horizon=max_horizon,
        pos_cols=layout.pos_cols,
        dac_cols=layout.dac_cols,
        vel_cols=layout.vel_cols,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        training_dtype=training_dtype,
        batch_size=batch_size,
        seed=seed,
        device=device,
        train_start_stride=train_start_stride,
        val_start_stride=val_start_stride,
        drop_last=drop_last,
        quiescent_seed=quiescent_seed,
        capture_seed=capture_seed,
        small_signal=small_signal,
    )


class LinearPath(torch.nn.Module):
    """
    A windowed model's linear path on its own: the plant a linear stage
    would be, with none of the network's nonlinear correction.
    """

    def __init__(self, linear: torch.nn.Linear):
        super().__init__()
        self.linear = linear

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x.flatten(start_dim=1))


class Plant:
    """
    A one-step model plus the bookkeeping to roll it forward over a horizon.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        input_stats: NormStats,
        target_stats: NormStats,
        layout: RolloutLayout,
        device: str = "cpu",
        rollout_kind: str = "windowed",
        predicts_delta: bool = True,
    ):
        self.model = model
        self.layout = layout
        self.device = device
        self.rollout_kind = rollout_kind
        self.predicts_delta = predicts_delta
        self._im = input_stats.mean.to(device=device, dtype=torch.float32)
        self._istd = input_stats.std.to(device=device, dtype=torch.float32)
        self._tm = target_stats.mean.to(device=device, dtype=torch.float32)
        self._tstd = target_stats.std.to(device=device, dtype=torch.float32)
        self._pos = torch.tensor(layout.pos_cols, device=device)
        self._vel = torch.tensor(layout.vel_cols, device=device)
        self._dac = torch.tensor(layout.dac_cols, device=device)

    @property
    def pos_std(self) -> torch.Tensor:
        """
        Per-axis z-score std of the position inputs, for denormalising
        position error.
        """

        return self._istd[self._pos]

    @property
    def pos_mean(self) -> torch.Tensor:
        """
        Per-axis z-score mean of the position inputs, for denormalising
        position error.
        """

        return self._im[self._pos]

    def encode_inputs(
        self, pos: torch.Tensor, vel: torch.Tensor, dac: torch.Tensor
    ) -> torch.Tensor:
        """
        Normalise physical per-axis (position, velocity, command) into a
        model input frame [..., F].
        """

        pos_c, vel_c, dac_c = self._pos, self._vel, self._dac
        out = pos.new_zeros(pos.shape[:-1] + (self.layout.n_features,))
        out[..., pos_c] = (pos - self._im[pos_c]) / self._istd[pos_c]

        if vel_c.numel():
            out[..., vel_c] = (vel - self._im[vel_c]) / self._istd[vel_c]
        out[..., dac_c] = (dac - self._im[dac_c]) / self._istd[dac_c]

        return out

    def normalise_command(self, dac: torch.Tensor) -> torch.Tensor:
        """
        Z-score a physical per-axis command to model units.
        """

        return (dac - self._im[self._dac]) / self._istd[self._dac]

    def seed_state(
        self, warmup: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Each (position, velocity), from a warmup window.

        Reads the window's last frame and denormalises it, so a controller
        can anchor a reference trajectory at the true starting state.
        """

        pos, vel = self._pos, self._vel
        window = warmup.float()
        cur_p = window[:, pos, -1] * self._istd[pos] + self._im[pos]
        if vel.numel():
            cur_v = window[:, vel, -1] * self._istd[vel] + self._im[vel]
        else:
            cur_v = torch.zeros_like(cur_p)

        return cur_p, cur_v

    def seed_command(self, warmup: torch.Tensor) -> torch.Tensor:
        """
        Physical command [B, A] at a warmup window's last frame.
        """

        dac = self._dac
        window = warmup.float()

        return window[:, dac, -1] * self._istd[dac] + self._im[dac]

    def feature_stats(
        self,
        features: Sequence[str],
        n_integral: int = 0,
        n_state: int = 0,
        error_scale: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns the per-feature (mean, std) for controller input
        normalisation.

        'error_scale' (position unit) replaces the workspace position std
        for the tracking error and the integral taps, so nanometre errors
        are not crushed below the fixed-point floor. 'n_state' appends
        identity columns for controller states that arrive already scaled.
        """

        pos_m, pos_s = self._im[self._pos], self._istd[self._pos]
        err_s = (
            pos_s
            if error_scale is None
            else torch.full_like(pos_s, float(error_scale))
        )

        if self._vel.numel():
            vel_m, vel_s = self._im[self._vel], self._istd[self._vel]
        else:
            vel_m, vel_s = torch.zeros_like(pos_m), torch.ones_like(pos_s)

        table = {
            "position": (pos_m, pos_s),
            "velocity": (vel_m, vel_s),
            "reference": (pos_m, pos_s),
            "reference_velocity": (vel_m, vel_s),
            "error": (torch.zeros_like(pos_m), err_s),
            "velocity_error": (torch.zeros_like(vel_m), vel_s),
            "command": (self._im[self._dac], self._istd[self._dac]),
            "command_residual": (
                torch.zeros_like(self._im[self._dac]),
                self._istd[self._dac],
            ),
        }
        unknown = [f for f in features if f not in table]

        if unknown:
            raise ValueError(f"Unknown controller features: {unknown}")
        means = torch.stack([table[f][0] for f in features], dim=1)  # [A, F]
        stds = torch.stack([table[f][1] for f in features], dim=1)  # [A, F]

        if n_integral:
            zero = torch.zeros_like(pos_m)[:, None].expand(-1, n_integral)
            span = err_s[:, None].expand(-1, n_integral)
            means = torch.cat([means, zero], dim=1)
            stds = torch.cat([stds, span], dim=1)
        if n_state:
            zero = torch.zeros_like(pos_m)[:, None].expand(-1, n_state)
            means = torch.cat([means, zero], dim=1)
            stds = torch.cat([stds, torch.ones_like(zero)], dim=1)

        return means, stds

    @classmethod
    def from_checkpoint(
        cls, config: RunConfiguration, ckpt_path: str, device: str = "cpu"
    ) -> Plant:
        """
        Build a frozen plant from an artifact config and a schema-v2 checkpoint.
        """

        bundle = load_checkpoint_bundle(ckpt_path, device, expected_schema=2)
        model = build_model(config).to(device)
        model.load_state_dict(bundle["model_state_dict"])
        model.eval()

        def stats(key: str) -> NormStats:
            s = bundle[key]
            mean = s["mean"]
            return NormStats(
                mean=mean, std=s["std"], normalizable=torch.ones_like(mean)
            )

        rollout_kind = (config.rollout or {}).get("rollout_kind", "windowed")

        return cls(
            model,
            stats("input_stats"),
            stats("target_stats"),
            RolloutLayout.from_config(config),
            device,
            rollout_kind=rollout_kind,
            predicts_delta=config.target_form == "delta",
        )

    def linear_only(self) -> Plant:
        """
        This plant with only its model's linear path, sharing its
        normalisation and layout.
        """

        linear = getattr(self.model, "linear_skip", None)
        if not isinstance(linear, torch.nn.Linear):
            raise ValueError("Linear_only needs a plant with a linear_skip")
        clone = copy.copy(self)
        clone.model = LinearPath(linear)

        return clone

    def observe(
        self, window: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        The physical position and velocity [B, A] the window [B, F, W] ends
        on, as a policy sees them.
        """

        pos, vel = self._pos, self._vel
        p = window[:, pos, -1] * self._istd[pos] + self._im[pos]
        if not vel.numel():
            return p, torch.zeros_like(p)

        return p, window[:, vel, -1] * self._istd[vel] + self._im[vel]

    def one_step(
        self, window: torch.Tensor, command: torch.Tensor
    ) -> torch.Tensor:
        """
        Advance a windowed plant one step, as 'closed_loop_rollout' does:
        the next position follows from the window as it stands and the
        command [B, A] decided now rides in the new row. Returns the next
        window [B, F, W].
        """

        cur_p, _ = self.observe(window)
        out = self.model(window).float() * self._tstd + self._tm
        next_p = cur_p + out if self.predicts_delta else out
        pos, vel, dac = self._pos, self._vel, self._dac
        col = window.new_zeros(window.shape[0], self.layout.n_features)
        col[:, pos] = (next_p - self._im[pos]) / self._istd[pos]
        if vel.numel():
            col[:, vel] = (next_p - cur_p - self._im[vel]) / self._istd[vel]
        col[:, dac] = (command - self._im[dac]) / self._istd[dac]

        return torch.cat([window[:, :, 1:], col.unsqueeze(-1)], dim=2)

    def make_stepper(self) -> RolloutStepper:
        """
        Build the per-rollout stepper for this plant's rollout config.
        """

        if self.rollout_kind == "windowed":
            return WindowedStepper(self.model)
        if self.rollout_kind == "streaming":
            return StreamingConvStepper(self.model)
        if self.rollout_kind == "recurrent":
            return RecurrentStepper(self.model)
        if self.rollout_kind == "decoupled":
            return DecoupledStepper(self.model)

        raise ValueError(f"Unknown rollout_kind: {self.rollout_kind!r}")

    def roll_forward(
        self,
        warmup: torch.Tensor,
        dac_future: torch.Tensor,
        horizon: int,
        teacher_pos: torch.Tensor | None = None,
        ss_prob: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """
        Roll the plant through the horizon steps, returning normalised
        predicted positions.
        """

        pos, vel, dac = self._pos, self._vel, self._dac
        tm, tstd = self._tm, self._tstd

        # Gather the per-axis normalisation constants once - they are
        # constant over the rollout, so indexing them per step is wasted
        # work.
        im_pos, istd_pos = self._im[pos], self._istd[pos]
        im_vel, istd_vel = self._im[vel], self._istd[vel]

        # Reconstruction runs in float32 for stability even under a bf16
        # autocast, so cast the (possibly bf16) loader tensors up front to
        # match the state window.
        warmup = warmup.float()
        dac_future = dac_future.float()
        if teacher_pos is not None:
            teacher_pos = teacher_pos.float()
        b = warmup.shape[0]
        cur_p = (
            warmup[:, pos, -1] * istd_pos + im_pos
        )  # physical current position

        stepper = self.make_stepper()
        raw_delta = stepper.reset(warmup)
        preds = []

        for k in range(horizon):
            out = raw_delta.float() * tstd + tm  # physical model output
            # Delta form integrates the change; absolute form is the next
            # position directly (self-correcting, no integrator drift).
            pred_p = cur_p + out if self.predicts_delta else out
            preds.append(
                (pred_p - im_pos) / istd_pos
            )  # store normalised (for loss)

            fed_p = pred_p
            if teacher_pos is not None and ss_prob > 0:
                truth_p = teacher_pos[:, k, :] * istd_pos + im_pos
                anchor = torch.rand(
                    b, 1, device=warmup.device, generator=generator
                )
                fed_p = torch.where(anchor < ss_prob, truth_p, pred_p)

            fed_v = (
                fed_p - cur_p
            )  # velocity = change in fed position (consistent)
            new_col = warmup.new_zeros(b, self.layout.n_features)
            new_col[:, pos] = (fed_p - im_pos) / istd_pos
            if vel.numel():
                new_col[:, vel] = (fed_v - im_vel) / istd_vel
            new_col[:, dac] = dac_future[:, k, :]
            cur_p = fed_p

            if k < horizon - 1:
                raw_delta = stepper.step(new_col)

        return torch.stack(preds, dim=1)  # [B, H, A]

    def closed_loop_rollout(
        self,
        warmup: torch.Tensor,
        reference: torch.Tensor,
        policy: ControlPolicy,
        horizon: int,
        reference_velocity: torch.Tensor | None = None,
        reanchor_every: int = 0,
        sensor: Any = None,
        actuator: Any = None,
        row_grad_bound: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Free-run the plant with the DAC produced by 'policy' each step
        (closed loop).

        'warmup' [B, F, W] seeds the window; 'reference' [B, H, A] is the
        target position trajectory and 'reference_velocity' [B, H, A] the
        matching velocity demand (the PVT feedforward, zeros if omitted),
        both physical. Each step the policy sees the current (position,
        velocity) and the demand (reference, reference_velocity) and
        returns a physical DAC command; the plant predicts the next
        position from the window's last frame. Returns (positions, dacs)
        in physical units, both [B, H, A]. Differentiable through the
        plant, so a policy trains by rolling it out and backpropagating a
        tracking loss (analytic policy gradient).

        'reanchor_every' (evaluation only; leave 0 for training) re-anchors
        the belief to the reference every that-many steps - the full state
        update real per-step interferometer feedback gives. It replaces the
        window's position and velocity history (and current
        position/velocity) with the reference, keeping the applied DACs, so
        the plant's autoregressive drift cannot accumulate in any channel.
        It isolates the controller's stationary per-step tracking from sim
        drift: each segment starts clean, so comparing the tracking
        excursion across segments over a long setpoint shows whether it is
        stationary.

        'sensor' (optional) is the hardware observation model: the policy
        sees the position and velocity it returns (the encoder-quantised
        state) rather than the plant's continuous belief, so the trained
        command does not exploit sub-count detail the real interferometer
        cannot resolve. The plant still integrates the true state and
        tracking is scored against it; only the policy's input is filtered.

        'actuator' (optional) is the hardware command model: the policy's
        command is rolled off through it before the plant integrates it,
        so the plant is only driven within the band its identification
        covered and the controller cannot excite the plant's
        out-of-band fantasy gain. The rolled-off command is what drives
        the plant and what is returned.

        'row_grad_bound' (training only) bounds each row's gradient through
        the plant state at every step (see 'bound_row_gradient'), so a row
        whose closed loop is unstable cannot outweigh the batch.

        This runs at the plant's own rate (one control step per plant
        transition); it does not model the 200 kHz-vs-20 kHz servo
        sub-stepping ('ten chances').
        """

        pos, vel, dac = self._pos, self._vel, self._dac
        tm, tstd = self._tm, self._tstd
        im_pos, istd_pos = self._im[pos], self._istd[pos]
        im_vel, istd_vel = self._im[vel], self._istd[vel]
        im_dac, istd_dac = self._im[dac], self._istd[dac]
        window = warmup.float()
        reference = reference.float()
        if reference_velocity is not None:
            ref_v = reference_velocity.float()
        else:
            ref_v = torch.zeros_like(reference)
        b = window.shape[0]
        w = window.shape[2]
        cur_p = window[:, pos, -1] * istd_pos + im_pos  # physical position
        if vel.numel():
            cur_v = window[:, vel, -1] * istd_vel + im_vel
        else:
            cur_v = torch.zeros_like(cur_p)

        # Clear any per-rollout policy state (e.g. a leaky integrator) so
        # each rollout starts from a fresh, on-manifold operating point.
        reset = getattr(policy, "reset", None)
        if callable(reset):
            reset(b, window.device)
        # A policy that remembers its last command starts from the one
        # already holding the seed.
        prime = getattr(policy, "prime", None)
        if callable(prime):
            prime(window[:, dac, -1] * istd_dac + im_dac)
        if sensor is not None:
            sensor.reset(cur_p)
        if actuator is not None:
            actuator.reset(window[:, dac, -1] * istd_dac + im_dac)

        positions, dacs = [], []

        for k in range(horizon):
            if reanchor_every and k > 0 and k % reanchor_every == 0:
                # Full-state feedback: replace the window's position +
                # velocity history with the true (reference) trajectory
                # over the last W steps - what an interferometer
                # measurement feeds the model - keeping applied DACs, so no
                # channel carries simulator drift across the correction.
                idx = torch.arange(
                    k - w + 1, k + 1, device=window.device
                ).clamp_min(0)
                ref_win = reference[:, idx, :]  # [B, W, A] physical
                window = window.index_copy(
                    1, pos, ((ref_win - im_pos) / istd_pos).transpose(1, 2)
                )
                cur_p = reference[:, k, :]
                if vel.numel():
                    refv_win = ref_v[:, idx, :]
                    window = window.index_copy(
                        1, vel, ((refv_win - im_vel) / istd_vel).transpose(1, 2)
                    )
                    cur_v = ref_v[:, k, :]
            if sensor is not None:
                obs_p, obs_v = sensor.observe(cur_p, cur_v)
            else:
                obs_p, obs_v = cur_p, cur_v
            dac_phys = policy(
                obs_p, obs_v, reference[:, k, :], ref_v[:, k, :]
            )  # [B, A]
            bound_state = getattr(policy, "bound_state", None)
            if callable(bound_state):
                bound_state(row_grad_bound)
            if actuator is not None:
                dac_phys = actuator.apply(dac_phys)
            # A row pairs each position with the command issued a step
            # earlier, so the next position follows from the window as it
            # stands (its last row holds the previous command) and the
            # command just decided from that position rides in the next row.
            dac_norm = (dac_phys - im_dac) / istd_dac
            out = self.model(window).float() * tstd + tm
            next_p = cur_p + out if self.predicts_delta else out
            positions.append(next_p)
            dacs.append(dac_phys)

            # Advance one step: slide in the next frame with this command.
            next_v = next_p - cur_p
            new_col = window.new_zeros(b, self.layout.n_features)
            new_col[:, pos] = (next_p - im_pos) / istd_pos
            if vel.numel():
                new_col[:, vel] = (next_v - im_vel) / istd_vel
            new_col[:, dac] = dac_norm
            window = torch.cat([window[:, :, 1:], new_col.unsqueeze(-1)], dim=2)
            cur_p, cur_v = next_p, next_v
            # Training only: one unstable row's exploding gradient must not
            # own the update.
            window = bound_row_gradient(window, row_grad_bound)
            cur_p = bound_row_gradient(cur_p, row_grad_bound)
            cur_v = bound_row_gradient(cur_v, row_grad_bound)

        return torch.stack(positions, dim=1), torch.stack(dacs, dim=1)
