"""
Quantisation-configurable neural controller (the FPGA deployment target).

A coupled MLP maps the per-axis control features (position, velocity,
reference, error) to a per-axis DAC command. Per-layer weight and
activation bit-widths are explicit, so the network trains in float with
straight-through fake-quant to the exact widths the PandA MAC engine
will use, and its weights export in a BRAM-ready integer layout. The
policy adapter assembles the feature vector and clamps the command to
the DAC safe band.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F  # noqa: N812  (conventional alias)
from torch import nn

from nn_motion_control.control.resource import (
    ALLOWED_FEATURES,
    LayerCost,
    QuantSpec,
    dense_layers,
)
from nn_motion_control.plant.rollout import bound_row_gradient

_QUANT_EPS = 1e-12
# Fixed activation scales: each training batch records its peak, over the
# rollout, of the ACT_QUANTILE row peak (so a single wild row cannot set
# it). Committed once per batch, the range only ever grows: a fixed-point
# range must cover the whole operating envelope, not the typical batch, or
# the rarer large inputs (far holds, long moves) saturate. ACT_HEADROOM
# sits above it before the code saturates, as it does on the FPGA.
ACT_QUANTILE = 0.99
ACT_HEADROOM = 4.0
# Floor for feat_std so a near-constant input channel doesn't divide by
# ~0 in normalisation.
_FEAT_STD_FLOOR = 1e-8


def _qmax(bits: int) -> int:
    """
    Largest positive code of a symmetric signed 'bits'-bit integer.
    """

    return (1 << (bits - 1)) - 1


def _quant_scale(
    x: torch.Tensor, bits: int, per_row: bool = False
) -> torch.Tensor:
    """
    Symmetric scale mapping the largest magnitude to the top code, over the
    whole tensor or, with 'per_row', over each row's last dimension.
    """

    mag = x.detach().abs()
    peak = mag.amax(dim=-1, keepdim=True) if per_row else mag.amax()

    return peak.clamp_min(_QUANT_EPS) / _qmax(bits)


def fake_quantize(
    x: torch.Tensor, bits: int, per_row: bool = False
) -> torch.Tensor:
    """
    Symmetric fake-quant with a straight-through estimator.

    'bits' outside 1..31 is a pass-through, which is how the wide
    (48-bit) interferometer input is represented at full precision in
    simulation. The rounding is non-differentiable, so the gradient is
    passed straight through to 'x'. 'per_row' gives each batch row its own
    scale, which is the deployed single-sample behaviour and keeps one
    diverged row from coarsening or poisoning the others.
    """

    if bits <= 0 or bits >= 32:
        return x
    qmax = _qmax(bits)
    scale = _quant_scale(x, bits, per_row)
    q = torch.clamp(torch.round(x / scale), -qmax, qmax) * scale

    return x + (q - x).detach()


def quantize_to_int(x: torch.Tensor, bits: int) -> tuple[torch.Tensor, float]:
    """
    Quantise a tensor to symmetric signed integers plus the shared float scale.
    """

    qmax = _qmax(bits)
    scale = _quant_scale(x, bits)
    codes = torch.clamp(torch.round(x / scale), -qmax, qmax).to(torch.int64)

    return codes, float(scale)


def soft_clip(x: torch.Tensor, limit: float | None) -> torch.Tensor:
    """
    'limit * tanh(x / limit)': linear well inside the limit, saturating
    smoothly at it. None passes 'x' through.
    """

    if limit is None:
        return x

    return limit * torch.tanh(x / limit)


@dataclass(frozen=True)
class FeatureSpec:
    """
    Which per-axis control features the controller consumes, in input
    order.

    'position'/'velocity' come from the plant state, 'reference' is the
    setpoint and 'error' is 'reference - position'. The assembled vector
    is axis-major (axis outer, feature inner), matching
    'SystemSpec.labels' ordering.
    """

    names: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.names:
            raise ValueError("Controller needs at least one feature")
        unknown = [n for n in self.names if n not in ALLOWED_FEATURES]
        if unknown:
            raise ValueError(f"Unknown controller features: {unknown}")

    @property
    def count(self) -> int:
        """
        Features per axis.
        """

        return len(self.names)

    def assemble(
        self,
        position: torch.Tensor,
        velocity: torch.Tensor,
        reference: torch.Tensor,
        reference_velocity: torch.Tensor,
        error_clip: float | None = None,
        command: torch.Tensor | None = None,
        hold: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Build the axis-major feature vector '[B, A * count]' from
        '[B, A]' inputs, the error soft-clipped by 'error_clip' if set.
        'command' is the previous output, required by the command features,
        and 'hold' the hold feedforward, required by 'command_residual'.
        """

        needs_command = {"command", "command_residual"} & set(self.names)
        if needs_command and command is None:
            raise ValueError(
                f"The {sorted(needs_command)} features need the previous "
                "command"
            )
        if "command_residual" in self.names and hold is None:
            raise ValueError("The command_residual feature needs a hold gain")

        available = {
            "position": position,
            "velocity": velocity,
            "reference": reference,
            "reference_velocity": reference_velocity,
            "error": soft_clip(reference - position, error_clip),
            "velocity_error": reference_velocity - velocity,
        }
        if command is not None:
            available["command"] = command
        if command is not None and hold is not None:
            available["command_residual"] = command - hold
        cols = [available[name] for name in self.names]  # each [B, A]
        stacked = torch.stack(cols, dim=-1)  # [B, A, F]

        return stacked.reshape(stacked.shape[0], -1)  # [B, A * F], axis-major


@dataclass(frozen=True)
class BramLayer:
    """
    One layer's weights as BRAM-ready integers plus the float
    reconstruction scales.
    """

    weight_codes: list[list[int]]  # [out][in], row-major by output neuron
    weight_scale: float
    bias_codes: list[int]  # [out]
    bias_scale: float
    weight_bits: int
    # Fixed-point step of the layer's input activation, None when it is
    # unquantised (the wide interferometer input) or was never observed.
    act_scale: float | None = None
    act_bits: int | None = None


@dataclass(frozen=True)
class BramExport:
    """
    The controller's weights laid out for the MAC engine's gain BRAM.
    """

    layers: list[BramLayer]
    layout: str = "row-major-by-output"

    def to_dict(self) -> dict:
        """
        JSON-serialisable view (no tensors) for the checkpoint sidecar.
        """

        return {
            "layout": self.layout,
            "layers": [
                {
                    "weight_codes": layer.weight_codes,
                    "weight_scale": layer.weight_scale,
                    "bias_codes": layer.bias_codes,
                    "bias_scale": layer.bias_scale,
                    "weight_bits": layer.weight_bits,
                    "act_scale": layer.act_scale,
                    "act_bits": layer.act_bits,
                }
                for layer in self.layers
            ],
        }


class ControllerNet(nn.Module):
    """
    A coupled dense MLP with per-layer fake-quantised weights and
    activations.

    'hidden' lists the hidden widths, 'quant' gives one 'QuantSpec' per
    linear layer (so 'len(quant) == len(hidden) + 1'). The first
    layer's 'act_bits' is the wide interferometer input width. ReLU
    follows every layer but the last.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden: Sequence[int],
        quant: Sequence[QuantSpec],
        feat_mean: torch.Tensor | None = None,
        feat_std: torch.Tensor | None = None,
        integral_out: torch.Tensor | None = None,
        hold_gain: torch.Tensor | None = None,
    ):
        super().__init__()
        dims = [in_features, *hidden, out_features]
        if len(quant) != len(dims) - 1:
            raise ValueError("Quant must have one entry per linear layer")
        self.dims = dims
        self.quant = tuple(quant)
        self.linears = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)
        )
        # Input normalisation (fit from the plant's stats) travels as
        # buffers so it is saved/loaded with the weights, identity by
        # default. Physical inputs are in raw units (counts), so this
        # keeps the first layer out of saturation.
        if feat_mean is None:
            feat_mean = torch.zeros(in_features)
        if feat_std is None:
            feat_std = torch.ones(in_features)
        self.register_buffer("feat_mean", feat_mean.reshape(-1).float())
        self.register_buffer(
            "feat_std", feat_std.reshape(-1).float().clamp_min(_FEAT_STD_FLOOR)
        )
        # Per-layer activation range for the fixed scales, learnt while
        # training. Zero means not yet observed: that layer falls back to a
        # per-row scale, which is how bundles saved before it behave.
        self.register_buffer("act_amax", torch.zeros(len(dims) - 1))
        # This batch's observed peaks, folded into 'act_amax' by
        # 'commit_act_scales'.
        self.register_buffer(
            "act_peak", torch.zeros(len(dims) - 1), persistent=False
        )
        # Optional per-output gain [out_features] on the true integral,
        # added to the raw output beside the MLP (see 'NNPolicy'), so the
        # loop has integral action from the start rather than once the net
        # learns to read a near-zero input.
        self.integral_out = (
            None
            if integral_out is None
            else nn.Parameter(integral_out.reshape(-1).float().clone())
        )
        # Optional hold feedforward [out, out], command per position unit:
        # the command holding the stage still at a reference, fitted to the
        # data's quiescent holds and fixed (see 'NNPolicy').
        self.hold_gain: torch.Tensor | None
        if hold_gain is None:
            self.hold_gain = None
        else:
            self.register_buffer("hold_gain", hold_gain.float().clone())
        # Optional count of activations clipped by the fixed range, read by
        # the preflight check; off by default so training pays nothing.
        self.track_saturation = False
        self.saturated = torch.zeros(())
        self.observed = torch.zeros(())

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        key = prefix + "act_amax"
        if key not in state_dict:
            state_dict[key] = torch.zeros_like(self.get_buffer("act_amax"))
        # A bundle saved without the integral gain starts it at its init.
        key = prefix + "integral_out"
        if self.integral_out is not None and key not in state_dict:
            state_dict[key] = self.integral_out.detach().clone()
        # A bundle saved without the hold feedforward keeps the fitted one.
        key = prefix + "hold_gain"
        if self.hold_gain is not None and key not in state_dict:
            state_dict[key] = self.hold_gain.clone()
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @torch.no_grad()
    def commit_act_scales(self) -> None:
        """
        Fold the batch's observed peaks into the fixed activation ranges.
        """

        amax = self.get_buffer("act_amax")
        peaks = self.get_buffer("act_peak")
        amax.copy_(torch.maximum(amax, peaks))
        peaks.zero_()

    def discard_act_peaks(self) -> None:
        """
        Drop the batch's observed peaks, for a batch that is not trained on.
        """

        self.get_buffer("act_peak").zero_()

    def act_scale(self, i: int) -> float | None:
        """
        Layer 'i' input activation's fixed-point step, None if unquantised
        or not yet observed.
        """

        bits = self.quant[i].act_bits
        amax = float(self.get_buffer("act_amax")[i])
        if bits <= 0 or bits >= 32 or amax <= 0.0:
            return None

        return ACT_HEADROOM * amax / _qmax(bits)

    def _quantize_act(self, x: torch.Tensor, i: int) -> torch.Tensor:
        bits = self.quant[i].act_bits
        if bits <= 0 or bits >= 32:
            return x
        amax = self.get_buffer("act_amax")[i]
        if self.training:
            peaks = self.get_buffer("act_peak")
            with torch.no_grad():
                rows = torch.nan_to_num(
                    x.detach().abs().amax(dim=-1), nan=0.0, posinf=0.0
                )
                peak = torch.quantile(rows.float(), ACT_QUANTILE)
                peaks[i] = torch.maximum(peaks[i], peak)
            # A new peak is covered within the batch that meets it.
            amax = torch.maximum(amax, peaks[i])
        qmax = _qmax(bits)
        if self.track_saturation and float(amax) > 0:
            with torch.no_grad():
                clipped = x.detach().abs() > ACT_HEADROOM * amax
                self.saturated = self.saturated + clipped.sum().cpu()
                self.observed = self.observed + clipped.numel()
        fixed = (ACT_HEADROOM * amax / qmax).clamp_min(_QUANT_EPS)
        scale = torch.where(amax > 0, fixed, _quant_scale(x, bits, True))
        q = torch.clamp(torch.round(x / scale), -qmax, qmax) * scale

        return x + (q - x).detach()

    @property
    def input_act_bits(self) -> int:
        """
        Activation width of the (wide) input layer.
        """

        return self.quant[0].act_bits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = cast(torch.Tensor, self.feat_mean)
        std = cast(torch.Tensor, self.feat_std)
        x = (x - mean) / std  # normalise raw physical features to ~unit scale
        last = len(self.linears) - 1

        for i, layer in enumerate(self.linears):
            linear = cast(nn.Linear, layer)
            x = self._quantize_act(x, i)
            w = fake_quantize(linear.weight, self.quant[i].weight_bits)
            x = F.linear(x, w, linear.bias)
            if i != last:
                x = F.relu(x)

        return x

    def resource_layers(self) -> list[LayerCost]:
        """
        Per-layer FPGA cost.
        """

        return dense_layers(
            self.dims,
            [q.weight_bits for q in self.quant],
            [q.act_bits for q in self.quant],
        )

    def export_bram(self) -> BramExport:
        """
        Quantise every layer's weights and bias to BRAM-ready integers.
        """

        layers: list[BramLayer] = []

        for i, (layer, spec) in enumerate(
            zip(self.linears, self.quant, strict=True)
        ):
            linear = cast(nn.Linear, layer)
            w_codes, w_scale = quantize_to_int(linear.weight, spec.weight_bits)
            b_codes, b_scale = quantize_to_int(linear.bias, spec.weight_bits)
            layers.append(
                BramLayer(
                    weight_codes=w_codes.tolist(),
                    weight_scale=w_scale,
                    bias_codes=b_codes.tolist(),
                    bias_scale=b_scale,
                    weight_bits=spec.weight_bits,
                    act_scale=self.act_scale(i),
                    act_bits=spec.act_bits,
                )
            )

        return BramExport(layers=layers)


def check_safe_range(safe_range: torch.Tensor, n_axes: int) -> None:
    if safe_range.shape != (n_axes, 2):
        raise ValueError(
            f"Safe_range must be [A, 2], got {tuple(safe_range.shape)}"
        )
    lo, hi = safe_range[:, 0], safe_range[:, 1]
    if bool(((lo > 0) | (hi < 0)).any()):
        raise ValueError(
            "Safe_range must contain zero on every axis, a zero command "
            f"is the stage at rest, got {safe_range.tolist()}"
        )


def bounded_command(
    squashed: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor
) -> torch.Tensor:
    """
    Map a tanh output in (-1, 1) onto the per-axis safe range [lo, hi].

    Each sign scales to its own limit, so a zero output is a zero command
    however asymmetric the range is, and each side saturates at its own
    limit.
    """

    lo = lo.to(squashed.device, squashed.dtype)
    hi = hi.to(squashed.device, squashed.dtype)

    return torch.where(squashed >= 0, hi, -lo) * squashed


class NNPolicy:
    """
    Adapt a 'ControllerNet' to the plant's
    '(position, velocity, reference) -> dac' policy contract, bounding
    the command to the per-axis DAC safe range.

    The net's raw output is mapped to 'safe_range' with a 'tanh', each
    sign scaled to its own limit (see 'bounded_command'). Unlike a hard
    clamp this keeps a live gradient everywhere, so the
    policy can always be improved: a hard clamp saturates and zeroes the
    policy gradient once the command hits a rail.
    """

    def __init__(
        self,
        net: ControllerNet,
        features: FeatureSpec,
        safe_range: torch.Tensor,
        n_axes: int,
        integral_lambdas: Sequence[float] | None = None,
        error_clip: float | None = None,
        command_backprop_steps: int = 0,
        integral_gain: float | None = None,
        integral_limit: float | None = None,
        history_taps: int = 0,
        history_stride: int = 1,
    ):
        if integral_gain is not None and integral_gain <= 0:
            raise ValueError(f"Integral_gain must be > 0, got {integral_gain}")
        if integral_limit is not None and integral_limit <= 0:
            raise ValueError(
                f"Integral_limit must be > 0, got {integral_limit}"
            )
        if (integral_limit is None) != (integral_gain is None):
            raise ValueError("Integral_gain and integral_limit go together")
        taps = (len(integral_lambdas) if integral_lambdas else 0) + (
            integral_gain is not None
        )
        if command_backprop_steps < 0:
            raise ValueError("Command_backprop_steps must be >= 0")
        # How many steps the gradient may run back through the fed-back
        # command before it is cut, 0 treating it as a measured input. The
        # plant and the policy already form a long recurrence, and a second
        # loop through the controller's own output lets gradients compound.
        self.command_backprop_steps = command_backprop_steps
        self._step = 0
        if error_clip is not None and error_clip <= 0:
            raise ValueError(f"Error_clip must be > 0, got {error_clip}")
        self.error_clip = error_clip
        if history_taps < 0 or history_stride < 1:
            raise ValueError(
                "History_taps must be >= 0 and history_stride >= 1"
            )
        # Decimated input history, per axis: 'history_taps' past readings
        # and past commands, 'history_stride' ticks apart, each relative to
        # the latest. A memoryless law sees a mode's amplitude but not its
        # phase. A few milliseconds of history lets it damp the stage's
        # coupled modes rather than only trading one against another.
        self.history_taps = history_taps
        self.history_stride = history_stride
        # Line slot i holds tick k-1-i, so tick k-stride*j sits at
        # stride*j-1: the slots both lines are read at, as state indices.
        n_lines = len(integral_lambdas or []) + (integral_gain is not None)
        span = history_taps * history_stride
        lags = torch.arange(history_taps) * history_stride + history_stride - 1
        self._history_index = torch.cat([n_lines + lags, n_lines + span + lags])
        self._history_cache: dict[torch.device, torch.Tensor] = {}
        expected = n_axes * (features.count + taps + 2 * history_taps)
        if net.dims[0] != expected:
            raise ValueError(
                f"Controller input {net.dims[0]} != axes*(features+integral"
                f"+2*history) {expected}"
            )
        check_safe_range(safe_range, n_axes)
        self.net = net
        self.features = features
        self.n_axes = n_axes
        self._lo = safe_range[:, 0]
        self._hi = safe_range[:, 1]

        # Error memory, one tap per column: a leaky EMA of the tracking
        # error at each decay lambda, then optionally a true integral (the
        # running sum of the error times 'integral_gain', clamped to
        # +-'integral_limit'). The EMAs settle to the error itself, so they
        # cannot force a constant error out. The sum can: a loop holding
        # still with the sum inside its limit has zero error, whatever the
        # net has learned.
        lambdas = [float(x) for x in integral_lambdas or []]
        gains = [1.0 - lam for lam in lambdas]
        if integral_gain is not None:
            lambdas.append(1.0)
            gains.append(float(integral_gain))
        self._lambda = torch.tensor(lambdas) if lambdas else None
        self._gain = torch.tensor(gains) if gains else None
        self._sum = integral_gain is not None
        self._limit = integral_limit
        # The raw output's scale near zero, per axis: the integral gain is
        # in command units, the raw output in units of the half range.
        self._half = (safe_range[:, 1] - safe_range[:, 0]) / 2
        self._s: torch.Tensor | None = None
        # Rows whose history lines start empty and fill from their first
        # reading and command (see '__call__').
        self._fresh: torch.Tensor | None = None
        # Taps the next reset starts chosen rows from (see 'hold_over').
        self._held: tuple[torch.Tensor, torch.Tensor] | None = None
        # The last command issued, fed back when 'command' is a feature.
        self._u: torch.Tensor | None = None
        # The last step's inputs, detached: (position, velocity, reference,
        # reference velocity, taps, previous command), an operating point
        # to linearise the controller at.
        self.last_inputs: tuple[torch.Tensor | None, ...] | None = None

    @property
    def n_taps(self) -> int:
        """Integrator taps per axis (0 without integral action)."""

        return 0 if self._lambda is None else self._lambda.numel()

    @property
    def history_span(self) -> int:
        """Ticks each history line keeps (0 without history)."""

        return self.history_taps * self.history_stride

    @property
    def state_width(self) -> int:
        """
        Controller state per axis: the integrator taps, then the reading
        line, then the command line (newest first, 'history_span' each).
        """

        return self.n_taps + 2 * self.history_span

    @property
    def has_integral(self) -> bool:
        """Whether each axis's last tap is the true integral."""

        return self._sum

    @property
    def integral_limit(self) -> float | None:
        return self._limit

    @property
    def taps(self) -> torch.Tensor | None:
        """The controller state [B, A, state_width] after the last step."""

        return self._s

    def hold_over(self, taps: torch.Tensor, rows: torch.Tensor) -> None:
        """
        Start the next rollout's 'rows' from 'taps' [len(rows), A,
        state_width] instead of at rest, once: a rollout continued from where
        another ended keeps its integral and its history.
        """

        self._held = (taps.detach(), rows)

    def bound_state(self, limit: float | None) -> None:
        """
        Bound each row's gradient through the taps, as the rollout bounds
        the plant state: the integral never decays, so without it the
        gradient runs back through every step of the horizon.
        """

        if self._s is not None:
            self._s = bound_row_gradient(self._s, limit)

    def reset(self, batch: int, device: torch.device | str) -> None:
        """Clear the controller state at the start of a rollout."""

        self._fresh = None
        if self.state_width:
            self._s = torch.zeros(
                batch, self.n_axes, self.state_width, device=device
            )
            self._fresh = torch.ones(batch, dtype=torch.bool, device=device)
            if self._held is not None:
                taps, rows = self._held
                rows = rows.to(self._s.device)
                self._s[rows] = taps.to(self._s)
                self._fresh[rows] = False
        self._held = None
        self._u = torch.zeros(batch, self.n_axes, device=device)
        self._step = 0

    def prime(self, command: torch.Tensor) -> None:
        """
        Start from the command [B, A] already holding the stage, so taking
        over is bumpless.
        """

        self._u = command

    def step(
        self,
        position: torch.Tensor,
        velocity: torch.Tensor,
        reference: torch.Tensor,
        reference_velocity: torch.Tensor,
        taps: torch.Tensor | None,
        command: torch.Tensor,
        cut: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        One step as a pure function of the controller state [B, A,
        state_width] (None without one) and the previous command [B, A].
        Returns the command and the advanced state. 'cut' detaches the
        command line, as the fed-back command is cut.
        """

        hold = self.hold_command(reference)
        x = self.features.assemble(
            position,
            velocity,
            reference,
            reference_velocity,
            self.error_clip,
            command.to(position.dtype),
            hold,
        )
        state = taps
        lines = None
        if state is not None and self.history_span:
            span, n = self.history_span, self.n_taps
            lines = (state[..., n : n + span], state[..., n + span :])
            taps = state[..., :n] if n else None
        if self._lambda is not None and taps is not None:
            lam = self._lambda.to(position.device, position.dtype)
            gain = cast(torch.Tensor, self._gain).to(
                position.device, position.dtype
            )
            # The taps integrate the clipped error, so a long move cannot
            # wind them up.
            error = soft_clip(reference - position, self.error_clip)
            taps = lam * taps.to(position.dtype) + gain * error[..., None]
            if self._sum and self._limit is not None:
                # Anti-windup on the sum only, the EMAs being bounded.
                taps = torch.cat(
                    [
                        taps[..., :-1],
                        taps[..., -1:].clamp(-self._limit, self._limit),
                    ],
                    dim=-1,
                )
            base = x.reshape(x.shape[0], self.n_axes, -1)  # [B, A, F]
            x = torch.cat([base, taps], dim=-1).reshape(x.shape[0], -1)
        if lines is not None:
            # One gather for both lines' read slots, less the latest reading
            # and command: few kernels, since this runs every tick.
            index = self._history_cache.get(position.device)
            if index is None:
                index = self._history_index.to(position.device)
                self._history_cache[position.device] = index
            h = self.history_taps
            latest = torch.cat(
                [
                    position[..., None].expand(-1, -1, h),
                    command.to(position.dtype)[..., None].expand(-1, -1, h),
                ],
                dim=-1,
            )
            lagged = cast(torch.Tensor, state)[..., index] - latest
            base = x.reshape(x.shape[0], self.n_axes, -1)
            x = torch.cat([base, lagged], dim=-1).reshape(x.shape[0], -1)
        raw = self.net(x)
        gain = getattr(self.net, "integral_out", None)
        if gain is not None and self._sum and taps is not None:
            half = self._half.to(raw.device, raw.dtype)
            raw = raw + gain * taps[..., -1].to(raw.dtype) / half

        out = bounded_command(torch.tanh(raw), self._lo, self._hi)
        if hold is not None:
            # The net's term keeps its own scale whatever the hold, so the
            # loop gain is the same at every hold, and only the sum is
            # clamped. The clamp passes its gradient straight through, so a
            # command on a rail still trains and still shows in the loop's
            # Jacobian.
            lo, hi = self._lo.to(out), self._hi.to(out)
            total = out + hold
            out = total + (total.clamp(lo, hi) - total).detach()
        if lines is not None:
            reads, cmds = lines
            issued = out[..., None]
            older = cmds[..., :-1].to(out.dtype)
            if cut:
                issued, older = issued.detach(), older.detach()
            parts = [
                position[..., None].to(out.dtype),
                reads[..., :-1].to(out.dtype),
                issued,
                older,
            ]
            if taps is not None:
                parts.insert(0, taps.to(out.dtype))
            taps = torch.cat(parts, dim=-1)

        return out, taps

    def hold_command(self, reference: torch.Tensor) -> torch.Tensor | None:
        """
        The hold feedforward [B, A] at a reference, inside the safe range,
        or None without a hold gain.
        """

        gain = getattr(self.net, "hold_gain", None)
        if gain is None:
            return None
        lo = self._lo.to(reference.device, reference.dtype)
        hi = self._hi.to(reference.device, reference.dtype)

        return (reference @ gain.to(reference.dtype).T).clamp(lo, hi)

    def __call__(
        self,
        position: torch.Tensor,
        velocity: torch.Tensor,
        reference: torch.Tensor,
        reference_velocity: torch.Tensor,
    ) -> torch.Tensor:
        if self._u is None:
            self._u = torch.zeros_like(position)
        if self._u.shape != position.shape:
            raise ValueError(
                f"Previous command {tuple(self._u.shape)} does not match the "
                f"batch {tuple(position.shape)}, reset the policy first"
            )
        if self.state_width and self._s is None:
            self.reset(position.shape[0], position.device)
        if self.history_span and self._fresh is not None:
            if bool(self._fresh.any()):
                # A fresh row's lines start full of its first reading and the
                # command holding it, so every history input starts at zero
                # and taking over stays bumpless.
                s = cast(torch.Tensor, self._s).clone()
                n, span = self.n_taps, self.history_span
                rows = self._fresh
                s[rows, :, n : n + span] = position[rows][..., None].to(s)
                s[rows, :, n + span :] = self._u[rows][..., None].to(s)
                self._s = s
            self._fresh = None
        self.last_inputs = tuple(
            None if x is None else x.detach()
            for x in (
                position,
                velocity,
                reference,
                reference_velocity,
                self._s,
                self._u,
            )
        )
        n = self.command_backprop_steps
        cut = n == 0 or (self._step + 1) % n == 0
        # The command line is a measured input like the fed-back command,
        # cut at the same steps.
        command, self._s = self.step(
            position,
            velocity,
            reference,
            reference_velocity,
            self._s,
            self._u,
            cut=cut,
        )
        self._step += 1
        self._u = command.detach() if cut else command

        return command
