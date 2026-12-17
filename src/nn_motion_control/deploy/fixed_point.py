"""
The deployed controller in integer arithmetic, as the FPGA computes it.

Every quantity is a signed integer with a fixed binary point, and every
product is rescaled by an integer multiplier and a right shift rounded half
away from zero, so this model defines the hardware bit for bit. It mirrors
'NNPolicy.step' for an MLP controller with error memory, the true integral
and its output path, and the hold feedforward:

1. Position and reference (nm, rest frame) give the error, soft-clipped by
   a tanh, and the velocities as first differences, as the board sees them
   (the reference velocity is a backward difference, the training reference
   a central one).
2. The error memory advances: three leaky averages and the clamped sum.
   With an input history, each axis also takes 'history_taps' past
   readings and past commands, 'history_stride' ticks apart, each minus
   the latest (readings at Q.POS_FRAC, commands at Q.CMD_FRAC, before the
   DAC's rounding), saturated to HISTORY_BITS.
3. The features are normalised, then three dense layers (16-bit weights,
   24-bit hidden activations, ReLU) give the raw output, plus the integral
   output path.
4. A tanh, scaled per sign to the safe range, plus the hold feedforward,
   clamped to the safe range, is the command. It is kept for the next tick's
   residual input, and rounded to whole counts for the DAC.

Integers ride in int64 tensors. Each layer's sum runs in float64, which is
exact here: every product is under 2^40 and a sum of 128 of them under 2^53.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from nn_motion_control.control.controller import ACT_HEADROOM
from nn_motion_control.core.checkpoints import load_checkpoint_bundle

# Binary points (fraction bits) of each quantity.
POS_FRAC = 10  # position, reference, error, velocities: nm
# Leaky averages and integral, nm. Rounding each tick stalls an average
# within half an LSB over (1 - decay) of its input, and the integral for
# errors under half an LSB over its gain: about 0.02 nm at this point.
TAP_FRAC = 12
COEF_FRAC = 20  # leaky-average decay and the integral gain
INPUT_FRAC = 12  # normalised network inputs
RAW_FRAC = 24  # raw network output, the tanh input
TANH_FRAC = 24  # tanh table values and slopes
OUTPUT_FRAC = 16  # tanh output before the command scaling
CMD_FRAC = 8  # command and hold feedforward: DAC counts
HOLD_GAIN_FRAC = 26  # hold feedforward gain: counts per nm
# Signed widths.
INPUT_BITS = 19
TAP_BITS = 26
RAW_BITS = 29  # past tanh's range, so saturating it changes nothing
MULT_BITS = 18  # rescaling multipliers, the DSP's narrow port
HISTORY_BITS = 32  # history differences before normalisation
# Piecewise-linear tanh over [0, TANH_RANGE), mirrored for negatives.
TANH_RANGE = 8.0
TANH_SEGMENTS = 1024
# The network's per-axis inputs, in order, then the taps.
INPUT_FEATURES = (
    "velocity",
    "reference_velocity",
    "error",
    "command_residual",
)
FEATURE_FRAC = {
    "velocity": POS_FRAC,
    "reference_velocity": POS_FRAC,
    "error": POS_FRAC,
    "command_residual": CMD_FRAC,
}


def round_shift(x: torch.Tensor, shift: int | torch.Tensor) -> torch.Tensor:
    """
    'x / 2^shift' rounded half away from zero ('fp_utils.round_half_away').
    An integer shift may be negative, scaling up exactly; a tensor of
    shifts (per element) must be positive.
    """

    if isinstance(shift, int) and shift <= 0:
        return x << -shift
    half = 1 << (shift - 1)

    return torch.where(x >= 0, (x + half) >> shift, -((half - x) >> shift))


def saturate(x: torch.Tensor, bits: int) -> torch.Tensor:
    top = (1 << (bits - 1)) - 1

    return x.clamp(-top - 1, top)


@dataclass(frozen=True)
class Scale:
    """
    A real factor as 'mult * 2^-shift' with 'mult' in MULT_BITS signed bits,
    the shift as large as that allows.
    """

    mult: int
    shift: int

    @classmethod
    def of(cls, value: float) -> Scale:
        if value == 0.0:
            return cls(0, 0)
        top = (1 << (MULT_BITS - 1)) - 1
        shift = math.floor(math.log2(top / abs(value)))
        mult = round(value * 2.0**shift)
        if abs(mult) > top:
            shift -= 1
            mult = round(value * 2.0**shift)

        return cls(mult, shift)

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        return round_shift(x * self.mult, self.shift)


def scale_tensors(scales: list[Scale]) -> tuple[torch.Tensor, torch.Tensor]:
    """Multipliers and shifts of per-element scales, every shift positive."""

    if any(s.shift <= 0 for s in scales):
        raise ValueError("Per-element scales need positive shifts")

    return (
        torch.tensor([s.mult for s in scales]),
        torch.tensor([s.shift for s in scales]),
    )


def tanh_table() -> tuple[torch.Tensor, torch.Tensor]:
    """
    Values and slopes (Q.TANH_FRAC) of tanh at the start of each segment.
    """

    step = TANH_RANGE / TANH_SEGMENTS
    x = torch.arange(TANH_SEGMENTS + 1, dtype=torch.float64) * step
    y = torch.tanh(x)
    one = 2.0**TANH_FRAC
    values = torch.round(y[:-1] * one).long()
    slopes = torch.round((y[1:] - y[:-1]) / step * one).long()

    return values, slopes


def tanh_fixed(
    x: torch.Tensor, values: torch.Tensor, slopes: torch.Tensor
) -> torch.Tensor:
    """
    tanh of 'x' (Q.RAW_FRAC) in Q.TANH_FRAC: odd symmetry, a segment index
    from the top bits and linear interpolation on the rest, saturating to
    the table's last value at the range's end.
    """

    seg_bits = int(math.log2(TANH_SEGMENTS / TANH_RANGE))
    seg_shift = RAW_FRAC - seg_bits
    mag = x.abs()
    index = (mag >> seg_shift).clamp(max=TANH_SEGMENTS - 1)
    within = mag - (index << seg_shift)
    end = values[-1] + round_shift(slopes[-1] << seg_shift, RAW_FRAC)
    y = values[index] + round_shift(slopes[index] * within, RAW_FRAC)
    y = torch.where(mag >> seg_shift >= TANH_SEGMENTS, end, y)

    return torch.where(x < 0, -y, y)


@dataclass
class FixedPointController:
    """
    The integer constants of a deployed controller, three axes by default,
    built from a saved checkpoint by 'from_checkpoint'.
    """

    n_axes: int
    servo_rate_hz: float
    # Error memory: decay and gain per leaky average, the integral's gain
    # and clamp.
    decay: torch.Tensor  # [T] Q.COEF_FRAC
    gain: torch.Tensor  # [T] Q.COEF_FRAC
    integral_gain: int  # Q.COEF_FRAC
    integral_limit: int  # Q.TAP_FRAC
    error_clip: float  # nm, the soft clip's scale
    to_clip_unit: Scale  # error Q.POS_FRAC to (error / clip) Q.RAW_FRAC
    from_clip_unit: Scale  # tanh Q.TANH_FRAC to clipped error Q.POS_FRAC
    # Normalisation per input slot (axis-major, as the net's input).
    input_mean: torch.Tensor  # [I] in each slot's own fraction
    input_mult: torch.Tensor  # [I] with 'input_shift', to Q.INPUT_FRAC
    input_shift: torch.Tensor
    # Dense layers: weights, biases (in accumulator units) and each output's
    # rescale to the next layer's input grid (the last, to Q.RAW_FRAC).
    weights: list[torch.Tensor]  # [out, in] int, WEIGHT bits
    biases: list[torch.Tensor]  # [out] int
    requant: list[Scale]
    act_bits: list[int]  # input width of each layer after the first
    # Per axis, the integral (Q.TAP_FRAC) to its raw-output share
    # (Q.RAW_FRAC).
    integral_mult: torch.Tensor  # [A]
    integral_shift: torch.Tensor  # [A]
    # Output stage: per-axis safe range (counts) and the hold feedforward.
    safe_lo: torch.Tensor  # [A] int counts
    safe_hi: torch.Tensor  # [A] int counts
    hold_gain: torch.Tensor  # [A, A] Q.HOLD_GAIN_FRAC
    # Input history per axis (0 taps without one).
    history_taps: int = 0
    history_stride: int = 1
    tanh_values: torch.Tensor = field(default_factory=lambda: tanh_table()[0])
    tanh_slopes: torch.Tensor = field(default_factory=lambda: tanh_table()[1])

    @property
    def n_taps(self) -> int:
        return int(self.decay.numel()) + 1

    @property
    def n_features(self) -> int:
        return len(INPUT_FEATURES)

    @property
    def history_span(self) -> int:
        return self.history_taps * self.history_stride

    @classmethod
    def from_checkpoint(cls, path: str) -> FixedPointController:
        bundle = load_checkpoint_bundle(path, "cpu", weights_only=False)
        features = tuple(bundle["features"])
        if features != INPUT_FEATURES:
            raise ValueError(
                f"The fixed-point controller takes features {INPUT_FEATURES}, "
                f"the checkpoint has {features}"
            )
        if not bundle.get("hold_feedforward") or not bundle.get(
            "integral_gain"
        ):
            raise ValueError(
                "The fixed-point controller needs the hold feedforward and "
                "the true integral"
            )
        state = bundle["model_state_dict"]
        n_axes = len(bundle["axes"])
        safe = bundle["safe_range"].double()
        clip = float(bundle["error_clip"])
        lambdas = torch.tensor(bundle["integral_lambdas"], dtype=torch.float64)
        decay = torch.round(lambdas * 2.0**COEF_FRAC).long()
        # Each average's gain completes its decay to one exactly, so a
        # constant error settles the average to the error itself, within
        # its rounding dead band.
        gain = (1 << COEF_FRAC) - decay
        history = bundle.get("history") or {"taps": 0, "stride": 1}
        h_taps, h_stride = int(history["taps"]), int(history["stride"])
        slot_frac = (
            [FEATURE_FRAC[f] for f in features]
            + [TAP_FRAC] * (decay.numel() + 1)
            + [POS_FRAC] * h_taps
            + [CMD_FRAC] * h_taps
        )
        mean = state["feat_mean"].double().view(n_axes, -1)
        std = state["feat_std"].double().view(n_axes, -1)
        input_mean, input_scale = [], []

        for a in range(n_axes):
            for s, frac in enumerate(slot_frac):
                input_mean.append(round(float(mean[a, s]) * 2.0**frac))
                input_scale.append(
                    Scale.of(2.0 ** (INPUT_FRAC - frac) / float(std[a, s]))
                )
        quant = bundle["quant"]
        amax = state["act_amax"].double()
        in_scale = 2.0**-INPUT_FRAC
        weights, biases, requant, act_bits = [], [], [], []
        n_layers = len(quant)

        for i in range(n_layers):
            w = state[f"linears.{i}.weight"].double()
            bits = int(quant[i]["weight_bits"])
            top = (1 << (bits - 1)) - 1
            # The per-tensor scale quantisation-aware training used.
            w_scale = float(w.abs().max()) / top
            weights.append(torch.round(w / w_scale).long().clamp(-top, top))
            acc_scale = in_scale * w_scale
            biases.append(
                torch.round(
                    state[f"linears.{i}.bias"].double() / acc_scale
                ).long()
            )
            if i + 1 < n_layers:
                nxt = int(quant[i + 1]["act_bits"])
                out_scale = (
                    ACT_HEADROOM * float(amax[i + 1]) / ((1 << (nxt - 1)) - 1)
                )
                act_bits.append(nxt)
            else:
                out_scale = 2.0**-RAW_FRAC
            requant.append(Scale.of(acc_scale / out_scale))
            in_scale = out_scale
        half = (safe[:, 1] - safe[:, 0]) / 2
        integral_mult, integral_shift = scale_tensors(
            [
                Scale.of(
                    float(state["integral_out"][a])
                    / float(half[a])
                    * 2.0 ** (RAW_FRAC - TAP_FRAC)
                )
                for a in range(n_axes)
            ]
        )
        input_mult, input_shift = scale_tensors(input_scale)

        return cls(
            n_axes=n_axes,
            servo_rate_hz=float(bundle["servo_rate_hz"]),
            decay=decay,
            gain=gain,
            integral_gain=round(
                float(bundle["integral_gain"]) * 2.0**COEF_FRAC
            ),
            integral_limit=round(
                float(bundle["integral_limit"]) * 2.0**TAP_FRAC
            ),
            error_clip=clip,
            to_clip_unit=Scale.of(2.0 ** (RAW_FRAC - POS_FRAC) / clip),
            from_clip_unit=Scale.of(clip * 2.0 ** (POS_FRAC - TANH_FRAC)),
            input_mean=torch.tensor(input_mean),
            input_mult=input_mult,
            input_shift=input_shift,
            weights=weights,
            biases=biases,
            requant=requant,
            act_bits=act_bits,
            integral_mult=integral_mult,
            integral_shift=integral_shift,
            safe_lo=safe[:, 0].round().long(),
            safe_hi=safe[:, 1].round().long(),
            hold_gain=torch.round(
                state["hold_gain"].double() * 2.0**HOLD_GAIN_FRAC
            ).long(),
            history_taps=h_taps,
            history_stride=h_stride,
        )


@dataclass
class ControllerState:
    """
    What the controller carries between ticks, per row [B, ...].
    """

    position: torch.Tensor  # [B, A] Q.POS_FRAC, last tick's
    reference: torch.Tensor  # [B, A] Q.POS_FRAC, last tick's
    command: torch.Tensor  # [B, A] Q.CMD_FRAC, before DAC rounding
    taps: torch.Tensor  # [B, A, T] Q.TAP_FRAC, the integral last
    # History lines, newest first: slot i holds tick k-1-i ([B, A, 0]
    # without a history).
    reads: torch.Tensor  # [B, A, span] Q.POS_FRAC
    commands: torch.Tensor  # [B, A, span] Q.CMD_FRAC, before DAC rounding


def initial_state(
    ctrl: FixedPointController,
    position: torch.Tensor,
    reference: torch.Tensor,
    command: torch.Tensor,
    reading: torch.Tensor | None = None,
) -> ControllerState:
    """
    Take over from the command already holding the stage with empty error
    memory. 'position' and 'reference' are the previous tick's, so the first
    velocities are measured. Inputs are integers in their formats. The
    history lines start full of 'reading' (the first tick's position,
    'position' if omitted) and of the held command, so every history input
    starts at zero.
    """

    b = position.shape[0]
    span = ctrl.history_span
    reading = position if reading is None else reading

    return ControllerState(
        position.clone(),
        reference.clone(),
        command.clone(),
        torch.zeros(
            b,
            ctrl.n_axes,
            ctrl.n_taps,
            dtype=torch.long,
            device=position.device,
        ),
        reading[..., None].expand(-1, -1, span).clone(),
        command[..., None].expand(-1, -1, span).clone(),
    )


def step(
    ctrl: FixedPointController,
    state: ControllerState,
    position: torch.Tensor,
    reference: torch.Tensor,
) -> tuple[torch.Tensor, ControllerState]:
    """
    One servo tick. 'position' and 'reference' are [B, A] Q.POS_FRAC nm in
    the rest frame; returns the whole-count DAC command [B, A] and the next
    state.
    """

    dev = position.device
    values, slopes = ctrl.tanh_values.to(dev), ctrl.tanh_slopes.to(dev)
    error = reference - position
    clipped = ctrl.from_clip_unit.apply(
        tanh_fixed(ctrl.to_clip_unit.apply(error), values, slopes)
    )
    velocity = position - state.position
    ref_velocity = reference - state.reference

    # An explicit integer sum: integer matrix products are not on the GPU.
    hold = round_shift(
        (reference[:, None, :] * ctrl.hold_gain.to(dev)[None]).sum(dim=-1),
        HOLD_GAIN_FRAC + POS_FRAC - CMD_FRAC,
    )
    lo = ctrl.safe_lo.to(dev) << CMD_FRAC
    hi = ctrl.safe_hi.to(dev) << CMD_FRAC
    hold = torch.maximum(torch.minimum(hold, hi), lo)

    taps = state.taps
    decay, gain = ctrl.decay.to(dev), ctrl.gain.to(dev)
    # Both products are brought to the finer of the two binary points.
    state_up = max(POS_FRAC - TAP_FRAC, 0)
    error_up = max(TAP_FRAC - POS_FRAC, 0)
    common = max(POS_FRAC, TAP_FRAC) + COEF_FRAC
    leaky = round_shift(
        (taps[..., :-1] * decay << state_up)
        + (clipped[..., None] * gain << error_up),
        common - TAP_FRAC,
    )
    integral = taps[..., -1] + round_shift(
        clipped * ctrl.integral_gain << error_up, common - TAP_FRAC
    )
    integral = integral.clamp(-ctrl.integral_limit, ctrl.integral_limit)
    taps = saturate(torch.cat([leaky, integral[..., None]], dim=-1), TAP_BITS)

    residual = state.command - hold
    feats = torch.stack([velocity, ref_velocity, clipped, residual], dim=-1)
    parts = [feats, taps]
    if ctrl.history_span:
        # Line slot i holds tick k-1-i, so tick k-stride*j sits at
        # stride*j-1.
        picks = torch.arange(
            ctrl.history_stride - 1,
            ctrl.history_span,
            ctrl.history_stride,
            device=dev,
        )
        parts.append(
            saturate(
                state.reads[..., picks] - position[..., None], HISTORY_BITS
            )
        )
        parts.append(
            saturate(
                state.commands[..., picks] - state.command[..., None],
                HISTORY_BITS,
            )
        )
    x = torch.cat(parts, dim=-1).reshape(position.shape[0], -1)
    x = (x - ctrl.input_mean.to(dev)) * ctrl.input_mult.to(dev)
    x = saturate(round_shift(x, ctrl.input_shift.to(dev)), INPUT_BITS)

    n_layers = len(ctrl.weights)

    for i in range(n_layers):
        w = ctrl.weights[i].to(dev)
        acc = (x.double() @ w.double().T).round().long()
        acc = acc + ctrl.biases[i].to(dev)
        if i + 1 < n_layers:
            acc = acc.clamp(min=0)  # ReLU
            x = saturate(ctrl.requant[i].apply(acc), ctrl.act_bits[i])
        else:
            x = ctrl.requant[i].apply(acc)
    integral_raw = round_shift(
        taps[..., -1] * ctrl.integral_mult.to(dev),
        ctrl.integral_shift.to(dev),
    )
    raw = saturate(x + integral_raw, RAW_BITS)

    t = round_shift(tanh_fixed(raw, values, slopes), TANH_FRAC - OUTPUT_FRAC)
    # Each sign scales to its own side of the safe range.
    limit = torch.where(t >= 0, hi >> CMD_FRAC, -(lo >> CMD_FRAC))
    command = round_shift(t * limit, OUTPUT_FRAC - CMD_FRAC) + hold
    command = torch.maximum(torch.minimum(command, hi), lo)
    dac = round_shift(command, CMD_FRAC)
    reads = torch.cat([position[..., None], state.reads[..., :-1]], dim=-1)
    commands = torch.cat([command[..., None], state.commands[..., :-1]], dim=-1)
    if not ctrl.history_span:
        reads, commands = state.reads, state.commands

    return dac, ControllerState(
        position, reference, command, taps, reads, commands
    )


def to_fixed(x: torch.Tensor, frac: int) -> torch.Tensor:
    return torch.round(x.double() * 2.0**frac).long()


class FixedPointPolicy:
    """
    A FixedPointController behind the plant's policy contract, for closed-
    loop simulation: physical position and reference in, whole-count DAC
    out. The controller forms its own velocities from its inputs, as on the
    board. The velocities it is handed are read on the first tick only, to
    stand in for the samples the board's input history already holds when
    it takes over.
    """

    def __init__(self, ctrl: FixedPointController):
        self.ctrl = ctrl
        self._state: ControllerState | None = None
        self._primed: torch.Tensor | None = None

    def reset(self, batch: int, device: torch.device | str) -> None:
        self._state = None
        self._primed = None

    def prime(self, command: torch.Tensor) -> None:
        self._primed = command

    def __call__(
        self,
        position: torch.Tensor,
        velocity: torch.Tensor,
        reference: torch.Tensor,
        reference_velocity: torch.Tensor,
    ) -> torch.Tensor:
        p = to_fixed(position, POS_FRAC)
        r = to_fixed(reference, POS_FRAC)
        if self._state is None:
            self._state = self.take_over(p, r, velocity, reference_velocity)
        dac, self._state = step(self.ctrl, self._state, p, r)

        return dac.to(position.dtype)

    def take_over(
        self,
        position: torch.Tensor,
        reference: torch.Tensor,
        velocity: torch.Tensor,
        reference_velocity: torch.Tensor,
    ) -> ControllerState:
        """
        The state the first tick starts from: the previous samples behind
        this tick's integer position and reference by the physical
        velocities, and the primed command.
        """

        held = (
            torch.zeros_like(velocity) if self._primed is None else self._primed
        )

        return initial_state(
            self.ctrl,
            position - to_fixed(velocity, POS_FRAC),
            reference - to_fixed(reference_velocity, POS_FRAC),
            to_fixed(held, CMD_FRAC),
            reading=position,
        )
