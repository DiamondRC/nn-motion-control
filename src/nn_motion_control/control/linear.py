"""
A fixed-structure linear controller: the PandA PID's feedback terms, then a
low-pass roll-off and a notch, per axis.

It is the linear reference for the learned controllers: designed on the
measured FRF to the same robustness target, and run through the same
evaluator. The feedback is the PID's (proportional on the error, integral,
velocity feedback on the measured position), shaped by two biquads: a
second-order low-pass that stops the derivative amplifying sensor noise
above crossover, and a notch of finite depth on the axis's structural mode.
The PID's feedforward is kept as it is, so the comparison is of feedback
alone. Each biquad is a standard IIR section, cheap on the FPGA.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import torch

from nn_motion_control.control.pid import PidGains

KIND = "linear_controller"


@dataclass(frozen=True)
class LinearAxis:
    """
    One axis's feedback, in the PID block's per-tick units: 'kp' and 'kv'
    in command per position unit, 'ki' per tick. A None corner leaves that
    filter out.
    """

    kp: float
    ki: float
    kv: float
    lowpass_hz: float | None = None
    lowpass_damping: float = 0.7
    notch_hz: float | None = None
    notch_depth: float = 1.0  # linear gain at the notch centre
    notch_q: float = 2.0


def lowpass_biquad(
    corner_hz: torch.Tensor, damping: torch.Tensor, rate_hz: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    (b, a) of a second-order low-pass with unit DC gain, by the bilinear
    transform prewarped at the corner. a[0] is 1 and omitted.
    """

    k = torch.tan(math.pi * corner_hz / rate_hz)
    norm = 1.0 / (1.0 + 2.0 * damping * k + k * k)
    b0 = k * k * norm
    b = torch.stack([b0, 2.0 * b0, b0])
    a = torch.stack(
        [2.0 * (k * k - 1.0) * norm, (1.0 - 2.0 * damping * k + k * k) * norm]
    )

    return b, a


def notch_biquad(
    centre_hz: torch.Tensor,
    depth: torch.Tensor,
    q: torch.Tensor,
    rate_hz: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    (b, a) of a peaking section with gain 'depth' at its centre and unit
    gain far from it (a notch for depth < 1). a[0] is 1 and omitted.
    """

    w0 = 2.0 * math.pi * centre_hz / rate_hz
    amp = torch.sqrt(depth)
    alpha = torch.sin(w0) / (2.0 * q)
    a0 = 1.0 + alpha / amp
    cos = torch.cos(w0)
    b = torch.stack([1.0 + alpha * amp, -2.0 * cos, 1.0 - alpha * amp]) / a0
    a = torch.stack([-2.0 * cos, 1.0 - alpha / amp]) / a0

    return b, a


def biquad_response(
    b: torch.Tensor, a: torch.Tensor, z1: torch.Tensor
) -> torch.Tensor:
    num = b[0] + b[1] * z1 + b[2] * z1 * z1

    return num / (1.0 + a[0] * z1 + a[1] * z1 * z1)


def axis_response(
    kp: torch.Tensor,
    ki: torch.Tensor,
    kv: torch.Tensor,
    filters: list[tuple[torch.Tensor, torch.Tensor]],
    freqs: torch.Tensor,
    rate_hz: float,
) -> torch.Tensor:
    """
    C(f) [F] with u = -C y for a zero reference: the PID's feedback terms
    times each biquad in 'filters'. Differentiable in every argument.
    """

    z1 = torch.exp(-2j * math.pi * freqs.double() / rate_hz)
    c = kp + ki / (1.0 - z1) + kv * (1.0 - z1)

    for b, a in filters:
        c = c * biquad_response(b.double(), a.double(), z1)

    return c


def _filters(
    axis: LinearAxis, rate_hz: float
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    t = torch.tensor
    out = []
    if axis.lowpass_hz is not None:
        out.append(
            lowpass_biquad(t(axis.lowpass_hz), t(axis.lowpass_damping), rate_hz)
        )
    if axis.notch_hz is not None:
        out.append(
            notch_biquad(
                t(axis.notch_hz), t(axis.notch_depth), t(axis.notch_q), rate_hz
            )
        )

    return out


def linear_response(
    axes: list[LinearAxis], freqs: torch.Tensor, rate_hz: float
) -> torch.Tensor:
    """
    The controller's response [F, A, A] in the measured-FRF convention
    (u = C y, diagonal), for 'sensitivity_peak_db' and the loop checks.
    """

    diag = [
        -axis_response(
            torch.tensor(ax.kp, dtype=torch.float64),
            torch.tensor(ax.ki, dtype=torch.float64),
            torch.tensor(ax.kv, dtype=torch.float64),
            _filters(ax, rate_hz),
            freqs,
            rate_hz,
        )
        for ax in axes
    ]

    return torch.diag_embed(torch.stack(diag, dim=-1))


@dataclass(frozen=True)
class LinearDesign:
    axes: list[LinearAxis]
    servo_rate_hz: float
    pid_capture: str  # whose feedforward and limits the controller keeps
    notes: dict

    def save(self, path: str | Path) -> None:
        payload = {
            "kind": KIND,
            "servo_rate_hz": self.servo_rate_hz,
            "pid_capture": self.pid_capture,
            "axes": [asdict(ax) for ax in self.axes],
            "notes": self.notes,
        }
        Path(path).write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> LinearDesign:
        payload = json.loads(Path(path).read_text())
        if payload.get("kind") != KIND:
            raise ValueError(f"{path} is not a linear controller design")

        return cls(
            [LinearAxis(**ax) for ax in payload["axes"]],
            float(payload["servo_rate_hz"]),
            payload["pid_capture"],
            payload.get("notes", {}),
        )


def is_linear_design(path: str) -> bool:
    if not path.endswith(".json"):
        return False
    try:
        return json.loads(Path(path).read_text()).get("kind") == KIND
    except (OSError, ValueError):
        return False


class LinearPolicy:
    """
    Policy '(position, velocity, reference, reference_velocity) -> command',
    each [B, A] physical: the design's filtered feedback plus the PID's
    feedforward, rounded to whole counts and capped as the PID block is.
    """

    def __init__(
        self,
        design: LinearDesign,
        gains: PidGains,
        position_ff_scale: torch.Tensor,
    ):
        self.g = gains
        self._ff_scale = position_ff_scale
        axes = design.axes
        self._kp = torch.tensor([ax.kp for ax in axes])
        self._ki = torch.tensor([ax.ki for ax in axes])
        self._kv = torch.tensor([ax.kv for ax in axes])
        # Per-axis sections, an identity where an axis has no such filter.
        rate = design.servo_rate_hz
        identity = (torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 0.0]))
        lowpass, notch = [], []

        for ax in axes:
            t = torch.tensor
            lowpass.append(
                identity
                if ax.lowpass_hz is None
                else lowpass_biquad(
                    t(ax.lowpass_hz), t(ax.lowpass_damping), rate
                )
            )
            notch.append(
                identity
                if ax.notch_hz is None
                else notch_biquad(
                    t(ax.notch_hz), t(ax.notch_depth), t(ax.notch_q), rate
                )
            )
        self._sections = [
            (
                torch.stack([b for b, _ in coeffs]).float(),  # [A, 3]
                torch.stack([a for _, a in coeffs]).float(),  # [A, 2]
            )
            for coeffs in (lowpass, notch)
        ]
        self._state: dict[str, torch.Tensor] | None = None
        self._primed: torch.Tensor | None = None

    def reset(self, batch: int, device: torch.device | str) -> None:
        self._state = None
        self._primed = None

    def prime(self, command: torch.Tensor) -> None:
        """
        Take over bumplessly: the first output equals 'command' [B, A], the
        integral and the filters starting at the steady state that gives it.
        """

        self._primed = command

    def _filter(
        self, x: torch.Tensor, steady: torch.Tensor | None
    ) -> torch.Tensor:
        st = cast(dict[str, torch.Tensor], self._state)

        for i, (b, a) in enumerate(self._sections):
            b = b.to(x.device, x.dtype)
            a = a.to(x.device, x.dtype)
            s1, s2 = f"s1_{i}", f"s2_{i}"
            if steady is not None:
                # Unit DC gain: a constant input passes unchanged.
                st[s2] = b[:, 2] * steady - a[:, 1] * steady
                st[s1] = b[:, 1] * steady - a[:, 0] * steady + st[s2]
            y = b[:, 0] * x + st[s1]
            st[s1] = b[:, 1] * x - a[:, 0] * y + st[s2]
            st[s2] = b[:, 2] * x - a[:, 1] * y
            x = y

        return x

    def __call__(
        self,
        position: torch.Tensor,
        velocity: torch.Tensor,
        reference: torch.Tensor,
        reference_velocity: torch.Tensor,
    ) -> torch.Tensor:
        g = self.g
        dev, dt = position.device, position.dtype
        kp, ki, kv = (k.to(dev, dt) for k in (self._kp, self._ki, self._kv))
        err = reference - position
        if self._state is None:
            zero = torch.zeros_like(position)
            self._state = {
                "pos": position,
                "set": reference,
                "v_des": zero,
                "integral": zero,
            }
            for i in range(len(self._sections)):
                self._state[f"s1_{i}"] = zero
                self._state[f"s2_{i}"] = zero
        st = self._state
        vel = (position - st["pos"]) * g.dt_inv
        v_des = (reference - st["set"]) * g.dt_inv
        ff_scale = self._ff_scale.to(dev, dt)
        ff = (
            g.kvff * v_des
            + g.kaff * (v_des - st["v_des"])
            + ff_scale
            * (g.kpff1 * reference + g.kpff0 * reference.abs() * reference)
        )
        direct = kp * err - kv * vel
        steady = None
        if self._primed is not None:
            # Feedback the filters pass at steady state, the integral taking
            # what the direct terms do not supply.
            steady = self._primed / g.k_tot - ff
            integral = (steady - direct).clamp(-g.max_integral, g.max_integral)
            self._primed = None
        else:
            integral = (st["integral"] + ki * g.dt * err).clamp(
                -g.max_integral, g.max_integral
            )
        feedback = self._filter(direct + integral, steady)
        command = torch.round(g.k_tot * (feedback + ff)).clamp(
            -g.max_output, g.max_output
        )
        st.update(pos=position, set=reference, v_des=v_des, integral=integral)

        return command


def _poly_mul(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    # Product of two polynomials in z^-1, coefficients lowest power first.
    out = p.new_zeros(len(p) + len(q) - 1)

    for i in range(len(p)):
        out = out + torch.nn.functional.pad(p[i] * q, (i, len(p) - 1 - i))

    return out


def axis_state_space(
    kp: torch.Tensor,
    ki: torch.Tensor,
    kv: torch.Tensor,
    filters: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    (A, B, C, D) of the axis's feedback from error to command in observer
    canonical form, x' = A x + B e, u = C x + D e: the same transfer
    function as 'axis_response', differentiable in every argument.
    """

    one = torch.ones((), dtype=kp.dtype)
    # kp + ki / (1 - z^-1) + kv (1 - z^-1) over the common (1 - z^-1).
    num = torch.stack([kp + ki + kv, -kp - 2.0 * kv, kv])
    den = torch.stack([one, -one])

    for b, a in filters:
        num = _poly_mul(num, b.to(kp.dtype))
        den = _poly_mul(den, torch.cat([one[None], a.to(kp.dtype)]))
    # The numerator can carry more delays than the denominator: realise at
    # the larger order, both padded with zeros.
    order = max(len(num), len(den)) - 1
    num = torch.nn.functional.pad(num, (0, order + 1 - len(num)))
    den = torch.nn.functional.pad(den, (0, order + 1 - len(den)))
    a = den[1:]
    b0 = num[0]
    shift = torch.diag(torch.ones(order - 1, dtype=kp.dtype), 1)
    matrix = shift - torch.nn.functional.pad(a[:, None], (0, order - 1))
    gain = (num[1:] - a * b0)[:, None]
    out = torch.nn.functional.pad(one[None, None], (0, order - 1))

    return matrix, gain, out, b0[None, None]
