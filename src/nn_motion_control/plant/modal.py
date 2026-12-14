"""
A linear modal stage with the deployed loop's timing, for closed-loop
controller training.

The learned plant steps once per servo tick: the controller reads the
position at a tick and its command drives the next transition, a clean
one-sample loop. The deployed loop is not that. On the PandA the NN's
command reaches the stage 'compute_s' (13 µs) after its tick and holds to
the next, and the position it reads is the interferometer's latest report,
which updates at 15.15 kHz, slipping against the 10 kHz tick so its age
cycles between about 0 and 66 µs. janus-motus measured the stage linear
within about 2 dB across amplitude and direction, and a time-domain loop
built from a modal fit of the measured 3x3 FRFs plus exactly this timing
reproduces the hardware's closed-loop error response within about 2 dB,
including the ~200 Hz ringing the one-sample loop does not show.

The plant directory (from 'janus-motus sim export-plant'):
  - model.npz: poles p [N] (upper half plane), residues r [out, in, N] and
    direct D [out, in], command (DAC counts) to position (nm): each mode
    z' = p z + u_in, position 2 Re(sum r z) + D u (a real pole carries a
    halved residue, so the same sum holds);
  - timing.toml: servo_rate_hz, compute_s, encoder_update_hz,
    encoder_phase, count_nm, poll_s;
  - vector.npz: commands and the positions janus computes for them, the
    check this implementation passes (tests/test_modal_plant.py).

Modes advance exactly with the command held, so a tick is linear in the
state and the last two commands:
  z(t_k+1) = E(T) z(t_k) + [old over the first compute_s] + [new after],
and the reading the policy sees at tick k+1 is the position at the latest
encoder report in (t_k, t_k+1], another such linear map. The reports repeat
every P ticks (P = 200 for 15.15 kHz against 10 kHz), so P maps are
precomputed. Each rollout row starts at its own place in the pattern
('phase'), as the deployed loop meets them all.

ModalPlant wraps a learned Plant for everything defined on its windows
(normalisation stats, seeding, the stability penalty's window
linearisation) and replaces the closed-loop rollout. A seed window is taken
as a hold: the modes start at rest on its last command, and the position
is the window's last position plus the motion from there.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nn_motion_control.plant.rollout import bound_row_gradient


@dataclass(frozen=True)
class LoopTiming:
    """The deployed loop's timing around the stage (timing.toml)."""

    servo_rate_hz: float = 10_000.0
    compute_s: float = 13e-6
    encoder_update_hz: float = 15_150.0
    encoder_phase: float = 0.3
    count_nm: float = 0.256
    poll_s: float = 1e-6

    @classmethod
    def from_toml(cls, path: str | Path) -> LoopTiming:
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        return cls(**{k: float(v) for k, v in raw.items()})

    @property
    def tick_s(self) -> float:
        return 1.0 / self.servo_rate_hz

    def pattern_ticks(self) -> int:
        """Ticks after which the encoder's reports repeat against them."""

        ratio = Fraction(self.encoder_update_hz / self.servo_rate_hz)
        return ratio.limit_denominator(100_000).denominator

    def sample_offsets(self) -> np.ndarray:
        """
        [P] seconds after tick k - 1 of the latest report in (t_k-1, t_k],
        for k = 1..P (the report times rounded up to the poll, as PandA sees
        them).
        """

        p = self.pattern_ticks()
        period = 1.0 / self.encoder_update_hz
        polls_per_tick = round(self.tick_s / self.poll_s)
        # Report times in whole polls, over P + 1 ticks.
        n = math.ceil((p + 1) * self.tick_s / period) + 2
        j = np.arange(n)
        seen = np.ceil((self.encoder_phase + j) * period / self.poll_s - 1e-6)
        seen = seen.astype(np.int64)
        offsets = np.zeros(p)
        for k in range(1, p + 1):
            lo, hi = (k - 1) * polls_per_tick, k * polls_per_tick
            inside = seen[(seen > lo) & (seen <= hi)]
            if not inside.size:
                raise ValueError(
                    "An encoder report slower than the tick is not supported"
                )
            offsets[k - 1] = (inside.max() - lo) * self.poll_s
        return offsets

    def mean_age_s(self) -> float:
        """The reading's mean age at the tick (s)."""

        return float(self.tick_s - self.sample_offsets().mean())


@dataclass(frozen=True)
class ModalStage:
    """The modes (model.npz)."""

    poles: np.ndarray  # [N] complex
    residues: np.ndarray  # [out, in, N] complex
    direct: np.ndarray  # [out, in]

    @classmethod
    def load(cls, path: str | Path) -> ModalStage:
        d = np.load(path)
        return cls(
            np.asarray(d["poles"], complex),
            np.asarray(d["residues"], complex),
            np.asarray(d["direct"], float),
        )

    def frf(self, freqs: np.ndarray) -> np.ndarray:
        """H [F, out, in] (nm per count) at 'freqs' (Hz)."""

        s = 2j * np.pi * np.asarray(freqs, float)[:, None]
        g = 1.0 / (s - self.poles[None])
        gc = 1.0 / (s - np.conj(self.poles)[None])
        r = self.residues
        h = np.einsum("kn,oin->koi", g, r)
        h = h + np.einsum("kn,oin->koi", gc, np.conj(r))
        return h + self.direct[None]

    def dc_gain(self) -> np.ndarray:
        """[out, in] nm per count at rest."""

        g = -2.0 * np.einsum("oin,n->oi", self.residues, 1.0 / self.poles).real
        return g + self.direct


def _e(p: np.ndarray, dt: float) -> np.ndarray:
    return np.exp(p * dt)


def _gamma(p: np.ndarray, dt: float) -> np.ndarray:
    """Integral of exp(p s) over [0, dt]: a held unit input's effect."""

    return np.expm1(p * dt) / p


def loop_frf(
    stage: ModalStage, timing: LoopTiming, freqs: np.ndarray
) -> np.ndarray:
    """
    The stage as a discrete loop sees it [F, out, in], for a per-frequency
    check of a controller linearised at a tick (u = C y): the command lands
    compute_s late and holds a tick (zero-order hold), and the reading is
    on average mean_age_s old. A per-frequency approximation: it cannot
    represent the reading's age cycling against the tick, which the
    rollout does (janus found it misplaces the ~200 Hz peak by tens of Hz),
    so treat it as a guide and the rollout as the judge.
    """

    f = np.asarray(freqs, float)
    w = 2 * np.pi * f
    t = timing.tick_s
    zoh = np.sinc(f * t) * np.exp(-1j * w * t / 2)
    delay = np.exp(-1j * w * (timing.compute_s + timing.mean_age_s()))

    return stage.frf(f) * (zoh * delay)[:, None, None]


class ModalPlant:
    """
    A learned Plant's window bookkeeping with the closed-loop rollout on the
    modal stage and the deployed timing (module docstring).

    'phase': "random" starts each rollout row at a random place in the
    encoder pattern, an int starts every row there.
    """

    def __init__(
        self,
        base: Any,
        stage: ModalStage,
        timing: LoopTiming,
        phase: str | int = "random",
        dtype: torch.dtype = torch.complex64,
    ):
        self.base = base
        self.stage = stage
        self.timing = timing
        self.phase = phase
        self.dtype = dtype
        device = getattr(base, "device", "cpu")
        self.device = device
        p = stage.poles
        t, c = timing.tick_s, timing.compute_s
        offsets = timing.sample_offsets()
        self.period = len(offsets)
        # A tick: the old command for c, the new one for t - c.
        e_c, g_c = _e(p, c), _gamma(p, c)
        e_rest, g_rest = _e(p, t - c), _gamma(p, t - c)
        tick_e = e_rest * e_c
        tick_old = e_rest * g_c
        tick_new = g_rest
        # The reading at offset d into the tick.
        rows_e, rows_old, rows_new, d_old = [], [], [], []
        for d in offsets:
            if d > c:
                after = _e(p, d - c)
                rows_e.append(after * e_c)
                rows_old.append(after * g_c)
                rows_new.append(_gamma(p, d - c))
                d_old.append(0.0)
            else:
                rows_e.append(_e(p, d))
                rows_old.append(_gamma(p, d))
                rows_new.append(np.zeros_like(p))
                d_old.append(1.0)

        def tensor(x: Any, dtype: torch.dtype = dtype) -> torch.Tensor:
            return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)

        real = torch.float64 if dtype == torch.complex128 else torch.float32
        self._tick = tuple(tensor(x) for x in (tick_e, tick_old, tick_new))
        self._read = tuple(
            tensor(np.stack(x)) for x in (rows_e, rows_old, rows_new)
        )  # each [P, N]
        self._read_old = tensor(d_old, real)  # [P]: reading before landing
        self._r = tensor(stage.residues)  # [out, in, N]
        self._d = tensor(stage.direct, real)
        self._pinv = tensor(1.0 / p)  # [N]
        self._real = real

    # --- the learned plant's window bookkeeping ---------------------------

    def __getattr__(self, name: str) -> Any:
        # Only reached for names ModalPlant does not define.
        return getattr(self.base, name)

    def linear_only(self) -> ModalPlant:
        """The same rollout over the base plant's linear path (its windows
        feed the stability penalty)."""

        return ModalPlant(
            self.base.linear_only(), self.stage, self.timing, self.phase,
            self.dtype,
        )  # fmt: skip

    def roll_forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise NotImplementedError(
            "ModalPlant rolls out closed loops only; open-loop rollouts are "
            "the learned plant's"
        )

    # --- the modal rollout -------------------------------------------------

    def output(self, z: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Position [B, out] (nm, before the offset) of modes z [B, in, N]
        with command u [B, in] on the stage."""

        modal = 2.0 * torch.einsum("oin,bin->bo", self._r, z).real

        return modal + u.to(self._real) @ self._d.T

    def equilibrium(self, u: torch.Tensor) -> torch.Tensor:
        """Modes [B, in, N] at rest under the held command u [B, in]."""

        return -u.to(self.dtype)[:, :, None] * self._pinv[None, None, :]

    def _phases(
        self, b: int, generator: torch.Generator | None
    ) -> torch.Tensor:
        if self.phase == "random":
            g = generator
            dev = self.device if g is None else g.device
            idx = torch.randint(0, self.period, (b,), generator=g, device=dev)
            return idx.to(self.device)

        return torch.full(
            (b,), int(self.phase) % self.period, device=self.device
        )

    def advance(
        self,
        z: torch.Tensor,
        old: torch.Tensor,
        new: torch.Tensor,
        k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        One tick from modes z [B, in, N] with the 'old' command on the stage
        and the 'new' one landing compute_s in, the rows at pattern places
        'k' [B]. Returns (modes at the next tick, the next reading's modes
        part [B, out] and command part folded in: the reading in nm before
        the offset).
        """

        o = old.to(self.dtype)[:, :, None]
        n = new.to(self.dtype)[:, :, None]
        re, ro, rn = (x[k][:, None, :] for x in self._read)  # [B, 1, N]
        zs = re * z + ro * o + rn * n
        w = self._read_old[k][:, None]
        held = w * old.to(self._real) + (1.0 - w) * new.to(self._real)
        reading = self.output(zs, held)
        te, to, tn = self._tick
        z_next = te * z + to * o + tn * n

        return z_next, reading

    def closed_loop_rollout(
        self,
        warmup: torch.Tensor,
        reference: torch.Tensor,
        policy: Any,
        horizon: int,
        reference_velocity: torch.Tensor | None = None,
        reanchor_every: int = 0,
        sensor: Any = None,
        actuator: Any = None,
        row_grad_bound: float | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        As Plant.closed_loop_rollout: the policy closes the loop for
        'horizon' ticks and (positions, dacs) [B, H, A] return, positions[k]
        being the stage at the tick after command k was decided. The policy
        sees the encoder's latest report (then 'sensor', the count
        quantiser, if given); its command lands compute_s after the tick.
        """

        if reanchor_every:
            raise NotImplementedError("ModalPlant does not re-anchor")
        base = self.base
        reference = reference.float()
        if reference_velocity is not None:
            ref_v = reference_velocity.float()
        else:
            ref_v = torch.zeros_like(reference)
        window = warmup.float()
        p0, _ = base.observe(window)
        u0 = base.seed_command(window)
        b = window.shape[0]

        reset = getattr(policy, "reset", None)
        if callable(reset):
            reset(b, window.device)
        prime = getattr(policy, "prime", None)
        if callable(prime):
            prime(u0)
        if actuator is not None:
            actuator.reset(u0)

        # The modes are kept as their deviation from rest under the seed's
        # command, driven by the command's change from it: a hold is then
        # exactly still, where absolute modes in single precision would
        # drift by tenths of a nm a few ticks in.
        z = torch.zeros(
            b, u0.shape[1], len(self.stage.poles), dtype=self.dtype,
            device=window.device,
        )  # fmt: skip
        offset = p0
        reading = p0  # the seed is a hold: the report is the position
        if sensor is not None:
            sensor.reset(reading)
        prev = reading
        old = u0
        k = self._phases(b, generator)
        positions, dacs = [], []

        for step in range(horizon):
            if sensor is not None:
                obs_p, obs_v = sensor.observe(reading, reading - prev)
            else:
                obs_p, obs_v = reading, reading - prev
            prev = reading
            dac = policy(obs_p, obs_v, reference[:, step, :], ref_v[:, step, :])
            bound_state = getattr(policy, "bound_state", None)
            if callable(bound_state):
                bound_state(row_grad_bound)
            if actuator is not None:
                dac = actuator.apply(dac)
            z, modal_read = self.advance(z, old - u0, dac - u0, k)
            reading = modal_read + offset
            positions.append(self.output(z, dac - u0) + offset)
            dacs.append(dac)
            old = dac
            k = (k + 1) % self.period
            z = bound_row_gradient(z, row_grad_bound)
            reading = bound_row_gradient(reading, row_grad_bound)

        return torch.stack(positions, dim=1), torch.stack(dacs, dim=1)


def load_modal_plant(
    base: Any,
    directory: str | Path,
    phase: str | int = "random",
    dtype: torch.dtype = torch.complex64,
) -> ModalPlant:
    """A ModalPlant over 'base' from an exported plant directory."""

    d = Path(directory)
    return ModalPlant(
        base,
        ModalStage.load(d / "model.npz"),
        LoopTiming.from_toml(d / "timing.toml"),
        phase=phase,
        dtype=dtype,
    )
