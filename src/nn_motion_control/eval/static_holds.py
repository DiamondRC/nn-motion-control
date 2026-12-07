"""
The plant's static response, hold to hold, against the measured stage.

A controller that holds by integrating can hide a plant's static error, one
that cannot (the recorded PID build, or any controller between integrator
updates) inherits it as an offset. This gate takes the held-out point-to-
point moves, seeds the plant at the end of one constant-command hold, plays
the recorded command through the move into the next and compares the held
position with the recording, so it measures the static step per move rather
than the drift of a long free run.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import h5py
import numpy as np
import torch

from nn_motion_control.core.config import RunConfiguration
from nn_motion_control.core.precision import strict_float32
from nn_motion_control.data._hdf5 import as_dataset
from nn_motion_control.plant.plant import Plant

logger = logging.getLogger(__name__)

SPLITS = ("val", "test")
KIND = "moves"
# A hold: every axis's command constant for at least this long (s).
HOLD_MIN_S = 0.3
# The held position is the mean over the hold's last stretch (s).
SETTLE_S = 0.1
# Moves smaller than this (position unit) are left out of the gain fit.
MIN_STEP = 100_000.0
# The gate: the static gain error (the error's slope against the step)
# within this share. What the slope leaves is history-dependent scatter
# (hysteresis), which no static correction removes, so it is reported only.
TOLERANCE = 0.001
PERCENT = 100.0


@dataclass(frozen=True)
class HoldError:
    segment: str
    axis: int
    step: float  # recorded change of held position, position unit
    error: float  # plant minus recorded held position


class _Playback:
    def __init__(self, commands: torch.Tensor):
        self.commands = commands  # [B, H, A], physical
        self.k = 0

    def reset(self, batch: int, device) -> None:
        self.k = 0

    def __call__(self, position, velocity, reference, reference_velocity):
        out = self.commands[:, self.k]
        self.k += 1

        return out


def _holds(dac: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    # Runs where every axis's command is unchanged, as [start, end).
    change = np.any(np.diff(dac, axis=0) != 0, axis=1)
    edges = np.flatnonzero(np.r_[True, change, True])
    runs = []

    for a, b in zip(edges[:-1], edges[1:], strict=True):
        if b - a >= min_len:
            runs.append((int(a), int(b)))

    return runs


def static_hold_errors(
    plant: Plant, cfg: RunConfiguration, device: str
) -> list[HoldError]:
    rate = float(cfg.system.data_rate_hz or 0.0)
    if rate <= 0:
        raise ValueError("The static-hold gate needs the system's data rate")
    w = cfg.window_size
    layout = plant.layout
    min_len = int(HOLD_MIN_S * rate)
    settle = int(SETTLE_S * rate)
    errors = []
    with h5py.File(cfg.datafile_dir, "r") as f:

        def column(key: str) -> np.ndarray:
            return np.asarray(as_dataset(f, key)[()])

        kind = column("segment_kind").astype(str)
        split = column("segment_split").astype(str)
        names = column("file_names").astype(str)
        offsets = column("segment_offsets")
        labels = list(column("input_labels").astype(str))
        inputs = as_dataset(f, "inputs")
        pos_idx = [labels.index(cfg.input_params[c]) for c in layout.pos_cols]
        vel_idx = [labels.index(cfg.input_params[c]) for c in layout.vel_cols]
        dac_idx = [labels.index(cfg.input_params[c]) for c in layout.dac_cols]

        for i in np.flatnonzero((kind == KIND) & np.isin(split, SPLITS)):
            rows = np.asarray(inputs[offsets[i] : offsets[i + 1]], np.float64)
            pos, vel, dac = rows[:, pos_idx], rows[:, vel_idx], rows[:, dac_idx]
            runs = [r for r in _holds(dac, min_len) if r[0] >= w]
            pairs = list(zip(runs[:-1], runs[1:], strict=True))
            if not pairs:
                continue
            starts = [prev[1] for prev, _ in pairs]
            ends = [cur[1] for _, cur in pairs]
            horizon = max(e - s for s, e in zip(starts, ends, strict=True))
            pad = np.pad(dac, ((0, horizon + 1), (0, 0)), mode="edge")

            def window(s: int, arr: np.ndarray) -> np.ndarray:
                return arr[s - w : s]

            t = torch.as_tensor
            warm = plant.encode_inputs(
                t(np.stack([window(s, pos) for s in starts]), device=device),
                t(np.stack([window(s, vel) for s in starts]), device=device),
                t(np.stack([window(s, dac) for s in starts]), device=device),
            ).float()
            # Rows pair each position with the previous command, so the
            # command played at a step is the next row's.
            play = np.stack([pad[s : s + horizon] for s in starts])
            commands = t(play, device=device, dtype=torch.float32)
            with torch.no_grad():
                sim, _ = plant.closed_loop_rollout(
                    warm.transpose(1, 2),
                    torch.zeros_like(commands),
                    _Playback(commands),
                    horizon,
                )
            sim = sim.double().cpu().numpy()

            for b, (s, e) in enumerate(zip(starts, ends, strict=True)):
                n = e - s
                held_sim = sim[b, n - settle : n].mean(axis=0)
                held_real = pos[e - settle : e].mean(axis=0)
                step = held_real - pos[s - settle : s].mean(axis=0)

                for ax in range(pos.shape[1]):
                    errors.append(
                        HoldError(
                            names[i],
                            ax,
                            float(step[ax]),
                            float(held_sim[ax] - held_real[ax]),
                        )
                    )

    return errors


def run_static_holds(
    plant_config: str, checkpoint: str | None = None, out_dir: str | None = None
) -> bool:
    """
    Score a plant's held positions on the held-out moves, write
    static_holds.md, and return whether it passes the gate.
    """

    device = "cuda" if torch.cuda.is_available() else "cpu"
    strict_float32()
    cfg = RunConfiguration(plant_config)
    plant = Plant.from_checkpoint(cfg, checkpoint or cfg.m_save_dir, device)
    errors = static_hold_errors(plant, cfg, device)
    axes = list(cfg.system.axes)
    lines = [
        f"# Static holds: {cfg.model_name}",
        "",
        f"Held-out {KIND} ({', '.join(SPLITS)}): the plant seeded at the end "
        "of one hold and played the recorded command into the next; error is "
        f"its held position (last {SETTLE_S:g} s) minus the recording's, on "
        f"steps over {MIN_STEP:g}. Gain error is the slope of error against "
        f"step (gate: within {PERCENT * TOLERANCE:g} %), scatter is what the "
        "slope leaves.",
        "",
        "| axis | holds | median abs error | gain error % | median scatter |",
        "|---|---|---|---|---|",
    ]
    passed = True

    for ax, name in enumerate(axes):
        e = [h for h in errors if h.axis == ax and abs(h.step) > MIN_STEP]
        if len(e) < 2:
            continue
        step = np.array([h.step for h in e])
        err = np.array([h.error for h in e])
        slope, intercept = np.polyfit(step, err, 1)
        scatter = err - (slope * step + intercept)
        lines.append(
            f"| {name} | {len(e)} | {np.median(np.abs(err)):.0f} | "
            f"{PERCENT * slope:+.3f} | {np.median(np.abs(scatter)):.0f} |"
        )
        if abs(slope) > TOLERANCE:
            passed = False
    lines += ["", f"Gate: {'PASS' if passed else 'FAIL'}"]
    out = out_dir or cfg.eval_dir
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "static_holds.md"), "w") as f:
        f.write("\n".join(lines))

    for line in lines:
        logger.info("%s", line)

    return passed
