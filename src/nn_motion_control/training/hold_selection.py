"""
Score a controller's holds under measured noise, for choosing among the
checkpoints of one run.

Validation loss is a poor guide to hold quality: it is dominated by the few
large references that track worst, and moves little while holds improve or
degrade by tens of percent. A HoldScorer holds fixed validation seeds near
and far from rest under the measured disturbance and sensor noise, with the
same noise realisation every time, so its score compares checkpoints.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from nn_motion_control.control.disturbance import (
    CommandDisturbance,
    DisturbanceSpectrum,
    NoisySensor,
)
from nn_motion_control.data.device_loader import RolloutWindowLoader
from nn_motion_control.plant.plant import ControlPolicy, Plant

# Error is read over this final share of each hold, past the take-over.
SCORE_TAIL = 0.9


class HoldScorer:
    """
    The mean over seed groups of the median per-row hold error (RMS over
    the tail, largest axis, position unit) under measured noise.
    """

    def __init__(
        self,
        plant: Plant,
        warmups: Sequence[torch.Tensor],
        steps: int,
        spectrum: DisturbanceSpectrum,
        seed: int,
    ):
        if steps <= 0 or not warmups:
            raise ValueError("A hold scorer needs seeds and steps")
        self.plant = plant
        self.warmups = list(warmups)
        self.steps = steps
        self.spectrum = spectrum
        self.seed = seed

    def __call__(self, policy: ControlPolicy) -> float:
        medians = []

        for i, warmup in enumerate(self.warmups):
            origin, _ = self.plant.seed_state(warmup)
            hold = origin[:, None, :].expand(-1, self.steps, -1).contiguous()
            device = warmup.device
            gens = [
                torch.Generator(device=device).manual_seed(
                    self.seed + 2 * i + k
                )
                for k in range(2)
            ]
            with torch.no_grad():
                pos, _ = self.plant.closed_loop_rollout(
                    warmup,
                    hold,
                    policy,
                    self.steps,
                    sensor=NoisySensor(
                        self.spectrum.sensor_std, generator=gens[1]
                    ),
                    actuator=CommandDisturbance(
                        self.spectrum, generator=gens[0]
                    ),
                )
            tail = max(1, int(round(SCORE_TAIL * self.steps)))
            err = (pos - hold)[:, -tail:]
            rms = err.pow(2).mean(dim=1).sqrt().amax(dim=-1)
            medians.append(rms.median())

        return float(torch.stack(medians).mean())


def hold_seeds(
    loader: RolloutWindowLoader,
    plant: Plant,
    rows: int,
    origin_radius: float,
) -> list[torch.Tensor]:
    """
    'rows' warmups near rest and 'rows' far from it (past 'origin_radius'
    on any axis), each spread across that side's starts. The loader's
    restriction is lifted afterwards.
    """

    origin, _ = plant.seed_state(loader.last_frames()[:, :, None])
    far = origin.abs().amax(dim=1) > origin_radius
    picked = []

    for mask in (~far, far):
        if int(mask.sum()) < rows:
            raise ValueError(
                f"Only {int(mask.sum())} seeds on one side of rest, hold "
                f"selection needs {rows}"
            )
        loader.restrict(mask)
        picked.append(loader.spread_warmups(rows))
    loader.restrict(None)

    return picked
