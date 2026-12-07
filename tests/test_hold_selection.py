"""
Noisy-hold checkpoint selection: the scorer and the trainer's use of it.
"""

import numpy as np
import pytest
import torch
from tests.test_control_trainer import (
    _dac_plant,
    _make_trainer,
    _tiny_controller,
)

from nn_motion_control.control.disturbance import DisturbanceSpectrum
from nn_motion_control.training import control as control_module
from nn_motion_control.training.hold_selection import HoldScorer

RATE = 1000.0
STEPS = 50


def _spectrum(level: float) -> DisturbanceSpectrum:
    freqs = np.linspace(0.0, RATE / 2, 11)

    return DisturbanceSpectrum(
        freqs, np.full((1, 11), level), RATE, np.full(1, level)
    )


def _warmups():
    warmup = torch.zeros(4, 3, 4)
    warmup[:, 0, -1] = torch.tensor([0.0, 1.0, 2.0, 3.0])

    return [warmup[:2], warmup[2:]]


def test_scorer_is_repeatable_and_sees_the_noise():
    plant = _dac_plant(0.1)
    net, policy = _tiny_controller()
    net.eval()  # as the trainer scores it, its activation ranges fixed
    quiet = HoldScorer(plant, _warmups(), STEPS, _spectrum(0.0), seed=1)
    noisy = HoldScorer(plant, _warmups(), STEPS, _spectrum(1e-2), seed=1)
    assert noisy(policy) == noisy(policy)
    assert noisy(policy) > quiet(policy)
    with pytest.raises(ValueError, match="seeds and steps"):
        HoldScorer(plant, [], STEPS, _spectrum(0.0), seed=1)


def test_trainer_keeps_the_best_hold(tmp_path, monkeypatch):
    scores = iter([5.0, 3.0, 4.0, 2.0])
    trainer = _make_trainer(tmp_path, hold_scorer=lambda _: next(scores))
    saved = []
    monkeypatch.setattr(
        control_module,
        "save_controller_checkpoint",
        lambda path, *_: saved.append(path),
    )
    trainer.controller_config = object()

    for _ in range(4):
        trainer._select_hold()
    assert trainer._best_hold == 2.0
    # Saved on each improvement only: 5, then 3, then 2.
    assert len(saved) == 3
    assert all(p.endswith("ctrl_best_hold.pth") for p in saved)
