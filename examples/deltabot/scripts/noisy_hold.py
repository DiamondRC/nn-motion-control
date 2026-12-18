"""
Three-axis holds on the modal plant under the measured noise.

Each controller holds 16 near-rest seeds for 2 s with the command
disturbance and sensor noise of a loop-open capture and the whole-count
DAC. Reported per axis: the hold RMS over the last second and the share of
its error in 50-70 Hz, where the stage's lightly damped y mode (about
61 Hz) shows when a controller under-damps it. On the stage, band200 holds
y and z at 25-30 nm with energy at 61 Hz where v13t holds about 8 nm; this
simulation shows the same direction, though not the full size.

Run from the repository root:
  python examples/deltabot/scripts/noisy_hold.py ref.pth candidate.pth ...
"""

import sys

import torch

from nn_motion_control.control.config import Controller, ControllerConfig
from nn_motion_control.control.disturbance import (
    CommandDisturbance,
    DisturbanceSpectrum,
    MeasuredStage,
    NoisySensor,
)
from nn_motion_control.control.hardware import QuantisedCommand
from nn_motion_control.core.config import RunConfiguration
from nn_motion_control.core.precision import strict_float32
from nn_motion_control.eval import controller_suite as suite
from nn_motion_control.plant.modal import load_modal_plant
from nn_motion_control.plant.plant import Plant

# Share of the unified CPU/GPU memory a script may take beside a training
# run (see the DGX Spark guide).
MEMORY_FRACTION = 0.25
CONFIG = (
    "examples/deltabot/configs/controller_panda_10k_tcn_workspace_v14c.json"
)
NOISE = "data/runs/noise/20261008-112637/noise.h5"
RATE = 10_000
STEPS = 20_000  # 2 s
TAIL = 10_000
SEEDS = 16


def main():
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
    strict_float32()
    cfg = ControllerConfig(CONFIG)
    pc = RunConfiguration(cfg.plant_config_path)
    tcn = Plant.from_checkpoint(pc, cfg.plant_checkpoint, dev)
    modal = load_modal_plant(tcn, str(cfg.modal_plant), phase="random")
    spectrum = DisturbanceSpectrum.from_capture(
        NOISE,
        MeasuredStage.from_dataset(pc.datafile_dir, tuple(cfg.axes)),
        cfg.servo_rate_hz,
        len(cfg.axes),
    )
    near, _ = suite.validation_seeds(cfg, pc, tcn, dev)
    warm = near[:SEEDS]
    origin, _ = tcn.seed_state(warm)
    ref = origin[:, None, :].expand(-1, STEPS, -1).contiguous()
    freqs = torch.fft.rfftfreq(TAIL, 1 / RATE).to(dev)
    band = (freqs >= 50) & (freqs <= 70)

    for ck in sys.argv[1:]:
        policy = Controller.from_checkpoint(ck, dev).policy
        gens = [
            torch.Generator(device=dev).manual_seed(7 + k) for k in range(3)
        ]
        actuator = CommandDisturbance(
            spectrum, inner=QuantisedCommand(), generator=gens[0]
        )
        sensor = NoisySensor(spectrum.sensor_std, generator=gens[1])
        with torch.no_grad():
            pos, _ = modal.closed_loop_rollout(
                warm, ref, policy, STEPS, sensor=sensor, actuator=actuator,
                generator=gens[2],
            )  # fmt: skip
        err = (pos - ref)[:, -TAIL:]
        err = err - err.mean(1, keepdim=True)
        rms = err.pow(2).mean(1).sqrt().median(0).values
        power = torch.fft.rfft(err, dim=1).abs().pow(2)
        share = (power[:, band].sum(1) / power.sum(1)).median(0).values
        name = ck.split("/")[-1].replace("deltabot_panda_10k_controller_", "")
        holds = "/".join(f"{float(v):5.1f}" for v in rms)
        shares = "/".join(f"{float(v):.2f}" for v in share)
        print(
            f"{name[:34]:34s} hold RMS x/y/z {holds} nm | "
            f"50-70 Hz share {shares}",
            flush=True,
        )


if __name__ == "__main__":
    main()
