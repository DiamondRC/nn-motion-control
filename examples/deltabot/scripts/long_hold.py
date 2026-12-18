"""
Long noise-free holds on the modal plant, near and far from rest.

Each controller holds 16 near and 16 far seeds for 12000 ticks (1.2 s).
Reported: the tail error's 95th percentile, the static offset, the
varying part's RMS, whether its envelope grows (last against first
segment, below 1 means decaying) and its dominant frequency. Shorter
windows catch the controller still settling, so judge holds here.

Run from the repository root:
  python examples/deltabot/scripts/long_hold.py ref.pth candidate.pth ...
"""

import sys

import torch

from nn_motion_control.control.config import Controller, ControllerConfig
from nn_motion_control.core.config import RunConfiguration
from nn_motion_control.core.precision import strict_float32
from nn_motion_control.eval import controller_suite as suite
from nn_motion_control.plant.modal import load_modal_plant
from nn_motion_control.plant.plant import Plant

# Share of the unified CPU/GPU memory a script may take beside a training
# run (see the DGX Spark guide).
MEMORY_FRACTION = 0.25
CONFIG = (
    "examples/deltabot/configs/controller_panda_10k_tcn_workspace_v13z.json"
)
RATE = 10_000
STEPS = 12_000
SEG = 2_000  # first and last segments compared for growth


def main():
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
    strict_float32()
    cfg = ControllerConfig(CONFIG)
    pc = RunConfiguration(cfg.plant_config_path)
    tcn = Plant.from_checkpoint(pc, cfg.plant_checkpoint, dev)
    modal = load_modal_plant(tcn, str(cfg.modal_plant), phase="random")
    near, far = suite.validation_seeds(cfg, pc, tcn, dev)
    warm = torch.cat([near[:16], far[:16]])
    origin, _ = tcn.seed_state(warm)
    ref = origin[:, None, :].expand(-1, STEPS, -1).contiguous()

    for ck in sys.argv[1:]:
        policy = Controller.from_checkpoint(ck, dev).policy
        with torch.no_grad():
            pos, _ = modal.closed_loop_rollout(
                warm, ref, policy, STEPS,
                generator=torch.Generator(device=dev).manual_seed(0),
            )  # fmt: skip
        err = (pos - ref).double()  # [B, T, 3]
        tail = err[:, -SEG:]
        static = tail.mean(1)  # offset per row and axis
        wobble = tail - static[:, None]
        first = (
            (
                err[:, 1000 : 1000 + SEG]
                - err[:, 1000 : 1000 + SEG].mean(1, keepdim=True)
            )
            .pow(2)
            .mean((1, 2))
            .sqrt()
        )
        last = wobble.pow(2).mean((1, 2)).sqrt()
        growth = (last / first.clamp_min(1e-6)).median()
        # Dominant tone of the tail's varying part, over all rows and axes.
        spec = torch.fft.rfft(wobble, dim=1).abs().pow(2).sum((0, 2))
        freqs = torch.fft.rfftfreq(SEG, 1 / RATE)
        spec[0] = 0
        k = int(spec[1:].argmax()) + 1
        share = float(spec[k - 1 : k + 2].sum() / spec.sum())
        p95 = tail.abs().amax(-1).amax(-1).quantile(0.95)
        name = ck.split("/")[-1][:44]
        offset = float(static.abs().amax(-1).median())
        print(
            f"{name:44s} tail P95 {float(p95):6.2f} nm | static offset "
            f"median {offset:5.2f} nm | varying RMS median "
            f"{float(last.median()):5.2f} nm, growth last/first "
            f"{float(growth):4.2f} | dominant tone {float(freqs[k]):6.0f} Hz "
            f"({100 * share:.0f}% of varying power)",
            flush=True,
        )


if __name__ == "__main__":
    main()
