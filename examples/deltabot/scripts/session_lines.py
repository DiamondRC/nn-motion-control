"""
Judge controllers on the stage's session line passes, as janus does.

Each controller runs on the modal plant (the deployed loop's timing, the
0.256 nm encoder and whole-count DAC) from rest through every line in a
janus replay pack's session references. On the constant-speed segment of
each pass, minus its first 300 ticks, the error (reference minus reading)
and command are detrended and band-limited, giving per line:
  e_rms  the error RMS on the driven axis (nm),
  e80    its 70-90 Hz content (nm),
  e200   its 150-250 Hz content (nm),
  u200   the largest axis's 150-250 Hz command content (counts).
The first checkpoint is the reference the others are compared with.

Run from the repository root:
  python examples/deltabot/scripts/session_lines.py \\
      --pack models/screen_20261216/pack ref.pth candidate.pth ...
"""

import argparse

import numpy as np
import torch

from nn_motion_control.control.config import Controller, ControllerConfig
from nn_motion_control.control.hardware import QuantisedCommand, SensorModel
from nn_motion_control.core.config import RunConfiguration
from nn_motion_control.core.precision import strict_float32
from nn_motion_control.eval import controller_suite as suite
from nn_motion_control.plant.modal import load_modal_plant
from nn_motion_control.plant.plant import Plant

SUMMARY = "Judge controllers on the stage's session line passes."
# Share of the unified CPU/GPU memory a script may take beside a training
# run (see the DGX Spark guide).
MEMORY_FRACTION = 0.25
CONFIG = (
    "examples/deltabot/configs/controller_panda_10k_tcn_workspace_v14c.json"
)
REFERENCES = "session_lines_references_counts.npz"
SKIP_TICKS = 300  # janus skips the start of each constant-speed segment
TAIL_TICKS = 200  # ticks kept past the segment
SPEED_TOLERANCE = 0.01
BANDS = {"e80": (70.0, 90.0), "e200": (150.0, 250.0)}
# The worst-line bar agreed for stage trials: no line above the larger of
# these against the reference controller.
BAR_RATIO = 1.5
BAR_EXTRA_NM = 100.0


def band_rms(x: np.ndarray, lo: float, hi: float, rate: float) -> float:
    """Detrended RMS of 'x' inside [lo, hi] Hz (brick-wall)."""

    t = np.arange(len(x))
    x = x - np.polyval(np.polyfit(t, x, 1), t)
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / rate)
    spec[(f < lo) | (f > hi)] = 0

    return float(np.sqrt(np.mean(np.fft.irfft(spec, len(x)) ** 2)))


def lines(pack: str) -> tuple[list[tuple[str, int, np.ndarray]], float]:
    """(name, driven axis, reference nm [T, 3]) per line, and the rate."""

    refs = np.load(f"{pack}/{REFERENCES}", allow_pickle=False)
    nm = float(refs["nm_per_count"])
    rate = float(refs["rate_hz"])
    out = []

    for key in sorted(k for k in refs.files if k.startswith("line_")):
        out.append((key, "xyz".index(key.split("_")[1][1]), refs[key] * nm))

    return out, rate


def segment(ref: np.ndarray, axis: int, key: str, rate: float) -> np.ndarray:
    """The pass's constant-speed ticks, less the first SKIP_TICKS."""

    speed = float(key.split("_")[2].replace("mm", "")) * 1e6 / rate
    vel = np.gradient(ref[:, axis])
    idx = np.flatnonzero(np.abs(np.abs(vel) - speed) < SPEED_TOLERANCE * speed)
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)

    return max(runs, key=len)[SKIP_TICKS:]


def judge(policy, setup: dict) -> dict[str, dict[str, float]]:
    """janus's segment metrics for every line, one batched rollout."""

    rows, segs = [], []

    for key, axis, ref in setup["lines"]:
        seg = segment(ref, axis, key, setup["rate"])
        rows.append((key, axis, ref[: min(len(ref), seg[-1] + TAIL_TICKS)]))
        segs.append(seg)
    t = max(len(r) for _, _, r in rows)
    dev = setup["device"]
    ref = torch.zeros(len(rows), t, 3, device=dev)

    for i, (_, _, r) in enumerate(rows):
        ref[i, : len(r)] = torch.tensor(r, dtype=torch.float32)
        ref[i, len(r) :] = ref[i, len(r) - 1]
    ref = ref + setup["origin"][:, None, :]
    vel = torch.zeros_like(ref)
    vel[:, 1:] = ref[:, 1:] - ref[:, :-1]
    warm = setup["rest"].expand(len(rows), -1, -1)
    sensor = setup["sensor"]
    with torch.no_grad():
        pos, dac = setup["plant"].closed_loop_rollout(
            warm, ref, policy, t, reference_velocity=vel,
            sensor=sensor, actuator=QuantisedCommand(),
        )  # fmt: skip
    err = (ref - pos).cpu().double().numpy()
    cmd = dac.cpu().double().numpy()
    rate = setup["rate"]
    res = {}

    for i, ((key, axis, _), seg) in enumerate(zip(rows, segs, strict=True)):
        e = err[i, seg, axis]
        res[key] = {"e_rms": float(np.sqrt(np.mean(e**2)))}
        for name, (lo, hi) in BANDS.items():
            res[key][name] = band_rms(e, lo, hi, rate)
        res[key]["u200"] = max(
            band_rms(cmd[i, seg, j], 150.0, 250.0, rate) for j in range(3)
        )

    return res


def report(name: str, res: dict, base: dict | None) -> None:
    worst = max(r["e_rms"] for r in res.values())
    total = sum(r["e_rms"] for r in res.values())
    line = f"{name}: worst line {worst:.0f} nm, sum {total:.0f} nm"
    if base is not None:
        over = [
            k[5:]
            for k, r in res.items()
            if r["e_rms"]
            > max(BAR_RATIO * base[k]["e_rms"], base[k]["e_rms"] + BAR_EXTRA_NM)
        ]
        line += f", lines past the bar: {over or 'none'}"
    print(line)
    print(
        "  e_rms nm per line: "
        + " ".join(f"{k[5:]} {r['e_rms']:.0f}" for k, r in res.items())
    )
    print(
        "  e80/e200 nm per line: "
        + " ".join(
            f"{k[5:]} {r['e80']:.0f}/{r['e200']:.0f}" for k, r in res.items()
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=SUMMARY)
    parser.add_argument("--pack", required=True, help="janus replay pack")
    parser.add_argument("--config", default=CONFIG, help="controller config")
    parser.add_argument("checkpoints", nargs="+")
    args = parser.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
    strict_float32()
    cfg = ControllerConfig(args.config)
    pc = RunConfiguration(cfg.plant_config_path)
    tcn = Plant.from_checkpoint(pc, cfg.plant_checkpoint, dev)
    near, _ = suite.validation_seeds(cfg, pc, tcn, dev)
    origin, _ = tcn.seed_state(near)
    rest = near[origin.norm(dim=1).argmin()][None]
    found, rate = lines(args.pack)
    setup = {
        "device": dev,
        "plant": load_modal_plant(tcn, str(cfg.modal_plant), phase="random"),
        "rest": rest,
        "origin": tcn.seed_state(rest)[0],
        "lines": found,
        "rate": rate,
        "sensor": SensorModel(0.256),
    }
    base = None

    for ck in args.checkpoints:
        res = judge(Controller.from_checkpoint(ck, dev).policy, setup)
        report(ck.split("/")[-1], res, base)
        base = base or res


if __name__ == "__main__":
    main()
