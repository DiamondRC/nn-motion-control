# Evaluate a controller

A controller is only worth exporting if it beats the deployed one where it matters, without new weak spots. This guide lists the checks in the order they are usually run. Each is a command or a script that takes one or more checkpoints, the first being the reference to compare against.

Run every check in strict float32 (all CLI commands and the scripts below do so). Run them from the repository root.

## 1. The controller suite

```bash
python -m nn_motion_control evaluate-controllers \
    examples/deltabot/runs/frozen/<reference>.pth \
    examples/deltabot/runs/frozen/<candidate>.pth \
    --noise-capture data/runs/noise/20261008-112637/noise.h5 \
    --out suite_<candidate>
```

The suite runs holds near and far from rest, every reference family, a long endurance case and a recorded hardware trajectory, all under measured noise, with the PandA PID as a baseline. `report.md` gives per-case median and 95th-percentile error and the number of lost (diverged) rows. Use the `--suite-config` of a modal-plant controller config to judge on the modal plant.

## 2. The stage's line passes

```bash
python examples/deltabot/scripts/session_lines.py \
    --pack models/screen_20261216/pack \
    examples/deltabot/runs/frozen/<reference>.pth \
    examples/deltabot/runs/frozen/<candidate>.pth
```

This runs every line pass of a janus session (six directions at 0.5, 1.5 and 3 mm/s, entered from rest as on the stage) on the modal plant with the deployed timing, and reports janus's own segment metrics:

- `e_rms`: the error on the driven axis
- `e80` and `e200`: the error in the 70-90 Hz and 150-250 Hz bands.

It also reports the worst line, the sum over lines and any line past the stage-trial bar. These numbers match janus's bit-exact replays within about 1 nm, so they predict janus's screening. They understate the 200 Hz band on hardware by 1.5 to 3.4 times.

The replay pack comes from janus (see [Data formats](../reference/data-formats.md#session-replay-pack)).

## 3. Holds

Holds matter more than mid-move peaks. Two scripts check them:

```bash
python examples/deltabot/scripts/long_hold.py <reference>.pth <candidate>.pth
python examples/deltabot/scripts/noisy_hold.py <reference>.pth <candidate>.pth
```

- `long_hold.py` holds 32 seeds for 1.2 s without noise. It reports the tail error, any static offset, whether the residue is growing or decaying, and its dominant frequency. A growing envelope or a strong tone near 61 Hz, 80 Hz or 200 Hz is a red flag.
- `noisy_hold.py` holds with all three axes under the measured noise. It reports per-axis hold RMS and the share of the error in 50-70 Hz, where the stage's lightly damped y mode sits. On the stage, three-axis holds can be several times worse than single-axis ones, and this is the check that catches it.

Judge holds over at least 12,000 ticks. Shorter windows catch a controller still settling.

## 4. The deployed (integer) controller

`examples/deltabot/reports/characterisation/deployed_check.py`, where present, compares the float controller, the float controller with whole-count commands, and the bit-exact integer controller on the suite. Quantisation should cost under a few percent.

## 5. Send it for screening

A candidate that passes is exported (see [Export to the FPGA](export-to-fpga.md)) and sent to janus for bit-exact screening against the deployed controller, and only then for a stage trial.
