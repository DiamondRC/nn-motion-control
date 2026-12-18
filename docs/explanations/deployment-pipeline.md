# Deployment pipeline

A trained controller is a PyTorch checkpoint, but on the stage it runs on a PandA FPGA in fixed-point integer arithmetic. This page explains how one becomes the other, and how each step is checked so that what runs on the stage is exactly what was trained and screened.

## Overview

```text
controller checkpoint (.pth)
   │  export-fpga
   ▼
integer controller (deploy/fixed_point.py)  ──▶  manifest, weights, constants, test vectors
   │                                                   │
   │                                     ┌─────────────┴─────────────┐
   ▼                                     ▼                           ▼
closed-loop simulation          VHDL design + cocotb         janus bit-exact model
(this repository)               (vhdl-panda-motion-          (janus-motus): session
                                 controllers): replays        replays, then the image
                                 the vectors bit-exactly      is built and flashed
```

Three implementations of the same controller exist: the integer model in this repository, the VHDL design that runs on the FPGA, and janus's own bit-exact model. All three are tested against the same exported **test vectors**, recorded closed-loop runs of the integer model. If all three reproduce the vectors exactly, a result measured in one is a result for the others.

## The integer controller

`deploy/fixed_point.py` defines the controller as the FPGA computes it. Every quantity is a signed integer with a fixed binary point: positions at 10 fraction bits of a nanometre, commands at 8 fraction bits of a DAC count, network inputs at 12 bits, and so on. Every product is rescaled by an integer multiplier and a right shift, rounded half away from zero, and saturated. The tanh is a 1024-segment piecewise-linear table. Weights are 16-bit, hidden activations 24-bit.

Because quantisation was simulated during training (`quant` in the config), the integer controller tracks the float one closely. Check this with the deployed-controller comparison described in [Evaluate a controller](../how-to/evaluate-controllers.md).

## The export

`python -m nn_motion_control export-fpga <checkpoint> --out <dir> [--vectors] [--hdl-dir <dir>]` writes:

| File | Purpose |
|---|---|
| `manifest.json` | Every integer constant and format: input slots and normalisation, layer shapes and rescales, the error memory, the history spec, the tanh table, the hold feedforward and the safe range. |
| `layer*_weights.mem`, `layer*_bias.mem`, `tanh_*.mem` | Memory initialisation files, one word per line. |
| `vectors/*.txt` | With `--vectors`: closed-loop runs of the integer model under measured noise, one take-over line, then one line per tick (position and reference in, command and DAC word out). |
| `<hdl-dir>/nn_consts.vhd`, `weights_lane*.mem` | With `--hdl-dir`: the VHDL constants package and the lane-banked weight memories the FPGA design reads. |

For exchange with janus, the exports are packaged per controller as `<name>/{hdl, vectors, checkpoint.pth, export.json, export_manifest.json, provenance.json}`. A checkpoint saved by anything other than the trainer must be re-saved with `save_controller_checkpoint` first, so that its bundled weight table and sidecar describe its own weights.

## The VHDL design

The design lives in the vhdl-panda-motion-controllers repository (`src/nn/`). `nn_controller` computes, each enabled tick: features, the error memory, the input history (`nn_history`), normalisation, the network on a shared multiply-accumulate engine, and the output stage. The constants come from the generated `src/nn/generated/nn_consts.vhd`. The cocotb test `tb/nn/test_nn_controller.py` replays exported vectors and requires every command and DAC word to match exactly. It also checks the measured cycles per tick against the design's own cost report. Expect each replay to take about an hour in GHDL.

To build a new controller into the design, regenerate `src/nn/generated/` with `export-fpga --hdl-dir` and rerun the replay.

## Screening and the stage

New controllers reach the stage only through janus, the stage team's tool, in this order:

1. **Simulation screening.** janus replays the controller bit-exactly on the modal plant against the stage's recorded session references (line passes in every direction and speed, injection sessions, three-dimensional paths). Its results agree with this repository's simulation within about 1 nm on the same references.
2. **Acceptance bar.** The candidate is compared line by line with the current deployed controller. The bar used for the December 2026 trial: no line worse than the larger of 1.5 times the deployed controller's error and the deployed controller's error plus 100 nm, with holds and pass error within about 20 percent.
3. **Image build and flash.** janus builds a PandA image with the new weights and flashes it. This always needs a person's approval.
4. **Stage sessions.** The same sessions run on the hardware, with a watchdog that stops the stage on large errors.

A replay pack of session references and janus traces, used to make this repository's simulation match janus, is described in [Data formats](../reference/data-formats.md).
