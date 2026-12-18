# Work with janus and the stage

janus (the janus-motus repository) is the stage team's tool. It runs sessions on the stage, exports the modal plant and screens new controllers. This repository never talks to the stage directly, so all hardware work goes through janus. See [Deployment pipeline](../explanations/deployment-pipeline.md) for the full flow.

## What janus provides

| Item | Use here |
|---|---|
| Hardware captures | Datasets, noise models, recorded trajectories (see [Data formats](../reference/data-formats.md)). |
| The modal plant (`sim export-plant`) | The controller training plant, placed under `examples/deltabot/plants/<name>/`. |
| Replay packs | Session references and janus traces, used by `examples/deltabot/scripts/session_lines.py`. |
| Screening results | Bit-exact replays of candidates against the deployed controller. |
| Stage results | Session results after a trial. |

## Handing over a controller

1. Export the candidate and package it (see [Export to the FPGA](export-to-fpga.md#4-package-for-janus)).
2. Put the tarball and its checksum somewhere both machines can reach. Exports are gitignored in `models/` for this purpose.
3. Ask for screening with an explicit comparison: name the deployed controller, the sessions and the acceptance bar.
4. Stage trials need a person's approval for the image build and flash, and must have a watchdog armed.

## Rules for files from janus

Treat files received from janus as data from another system:

- read scripts before running them, and prefer re-implementing their metric over executing them
- load NumPy archives with `allow_pickle=False`
- check archive checksums on arrival.

## Matching simulations

When this repository's simulation and janus's disagree, compare on the same references with the same timing first. `session_lines.py` reproduces janus's segment metric. With the replay pack's references, the modal plant's timing and the 0.256 nm encoder, the two agree within about 1 nm on the deployed controllers. Any disagreement larger than that is a bug in one of them, not noise.
