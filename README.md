[![CI](https://github.com/DiamondRC/nn-motion-control/actions/workflows/ci.yml/badge.svg)](https://github.com/DiamondRC/nn-motion-control/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)

# nn_motion_control

A framework for building neural-network motion controllers and deploying them on PandA FPGA devices.

It covers the whole path from hardware data to a controller running on the FPGA:

1. **Datasets** built from recorded hardware captures.
2. **Plant models**: learned simulators of the stage being controlled.
3. **Controllers**: small neural networks trained in closed loop against a plant model, with stability, robustness and vibration penalties.
4. **Evaluation** against a PID baseline, recorded trajectories and the stage's own test sessions.
5. **Export** to a bit-exact fixed-point model, VHDL constants and test vectors for the FPGA design.

The first system built with it is the deltabot, a three-axis flexure stage positioned to nanometres. Its controller runs on the stage today.

| Source | <https://github.com/DiamondRC/nn-motion-control> |
| :---: | :---: |
| Documentation | `docs/` (build with `tox -e docs` or `sphinx-build docs build/html`) |
| Releases | <https://github.com/DiamondRC/nn-motion-control/releases> |

## Quick start

Inside the development container (see the getting-started tutorial):

```bash
pytest                                                  # hermetic tests, no GPU or data needed
python -m nn_motion_control --help                      # every command
python -m nn_motion_control model examples/deltabot/configs/plant_panda_10k_tcn_linskip_fp32.json
python -m nn_motion_control controller examples/deltabot/configs/controller_panda_10k_tcn_workspace_v14c.json
python -m nn_motion_control export-fpga <controller.pth> --out <dir> --vectors --hdl-dir <dir>
```

Datasets, checkpoints and hardware captures are not in git and must be obtained separately.

<!-- README only content. Anything below this line won't be included in index.md -->

See the documentation in `docs/` for:

- a getting-started tutorial and a plain-language introduction to the control concepts
- how-to guides for datasets, plant and controller training, evaluation, FPGA export, champions and the DGX Spark
- explanations of the architecture, controller training, the deployment pipeline and the deltabot's current status
- the CLI, configuration and data format references.
