# Export a controller to the FPGA

This guide turns a trained controller checkpoint into the files the FPGA design and janus need. See [Deployment pipeline](../explanations/deployment-pipeline.md) for the background.

## 1. Make sure the checkpoint is a proper bundle

Checkpoints written by the trainer are ready. A checkpoint produced any other way (for example by an offline fine-tuning script that copied another checkpoint and replaced its weights) still carries the source's bundled weight table and sidecar. Re-save it first:

```python
from nn_motion_control.control.config import (
    Controller, ControllerConfig, save_controller_checkpoint,
)

ctrl = Controller.from_checkpoint("fine_tuned.pth")
cfg = ControllerConfig("examples/deltabot/configs/<the config it was trained with>.json")
cfg.model_name = "<new name>"
save_controller_checkpoint("out/checkpoint.pth", ctrl.net, cfg)
```

## 2. Export

```bash
python -m nn_motion_control export-fpga out/checkpoint.pth \
    --out out/fpga --vectors --hdl-dir out/hdl
```

- `--out` receives the manifest and memory files.
- `--vectors` also records 20 closed-loop test-vector files under measured noise. This takes a few minutes, and must run from the repository root because it reads the suite config and noise capture by relative paths.
- `--hdl-dir` writes `nn_consts.vhd` and the lane-banked weight memories for the VHDL design.

## 3. Check bit-exactness in the VHDL design

In the vhdl-panda-motion-controllers repository, copy the generated `nn_consts.vhd`, the `.mem` files and `nn_manifest.json` into `src/nn/generated/`, and some vector files into `tb/nn/vectors/`. Then run:

```bash
python -m pytest tb/nn/test_nn_controller.py::test_nn_controller
```

Expect about an hour. Every command and DAC word must match. Run the whole suite (`scripts/run_vhdl_tests.sh` and `python -m pytest tb`) before committing changes to the design.

## 4. Package for janus

janus installs each controller from a directory with this layout:

```text
<name>/
  hdl/                   nn_consts.vhd, nn_manifest.json, weights_lane*.mem, *_bias.mem, tanh_*.mem
  vectors/               the test vectors
  checkpoint.pth
  export.json            the checkpoint's sidecar
  export_manifest.json   the manifest from --out
  provenance.json        what it is, what it came from, its training config, the plant, its safe limits
```

Tar each directory and hand it over. Large files cannot be sent through chat sessions, so a person must copy them. Publish a checksum with each tarball: a failed copy once arrived as a file of zeros.
