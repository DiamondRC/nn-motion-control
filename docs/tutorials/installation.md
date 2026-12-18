# Getting started

This tutorial sets up a working environment, runs the tests and makes a first short run of each kind of tool. It takes about half an hour, most of it the container build.

## 1. Open the development container

The project is developed in a VS Code development container (`.devcontainer/`) built on NVIDIA's PyTorch image (`nvcr.io/nvidia/pytorch:25.12-py3`). The image provides Python, CUDA and a PyTorch build matched to the GPU. PyTorch is deliberately not a dependency in `pyproject.toml`: installing it from PyPI would replace the NVIDIA build.

1. Clone the repository next to any related repositories. The container mounts the parent directory at `/workspaces`.
2. Open the folder in VS Code and choose **Reopen in Container**.
3. On first creation the container runs `uv sync`, which creates a virtual environment in `/cache` and installs the project and its development tools in editable mode. The environment is already on `PATH`, so there is no need to activate it or to prefix commands with `uv run`.

Check it worked:

```bash
python -m nn_motion_control --help
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Without the container, use Python 3.11 or later, install a PyTorch build for your hardware first, then `pip install -e .[dev]`.

## 2. Run the checks

```bash
pytest                         # the test suite, about 10 minutes, no GPU or data needed
ruff check                     # lint
pyright src/nn_motion_control  # types
```

The tests build tiny synthetic datasets, so they pass on a fresh clone. The same checks run in CI (`.github/workflows/ci.yml`) and as pre-commit hooks. Install the hooks with `pre-commit install`.

## 3. Get the data

Datasets, checkpoints and hardware captures are not in git. Obtain the hardware captures from the stage team, place them under `data/runs/` at the repository root, and build the dataset:

```bash
python -m nn_motion_control build-dataset examples/deltabot/datasets/panda_10k.json
```

This writes `examples/deltabot/data/panda_10k.h5` (about 10 GB, a few minutes). See [Data formats](../reference/data-formats.md) for what goes where. Obtain trained checkpoints, at least the plant champion and the deployed controller, the same way, and place them at the paths in `examples/deltabot/champions_system_panda_10k.json`. Check with:

```bash
python -m nn_motion_control champions --system examples/deltabot/system_panda_10k.toml
```

## 4. A first look at each tool

Evaluate the plant champion's drift over a horizon:

```bash
python -m nn_motion_control horizon examples/deltabot/configs/plant_panda_10k_tcn_linskip_fp32.json
```

Run the controller suite on the deployed controller:

```bash
python -m nn_motion_control evaluate-controllers \
    examples/deltabot/runs/frozen/deltabot_panda_10k_controller_ws_v13t_band200.pth \
    --out first_suite
```

Then open `first_suite/report.md`.

Export it as the FPGA would run it:

```bash
python -m nn_motion_control export-fpga \
    examples/deltabot/runs/frozen/deltabot_panda_10k_controller_ws_v13t_band200.pth \
    --out first_export
```

Commands run without a config open an interactive picker.

## Where next

- [Core concepts](../explanations/concepts.md) if the control vocabulary is new.
- [Deltabot status](../explanations/deltabot-status.md) for where the work stands.
- [Train a controller](../how-to/train-a-controller.md) to make a new one.
