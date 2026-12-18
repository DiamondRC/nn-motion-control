# Architecture

This page describes how the repository is organised and how data flows through it, from recorded hardware captures to a controller running on the FPGA. Read [Core concepts](concepts.md) first if terms such as plant or rollout are unfamiliar.

## The pipeline at a glance

```text
 hardware captures ──build-dataset──▶ HDF5 dataset ──model──▶ plant model ─┐
 (PandA, janus)                       (schema v3)             (checkpoint) │
                                                                           ▼
 modal plant (janus export) ─────────────────────────────▶ controller training
                                                           (controller CLI)
                                                                           │
                                                                           ▼
            stage ◀── PandA FPGA image ◀── VHDL design ◀── export-fpga ◀── controller
                      (other repos)       (vhdl repo)      (fixed point)   checkpoint
```

Every stage is driven by a file:

- a **system spec** (TOML) describes the stage: axes, channels, rates, ranges and safety limits
- a **plant config** (JSON) describes one plant model: its data, architecture and training
- a **controller config** (JSON) describes one controller: its inputs, network, plant, references and training.

Configs refer to channels by name, and the system spec expands them per axis, so configs never hold column lists. A config can refer to a model by role, `champion:plant`, rather than by path. The champion registry resolves the reference (see [Champions](../how-to/manage-champions.md)).

## Package layout

All code lives in `src/nn_motion_control/`.

| Package | Responsibility |
|---|---|
| `core/` | The system spec (`system.py`), plant run config (`config.py`), checkpoint bundles (`checkpoints.py`), the champion registry (`champions.py`), numeric precision switches (`precision.py`) and seeding. |
| `data/` | Reading PandA captures (`panda.py`), building datasets (`capture_ingest.py`), windowed datasets and splits (`dataset.py`, `splits.py`, `loaders.py`), GPU-resident loaders (`device_loader.py`), normalisation, and rollout seeds from recorded closed-loop captures (`capture_seeds.py`). |
| `data_analysis/` | Descriptive analysis and characterisation of datasets: envelope, spectra, linearity, entropy and dynamics measures. |
| `models/` | Plant model architectures: the JSON-built network (`builder.py`), state-space models (`ssm.py`), the decoupled model, and performance variants (`channels_last.py`, `chunked.py`). |
| `plant/` | The plant as a simulator: `plant.py` wraps a trained one-step model and rolls it forward, open or closed loop. `modal.py` is the modal plant with the deployed loop's timing. `rollout.py` holds the steppers. |
| `control/` | Controllers and everything around them: the neural controller and its policy (`controller.py`), the controller config and checkpoints (`config.py`), reference generators (`workspace.py`, `trajectories.py`), stability analysis (`stability.py`), noise models (`disturbance.py`), sensor and DAC models (`hardware.py`), the PandA PID as a baseline (`pid.py`), a linear reference controller (`linear.py`), a recurrent controller variant, and the FPGA resource model (`resource.py`). |
| `training/` | Plant training (`run.py`, `trainer.py`, `rollout.py`), controller training (`control_run.py` orchestrates, `control.py` is the trainer and its loss terms), pre-training checks (`preflight.py`) and noisy hold scoring (`hold_selection.py`). |
| `eval/` | Plant evaluation (one-step, horizon drift, frequency response, small-signal and static gates) and the controller evaluation suite (`controller_suite.py`). |
| `deploy/` | The bit-exact integer controller (`fixed_point.py`), the export (`export.py`), the VHDL constants and memory files (`hdl.py`), and a plain-network variant (`network.py`). |
| `cli/` | Interactive pickers used when a command is run without a config. |
| `__main__.py` | The command-line interface (see [CLI reference](../reference/cli.md)). |

Tests live in `tests/` and are hermetic: they build tiny synthetic data and need neither a GPU nor the real datasets.

## The example instance

`examples/deltabot/` holds everything specific to the deltabot:

| Path | Contents |
|---|---|
| `system*.toml` | System specs. `system_panda_10k.toml` is the current one (PandA data at 10 kHz). |
| `champions*.json` | Champion registries, one per system spec (see [Champions](../how-to/manage-champions.md)). |
| `configs/` | Plant and controller configs, one per artifact. Controller configs are versioned by name (`..._v14c.json`). |
| `datasets/` | Dataset build recipes (JSON) for `build-dataset`. |
| `plants/` | The modal plant directory exported from janus. |
| `runs/` | Training outputs, one folder per model name. `runs/frozen/` holds checkpoints kept on purpose. `runs/fpga/` holds exports. Gitignored. |
| `data/` | Built datasets (HDF5). Gitignored. |
| `reports/` | Investigation notes and analysis scripts. Gitignored, local only. |

The raw hardware captures live outside git, in the top-level `data/` directory (see [Data formats](../reference/data-formats.md)).

## Related repositories

- **vhdl-panda-motion-controllers**, checked out under `info/`: the VHDL design of the controller for the PandA FPGA, with cocotb testbenches that replay this repository's exported test vectors bit for bit.
- **janus-motus**, the stage team's tool: it runs hardware sessions on the stage, exports the modal plant, and replays candidate controllers bit-exactly against recorded session references before they are allowed on the stage.

See [Deployment pipeline](deployment-pipeline.md) for how the three fit together.
