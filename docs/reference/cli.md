# Command-line reference

`nn_motion_control` is driven from a single command-line program:

```bash
python -m nn_motion_control <command> [options]
```

Run every command from the repository root. Default paths (for example `data_analysis/` and the PandA capture paths under `data/runs/`) are resolved against the working directory, and paths inside configs are resolved relative to the config file. Commands that train, simulate or evaluate a model use the GPU when CUDA is available and fall back to the CPU otherwise. Every command starts in strict float32 precision, even when the environment enables TF32. A training config can opt back in to TF32.

Run `python -m nn_motion_control <command> --help` for the options of a single command. The top-level program also accepts `--version` (print the version and exit), `--install-completion` and `--show-completion` (shell tab completion).

## Key terms

- **Stage**: the physical 3-axis positioning mechanism being controlled (the deltabot in `examples/deltabot/`).
- **Plant model**: a learned neural-network model of how the stage moves in response to commands. It is trained on recorded hardware data and then used as a simulator.
- **Controller**: a small neural network that decides which command to send to the stage at each tick, so that the measured position follows a reference trajectory. Controllers are trained against a plant model, not against the hardware.
- **SystemSpec**: the `system*.toml` file that describes the stage: axes, signal channels, sample rates and safety limits.
- **Config**: a JSON file in `examples/deltabot/configs/` that defines one trainable artifact (a plant or a controller): its architecture, data and training settings. The `model_name` and `run.out_dir` fields decide where outputs go.
- **Checkpoint**: the saved model bundle (`.pth`), holding weights, normalisation statistics and provenance. A config's checkpoint lives at `<out_dir>/<model_name>/<model_name>.pth`, typically `examples/deltabot/runs/<model_name>/<model_name>.pth`.
- **Champion**: the current best model for a role (`plant` or `controller`), recorded in a registry file such as `examples/deltabot/champions_system_panda_10k.json`. A config can reference `champion:plant` instead of a hard-coded path.
- **Free-run (rollout)**: running a plant on its own predictions for many steps, as a simulator does. **Teacher-forced** (one-step) prediction instead feeds in the true recorded state at every step.
- **FRF (frequency response function)**: how much a system amplifies and delays a sine-wave input at each frequency.
- **DAC counts**: the units of the raw command sent to the stage's drive electronics.
- **PandA**: the data acquisition and control hardware used on the rig. **PID**: the classical feedback controller that the rig runs today and that learned controllers are compared against.
- **Hold**: keeping the stage still at a set point. **Command thrash**: a command that oscillates rapidly while the position barely changes.

## Interactive selection

Commands whose config argument is shown as optional (`model`, `horizon`, `analyse`, `characterise`, `compare`, `plant-frf`, `reliability`, `controller`, `resource`, `track`) open a terminal picker when the argument is omitted. The picker lists every `configs/*.json` and `examples/*/configs/*.json`, with champions first. `reliability` and `track` also prompt for their options and save the answers to `.nnmc_prefs.json` in the working directory, offering to reuse them next time. When stdin is not a terminal (scripts, CI), omitting the argument is an error, so always pass the path in automation.

## Output locations at a glance

| Output | Location |
|---|---|
| Checkpoint | `examples/deltabot/runs/<model_name>/<model_name>.pth` (plus `.norm.json` or `.export.json` sidecars) |
| Training logs, config snapshot, preflight report | `examples/deltabot/runs/<model_name>/history/` |
| Per-model evaluation outputs | `examples/deltabot/runs/<model_name>/eval/` |
| Dataset analyses and cross-model reports | `data_analysis/...` under the working directory |
| Champion registry | `examples/deltabot/champions*.json` |

---

## Datasets

### `build-dataset`

Builds a training dataset (an HDF5 file, schema v3) from raw open-loop PandA captures. A build spec JSON lists which capture folders to include, how to split them into train, validation and test, the resampling rate, anti-alias filter and the stage's mechanical stops. Use it when new hardware captures arrive or the split changes. Captures with a frozen interferometer are dropped, and segments that touch a stop are held apart in a separate group.

```text
python -m nn_motion_control build-dataset SPEC [--overwrite | --no-overwrite]
```

| Option | Type / default | Meaning |
|---|---|---|
| `SPEC` | path, required | Build spec JSON, for example `examples/deltabot/datasets/panda_10k.json`. |
| `--overwrite / --no-overwrite` | flag, `--overwrite` | Replace an existing output file. With `--no-overwrite` the build stops if the output exists. |

- **Reads**: the spec, and the captures under its `runs_root` (typically `data/runs/`).
- **Writes**: the spec's `output`, for example `examples/deltabot/data/panda_10k.h5`. The file is built as `<output>.partial` and renamed only on success, so a failed build leaves the previous dataset intact. Prints a JSON summary.
- **Side effects**: replaces the existing dataset by default. Builds are large (several GB) and slow.

```bash
python -m nn_motion_control build-dataset examples/deltabot/datasets/panda_10k.json --no-overwrite
```

### `analyse`

Produces a descriptive report on a dataset: the envelope of positions reached, per-channel statistics and histograms, and how linearly the command maps to position. Use it to sanity-check a new dataset before training on it.

```text
python -m nn_motion_control analyse [SOURCE] [--system PATH] [--out DIR] [--per-axis | --no-per-axis]
```

| Option | Type / default | Meaning |
|---|---|---|
| `SOURCE` | path, optional | A dataset `.h5`, or a config `.json` whose dataset and SystemSpec are used. Omit to pick a config. |
| `--system` | path, empty | SystemSpec for a bare `.h5`. Default: the single `examples/*/system.toml`. Ignored for a config. |
| `--out` | path, `data_analysis/<dataset>` | Output directory. |
| `--per-axis / --no-per-axis` | flag, `--per-axis` | Also write full-size per-axis figures under `per_axis/`. |

- **Reads**: the dataset and SystemSpec.
- **Writes**: `report.md` and SVG figures in the output directory.

Note: when passing a bare `.h5`, the default SystemSpec is found by globbing `examples/*/system.toml`, which matches only `system.toml` itself. For the PandA datasets, pass a config or `--system examples/deltabot/system_panda_10k.toml`.

```bash
python -m nn_motion_control analyse examples/deltabot/configs/plant_panda_10k_tcn.json
```

### `characterise`

Runs a signal-characterisation battery on a dataset: how much data there is, how complex the signals are (effective dimension, spectrum, entropy, dynamics) and physics consistency checks. Use it to understand what a plant model has to learn, and as the data baseline that `compare` measures a plant against.

```text
python -m nn_motion_control characterise [SOURCE] [--system PATH] [--out DIR]
```

| Option | Type / default | Meaning |
|---|---|---|
| `SOURCE` | path, optional | A dataset `.h5` or a config `.json`, as for `analyse`. |
| `--system` | path, empty | SystemSpec for a bare `.h5`, as for `analyse`. |
| `--out` | path, `data_analysis/<dataset>/characterisation` | Output directory. |

- **Reads**: the dataset and SystemSpec.
- **Writes**: `report.md`, `psd.svg`, `bode.svg` and `d2_saturation.svg` in the output directory.

```bash
python -m nn_motion_control characterise examples/deltabot/configs/plant_panda_10k_tcn.json
```

---

## Plant models

### `model`

Trains a model from its config, then tests it on the held-out split. This is the main entry point for training a plant model. If the config has a `rollout` block, the model is trained by free-running it over many steps instead of one-step prediction, and the separate test step is skipped (use `horizon` afterwards).

```text
python -m nn_motion_control model [CONFIG]
```

| Option | Type / default | Meaning |
|---|---|---|
| `CONFIG` | path, optional | Plant config JSON. Omit to pick. |

- **Reads**: the config, its SystemSpec, its dataset, and an optional `run.init_checkpoint` to warm-start from.
- **Writes**: the checkpoint `runs/<model_name>/<model_name>.pth` (best epoch), and under `history/` a timestamped log, a snapshot of the config (`<timestamp>.config.json`) and loss and test plots.
- **Side effects**: overwrites the existing checkpoint for that `model_name`. On an interactive terminal it then asks whether to record the model as `champion:plant` in the registry beside the SystemSpec (default no).

```bash
python -m nn_motion_control model examples/deltabot/configs/plant_panda_10k_tcn.json
```

### `horizon`

Measures how a trained plant's position error grows as it free-runs further from its last true state. A plant that is accurate one step ahead can still drift badly over hundreds of steps, which matters because controllers are trained inside long simulated rollouts.

```text
python -m nn_motion_control horizon [CONFIG] [--checkpoint PATH] [--steps N] [--max-batches N] [--example-step N] [--early-step N]
```

| Option | Type / default | Meaning |
|---|---|---|
| `CONFIG` | path, optional | Plant config JSON. Omit to pick. |
| `--checkpoint` | path, config's checkpoint | Plant checkpoint to evaluate. |
| `--steps` | int, `256` | Rollout length to evaluate. |
| `--max-batches` | int, `32` | Number of test batches, spread across the whole test set. |
| `--example-step` | int, `0` | Step for the late worked examples. `0` picks a mid-rollout step. |
| `--early-step` | int, `1` | Step for the early (noise-floor) worked examples. |

- **Reads**: config, checkpoint, test split of the dataset.
- **Writes**: logs the error curve in nm, and saves `runs/<model_name>/eval/error_vs_horizon.svg`.

```bash
python -m nn_motion_control horizon examples/deltabot/configs/plant_panda_10k_tcn_rollout.json --steps 512
```

### `plant-frf`

Checks a plant's frequency response: it free-runs the plant on the held-out multisine (sum-of-sines) test records and compares, band by band, the plant's gain and phase with what the real stage recorded. Use it to see over which frequency range the plant is a faithful simulator.

```text
python -m nn_motion_control plant-frf [CONFIG] [--checkpoint PATH]
```

| Option | Type / default | Meaning |
|---|---|---|
| `CONFIG` | path, optional | Plant config JSON. Omit to pick. |
| `--checkpoint` | path, config's checkpoint | Plant checkpoint to evaluate. |

- **Reads**: config, checkpoint, multisine records in the dataset's validation and test splits. Fails if the dataset has none, or the SystemSpec has no `data_rate_hz`.
- **Writes**: prints the report, and writes `runs/<model_name>/eval/frf/frf.json` and `report.md`.

```bash
python -m nn_motion_control plant-frf examples/deltabot/configs/plant_panda_10k_tcn_linskip_fp32.json
```

### `plant-small-signal`

A pass/fail gate on the plant's response to very small commands (a few DAC counts of noise), compared with the stage's measured FRF. Real control spends most of its time making tiny corrections around a hold, so a plant that is right for large moves but wrong for tiny ones will mislead controller training.

```text
python -m nn_motion_control plant-small-signal CONFIG [--out DIR]
```

| Option | Type / default | Meaning |
|---|---|---|
| `CONFIG` | path, required | Plant config JSON. |
| `--out` | path, `runs/<model_name>/eval` | Output directory. |

- **Reads**: config, the config's own checkpoint (there is no `--checkpoint` option), measured FRF.
- **Writes**: `small_signal.md` with a gain table per axis and band, ending in `Gate: PASS` or `Gate: FAIL`.
- **Note**: the gate result is reported in the file and log only. The exit code is 0 either way.

```bash
python -m nn_motion_control plant-small-signal examples/deltabot/configs/plant_panda_10k_tcn_linskip_fp32.json
```

### `plant-static`

A pass/fail gate on the plant's static accuracy: after each held-out point-to-point move, it compares the position where the plant settles with where the real stage settled. A systematic gain error here means the plant thinks the stage moves further (or less far) per unit command than it does.

```text
python -m nn_motion_control plant-static CONFIG [--checkpoint PATH] [--out DIR]
```

| Option | Type / default | Meaning |
|---|---|---|
| `CONFIG` | path, required | Plant config JSON. |
| `--checkpoint` | path, config's checkpoint | Plant checkpoint to evaluate. |
| `--out` | path, `runs/<model_name>/eval` | Output directory. |

- **Reads**: config, checkpoint, held-out moves in the dataset.
- **Writes**: `static_holds.md` with per-axis error, gain error and scatter, ending in `Gate: PASS` or `Gate: FAIL`. As with `plant-small-signal`, the exit code does not reflect the gate.

```bash
python -m nn_motion_control plant-static examples/deltabot/configs/plant_panda_10k_tcn_linskip_fp32.json
```

### `reliability`

Probes how smooth and robust a trained plant's learned mapping is. It measures sensitivity (how much the output changes for a small input change, via the Jacobian and Lipschitz estimates) and fragility when the weights are rounded to 8, 6 and 4 bits, as fixed-point FPGA hardware would. High sensitivity predicts unstable rollouts.

```text
python -m nn_motion_control reliability [CONFIG] [--checkpoint PATH] [--samples N]
```

| Option | Type / default | Meaning |
|---|---|---|
| `CONFIG` | path, optional | Plant config JSON. Omit to pick (also prompts for the options below). |
| `--checkpoint` | path, config's checkpoint | Plant checkpoint to probe. |
| `--samples` | int, `2048` | Number of held-out windows to probe. |

- **Reads**: config, checkpoint, test split.
- **Writes**: results to the log only. The interactive form saves its answers to `.nnmc_prefs.json`.

```bash
python -m nn_motion_control reliability examples/deltabot/configs/plant_panda_10k_tcn_linskip_fp32.json --samples 1024
```

### `compare`

Runs the `characterise` battery on the real data and on signals generated by a plant, both teacher-forced (one step ahead) and free-run, and reports the differences side by side. Use it to find which properties of the real signals (spectrum, complexity, dynamics) a plant fails to reproduce.

```text
python -m nn_motion_control compare [CONFIG] [--horizon N] [--out DIR]
```

| Option | Type / default | Meaning |
|---|---|---|
| `CONFIG` | path, optional | Plant config JSON. Omit to pick. |
| `--horizon` | int, `20000` | Window length in steps driven through the plant. |
| `--out` | path, `data_analysis/<model_name>/comparison` | Output directory. |

- **Reads**: config, its checkpoint, the dataset.
- **Writes**: `report.md` and `psd_compare.svg` in the output directory.

```bash
python -m nn_motion_control compare examples/deltabot/configs/plant_panda_10k_tcn_linskip_fp32.json
```

---

## Controllers

Controller configs name their plant (often as `champion:plant`) and are trained and evaluated in closed loop: the controller drives the plant model, and the plant's output is fed back to the controller.

### `controller`

Trains a controller by back-propagating tracking error through the plant model over simulated rollouts. Weight and activation bit widths are set in the config, so the trained network matches the fixed-point FPGA arithmetic. Before training starts, the preflight checks described under `preflight` run, and in the default `enforce` mode a failing check stops the run.

```text
python -m nn_motion_control controller [CONFIG]
```

| Option | Type / default | Meaning |
|---|---|---|
| `CONFIG` | path, optional | Controller config JSON. Omit to pick. |

- **Reads**: the controller config, the plant config and checkpoint it references, the plant's dataset (for starting states), an optional warm-start checkpoint and optional PID baseline.
- **Writes**: the checkpoint `runs/<model_name>/<model_name>.pth` with an `.export.json` sidecar, and under `history/` a timestamped log and `preflight.md`. Logs the controller's FPGA cost at the end.
- **Side effects**: overwrites the existing checkpoint for that `model_name`. Raises `PreflightError` if a preflight check fails in `enforce` mode. On an interactive terminal it offers to record the model as `champion:controller`.

```bash
python -m nn_motion_control controller examples/deltabot/configs/controller_panda_10k_tcn_workspace_v14c.json
```

### `preflight`

Builds a controller training run (plant, data, starting states, trainer) and runs only its preflight checks, without training. The checks catch configuration mistakes that would otherwise waste a long training run: settings that disagree with the data, references the stage cannot physically follow (judged against the measured FRF), bad starting states, a loss that would rank trivial controllers (for example one that outputs zero) above useful ones, an unbalanced loss, heavy-tailed gradients and saturated activations.

```text
python -m nn_motion_control preflight CONFIG
```

| Option | Type / default | Meaning |
|---|---|---|
| `CONFIG` | path, required | Controller config JSON. |

- **Reads**: the same inputs as `controller`.
- **Writes**: `runs/<model_name>/history/preflight.md` and a timestamped log.
- **Side effects**: exits with `PreflightError` if a check fails and the config's `training.preflight` is `enforce` (the default). With `warn` failures are only reported, and with `off` no checks run.

```bash
python -m nn_motion_control preflight examples/deltabot/configs/controller_panda_10k_tcn_workspace_v14c.json
```

### `resource`

Estimates what a controller config would cost on the FPGA, without training: parameter count, block RAM (BRAM) bits for the weights, DSP (multiplier) cycles, and the highest servo rate the design could run at. Use it to check that an architecture fits before spending time training it.

```text
python -m nn_motion_control resource [CONFIG] [--servo-rate HZ]
```

| Option | Type / default | Meaning |
|---|---|---|
| `CONFIG` | path, optional | Controller config JSON. Omit to pick. |
| `--servo-rate` | float, `0.0` | Servo rate in Hz to score at. `0` uses the config's `servo_rate_hz`. |

- **Reads**: the controller config only.
- **Writes**: nothing. Prints the cost and an `OK` or `X` line per constraint.

```bash
python -m nn_motion_control resource examples/deltabot/configs/controller_panda_10k_tcn_workspace_v14c.json
```

### `track`

Evaluates one trained controller in closed loop on the plant: per-axis tracking error metrics and plots of the motion. Use it to look at how a controller behaves on a chosen reference trajectory.

```text
python -m nn_motion_control track [CONFIG] [--samples N] [--viz-steps N] [--reanchor N] [--no-animate] [--no-show] [--shape NAME] [--seed N]
```

| Option | Type / default | Meaning |
|---|---|---|
| `CONFIG` | path, optional | Controller config JSON. Omit to pick (also prompts for the options below). |
| `--samples` | int, `4096` | Number of rollouts, each started from a quiet hold. |
| `--viz-steps` | int, `512` | Free-run length for the animation and the interactive 3D window. |
| `--reanchor` | int, `0` | Snap the simulated position back onto the reference every N steps, so plant drift cannot accumulate. `0` is a raw free-run, which mixes controller error with simulator drift. |
| `--no-animate` | flag | Skip the GIF animation. |
| `--no-show` | flag | Skip the interactive 3D window (use on headless machines). |
| `--shape` | `config` | Reference trajectory: `config` (the config's own), `spiral`, `helix`, `line`, `step`, `smooth`, `mixed`, `morph` or `sequence`. |
| `--seed` | int, `42` | Seed for the randomised shapes. `step` and `helix` are deterministic. |

- **Reads**: the controller config and checkpoint, the plant and its dataset.
- **Writes**: `runs/<model_name>/eval/<model_name>_track.svg`, `<model_name>_error.svg` and, unless `--no-animate`, `<model_name>_track.gif`. Opens a blocking 3D window unless `--no-show`.

```bash
python -m nn_motion_control track examples/deltabot/configs/controller_panda_10k_tcn_workspace_v14c.json --shape step --no-show
```

### `evaluate-controllers`

The reference scoring suite for controllers. It scores each controller, and the rig's current PID controller as a baseline, on a fixed set of cases: holds near and far from rest, every reference family, a long endurance run and the hardware trajectory from a real PID capture. It reports tracking error, divergence (runaway rows) and command thrash. Use it to decide whether a new controller is better than PID and than previous controllers.

```text
python -m nn_motion_control evaluate-controllers [CONTROLLERS...] [--suite-config PATH] [--pid-capture DIR] [--out DIR] [--pid-gates LIST] [--noise-capture PATH]
```

| Option | Type / default | Meaning |
|---|---|---|
| `CONTROLLERS` | paths, optional | Controller configs (`.json`) or checkpoints (`.pth`). None scores the PID alone. |
| `--suite-config` | path, `examples/deltabot/configs/controller_panda_10k_tcn_workspace.json` | Controller config whose system, plant and starting states define the suite. |
| `--pid-capture` | path, `data/runs/campaign/20261016-142922/closed_loop/drive_x/20261016-151422` | PandA PID capture run. Its `manifest.json` sets the PID gains and its trajectory sets the hardware case. |
| `--out` | path, `data_analysis/controller_suite` | Output directory. |
| `--pid-gates` | text, `always,moving` | Comma-separated PID integral-action variants to score: `always`, `still` or `moving`. Others are rejected. |
| `--noise-capture` | path, empty | Loop-open, zero-command capture whose measured disturbance and sensor noise every controller faces, for example `data/runs/noise/20261008-112637/noise.h5`. Empty runs noise-free. |

- **Reads**: the controllers, the suite config's plant, the PID capture, the optional noise capture.
- **Writes**: `report.md` (one table per case) and `results.json` in the output directory.

```bash
python -m nn_motion_control evaluate-controllers examples/deltabot/configs/controller_panda_10k_tcn_workspace_v14c.json --noise-capture data/runs/noise/20261008-112637/noise.h5
```

### `bench-controllers`

Benchmarks several trained controllers head to head from shared starting states and references: long hold, tracking, step response, rejection of a constant command offset (DAC bias, which mimics a drive offset) and FPGA cost. Every controller tracks the first config's trajectory distribution, retimed to its own servo rate. It is a quicker, narrower comparison than `evaluate-controllers`.

```text
python -m nn_motion_control bench-controllers CONFIGS... [--bias COUNTS] [--out DIR]
```

| Option | Type / default | Meaning |
|---|---|---|
| `CONFIGS` | paths, required | One or more controller configs. |
| `--bias` | float, `10.0` | DAC bias in DAC counts for the step-rejection test. |
| `--out` | path, `data_analysis/controller_bench` | Output directory. |

- **Reads**: each config, its checkpoint and plant.
- **Writes**: `report.md` and `results.json` in the output directory.

```bash
python -m nn_motion_control bench-controllers examples/deltabot/configs/controller_panda_10k_tcn_workspace_v13r.json examples/deltabot/configs/controller_panda_10k_tcn_workspace_v14c.json
```

### `endurance-controllers`

Runs each controller for 30 simulated seconds on a biased hold, a step and bounded trajectories, and reports the error at 0.5, 1, 5, 10 and 30 s. Use it to catch slow instabilities that short training horizons do not reveal.

```text
python -m nn_motion_control endurance-controllers CONFIGS... [--bias COUNTS] [--out DIR]
```

| Option | Type / default | Meaning |
|---|---|---|
| `CONFIGS` | paths, required | One or more controller configs. |
| `--bias` | float, `10.0` | DAC bias in DAC counts for the biased hold. |
| `--out` | path, `data_analysis/controller_endurance` | Output directory. |

- **Reads**: each config, its checkpoint and plant.
- **Writes**: `report.md` and `results.json` in the output directory.

```bash
python -m nn_motion_control endurance-controllers examples/deltabot/configs/controller_panda_10k_tcn_workspace_v14c.json
```

### `compare-controllers`

Runs the `characterise` battery on two controllers in closed loop, one built on an SSM (state-space model) plant and one on a TCN (temporal convolutional network) plant, and compares the controlled position and tracking error with the data, both with and without re-anchoring. It is a fixed two-way comparison: the options name the SSM and TCN configs.

```text
python -m nn_motion_control compare-controllers [--ssm-cfg PATH] [--tcn-cfg PATH] [--horizon N] [--out DIR]
```

| Option | Type / default | Meaning |
|---|---|---|
| `--ssm-cfg` | path, `examples/deltabot/configs/controller_ssm_integral.json` | SSM controller config. |
| `--tcn-cfg` | path, `examples/deltabot/configs/controller_tcn_integral.json` | TCN controller config. |
| `--horizon` | int, `20000` | Closed-loop rollout length in steps. |
| `--out` | path, `data_analysis/controller_comparison` | Output directory. |

- **Reads**: both configs, their checkpoints, plants and data.
- **Writes**: `report.md` and `psd_controllers.svg` in the output directory.

```bash
python -m nn_motion_control compare-controllers --horizon 5000
```

---

## Deployment

### `export-fpga`

Converts a trained controller checkpoint into the fixed-point form the FPGA runs, and writes the files the hardware design loads: a manifest describing every layer's number formats, and memory initialisation (`.mem`) files for the weights, biases and the tanh lookup table. Optionally it also records closed-loop test vectors (inputs and expected outputs from simulation, for checking the hardware implementation bit for bit) and the generated sources for the VHDL design.

```text
python -m nn_motion_control export-fpga CHECKPOINT --out DIR [--vectors | --no-vectors] [--suite-config PATH] [--noise-capture PATH] [--hdl-dir DIR] [--lanes N]
```

| Option | Type / default | Meaning |
|---|---|---|
| `CHECKPOINT` | path, required | Controller checkpoint (`.pth`) to deploy. |
| `--out` | path, required | Output directory. |
| `--vectors / --no-vectors` | flag, `--no-vectors` | Also record closed-loop test vectors on the plant. |
| `--suite-config` | path, `examples/deltabot/configs/controller_panda_10k_tcn_workspace_v13r.json` | Controller config whose plant and starting states the vectors use. Only used with `--vectors`. |
| `--noise-capture` | path, `data/runs/noise/20261008-112637/noise.h5` | Loop-open capture whose measured noise the vectors run under. Only used with `--vectors`. |
| `--hdl-dir` | path, empty | Also write the VHDL design's generated sources here: `nn_consts.vhd`, lane-banked `weights_lane<l>.mem`, bias and tanh `.mem` files and `nn_manifest.json`. |
| `--lanes` | int, `16` | Number of parallel engine lanes the HDL is built for. Only used with `--hdl-dir`. |

- **Reads**: the checkpoint and, with `--vectors`, the suite config's plant and the noise capture.
- **Writes**: in `--out`, `manifest.json`, `layer<i>_weights.mem`, `layer<i>_bias.mem`, `tanh_values.mem`, `tanh_slopes.mem` and, with `--vectors`, a `vectors/` directory. Existing files with the same names are overwritten.

```bash
python -m nn_motion_control export-fpga \
  examples/deltabot/runs/deltabot_panda_10k_controller_tcn_workspace_v13r/deltabot_panda_10k_controller_tcn_workspace_v13r.pth \
  --out build/fpga_v13r --vectors
```

---

## Registry

### `champions`

Lists the champion registry: the current best model per role, with its config, checkpoint, promotion date and the metric that justified it. Each entry is marked `OK` or `MISSING` depending on whether its checkpoint file exists (checkpoints are not tracked in git, so a fresh clone shows them as missing). Champions are recorded interactively at the end of `model` and `controller` runs, and the registry is a small JSON file that can also be edited by hand.

```text
python -m nn_motion_control champions [--system PATH]
```

| Option | Type / default | Meaning |
|---|---|---|
| `--system` | path, none | SystemSpec whose registry to list. Default: every `examples/*/champions*.json`. |

- **Reads**: the registry files and checks the checkpoint paths they name.
- **Writes**: nothing.

```bash
python -m nn_motion_control champions --system examples/deltabot/system_panda_10k.toml
```
