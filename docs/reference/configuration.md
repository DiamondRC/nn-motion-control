# Configuration reference

`nn_motion_control` is configured entirely through files. Three kinds of file describe a project, and a fourth records which trained models are current:

| File | Format | Parsed by | Describes |
| --- | --- | --- | --- |
| System spec, `examples/<instance>/system*.toml` | TOML | `SystemSpec` (`src/nn_motion_control/core/system.py`) | The machine: axes, signals, rates, safety limits |
| Plant config, `configs/plant_*.json` | JSON | `RunConfiguration` (`src/nn_motion_control/core/config.py`) | One learned plant model: architecture, data, training |
| Controller config, `configs/controller_*.json` | JSON | `ControllerConfig` (`src/nn_motion_control/control/config.py`), training block in `src/nn_motion_control/training/control_run.py` and `src/nn_motion_control/training/control.py` | One learned controller: network, inputs, safety, closed-loop training |
| Champion registry, `champions*.json` beside a system spec | JSON | `src/nn_motion_control/core/champions.py` | The current best model per role |

Every default below is read from the code. A key marked **required** has no default and parsing fails without it.

## Key terms

- **Plant**: the physical stage being controlled. A **plant model** is a neural network trained on recorded hardware data to predict how the stage moves in response to commands. Once trained it is frozen and used as a simulator.
- **Controller**: the small network that decides, at every tick, which command to send so that the measured position follows a reference.
- **Command (DAC)**: the drive signal sent to the stage's amplifiers, in DAC counts on the PandA stage.
- **Axis**: one direction of motion (`x`, `y`, `z` on the deltabot).
- **Channel**: one named signal of the system, such as `position` or `dac`.
- **Window**: the slice of recent history a plant model reads to predict the next step.
- **Rollout**: simulating the model forward over many steps on its own predictions. A **closed-loop rollout** simulates the controller and the plant together over time. The number of steps is the **horizon**.
- **Teacher forcing / scheduled sampling**: feeding the recorded truth instead of the model's own prediction at some rollout steps, to make early training easier.
- **Curriculum**: training that starts with easy, short episodes and lengthens or widens them as training proceeds.
- **Reference**: the trajectory the controller is asked to follow. **Tracking error** is reference minus position.
- **Hold**: keeping the stage still at one position. **Seed**: the recorded window a rollout starts from.
- **Integrator / integral action**: a running memory of past tracking error that lets a controller remove a steady offset.
- **Quantisation**: representing weights and activations as fixed-width integers, as the FPGA does.
- **FRF (frequency response function)**: how much a system amplifies and delays a sine-wave input at each frequency.
- **Loop stability radius**: the magnitude of the slowest pole of the linearised closed loop. Below 1 a disturbance dies away, at or above 1 it does not. Values close to 1 mean slow recovery.
- **Sensitivity peak**: the largest amplification of a disturbance by the closed loop, in dB. Lower means more robust. About 6 dB corresponds to a phase margin near 30 degrees.
- **Checkpoint**: the saved model bundle (`.pth`): weights, fitted normalisation statistics and provenance.

## Path resolution

Relative paths inside a config (`system`, `data`, `run.out_dir`, `run.init_checkpoint`, `plant.config`, `plant.checkpoint`, `modal_plant.dir`, `pid_baseline`, `noise_capture`, `seed_captures.glob`) are resolved against the directory of the config file, not the working directory. Absolute paths pass through unchanged. Paths inside a champion registry are resolved against the registry's own directory.

A trained artifact writes to `<run.out_dir>/<model_name>/`:

- `<model_name>.pth`: the checkpoint.
- `history/`: run logs (and, for controllers, `preflight.md`).
- `eval/`: evaluation plots.

(system-spec)=
## System spec (TOML)

The system spec answers "what am I controlling". Data schema, model input and output sizing, the controller's output clamp and the workspace limits all derive from it. Plant and controller configs reference it through their `system` key.

### Top-level keys

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `name` | string | **required** | Name of the system, for example `"deltabot"`. |
| `axes` | list of strings | **required** | The axes, in order. Must be non-empty and unique. The order fixes the layout of every per-axis column and tensor (axis-major: all of one axis's channels, then the next axis). |
| `servo_rate_hz` | number | none | The controller's deployment rate. Descriptive: the controller's own `controller.servo_rate_hz` is what training uses, and it must equal `data_rate_hz`. A value of `0` is treated as absent. |
| `data_rate_hz` | number | none | The sample rate of the identification dataset, and therefore the plant model's step rate. When set, it is checked against the dataset's recorded `rate_hz` attribute (schema v3 datasets), the controller's `servo_rate_hz` must equal it, and `seed_quiescence.max_speed_per_s` is converted with it. |
| `target` | table | `{}` | The deployment target, see below. |
| `channels` | table of tables | `{}` | The signals, one `[channels.<name>]` table each, see below. |

### `[target]`

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `target.board` | string | none | FPGA part name, for example `"xc7z030"`. Descriptive. |
| `target.clock_hz` | number | none | FPGA fabric clock. Descriptive: the FPGA resource report uses its own hardware model (125 MHz default in `control/resource.py`), not this value. |

### `[channels.<name>]`, keys common to every channel

The table name is the channel name used in plant `inputs`/`targets`. The deltabot uses `position`, `velocity`, `acceleration`, `jerk` and `dac`.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `kind` | string | **required** | `"measured"` (read from a sensor), `"derived"` (computed from another channel) or `"command"` (the drive signal). A controller needs exactly one `command` channel. |
| `per_axis` | bool | `true` | Whether the channel exists once per axis (one dataset column per axis) or once for the whole system. |
| `unit` | string | none | Unit of the stored values. For the measured channel this is the "position unit" used throughout this reference (`"nm"` on the deltabot). Recognised length units for reporting are `nm`, `um`, `mm`, `m`. Checked against the dataset's `position_unit`/`command_unit` attributes when the dataset records them. |
| `label` | string | `"{axis}_{name}"` | Template mapping the channel to its dataset column name. `{axis}` and `{name}` are substituted. A per-axis channel's template must contain `{axis}`, otherwise every axis would collapse onto one column. The deltabot keeps legacy column names such as `"{axis}_pos"` and `"{axis}_DAC_real"`. |

Per-axis fields below accept either a single value, which is broadcast to every axis, or a table keyed by axis (`x = ...`, `y = ...`, `z = ...`). A table must name exactly the system's axes.

### Measured channel keys

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `limits` | `[lo, hi]` or per-axis table | none | Physical travel limits in the position unit (on the PandA spec, the measured end-stop contacts from rest). The workspace reference generator builds its travel box from these, brought in by `reference.margin`. Required when a controller uses a `"workspace"` reference. |
| `resolution` | number or per-axis table | none | Sensor resolution in metres per count (`0.256e-9` for the interferometer). Required, and must be the same on every axis, when a controller uses `training.seed_captures`. |
| `noise_rms` | number or per-axis table | none | Measured position noise in the position unit. Descriptive: parsed but not consumed by training. |

### Derived channel keys

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `from` | string | none | Name of the source channel. Must name an existing channel. |
| `order` | int | none | Derivative order: `1` velocity, `2` acceleration, `3` jerk. The rollout identifies the velocity channel as the derived channel with `order = 1` from the position channel, so that pairing must be declared for rollouts to update velocity. |

### Command channel keys

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `range` | `[lo, hi]` or per-axis table | none | Physical command range. Descriptive. |
| `safe_range` | `[lo, hi]` or per-axis table | none | The clamp on the controller's output, per axis. **Required for any controller.** The controller's final `tanh` is scaled separately on each side, positive outputs to `hi` and negative to `-lo`, so an asymmetric range is honoured exactly. The workspace generator also limits how much of this range a reference may plan to use. Changing it invalidates warm starts from checkpoints saved with the old range. |

### Choosing between system specs

`examples/deltabot/` holds three specs for one stage. `system.toml` is the original PMAC-era spec (200 kHz servo rate, symmetric DAC range). `system_panda_10k.toml` and `system_panda_20k.toml` describe the PandA-driven stage with measured end-stops and asymmetric safe ranges, at the two dataset rates. Each spec owns its own champion registry (see [Champion registry](#champion-registry)).

(plant-config)=
## Plant config (JSON)

A plant config describes one trainable plant model. Train it with `python -m nn_motion_control model <config>`. It never lists dataset columns: `inputs` and `targets` are channel names that the system spec expands per axis.

### Top-level keys

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `model_name` | string | **required** | Artifact name, also the output folder and checkpoint file name. |
| `system` | path | **required** | The system spec this plant belongs to. |
| `data` | path | **required** | The HDF5 dataset. Its recorded rate and units, when present, must match the system spec. |
| `inputs` | list of channel names | **required** | Channels the model reads, for example `["position", "velocity", "dac"]`. Expanded axis-major into concrete columns, so three channels on three axes give 9 inputs. The first layer's input size must equal this count. |
| `targets` | object | **required** | Channels the model predicts, keyed by channel name, see [Targets](#plant-targets). |
| `architecture` | object | **required** | Model structure, see [Architecture](#plant-architecture). |
| `training` | object | **required** | Optimiser and loop settings, see [Training](#plant-training). |
| `rollout` | object | absent | Present: train on multi-step free-running rollouts. Absent: train one-step (predict the next sample only). See [Rollout](#plant-rollout). |
| `run` | object | `{}` | Run scaffolding, see [Run](#plant-run). |
| `role` | string | none | Present in every plant config as `"plant"`, but not read by the code. The champion role is chosen at promotion time. |

(plant-targets)=
### Targets

Each key of `targets` is a channel name, and its value an object:

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `targets.<channel>.form` | string | `"delta"` | `"delta"` predicts the change to the next sample (dataset column suffix `_delta`). `"absolute"` predicts the next sample itself (suffix `_nxt`). All targets must share one form, because the rollout either integrates deltas or takes absolute values. |
| `targets.<channel>.weight` | number | `1` | Loss weight for this channel's columns, applied by `WeightedMSELoss`. |
| `targets.<channel>.predict` | string | none | Legacy. `"next"` means `form: "absolute"`. Ignored when `form` is present. |

The last layer's output size must equal the expanded target count (3 for `position` on three axes).

(plant-architecture)=
### Architecture

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `architecture.window_size` | int | `1` | Samples of history the model sees per prediction. Must be at least 1. For an MLP (first layer `Linear`) the window is flattened and the first `Linear`'s input size is multiplied by it automatically. |
| `architecture.hidden_layers` | list | `[]` | The layer stack, see below. Required unless `decoupled` is given. |
| `architecture.linear_skip` | bool | `false` | Adds a learned linear path from the whole input window to the output, summed with the stack. It starts at zero, so adding it to an existing model changes nothing until it is fitted or trained. Requires a windowed temporal stack (not an SSM) and `training.allow_tf32: false`, because TF32 rounding of the path's large cancelling weights corrupts training. |
| `architecture.freeze_linear_skip` | bool | `false` | Holds the linear path fixed (typically after a least-squares fit loaded through `run.init_checkpoint`), so the stack learns only what the linear path leaves. Only meaningful with `linear_skip`. |
| `architecture.decoupled` | object | absent | Selects the decoupled SSM plant instead of the flat stack, see below. An experiment that did not beat the windowed models, kept for reproducibility. |

#### Layer specification (`hidden_layers`)

Each entry is either a bare string for a layer with no arguments (`"ReLU"`) or a single-key object mapping a layer name to its positional constructor arguments (`{"Linear": [64, 128]}`). The first layer decides the model type: a temporal layer makes a model that reads `[batch, channels, time]`, a `Linear` first makes a windowed MLP.

| Layer | Arguments | Notes |
| --- | --- | --- |
| `Linear` | `[in, out]` (PyTorch `nn.Linear`) | Fully connected. |
| `ReLU` | none | Activation. |
| `Dropout` | `[p]` | |
| `Flatten` | `[start_dim]` | Usually `[1]` after a pooling head. |
| `LayerNorm` | `[shape]` | |
| `Conv1d` | PyTorch `nn.Conv1d` arguments | Temporal. |
| `TemporalConv` | `[in, out, kernel, stride, dilation, dropout]` (dropout defaults to 0.2 when omitted) | One TCN block: two causal, weight-normalised dilated convolutions with a residual connection. Doubling the dilation per block grows the receptive field geometrically. |
| `AdaptiveAvgPool1d` | `[output_size]` | Averages over time, `[1]` collapses the window. |
| `LastFrame` | none | Takes only the last time step. Streaming-friendly alternative to the average pool. |
| `AvgPoolLastK` | `[k]` | Averages the last `k` steps. |
| `DiagSSM` | `[d_in, d_out, d_state, mag_floor]` (`mag_floor` defaults to 0.0) | Diagonal state-space (recurrent) layer. |

#### Decoupled sub-spec (`architecture.decoupled`)

Inputs that are also targets (position) go through a static path, the rest (velocity, command) through a recurrent stack. Each sub-key is a layer list in the format above.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `decoupled.dynamic` | layer list | **required** | Recurrent stack over the non-target inputs. |
| `decoupled.static` | layer list | none | Static path over the current position. |
| `decoupled.head` | layer list | **required** | Readout over the concatenated dynamic and static features. Its last layer sizes the output. |

(plant-training)=
### Training

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `training.batch_size` | int | **required** | Windows per optimiser step. |
| `training.learning_rate` | float | **required** | Optimiser learning rate. |
| `training.optimiser` | string | **required** | Name of a `torch.optim` class, for example `"AdamW"`. |
| `training.loss_function` | string | **required** | A class from `nn_motion_control.training.losses` (`"WeightedMSELoss"`) or `torch.nn`. |
| `training.grad_scaler` | string | **required** | A `torch.amp` class, normally `"GradScaler"`. A controller run also takes its scaler from its plant's config. |
| `training.max_epochs` | int | `1000` | Upper bound on epochs. |
| `training.patience` | int | `100` | Epochs without improvement before early stopping. |
| `training.min_delta` | float | `1e-4` | Relative improvement an epoch must make to count: validation loss must fall below `best * (1 - min_delta)`. `0` accepts any improvement. |
| `training.accumulation_steps` | int | `1` | Batches whose gradients are summed per optimiser step. |
| `training.training_dtype` | string | `"float32"` | A `torch` dtype name: `"float32"`, `"bfloat16"` or `"float16"` (on CPU, `float16` falls back to `bfloat16`). A `float32` run uses strict float32 unless `allow_tf32` is set. |
| `training.allow_tf32` | bool | `false` | Lets a float32 run use TensorFloat-32 matmuls (faster, 10-bit mantissa). Must stay `false` with `linear_skip`. |
| `training.train_ratio` | float | `0.8` | Training share of a dataset that does not assign splits itself. A schema v3 dataset assigns each recording to a split and these ratios are then unused. |
| `training.validation_ratio` | float | `0.1` | Validation share, as above. The remainder is the test split. |
| `training.start_stride` | int | `1` | One-step training only: use every Nth window start, since neighbouring windows overlap almost entirely. Rollout training uses `rollout.start_stride` instead. |
| `training.test_display_num` | int | `3` | Number of example predictions plotted by the post-training test. |
| `training.small_signal` | object | none | Oversamples quiet, small-command windows, see below. |
| `training.linearity_augment` | object | none | Rollout training only: adds scaled copies of windows, see below. |
| `training.dataloader` | object | `{}` | Data loading performance, see below. |

`training.small_signal`: a precision stage spends most of its time holding with a count or so of command activity, which is a sliver of the identification data. This repeats windows in that regime.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `small_signal.band` | `[lo, hi]` | **required** | Command standard deviation range (command unit, largest axis) that counts as small-signal. `0 <= lo < hi`. |
| `small_signal.factor` | int | **required** | How many times each matching window is repeated. `1` disables. |
| `small_signal.span` | int | **required** | Samples, ending at the window's last frame, over which the command standard deviation is measured. At least 2. |

`training.linearity_augment` (rollout training only): replaces part of each batch with copies scaled down about the window's equilibrium, valid examples of the stage's linear small-signal behaviour. Reads `static_gain_nm_per_count` from the dataset.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `linearity_augment.fraction` | float | **required** | Share of each batch replaced, in `(0, 1]`. |
| `linearity_augment.scale` | `[lo, hi]` | **required** | Scale factor range, drawn log-uniformly, `0 < lo <= hi <= 1`. |
| `linearity_augment.weighted` | bool | `false` | Weight each scaled copy's loss by `1 / scale^2` so it counts as much as the original. |

`training.dataloader` (one-step training only, rollout training keeps data on the device):

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `dataloader.num_workers` | int | `0` | Worker processes. |
| `dataloader.prefetch_factor` | int | `2` | Batches prefetched per worker. |
| `dataloader.auto_tune` | bool | `false` | Pick the worker count automatically. |
| `dataloader.cpu_util` | int | `80` | Percentage of CPU cores auto-tuning may use. |

(plant-rollout)=
### Rollout

Present only for rollout (multi-step) training. The model is run forward on its own predictions for up to `horizon` steps and scored on the whole trajectory, which teaches it not to drift. Validation always runs free (no teacher forcing) at the full horizon so epochs are comparable.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `rollout.horizon` | int | **required** | Longest rollout, in steps. |
| `rollout.curriculum_start` | int | `4` | Horizon at epoch 0. The training horizon grows linearly to `horizon` over `curriculum_ramp` epochs. |
| `rollout.curriculum_ramp` | int | `20` | Epochs to reach the full horizon. `0` starts at the full horizon. |
| `rollout.ss_start` | float | `1.0` | Scheduled sampling: probability, per row and step, of feeding the recorded position instead of the prediction, at epoch 0. |
| `rollout.ss_end` | float | `0.0` | Probability at the end of the ramp. `0` is fully free-running. |
| `rollout.ss_ramp` | int | `30` | Epochs over which the probability moves from `ss_start` to `ss_end`. |
| `rollout.step_weight` | float | `0.1` | Weight of an extra term matching per-step increments (the velocity shape), added to the accumulated position error. |
| `rollout.horizon_weighting` | string | `"uniform"` | How steps of the horizon are weighted: `"uniform"`, `"discount"` (near steps weigh more) or `"increasing"` (late steps weigh more). |
| `rollout.axis_weights` | list of floats | none | Per-axis loss weights, normalised to mean 1. |
| `rollout.auto_balance` | bool | `false` | When `axis_weights` is absent, calibrate per-axis weights as the inverse of each axis's error so no axis dominates. |
| `rollout.small_signal_flatness` | object | none | Penalty keeping the temporal stack flat to small same-axis changes, so the linear path alone carries the small-signal response. Needs `linear_skip`. Keys: `weight` (**required**), `counts` (default `1.0`, command RMS of the probe). |
| `rollout.start_stride` | int | `1` | Use every Nth training window start. |
| `rollout.val_start_stride` | int | `1` | Use every Nth validation window start. |
| `rollout.rollout_kind` | string | `"windowed"` | How the model is stepped: `"windowed"` (slide the input window, the default for TCNs), `"streaming"`, `"recurrent"` (carry SSM state) or `"decoupled"` (for `architecture.decoupled`). A streaming rollout is not compiled. |
| `rollout.channels_last` | bool | `true` | Run the temporal convolutions channels-last on CUDA during rollout. Same maths, faster on this hardware. |
| `rollout.compile_mode` | string | `"default"` | `torch.compile` mode for the one-step model inside the rollout. |

(plant-run)=
### Run

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `run.out_dir` | path | `"runs"` | Parent folder of the artifact's output folder. |
| `run.seed` | int | `42` | Seeds every random number generator. |
| `run.verbose_logging` | bool | `true` | Debug-level logging of the model build and environment. |
| `run.compile` | bool | `true` | `torch.compile` the model (CUDA only). |
| `run.compile_mode` | string | `"default"` | `torch.compile` mode for one-step training. `"reduce-overhead"` captures CUDA graphs and drops the ragged last batch. |
| `run.channels_last` | bool | `true` | Channels-last convolutions for one-step training on CUDA. |
| `run.init_checkpoint` | path | none | Checkpoint whose weights initialise the model (warm start or fine-tuning). The warm-started model is validated before the first epoch, so it sets the bar later epochs must beat. |

(controller-config)=
## Controller config (JSON)

A controller config describes one trainable controller. Train it with `python -m nn_motion_control controller <config>`. The controller is trained by **policy gradient through a frozen plant**: closed-loop rollouts of controller plus plant model are differentiated end to end, and only the controller's weights change.

Unlike a plant, a controller does not expand channels: its input count is `len(axes) * (len(features) + integrator taps + 2 * history.taps + recurrent states)` and its output count is `len(axes)`.

### Top-level keys

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `model_name` | string | **required** | Artifact name, output folder and checkpoint name. |
| `system` | path | **required** | The system spec. Supplies axes, the command channel's `safe_range`, position `limits` and `data_rate_hz`. |
| `plant` | string or object | **required** | The frozen plant to train against, see [Plant reference](#controller-plant). |
| `modal_plant` | object | absent | Train and judge on a modal stage model with the deployed loop's timing, see [Modal plant](#controller-modal-plant). |
| `controller` | object | **required** | Network, inputs, safety and training, see the sections below. |
| `run` | object | `{}` | `out_dir` (default `"runs"`), `seed` (default `42`), `init_checkpoint` (default none, see [Warm start](#controller-warm-start)). |

(controller-plant)=
### Plant reference

`plant` takes one of three forms:

| Form | Example | Meaning |
| --- | --- | --- |
| Champion string | `"champion:plant"` | Resolve the role through the champion registry beside the system spec (see [Champion registry](#champion-registry)). Promoting a new plant then flows into the controller without editing the config. |
| Champion object | `{"champion": "plant"}` | Same as the string form. |
| Explicit paths | `{"config": "plant_x.json", "checkpoint": "../runs/x/x.pth"}` | Both keys **required** in this form. |

The plant's own config is loaded too: its dataset supplies the seed windows, normalisation statistics, the measured FRF and static gain, and its `training.grad_scaler` is reused.

(controller-modal-plant)=
### Modal plant

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `modal_plant.dir` | path | **required** when the block is present | A plant export directory containing `model.npz` (the modal stage) and `timing.toml` (the deployed loop's timing). Rollouts then run on this stage instead of the learned plant's one-sample loop. The learned plant still supplies seeds, normalisation and the stability penalty's linearisation, and the robustness term closes the loop on this stage's FRF instead of the measured one. |
| `modal_plant.phase` | `"random"` or int | `"random"` | Where each rollout starts in the encoder's sampling pattern. `"random"` draws a place per row, an integer starts every row at that place. |

### Network shape

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `controller.architecture` | string | `"mlp"` | `"mlp"`: a memoryless network, optionally given memory through the integrator taps and history. `"recurrent"`: a learned per-axis bank of error states feeding the network. The recurrent form was benchmarked in `controller_tcn_recurrent*.json` and supports none of `integral_*`, `error_clip`, `history`, `hold_feedforward` or the `command` feature. |
| `controller.hidden` | list of ints | **required** | Hidden layer widths, for example `[128, 128]`. |
| `controller.quant` | list of objects | **required** | One entry per linear layer, so exactly `len(hidden) + 1` entries. Each has `weight_bits` and `act_bits` (both **required**, at least 2): the fixed-point width of the layer's weights and of its incoming activations, as deployed on the FPGA. Training simulates this rounding. Wider is more accurate and costs more FPGA resources. |
| `controller.recurrent` | object | `{}` | Only with `architecture: "recurrent"`. See the next table. |

`controller.recurrent` (each key optional):

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `recurrent.n_leaky` | int | `2` | Leaky (exponentially forgetting) error states per axis. |
| `recurrent.n_resonant` | int | `2` | Resonant state pairs per axis. |
| `recurrent.leaky_tau_s` | `[lo, hi]` | `[0.001, 0.1]` | Time constant span (s) the leaky states are initialised across. |
| `recurrent.resonant_max_hz` | float | `25.0` | Cap on the resonant frequencies. |
| `recurrent.resonant_tau_s` | float | `0.05` | Initial resonant decay time (s). |
| `recurrent.integrator_tau_s` | float | `0.01` | Time (s) for a constant unit error to charge the integrator to one. |
| `recurrent.anti_windup` | float | `1.0` | How strongly a saturated command bleeds the integrator. |
| `recurrent.readout` | string | `"mlp"` | `"mlp"`, or `"linear+mlp"` for a per-axis linear law with the MLP as a residual. |
| `recurrent.coeff_bits` | int | `16` | Fixed-point width of the recurrence coefficients. |

The recurrent architecture also requires `controller.error_scale`. States per axis are `1 + n_leaky + 2 * n_resonant`.

### Inputs and features

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `controller.features` | list of strings | **required** | Per-axis inputs, in order. Allowed: `position`, `velocity` (from the plant state), `reference`, `reference_velocity` (the demand), `error` (reference minus position), `velocity_error`, `command` (the controller's own previous output, MLP only), `command_residual` (previous command minus the hold feedforward, needs `hold_feedforward`). Inputs are normalised with the plant dataset's statistics. Absolute inputs (`position`, `reference`) make the controller position-dependent, which `hold_feedforward` replaces. |
| `controller.error_scale` | float | none | Normalisation scale (position unit) for the `error` feature and the integrator taps. Without it the workspace position spread is used, which crushes nanometre errors below the fixed-point floor. Set it near the error size the controller must resolve. Required for `recurrent`. |
| `controller.error_clip` | float | none | Soft clip on the tracking error before it reaches the network and integrators: `error_clip * tanh(error / error_clip)`. Linear well inside the limit, saturating smoothly at it, so a large move cannot flood the integrators. MLP only. |
| `controller.history.taps` | int | `0` (no history) | Past samples per axis fed to the network: `taps` past position readings and `taps` past commands, each as a difference from the current value, so the inputs start at 0. MLP only. |
| `controller.history.stride` | int | `1` | Ticks between history samples, so the history spans `taps * stride` ticks. |

### Integrator state

These give the otherwise memoryless MLP the low-frequency memory it needs to cancel a slowly accumulating bias. Each adds one input per axis (a "tap"), after the features. MLP only.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `controller.integral_taus` | list of floats | `[]` | Time constants (s) of leaky integrators: each is an exponential moving average of the tracking error, with per-tick decay `exp(-1 / (tau * servo_rate_hz))`. |
| `controller.integral_time_s` | float | none | Adds a true integral: the running sum of error, gaining `e` every `integral_time_s` for a constant error `e`. Unlike the averages it cannot settle while an error remains. Must be positive and must be given together with `integral_limit`. |
| `controller.integral_limit` | float | none | Clamp on the true integral (position unit) against windup. A large move saturates the sum, which then unwinds slowly, so set it a few times the offset it must cancel. Also used as the integral input's normalisation scale. |
| `controller.integral_output_gain` | float | none | Adds a learnable per-axis direct path `command += gain * integral` beside the network, initialised to this value in command units per position unit per tick (the PID's `ki`). Needs `integral_time_s`. |

### Output mapping and safety

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `controller.servo_rate_hz` | number | **required** | Controller update rate. Must equal the system's `data_rate_hz`, because one controller step is taken per plant step and every per-step quantity (integrator decays, actuator filter, reference speeds) assumes it. |
| `controller.hold_feedforward` | bool | `false` | Adds a fixed feedforward: the command that holds the stage still at the reference, fitted by least squares to the dataset's quiescent holds when training starts. The network then only supplies feedback around it. Needs rollout seeds (`training.seed_quiescence`). MLP only. |
| `controller.sensor.grid` | float | `0.0` (off) | Quantise the position the controller reads to this step (position unit), as the deployed encoder does. `0` or absent lets the controller read the plant's continuous state. |
| `controller.actuator.cutoff_hz` | float | `0.0` (off) | Low-pass the command before the plant sees it, keeping the plant inside its identified band. |
| `controller.actuator.quantise` | bool | `false` | Round the command to whole counts, as the DAC does. |
| `controller.command_backprop_steps` | int | `0` | Training only: how many steps the gradient may flow back through the fed-back previous command. `0` cuts it at every step. |

The output itself is not configurable here: the network's output passes through `tanh` and is scaled per sign to the command channel's `safe_range` in the system spec.

### Training loop basics

These sit directly under `controller`, not under `controller.training`.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `controller.batch_size` | int | **required** | Rollouts per optimiser step. |
| `controller.learning_rate` | float | **required** | Optimiser learning rate. |
| `controller.optimiser` | string | `"Adam"` | A `torch.optim` class name. |
| `controller.max_epochs` | int | `200` | Upper bound on epochs. |
| `controller.patience` | int | `30` | Epochs without validation improvement before early stopping. |
| `controller.min_delta` | float | `0.0` | Relative improvement an epoch must make to count as better. |

The remaining keys live in `controller.training`:

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `training.training_dtype` | string | `"bfloat16"` | `"bfloat16"` or `"float32"`. bfloat16 resolves the plant's normalised position only to tens of nanometres, so nanometre-level control uses `"float32"` (strict, no TF32). |
| `training.linear_plant` | bool | `false` | Train against the plant's linear path alone (plants with `linear_skip`). Rollouts are cheap and gradients do not compound chaotically. Validation and hold selection still use the full plant. |
| `training.preflight` | string | `"enforce"` | Pre-training checks written to `history/preflight.md`: `"enforce"` stops the run on a failed check, `"warn"` logs and continues, `"off"` skips them. |
| `training.pid_baseline` | path | none | A rig drive `manifest.json` holding the PID gains (`pid.gains`). Preflight compares the controller against this PID. |

### Seeds (where rollouts start)

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `training.start_stride` | int | `1` | Use every Nth training seed window. |
| `training.val_start_stride` | int | `1` | Use every Nth validation seed window. |
| `training.seed_quiescence` | object | none | Keep only seeds where the stage is holding still, the condition a controller starts from, rather than mid-excitation transients from the identification data. See below. |
| `training.seed_captures` | object | none | Add seeds from recorded closed-loop captures (mid-scan operating states absent from the open-loop data). See below. |
| `training.seed_curriculum` | object | none | `{"start": radius, "epochs": n}`: training seeds widen geometrically from within `start` (position unit) of rest to the whole travel over `n` curriculum stages. `start` must be positive. |

`training.seed_quiescence`:

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `max_dac` | float | `20.0` | Without `max_dac_ripple`: largest absolute command anywhere in the window. |
| `max_speed` | float | `2.0` | Largest speed at the window's last frame, in position unit per step. |
| `max_speed_per_s` | float | none | The same limit per second. Converted with the system's `data_rate_hz` and takes precedence over `max_speed`. |
| `speed_window` | int | `1` | Above 1, speed is the mean over this many steps, so sensor noise does not decide the test. |
| `max_dac_ripple` | float | none | Accept a steady command at any level (a hold anywhere in the travel): the command's peak-to-peak on every axis stays below this. Replaces the `max_dac` test. |
| `max_pos_ripple` | float | none | With `max_dac_ripple`: the position's peak-to-peak must also stay below this. The span checked is the longer of the window and `speed_window`, which should outlast the slowest resonance period. |
| `bounds` | `[[lo, hi], ...]` per axis | none | Keep only seeds inside this box. With a `"workspace"` reference it is set automatically to the reference's travel box, replacing any configured value. |
| `off_origin_fraction` | float | none | Rebalance seeds so this share, in `(0, 1)`, lies further than `origin_radius` from rest. Needs `origin_radius`. |
| `origin_radius` | float | **required** with `off_origin_fraction` | Distance from rest (position unit, any axis) that counts as off-origin. |

`training.seed_captures`:

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `glob` | string | **required** | Glob (relative to the config, `**` allowed) matching capture files. |
| `max_files` | int | all matches | Use only the first N sorted matches. |
| `axis` | int | `0` | Index of the axis the recorded controller drove. |
| `stride` | int | `64` | Rows between consecutive capture seeds. |
| `val_fraction` | float | `0.1` | Tail share of the capture seeds held out for validation. |

### Horizon curriculum

The rollout horizon grows from `curriculum_start` to `horizon` over `curriculum_ramp` **stages**. Without a gate a stage is an epoch. With `stability_gated_curriculum` the stage only advances after an epoch whose loop passed the gate, so a longer horizon never meets a loop that is not yet stable. The same stage counter drives `reference.amplitude_curriculum` and `seed_curriculum`.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `training.horizon` | int | `32` | Longest training rollout, in steps (ticks). |
| `training.curriculum_start` | int | `8` | Horizon at stage 0. |
| `training.curriculum_ramp` | int | `20` | Stages to reach the full horizon. `0` starts at the full horizon. |
| `training.val_horizon` | int | `horizon` | Validation rollout length. Can exceed the training horizon: a slowly unstable controller looks excellent over a short rollout, so early stopping should see the deployed horizon. |
| `training.curriculum_start_stage` | int | `0` | Stage to start from, used to resume a gated curriculum from a warm start that was verified stable at that stage. Needs `stability_gated_curriculum`. |

### Loss terms

The base objective is `tracking_weight * tracking + velocity_weight * velocity + effort_weight * effort + rate_weight * rate`, each term a mean over rows, steps and axes.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `training.tracking_weight` | float | `1.0` | Weight of position tracking error. |
| `training.huber_delta` | float | `0.0` | Above 0, tracking uses a Huber loss with this threshold (position unit): squared for small errors, linear for large ones, so divergent rollouts do not dominate. |
| `training.tracking_scale` | float | `0.0` | Above 0, tracking uses `log(1 + (error / scale)^2)` instead, so every tenfold of error costs alike and nanometre holds weigh as much as millimetre moves. Takes precedence over `huber_delta`. |
| `training.velocity_weight` | float | `0.0` | Weight of per-step motion versus the reference velocity. |
| `training.effort_weight` | float | `1e-3` | Weight of command magnitude squared. |
| `training.rate_weight` | float | `1e-3` | Weight of the step-to-step command change squared (smoothness). |
| `training.axis_weights` | list of floats | none | Per-axis tracking weights, normalised to mean 1 so the overall magnitude is unchanged. |
| `training.row_error_cap` | float | none | A training row whose largest error over the last `growth_tail` of the rollout exceeds this (position unit) is treated as diverged and left out of the tracking terms, so its exploding gradient cannot dominate. |
| `training.row_grad_bound` | float | none | Bounds each row's gradient through the plant state at every step, so an unstable row cannot outweigh the batch. |
| `training.equilibrium_weight` | float | `0.0` | Weight of a Huber penalty on the loop's predicted steady-state offset at holds. A stable loop can settle away from its reference, and a short horizon barely sees the drift. |
| `training.late_hold_fraction` | float | `0.0` | Share of each training batch, in `[0, 1]`, that first holds without gradients for `late_hold_steps`, then trains from wherever it drifted to. A short horizon otherwise only ever sees a hold's first moments. Needs `late_hold_steps >= 1`. |
| `training.late_hold_steps` | int | `0` | Length of that gradient-free hold, in steps. |

### Stability terms

Two independent mechanisms. **Trajectory growth** reruns part of the batch from a slightly offset start and penalises the offset growing. **Hold stability** linearises the closed loop at hold seeds and penalises its slowest poles.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `training.growth_weight` | float | `0.0` | Weight of the growth penalty `log(1 + relu(growth - 1)^2)`: zero while a perturbation dies away, so a stable but slow loop is not pushed to higher gain. |
| `training.growth_perturb` | float | `10.0` | Starting offset (position unit), applied to every axis across the whole seed window. Must be positive. |
| `training.growth_fraction` | float | `0.25` | Share of the batch rerun perturbed, in `(0, 1]`. |
| `training.growth_tail` | float | `0.5` | Final share of the rollout over which growth is judged, in `(0, 1]`. Also the tail `row_error_cap` reads. |
| `training.growth_min_horizon` | int | `500` | The growth term only runs once the horizon reaches this, because over a short horizon even a stable loop has not yet removed a perturbation. |
| `training.growth_project_s` | float | `0.0` | Above 0, growth is projected this many seconds ahead from how fast the gap changes over the last two quarters of the rollout, catching a slowly unstable mode a short rollout would miss. |
| `training.stability_weight` | float | `0.0` | Weight of the hold stability penalty: each of the leading `stability_modes` poles past `stability_radius` is penalised, measured in units of the margin left below 1. Required (above 0) by `stability_gated_curriculum`. |
| `training.stability_radius` | float | `0.9995` | Pole magnitude past which the penalty starts, in `(0, 1)`. The PandA PID sits at 0.9992 (slowest pole about 0.12 s at 10 kHz). |
| `training.stability_rows` | int | `4` | Seeds linearised per batch. |
| `training.stability_modes` | int | `16` | Leading modes penalised, so pushing one pole down cannot let the next take over. |
| `training.stability_every` | int | `1` | Run the (costly) linearisation on every Nth training batch, its term scaled by N so the average push is unchanged. |
| `training.stability_relative` | bool | `false` | Scale the penalty by a slow running mean of the tracking loss, so it keeps its weight as a longer horizon grows the tracking term, without letting one batch trade stability for its own tracking. |

### Frequency-domain terms

Command energy above the stage's useful bandwidth is chatter or amplified sensor noise. These terms price it directly.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `training.hf_weight` | float | `0.0` | Weight of the command variance above `hf_cutoff_hz`. Too strong a weight freezes the command. |
| `training.hf_cutoff_hz` | float | `200.0` | Cutoff of the high-frequency term. The stage's loop delay caps a practical crossover near 200 Hz. |
| `training.hf_holds_only` | bool | `false` | Apply the term only on rows whose reference never moves, where a quiet command is the right answer. Over every row the cheapest way to cut the term is to stop moving the command. |
| `training.hf_moving_weight` | float | `0.0` | With `hf_holds_only`, a separate (much smaller) weight for the moving rows, damping ringing during motion. Needs `hf_holds_only`. |
| `training.hf_relative` | bool | `false` | Scale the term with the running tracking loss, like `stability_relative`. |
| `training.ring_weight` | float | `0.0` | Weight of position ringing on moving rows: squared band RMS of the tracking error (detrended) in `ring_bands_hz`, worst axis per row. |
| `training.ring_bands_hz` | list of `[lo, hi]` | `[[70, 90], [150, 250]]` | Bands for `ring_weight`: the coupled x/z mode and the 200 Hz ring. |
| `training.ring_hold_weight` | float | `0.0` | The same penalty on hold rows, in `ring_hold_bands_hz`. A hold only rings when something excites it, so this is meant for use with `noise_capture`. |
| `training.ring_hold_bands_hz` | list of `[lo, hi]` | `[[50, 70]]` | Bands for `ring_hold_weight`: the lightly damped y mode near 61 Hz. |
| `training.noise_capture` | path | none | A noise capture from the rig. Training rollouts (not validation) then run under the stage's measured noise, added to the command and to the sensor reading, so a mode the noise excites shows in the loss. |

All frequency terms need `controller.servo_rate_hz`.

### Robustness terms

The learned plant cannot be trusted to show the stability margin a loop needs on the real stage. These terms linearise the controller at a hold and close it on the dataset's **measured FRF** (or the modal stage's FRF with `modal_plant`).

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `training.robust_weight` | float | `0.0` | Weight of the penalty on peak sensitivity above `robust_peak_db`. |
| `training.robust_peak_db` | float | `6.0` | Allowed peak sensitivity (dB). About 6 dB keeps a phase margin near 30 degrees. |
| `training.robust_rows` | int | `4` | Hold seeds linearised per batch. |
| `training.robust_relative` | bool | `false` | Scale the term with the running tracking loss. |
| `training.robust_moving_rows` | int | `0` | Also check up to this many rows still moving at the end of their rollout, since a learned controller's local gain shifts with speed and direction. Needs the robustness term (`robust_weight > 0` or `gate_peak_sensitivity_db`). |
| `training.robust_moving_weight` | float | `robust_weight` | Separate weight for the moving rows. Moving points start far past the target, so at the holds' weight the term can swamp tracking. |

### Gates and rollback

With `stability_gated_curriculum`, after each epoch a held-out check decides whether the curriculum advances. It linearises the loop on 16 validation seeds within the current seed radius and requires every radius below 1 and the median below `gate_radius`, plus each optional check below that is set.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `training.stability_gated_curriculum` | bool | `false` | Advance the horizon, amplitude and seed curricula only after an epoch that passes the gate. Needs `stability_weight > 0`. |
| `training.gate_radius` | float | `stability_radius` | The gate's bound on the median radius, in `(0, 1)`. Kept apart from the penalty's target because a true integral's slow pole sits near 1. |
| `training.gate_hold_error` | float | none | Also require held-out noise-free holds over the stage's horizon to have a median tail error below this (position unit). |
| `training.gate_command_std` | float | none | Also require those holds' median command standard deviation below this (command unit), so the curriculum cannot advance into chatter. Needs `gate_hold_error`. |
| `training.gate_peak_sensitivity_db` | float | none | Also require the peak sensitivity on the measured plant below this (dB). Enables the measured-FRF machinery even when `robust_weight` is 0. |
| `training.gate_family_factor` | float | none | Also require each reference family's validation P95 tail error to stay within this factor (at least 1) of that family's best accepted value. The decision then waits for the epoch's validation. Needs `stability_gated_curriculum` and a `"workspace"` reference. |
| `training.gate_family_floor` | float | `0.0` | Absolute floor (position unit) for the family check: the allowed error is the larger of factor times best and this floor. |
| `training.rollback_factor` | float | none | If any family's P95 exceeds this factor (at least 1) of its best accepted value, restore the last accepted controller and optimiser state and retry the stage at a reduced learning rate. Needs `gate_family_factor`. |
| `training.rollback_lr_factor` | float | `0.5` | Learning-rate multiplier applied on each rollback, in `(0, 1]`. |
| `training.lr_warmup_steps` | int | `0` | Ramp the learning rate from 5% to 100% over this many optimiser steps, at the start of the run and after every rollback. Protects a warm-started long-horizon controller from its first full-rate steps. |

### Checkpoint selection

The trainer saves the checkpoint on validation-loss improvement, as in plant training. A warm-started run is validated before training so the warm start sets the bar. One extra selector is available:

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `training.hold_selection` | object | none | After the warm start and after each stable epoch, score the controller's holds under the stage's measured noise on the full plant, and keep the best as `<model_name>_best_hold.pth`. Needs rollout seeds. |
| `hold_selection.noise_capture` | path | **required** | Noise capture the disturbance spectrum is built from. |
| `hold_selection.rows` | int | `32` | Hold seeds scored per side of rest. |
| `hold_selection.seconds` | float | `1.0` | Length of each scored hold. |
| `hold_selection.origin_radius` | float | `20000.0` | Distance from rest (position unit) that counts as far. |
| `hold_selection.seed` | int | `7026` | Seed of the noise draw, fixed so scores are comparable across epochs. |

(controller-reference)=
### Reference generation

`training.reference` chooses the trajectories the controller learns to follow. `kind` selects the generator.

| `kind` | Use |
| --- | --- |
| `"workspace"` | The current generator. A mix of shape families across the whole travel, sized in seconds and hertz, bounded by the travel box and the command budget. |
| `"step"` | Default when `reference` is absent or has no `kind`. A single step. With the default `amplitude` of 0 this is a pure hold. |
| `"spiral"` | One deterministic spiral or helix. |
| `"mixed"` | A random mix of spiral, line, step and smooth families, in per-step units. Used by the earlier generalist configs. |
| `"line"`, `"helix"`, `"smooth"` | One randomised family from the `mixed` set. |
| `"morph"` | Blends one family into another across the horizon. |
| `"sequence"` | Concatenates families in time. |

#### `kind: "workspace"`

Each row draws a family, a unit shape and a rate, then an amplitude drawn log-uniformly up to the largest the row can realise. That ceiling is the smaller of the room left in the travel box from the seed and the share of command headroom the shape may use, estimated by inverting the stage's dominant mode (fitted to the plant dataset's FRF, corrected above its fit band by the measured FRF). Every shape fades in with a minimum-jerk envelope, so a stage at rest is never asked for a velocity step. Requires the system's position `limits`, three axes and a dataset with an FRF and `static_gain_nm_per_count`.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `reference.margin` | float | `100000.0` | Clearance (position unit) kept from each measured end-stop. The box is further cut to where the static holding command stays within 90% of the safe range. |
| `reference.amplitude` | `[lo, hi]` | `[10.0, 1000000.0]` | Peak excursion range (position unit), drawn log-uniformly so nanometre moves keep a fair share. `0 < lo < hi`. |
| `reference.frequency_hz` | `[lo, hi]` | `[0.5, 300.0]` | Shape rate range (rotation rate, line rate or component frequency), drawn log-uniformly. The upper end is clipped to 300 Hz and to Nyquist. |
| `reference.weights` | object | every family `1.0`, `pass` `0.0` | Relative draw weight per family. Families: `hold`, `move` (minimum-jerk point-to-point), `line` (sinusoid along a direction), `arc`, `spiral`, `helix`, `raster`, `smooth` (sum of sinusoids), `pass` (constant-speed back-and-forth). Unknown names are rejected. Weights must be non-negative and not all zero. `pass` defaults to 0 so older specs draw as they always did. |
| `reference.pass_speed` | `[lo, hi]` | `[500000.0, 3000000.0]` | Speed range of `pass` rows, position unit per second (0.5 to 3 mm/s in nm). |
| `reference.pass_turn_s` | float | `0.02` | Duration (s) of each minimum-jerk start, stop or reversal in a pass. Must be positive. |
| `reference.pass_dwell_s` | float | `0.0` | Hold time (s) between legs of a pass. `0` reverses without stopping. |
| `reference.amplitude_curriculum` | object | none | `{"start": nm, "epochs": n}`: the amplitude ceiling widens geometrically from `start` to `amplitude[1]` over `n` curriculum stages. Validation always uses the full range. |

#### Other kinds

These are in per-step units (position unit, radians per step, position unit per step), so their meaning changes with the servo rate.

| Kind | Key | Default | Meaning |
| --- | --- | --- | --- |
| `step` | `amplitude` | `0.0` | Step size, a scalar or a per-axis list. |
| `step` | `step_at` | `0` | Step at which the step happens. |
| `spiral` | `radius` | **required** | Spiral radius. |
| `spiral` | `angular_step` | `0.1` | Radians per step. |
| `spiral` | `z_rate` | `0.0` | Climb per step on the third axis. |
| `spiral` | `xy` | `[0, 1]` | Axis indices of the spiral plane. |
| `spiral` | `tilt` | none | Random plane tilt: a maximum angle, or `[min, max]` radians. |
| `spiral` | `radius_end` | none | Final radius (the radius ramps to it). |
| `mixed`, `line`, `helix`, `smooth`, `morph`, `sequence` | `radius` | `[50.0, 1500.0]` | Spiral and line radius range. |
| same | `angular` | `[0.002, 0.03]` | Angular rate range (smooth paths reach twice the upper end). |
| same | `z_rate` | `[-30.0, 30.0]` (`helix`: `[10.0, 30.0]`) | Climb-rate range. |
| same | `step` | `[-1000.0, 1000.0]` | Step offset range per axis. |
| same | `smooth_amp` | `[0.0, 300.0]` | Smooth component amplitude range. |
| same | `components` | `3` | Sinusoids per axis in a smooth path. |
| same | `xy` | `[0, 1]` | Axis indices of the spiral plane. |
| `mixed` | `weights` | `[1, 1, 1, 1]` | Draw weights for spiral, line, step, smooth, in that order. |
| `morph` | `from`, `to` | `"spiral"`, `"line"` | The two families blended. |
| `sequence` | `segments` | `["spiral", "line", "step"]` | Families in time order. |
| `sequence` | `durations` | even split | Steps per segment, must sum to the horizon. |

(controller-warm-start)=
### Warm start (`run.init_checkpoint`)

`run.init_checkpoint` loads a saved controller's weights before training. The run is validated first, so the warm start sets the bar. The load is refused unless the checkpoint is a controller with the same:

- `architecture` and `hidden` widths,
- `error_scale`,
- `integral_taus` (as decay factors),
- `safe_range` from the system spec,
- plant checkpoint path. Re-promoting the plant champion therefore breaks warm starts from controllers trained on the old plant.
- true-integral gain, when the checkpoint has one (that is, the same `integral_time_s`),
- history `taps` and `stride`, when the checkpoint has a history,
- relative order of the features both share.

Allowed changes:

- `quant` widths and `error_clip` may change (logged).
- New features may be added. Their first-layer weights start at zero, so the network behaves as the saved one until training moves them.
- A true integral or a history may be added to a checkpoint without one, also at zero weight.
- With `hold_feedforward`, the absolute features `position` and `reference` may be dropped (folded into the first bias at their rest value), and `command` may be replaced by `command_residual`, which inherits its weights.
- A checkpoint with a hold feedforward needs a config with `hold_feedforward`. The saved hold gain is kept over a freshly fitted one.

The feature normalisation travels with the weights, so a warm-started network keeps the scales it was trained with.

(champion-registry)=
## Champion registry

A champion is a label for the current best model of a role (for example `plant` or `controller`). It is a bookkeeping record, not a file link: checkpoints are gitignored, the registry is tracked.

**Location.** Each system spec owns its registry, in the same folder: `system.toml` uses `champions.json`, any other spec uses `champions_<spec stem>.json` (`system_panda_10k.toml` uses `champions_system_panda_10k.json`). Specs sharing a folder therefore never resolve each other's champions.

**Format.** A JSON object keyed by role:

| Key | Type | Meaning |
| --- | --- | --- |
| `<role>.model` | string | The champion's `model_name`. |
| `<role>.config` | path | Its config, relative to the registry. |
| `<role>.checkpoint` | path | Its checkpoint, relative to the registry. |
| `<role>.promoted` | string | Promotion date. |
| `<role>.metric` | string | One-line reason or metric. |
| `<role>.note` | string | Free-form notes. |

**Resolution.** A controller's `"plant": "champion:<role>"` (or `{"champion": "<role>"}`) looks up `<role>` in the registry beside the controller's system spec and uses that entry's config and checkpoint. An unknown role is an error. Role names are free-form: `champions.json` also defines `plant_tcn`.

**Promotion.** After an interactive `model` or `controller` run, the CLI offers to record the new artifact as `champion:plant` or `champion:controller`, writing (or replacing) that role's entry and keeping the others. Nothing is promoted when stdin is not a terminal.

**Listing.** `python -m nn_motion_control champions` lists every `examples/*/champions*.json` and flags missing checkpoints. `--system <spec.toml>` lists only that spec's registry.

## Annotated controller example

`examples/deltabot/configs/controller_panda_10k_tcn_workspace_v14c.json`:

```json
{
  "model_name": "deltabot_panda_10k_controller_tcn_workspace_v14c",
  "system": "../system_panda_10k.toml",
  "run": {
    "out_dir": "../runs",
    "seed": 42,
    "init_checkpoint": "../runs/frozen/deltabot_panda_10k_controller_ws_v14b_stage46.pth"
  },
  "plant": "champion:plant",
  "modal_plant": {
    "dir": "../plants/modal-20261210",
    "phase": "random"
  },
  "controller": {
    "features": ["velocity", "reference_velocity", "error", "command_residual"],
    "hold_feedforward": true,
    "integral_taus": [0.002, 0.006, 0.015],
    "integral_time_s": 0.01,
    "integral_limit": 5000.0,
    "integral_output_gain": 0.0002,
    "history": { "taps": 8, "stride": 5 },
    "hidden": [128, 128],
    "quant": [
      { "weight_bits": 16, "act_bits": 48 },
      { "weight_bits": 16, "act_bits": 24 },
      { "weight_bits": 16, "act_bits": 24 }
    ],
    "servo_rate_hz": 10000,
    "training": {
      "horizon": 5000,
      "curriculum_start": 24,
      "curriculum_ramp": 60,
      "tracking_weight": 1.0,
      "velocity_weight": 0.0,
      "effort_weight": 0.001,
      "rate_weight": 10.0,
      "huber_delta": 100.0,
      "reference": {
        "kind": "workspace",
        "margin": 100000.0,
        "amplitude": [10.0, 1000000.0],
        "frequency_hz": [0.5, 300.0],
        "amplitude_curriculum": { "start": 1000.0, "epochs": 20 },
        "weights": { "hold": 5.6, "pass": 3.0 },
        "pass_turn_s": 0.003,
        "pass_dwell_s": 0.1
      },
      "seed_quiescence": {
        "max_dac_ripple": 10.0,
        "max_pos_ripple": 1500.0,
        "max_speed_per_s": 20000.0,
        "speed_window": 1000,
        "origin_radius": 100000.0,
        "off_origin_fraction": 0.25
      },
      "start_stride": 64,
      "val_start_stride": 16,
      "val_horizon": 10000,
      "growth_weight": 0.0,
      "growth_perturb": 200.0,
      "growth_fraction": 0.25,
      "growth_tail": 0.5,
      "growth_min_horizon": 500,
      "training_dtype": "float32",
      "pid_baseline": "../../../data/runs/campaign/20261016-142922/closed_loop/drive_x/20261016-151422/manifest.json",
      "linear_plant": true,
      "stability_weight": 10.0,
      "stability_rows": 32,
      "stability_every": 3,
      "stability_radius": 0.9995,
      "gate_radius": 0.9997,
      "stability_relative": true,
      "stability_gated_curriculum": true,
      "stability_modes": 16,
      "row_grad_bound": 1000000.0,
      "gate_hold_error": 200.0,
      "curriculum_start_stage": 47,
      "late_hold_fraction": 0.5,
      "late_hold_steps": 8000,
      "hf_weight": 1000.0,
      "hf_holds_only": true,
      "ring_weight": 0.5,
      "gate_command_std": 20.0,
      "gate_family_factor": 2.0,
      "gate_family_floor": 100.0,
      "rollback_factor": 5.0,
      "rollback_lr_factor": 0.5,
      "robust_weight": 1000.0,
      "robust_peak_db": 6.0,
      "robust_rows": 16,
      "gate_peak_sensitivity_db": 14.0,
      "lr_warmup_steps": 300,
      "preflight": "warn"
    },
    "batch_size": 64,
    "max_epochs": 60,
    "patience": 20,
    "min_delta": 0.001,
    "learning_rate": 1.5e-5,
    "optimiser": "Adam",
    "error_scale": 100.0,
    "error_clip": 50000.0,
    "sensor": { "grid": 0.256 }
  }
}
```

The file in the repository is Prettier-formatted, so its line breaks differ. Units: position in nm, command in DAC counts, one step is 0.1 ms at 10 kHz.

| Key | Value | Why |
| --- | --- | --- |
| `system` | `system_panda_10k.toml` | The PandA stage at 10 kHz. Supplies the asymmetric DAC `safe_range`, the measured end-stops and `data_rate_hz = 10000`, which `servo_rate_hz` must match. |
| `run.init_checkpoint` | v14b at stage 46 | Continues the previous version's training. Only valid because architecture, error scale, taps, safe range and plant checkpoint are unchanged. |
| `plant` | `"champion:plant"` | Resolves through `champions_system_panda_10k.json` to `plant_panda_10k_tcn_linskip_fp32.json` and its frozen checkpoint. |
| `modal_plant` | `plants/modal-20261210` | Rollouts and the robustness term use the modal stage with the deployed loop's timing (delay, encoder sampling), with a random encoder phase per row. |
| `features` | velocity, reference velocity, error, command residual | No absolute position or reference: the hold feedforward carries the position-dependent command, so the network sees only relative quantities. |
| `hold_feedforward` | `true` | Fits the holding command per position from quiescent seeds. Required by `command_residual`. |
| `integral_taus` | 2, 6, 15 ms | Three leaky error averages (per-tick decays about 0.951, 0.983, 0.993). |
| `integral_time_s`, `integral_limit` | 10 ms, 5000 nm | A true integral gaining the error every 10 ms (0.01 of the error per tick), clamped at 5 um against windup. |
| `integral_output_gain` | `0.0002` | Starts the direct integral-to-command path at a PID-like `ki` of 0.0002 counts per nm per tick. |
| `history` | 8 taps, stride 5 | Eight past readings and commands, 0.5 ms apart, spanning 4 ms. |
| Inputs | 72 | Per axis: 4 features + 4 integrator taps (3 averages, 1 integral) + 16 history values, times 3 axes. |
| `quant` | 3 entries | One per linear layer (two hidden plus output): 16-bit weights throughout, 48-bit activations into the first layer and 24-bit after. |
| `horizon`, `curriculum_start`, `curriculum_ramp` | 5000, 24, 60 | Horizon grows from 24 steps to 0.5 s over 60 gated stages. |
| `curriculum_start_stage` | 47 | Resumes where v14b was verified stable: the first horizon is `24 + (5000 - 24) * 47 / 60`, about 3922 steps. |
| `val_horizon` | 10000 | Validates over 1 s, twice the training horizon, to expose slow instability. |
| `rate_weight`, `effort_weight` | 10.0, 0.001 | A strong smoothness term, a light effort term. |
| `huber_delta` | 100 nm | Errors above 100 nm count linearly, so a large-move transient does not dominate. |
| `reference.weights` | hold 5.6, pass 3.0 | Holds dominate the draw, constant-speed passes are switched on, all other families keep weight 1. |
| `pass_turn_s`, `pass_dwell_s` | 3 ms, 0.1 s | Sharp starts and stops with a 0.1 s hold between legs, like the rig's line tests. |
| `amplitude_curriculum` | 1 um over 20 stages | Already complete at stage 47, so the full 10 nm to 1 mm range is in use. |
| `seed_quiescence` | ripple limits, 20 um/s, 1000-step speed window | Seeds are steady holds anywhere in the travel (command ripple under 10 counts, position ripple under 1.5 um over 0.1 s), with a quarter of them more than 100 um from rest. |
| `start_stride`, `val_start_stride` | 64, 16 | Subsamples heavily overlapping seed windows. |
| `growth_weight` | `0.0` | Trajectory growth is off. The other `growth_*` values are inert except `growth_tail`, which has no `row_error_cap` to serve here. |
| `training_dtype` | `float32` | Nanometre control needs full float32. |
| `linear_plant` | `true` | Trains on the plant's linear path (the plant has `linear_skip`), with modal timing on top. |
| `stability_*` | weight 10, radius 0.9995, 32 rows every 3rd batch, 16 modes, relative | Hold-stability penalty, scaled with tracking loss. |
| `gate_radius` | 0.9997 | Looser than the penalty target, leaving room for the true integral's slow pole. |
| `gate_hold_error`, `gate_command_std` | 200 nm, 20 counts | A stage advances only if held-out holds are accurate and quiet. |
| `gate_family_factor`, `gate_family_floor` | 2.0, 100 nm | No reference family may get more than twice worse than its best accepted P95 (or 100 nm). |
| `rollback_factor`, `rollback_lr_factor` | 5.0, 0.5 | A family five times worse restores the last accepted state and halves the learning rate. |
| `row_grad_bound` | 1e6 | Caps any single row's gradient through the plant. |
| `late_hold_fraction`, `late_hold_steps` | 0.5, 8000 | Half of each batch first holds for 0.8 s without gradients, then trains from where it drifted. |
| `hf_weight`, `hf_holds_only` | 1000, `true` | Penalises command energy above 200 Hz on holds only. |
| `ring_weight` | 0.5 | Penalises position ringing at 70 to 90 Hz and 150 to 250 Hz during moves. |
| `robust_*`, `gate_peak_sensitivity_db` | weight 1000, 6 dB target, 16 rows, 14 dB gate | Penalises sensitivity peaks above 6 dB on the modal stage's FRF, and refuses to advance past 14 dB. |
| `lr_warmup_steps` | 300 | Gentle restart from the warm start and after each rollback. |
| `preflight` | `"warn"` | Preflight failures are logged but do not stop the run. |
| `error_scale`, `error_clip` | 100 nm, 50 um | Error inputs normalised at 100 nm, softly clipped at 50 um. |
| `sensor.grid` | 0.256 nm | The controller reads interferometer-quantised positions. |
| `learning_rate`, `batch_size` | 1.5e-5, 64 | A small rate for fine-tuning a long-horizon controller. |

## Annotated plant example

`examples/deltabot/configs/plant_panda_10k_tcn_linskip_fp32.json`, the current `champion:plant` for `system_panda_10k.toml` (abridged, the hidden layers shown in one line each):

```json
{
  "system": "../system_panda_10k.toml",
  "role": "plant",
  "model_name": "deltabot_panda_10k_plant_tcn_linskip_fp32",
  "architecture": {
    "window_size": 64,
    "hidden_layers": [
      { "TemporalConv": [9, 64, 3, 1, 1, 0.0] },
      { "TemporalConv": [64, 64, 3, 1, 2, 0.0] },
      { "TemporalConv": [64, 64, 3, 1, 4, 0.0] },
      { "TemporalConv": [64, 64, 3, 1, 8, 0.0] },
      { "TemporalConv": [64, 64, 3, 1, 16, 0.0] },
      { "AdaptiveAvgPool1d": [1] },
      { "Flatten": [1] },
      { "Linear": [64, 128] },
      "ReLU",
      { "Linear": [128, 3] }
    ],
    "linear_skip": true,
    "freeze_linear_skip": true
  },
  "inputs": ["position", "velocity", "dac"],
  "targets": { "position": { "form": "delta", "weight": 1 } },
  "data": "../data/panda_10k.h5",
  "training": {
    "batch_size": 128,
    "max_epochs": 6,
    "patience": 2,
    "min_delta": 0,
    "learning_rate": 1e-5,
    "optimiser": "AdamW",
    "grad_scaler": "GradScaler",
    "loss_function": "WeightedMSELoss",
    "training_dtype": "float32",
    "accumulation_steps": 1,
    "test_display_num": 3,
    "dataloader": { "auto_tune": false, "cpu_util": 80, "num_workers": 8, "prefetch_factor": 4 },
    "small_signal": { "band": [0.5, 5.0], "factor": 3, "span": 1000 },
    "allow_tf32": false
  },
  "rollout": {
    "horizon": 1024,
    "curriculum_start": 1024,
    "curriculum_ramp": 0,
    "ss_start": 0.0,
    "ss_end": 0.0,
    "ss_ramp": 1,
    "step_weight": 0.1,
    "horizon_weighting": "uniform",
    "start_stride": 1024,
    "val_start_stride": 4096
  },
  "run": {
    "seed": 42,
    "out_dir": "../runs",
    "verbose_logging": true,
    "compile": true,
    "init_checkpoint": "../runs/frozen/deltabot_panda_10k_plant_linskip_ls.pth"
  }
}
```

| Key | Value | Why |
| --- | --- | --- |
| `inputs` | position, velocity, dac | Three channels on three axes: 9 input columns, matching the first `TemporalConv`'s 9 input channels. |
| `targets.position.form` | `"delta"` | Predicts the change in position to the next sample. The last `Linear` outputs 3, one per axis. |
| `window_size` | 64 | 6.4 ms of history at 10 kHz. |
| `TemporalConv` dilations | 1, 2, 4, 8, 16 | Kernel 3 with doubling dilation gives a receptive field that covers the window. Dropout is 0. |
| `linear_skip`, `freeze_linear_skip` | `true`, `true` | A linear path fitted by least squares (loaded from `init_checkpoint`) and held fixed carries the stage's linear response exactly. The TCN learns the remainder. |
| `allow_tf32`, `training_dtype` | `false`, `float32` | Strict float32, required with `linear_skip`. |
| `small_signal` | band 0.5 to 5 counts, factor 3, span 1000 | Triples windows whose command activity over the last 0.1 s is at the count level, where the stage holds. |
| `rollout.horizon`, `curriculum_ramp`, `ss_*` | 1024, 0, all 0 | Trains fully free-running at 1024 steps from the first epoch, no curriculum and no teacher forcing. |
| `start_stride`, `val_start_stride` | 1024, 4096 | Non-overlapping training rollouts, sparser validation. |
| `max_epochs`, `patience`, `min_delta` | 6, 2, 0 | A short fine-tune that keeps any improvement. |
| `role` | `"plant"` | Not read by the code. |
