# Data formats

This page describes every data file the tool reads or writes. None of the data is in git: hardware captures, built datasets, checkpoints and exports are large and are kept on disk beside the repository. A new user must obtain the captures separately. The layouts below are the ones the code expects.

## Raw hardware captures

Hardware data comes from sessions run on the stage by janus. Each recording is one PandA position-capture (PCAP) file in HDF5, one dataset per captured field, sampled at 40 kHz:

| Field | Meaning |
|---|---|
| `INENC1.VAL.Value` to `INENC3.VAL.Value` | Interferometer position of x, y and z (counts of 0.256 nm, or nm when the capture stores scaled values). |
| `PGEN1.OUT.Value` to `PGEN3.OUT.Value` | The command table driven onto the amplifiers, in DAC counts. Updated at 20 kHz. |
| `PCAP.TS_START.Value` | Capture timestamps. |
| `PCAP.BITS0.Value` | Packed digital lines. |
| Others (`PID.*`, `LQR.*`, `CALC*`) | Outputs of other PandA blocks, present in some sessions. |

File attributes record the arm and start times. The top-level `data/runs/` directory holds one folder per session type, each with timestamped runs:

| Folder | Contents |
|---|---|
| `campaign/<time>/` | Identification campaigns: `positions/`, `moves/`, `mimo/`, `noise/`, `quiet_*`, multisine bands (`low`, `high`, `full_odd`) and `closed_loop/` runs under the PandA PID. |
| `profile/`, `profile_bla/` | Frequency-response profiling and best-linear-approximation runs, plus stitched frequency responses (`*_stitched.npz`). |
| `travel*/` | Levels across the travel, used to measure the end stops and static gain. |
| `noise/<time>/noise.h5` | Loop-open noise captures, used to model measured noise in simulation. |
| `drive_x/`, `trapezoid_a/`, `band_*/` | Other excitation sessions. |

Things to know about the captures:

- The first two samples of every capture are stale. The reader drops them.
- `latest` symbolic links duplicate a run and must not be globbed twice. `.stopped-N.h5` files are aborted retries and `*.zlost/` folders lost the z encoder. All are excluded by the build recipes.
- The z encoder's zero can jump between sessions, so every capture is referenced to its own rest position (its first 20 ms).
- The interferometer reports roughly every 66 microseconds, asynchronously to the capture clock, so consecutive 20 kHz samples sometimes repeat. This is real hardware behaviour and is kept.

## Dataset build recipe

`build-dataset <recipe.json>` turns captures into a training dataset. Recipes live in `examples/deltabot/datasets/`. Paths in a recipe are relative to the recipe file.

| Key | Meaning |
|---|---|
| `runs_root` | The captures' root directory. |
| `output` | The HDF5 file to write. |
| `rate_hz`, `drive_rate_hz`, `capture_rate_hz` | Output rate, the command update rate and the capture rate. |
| `resolution_nm` | Interferometer resolution. |
| `rest_seconds` | Length of the start-of-capture window used as each capture's rest position. |
| `anti_alias` | Filter used when resampling below the capture rate. |
| `sources` | A list of `{glob, split, exclude?, max_seconds?}`: which captures go to which split (`train`, `val`, `test`, or a list to deal across several). |
| `exclude` | Global exclusion globs. |
| `stops_um`, `stop_margin_um` | Measured end stops. Data within the margin of a stop is held apart as `contact`. |
| `frf` | Stitched frequency responses stored with the dataset, used by robustness checks and reference generation. |

## Built dataset (HDF5, schema v3)

The dataset (for example `examples/deltabot/data/panda_10k.h5`) stores aligned input and target rows plus segment metadata:

| Dataset | Shape | Meaning |
|---|---|---|
| `inputs` | `[rows, 16]` | Per row: `timestep`, then per axis `{axis}_pos`, `_vel`, `_acc`, `_jer`, then `{axis}_DAC_real`. Positions in nm, derivatives per step, commands in counts. |
| `targets` | `[rows, 25]` | The next step's values (`*_nxt`) and their changes (`*_delta`). |
| `input_labels`, `target_labels` | | Column names. |
| `segment_offsets` | `[segments + 1]` | Row ranges of each contiguous recording segment. |
| `segment_kind`, `segment_group`, `segment_source`, `segment_split` | `[segments]` | What each segment is (`quiet`, `moves`, `multisine`, `travel`, ...), where it came from and its split. |
| `segment_axes`, `segment_band_hz`, `segment_level`, `segment_peak_command` | `[segments]` | Excitation metadata. |
| `file_names`, `file_row_counts`, `file_position_offsets` | `[files]` | Provenance and each file's rest offset. |
| `contact/...` | | The same layout for data held apart near the end stops. |
| `frf/{x,y,z}/freqs`, `frf/{x,y,z}/H` | | The measured frequency response per driven axis. |

File attributes record the build recipe, rates, units, the git commit and code hash that built it, and excluded files. Normalisation is not stored in the dataset: it is fitted at training time and saved with each checkpoint.

## Checkpoints

Every trained artifact is a checkpoint bundle (`.pth`) written by the trainer:

- **Plant checkpoints** hold the weights, the fitted normalisation (also as `<name>.norm.json`) and provenance.
- **Controller checkpoints** hold the weights, every setting needed to rebuild the controller (features, history, integrator settings, quantisation, safe range, plant references) and a BRAM-ready weight table. A sidecar `<name>.export.json` summarises what the FPGA needs.

Runs write to `examples/deltabot/runs/<model_name>/`: the latest checkpoint, stage checkpoints (`<name>_stage<N>.pth`) and a `history/` folder with the training log and `preflight.md`. Copy checkpoints you want to keep into `runs/frozen/`, which nothing overwrites.

## Modal plant directory

Exported by `janus-motus sim export-plant` (for example `examples/deltabot/plants/modal-20261210/`):

| File | Contents |
|---|---|
| `model.npz` | Poles `[N]`, residues `[out, in, N]` and direct term `[out, in]` of the fitted modal model: command in counts to position in nm. |
| `timing.toml` | The loop timing: servo rate, command delay, encoder update rate and phase, count size, poll period. |
| `vector.npz` | Random commands and janus's positions for them, used by the tests to check this implementation. |

## Controller export

See [Deployment pipeline](../explanations/deployment-pipeline.md) for the files `export-fpga` writes and the package layout exchanged with janus.

## Session replay pack

To compare simulations with janus's, janus can provide a replay pack (for example `models/screen_20261216/pack/`):

- `session_lines_references_counts.npz`: the exact per-tick references of a session's line passes, keyed `line_<direction>_<speed>mm_s`, in counts, with `nm_per_count` and `rate_hz`
- `traces.npz`: janus's bit-exact per-tick reference, reading and command for named controllers and lines
- janus's own analysis scripts (`lines.py`, `envelope.py`) and a README describing the session profile.

Reference janus's metrics as follows. The constant-speed segment of each pass, minus its first 300 ticks, is detrended. Then the error is band-limited to 70-90 Hz and 150-250 Hz, and its error RMS is taken as reference minus reading.
