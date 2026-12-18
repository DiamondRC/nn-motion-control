# Controller training

This page explains what happens when `python -m nn_motion_control controller <config>` trains a controller, what each part of the loss is for, and why it is built that way. Exact key names, types and defaults are in the [configuration reference](../reference/configuration.md).

## One training step

Each training step:

1. **Draws seeds.** A batch of recorded windows in which the stage was holding still (quiescent seeds), some near the centre of travel and some far from it. Seeds give a realistic starting state and the command that was holding the stage there.
2. **Draws references.** The reference generator draws one path per row from a mix of families (see below), scaled to fit the travel box and the command budget.
3. **Rolls out.** The controller and the plant run together for the current curriculum horizon, typically 3,839 to 5,000 ticks (0.38 to 0.5 s).
4. **Scores.** The loss combines tracking error with the penalties below.
5. **Updates** the network weights with Adam, with gradient clipping and per-row gradient bounds that stop a single diverging rollout from dominating the update.

At the end of each epoch the trainer validates on held-out seeds, logs a per-family table, decides whether the curriculum may advance, and saves checkpoints.

## The plant used in training

`plant` in the config names the learned plant model, usually `champion:plant`. With `modal_plant` set, the closed-loop rollouts run on the modal plant instead. That is a fitted sum of the stage's measured vibration modes plus the deployed loop's timing (the command lands 13 microseconds after the tick, the position reading is 0 to 66 microseconds old). The learned plant still supplies the seed windows, the input normalisation and the windows the stability analysis linearises. The modal plant reproduces the hardware's closed-loop behaviour within a few decibels up to several hundred hertz, which the learned plant does not.

## References: what the controller is asked to do

The `workspace` reference generator draws from these families, each with a weight:

| Family | Shape |
|---|---|
| `hold` | Stay at the seed position. |
| `move` | A smooth point-to-point move. |
| `line` | A back-and-forth sine along a random direction. |
| `arc`, `spiral`, `helix` | Curved paths in random planes. |
| `raster` | A scan: fast triangle along one direction, slow step along another. |
| `smooth` | A sum of smooth random components. |
| `pass` | Constant-speed passes along a random direction (0.5 to 3 mm/s by default), optionally with sharp entries (`pass_turn_s`) and holds between legs (`pass_dwell_s`), matching how the stage's own line tests run. |

Amplitudes are drawn log-uniformly, so nanometre-scale and millimetre-scale motion both get a fair share, and each path is capped so that its estimated command stays inside the safe range with headroom left for feedback. `pass` is off unless given a weight, so older configs draw exactly as before.

## The curriculum

Long rollouts from an untrained or changed controller diverge, so training lengthens the horizon in stages (`curriculum_start`, `curriculum_ramp`, `horizon`). With `stability_gated_curriculum`, the trainer only advances a stage once the epoch's controller is stable on held-out seeds, holds well and, if configured, keeps each reference family's error within a bound of its best so far. When the curriculum moves past a stable stage, the trainer saves a stage checkpoint (`..._stage46.pth`) and can roll back to it if the next stage goes badly.

## The loss terms

The total loss is a sum of terms. Each is optional and has a weight.

| Term | What it penalises | Why |
|---|---|---|
| Tracking | Squared (Huber) error between position and reference. | The main objective. |
| Effort, rate | Large commands and fast command changes. | Keeps commands physically reasonable. |
| Stability | Leading eigenvalue magnitudes of the linearised closed loop at holds above `stability_radius`. | Prevents slowly growing instability that a short rollout cannot see. |
| Robustness | Peak sensitivity above `robust_peak_db`, with the controller linearised at holds and closed on the measured (or modal) frequency response. | Keeps margin against the real stage being slightly different from the model. |
| Moving robustness (`robust_moving_rows`) | The same check at the operating points of rows still moving at the end of the rollout. | A neural controller's local behaviour changes with speed and direction. |
| High frequency (`hf_weight`, `hf_moving_weight`) | Command energy above a cutoff, on holds and optionally on moving rows. | Stops the controller exciting modes it cannot control. |
| Ringing (`ring_weight`) | Position error in the 70 to 90 Hz and 150 to 250 Hz bands on moving rows, every direction alike. | Targets the stage's two ringing modes directly. |
| Hold ringing (`ring_hold_weight`) | Position error in the 50 to 70 Hz band on holds. | Targets the lightly damped y mode near 61 Hz, which noise excites at a hold. |

The stability and robustness terms linearise the closed loop and take eigenvalues, which is the most expensive part of training. `stability_every` runs them on every Nth batch only, scaled by N.

## Measured noise in training

With `noise_capture` set, training rollouts run under the stage's measured noise: a command disturbance and sensor noise drawn from a loop-open capture. Without noise, a lightly damped mode that only noise excites never appears in the loss. Validation stays noise-free so that epochs remain comparable.

## Hardware realism

- `sensor.grid` rounds the position the controller sees to the encoder's 0.256 nm counts.
- `actuator` can round commands to whole DAC counts, as the hardware does.
- `quant` sets the network's weight and activation bit widths. Training fakes this quantisation so the fixed-point controller behaves as the trained one.

## Controller state and history

The controller carries state between ticks: the integrator taps and, with `history`, two delay lines per axis holding past readings and past commands. The network sees a few samples from each line (for example 8 samples 0.5 ms apart), each relative to the latest. A memoryless law can see a vibration's size but not its phase. A few milliseconds of history let it damp a mode rather than trade one mode against another. A controller warm-started from one without history gets the new inputs at zero weight, so it starts exactly where the old one was.

## Preflight

Before training, `preflight` checks the run is sensible: the settings against the data, that the references are realisable within the command budget, that the seeds are valid, that obviously bad controllers score worse than the starting one, and the gradient tail of a full-length rollout. A failure stops the run unless `training.preflight` is `warn` or `off`. The gradient-tail check is strict: a single locally unstable row can fail it while training, which bounds every row's gradient, would be fine.

## Reading the training log

Each epoch ends with:

- **Validation tail by family:** for each reference family, the median and 95th percentile tail error, diverged rows, command standard deviation, the share of command energy above 200 Hz, and `ring`, the command content in 150 to 250 Hz. On the deployed loop the whole-band command figures are dominated by an encoder artefact near 4.85 kHz, so judge ringing by `ring`.
- **Held-out loop at holds:** spectral radius, predicted offset, hold error, command activity and peak sensitivity, with the gate's bounds.
- **Train terms:** the epoch's average of each loss term.
- **Epoch line:** training and validation time, train and validation loss, and the curriculum decision.

Validation loss alone can mislead: it is dominated by the largest rows. Judge candidates with the evaluation tools in [Evaluate a controller](../how-to/evaluate-controllers.md).
