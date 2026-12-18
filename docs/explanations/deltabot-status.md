# Deltabot: status and findings

This page records where the deltabot work stands, what has been learned and what is open. It is the starting point for anyone continuing the work. Dates are 2026.

## Current state (18 December 2026)

- **Deployed controller:** `v13t-band200` runs on the stage's PandA (image 0.2.3). It replaced `v13t-stage46` on 17 December after a stage trial.
- **Plant model champion:** `deltabot_panda_10k_plant_tcn_linskip_fp32` (see `examples/deltabot/champions_system_panda_10k.json`), a TCN with a parallel least-squares linear branch, trained in strict float32.
- **Training plant:** the modal plant `examples/deltabot/plants/modal-20261210`, exported from janus, used for all controller training since December.
- **Trialled on the stage:** `v14d-e1` (image 0.2.4), a controller with input history (8 past readings and commands per axis) trained under measured noise with ringing and hold-ringing penalties. Checkpoint `runs/frozen/deltabot_panda_10k_controller_ws_v14d_e1.pth`, export `models/v14d-e1.tar.gz`. Its 18 December stage screen is below. Whether it or band200 stays deployed is a choice between better holds and slow 3D paths (v14d) and better line tracking (band200).

## The controller lineage

| Controller | What it is | Outcome |
|---|---|---|
| v13t, stage 46 | The first deployed neural controller: MLP 24-128-128-3 with integrator taps and hold feedforward, trained on the learned plant. | Holds about 9 nm on the stage, beats the PID on easy moves, but rings during moves: about 200 Hz in -x, -y and +z (up to about 1.4 um at 3 mm/s) and about 80 Hz in +x and -z. |
| v13w to v13z | Retrains on the modal plant with high-frequency and robustness penalties. | None removed the ringing without breaking holds. |
| e125 | Offline fine-tune of v13t on the linearised loop at mid-pass operating points. | Cut 200 Hz ringing about 8x in simulation, but raised 80 Hz ringing on -z. Not deployed. |
| band200 | Offline fine-tune from e125 on time-domain band content of short pass rollouts. | Stage trial: worst line 1405 to 508 nm, sum over 18 lines down 38 percent, holds 9.0 to 7.2 nm, no trips. Deployed. |
| v14a, v14b, v14c | v13t with an input history, trained in the full trainer on session-style passes with the ringing penalties. | v14c fixed the 80 Hz ring but brought back 200 Hz ringing on -y and -x. Not exported. |
| v14d, epoch 1 | v14c plus measured noise in training and the hold-ringing penalty. | Simulation: three-axis holds 5.5/4.2/3.3 nm (band200 6.4/10.4/6.8), worst line 428 nm (band200 485), 80 Hz fixed without the 200 Hz return. One line past the bar (+z at 1.5 mm/s, 252 against 149 nm, low-frequency lag). Packaged as the stage candidate. |

The checkpoints are in `examples/deltabot/runs/frozen/` and the exports in `models/` (both local, not in git).

## What was learned about the ringing

- **The ringing is the controller's, not the stage's.** The stage is close to linear and does not change across its travel. v13t's local gain, though, changes with its speed and direction by up to about 13 dB, so it closes a different loop in each direction. A linear modal model of the stage with the real loop timing reproduces the hardware's direction pattern.
- **Training could not see it.** The learned plant did show the 200 Hz peak, but the old penalties acted only at holds, and the references never contained the stage's sharp-entry constant-speed passes.
- **The 80 Hz ring sits on a coupled x/z mode** (69 Hz open loop, damping ratio 0.055, nearly equal x and z response). Damping it needs coordinated x and z commands, which is why +x and -z are the bad pair.
- **The 200 Hz ring involves the y and z modes** near 180 to 250 Hz. The simulation places it 10 to 30 Hz high and underestimates it on hardware by 1.5 to 3.4 times.
- **Encoder age is real but not the cause.** The interferometer is read every 66 microseconds, which adds lines at 303 Hz and about 4.85 kHz proportional to speed. Judge ringing in its own bands, never by a whole-band measure.
- **Every fine-tune of v13t's architecture moved error between the two rings.** A study fitting linear controllers on the network's own inputs showed the inputs are adequate at rest, but the moving behaviour needs more than a memoryless map, hence the input history in v14.

## v14d-e1 on the stage (18 December)

janus screen, image 0.2.4, 34 runs with no trips. Figures are janus's run metric (RMS following error over the scored part), against band200's 16 and 17 December stage runs.

| Case | v14d-e1 | band200 |
|---|---|---|
| Three-axis holds, x/y/z | 6.7 / 6.0 / 5.6 nm (best yet, v13t 8.6 / 6.9 / 7.6) | 7.2 / 12.8 / 10.1 nm |
| Helices 03 to 07 (3D RMS) | 13 to 30 nm (v13t's level, 14 to 27) | 39 to 48 nm |
| Saturation recovery, spiral_05 (3D) | 5.2 um, peak ring-up 7.5 um | 9.7 um, peak 20.6 um |
| 18 session lines, sum | 3,803 nm | 3,327 nm |
| Worst line | 478 nm (+z 3 mm/s) | 524 nm (-z 3 mm/s) |
| +z lines at 0.5 / 1.5 / 3 mm/s | 202 / 272 / 478 nm | 44 / 124 / 355 nm |
| Fast helices 00 / 01 / 02 | 366 / 836 / 840 nm | 182 / 853 / 689 nm |

- **Fixed:** band200's three-axis hold weakness (y and z roughly halved, the 61 Hz energy gone, the best holds of any controller so far), its saturation ring-up, and slow 3D paths, which return to v13t's level.
- **Worse:** +z lines at every speed ring through the whole constant-speed pass at about 310 to 340 Hz (a few hundred nm), and -x at 3 mm/s rings near 250 Hz. Both sit at or above the top of the penalised bands (70 to 90 and 150 to 250 Hz), so training never saw them. The fast helices 00 and 02 are also worse. The simulation flagged +z at 1.5 mm/s but read it as lag and understated it. The +z ring sits near the encoder-age line at 303 Hz (see below), which a controller that looks at past readings may amplify. Better: -z lines, +y lines and -x at 1.5 mm/s.
- **Bit-exactness:** janus's exact and live shadow runs matched bit for bit. Live checking of history controllers needs the checker to skip one history span at start-up.
- **The FPGA build** met timing (WNS +0.164 ns) with about 9,300 more flip-flops for the history lines. `nn_history` also has a `shift_line` architecture, equivalent bit for bit, that maps the lines to shift-register LUTs if the fabric gets tighter.

## band200's known weak spots

Measured on the stage after deployment:

1. **+x and -z moves** (the 80 Hz x/z mode): for example line +x at 3 mm/s 280 to 397 nm. Quadrant moves along +x-z are worst.
2. **Three-axis holds:** with all three axes under the network, y and z hold at 25 to 30 nm against v13t's 8 nm, with energy at 61 Hz, a lightly damped y mode. Single-axis holds are fine. The simulation reproduces the direction of this effect under measured noise, but not its full size.
3. **Saturation recovery:** on a path beyond the actuator's range both controllers saturate, and band200 then rings for longer than v13t.

Elsewhere it wins clearly: fast spirals and cones roughly halve their error, and -y lines improve about fivefold.

## Other findings worth knowing

- **Simulation numbers are only comparable at full float32 precision.** The GPU defaults to TF32 for float32, which resolves positions to about 300 nm. Every command runs in strict float32 (see [Running on the DGX Spark](../how-to/run-on-dgx-spark.md)).
- **Holds must be judged over at least 12,000 ticks.** Shorter windows catch the controller still settling.
- **The PandA PID tuned by Bayesian optimisation** (janus side) is currently the best y-axis controller on y lines. A hybrid, or a per-axis choice, is worth considering.
- **The equilibrium-offset predictor** was once judged useless, but that conclusion predates a fix for a CUDA bug that corrupted it, and should be retested.

## Open problems and next steps

1. Choose between v14d-e1 and band200 for the deployed controller (see the stage table), or close the gap. The next training run should widen the moving ring band to cover 150 to 400 Hz (`ring_bands_hz`) so the +z and -x rings are penalised, judge them in simulation with `session_lines.py` extended to that band, and warm-start from v14d-e1. Check whether the +z ring follows the 303 Hz encoder-age line, in which case encoder-age compensation (below) is the real fix.
2. Resume training from `runs/deltabot_panda_10k_controller_tcn_workspace_v14d/..._stage47.pth` at curriculum stage 48 if more epochs are wanted. Each takes about 11 hours, over half of it in late holds (see [Running on the DGX Spark](../how-to/run-on-dgx-spark.md)).
3. Add +x-z quadrant moves to the training references.
4. Address saturation recovery: train or test with references that briefly exceed the actuator range.
5. Make controller training faster. See [Running on the DGX Spark](../how-to/run-on-dgx-spark.md) for where the time goes.
6. Encoder-age compensation in the FPGA design would remove the 303 Hz and 4.85 kHz lines. It needs the BiSS master's per-report strobe routed out (it is currently left unconnected).
