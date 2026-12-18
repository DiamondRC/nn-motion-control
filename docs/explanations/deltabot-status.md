# Deltabot: status and findings

This page records where the deltabot work stands, what has been learned and what is open. It is the starting point for anyone continuing the work. Dates are 2026.

## Current state (December)

- **Deployed controller:** `v13t-band200` runs on the stage's PandA (image 0.2.3). It replaced `v13t-stage46` on 17 December after a stage trial.
- **Plant model champion:** `deltabot_panda_10k_plant_tcn_linskip_fp32` (see `examples/deltabot/champions_system_panda_10k.json`), a TCN with a parallel least-squares linear branch, trained in strict float32.
- **Training plant:** the modal plant `examples/deltabot/plants/modal-20261210`, exported from janus, used for all controller training since December.
- **In progress:** `v14c`/`v14d`, a controller with input history (8 past readings and commands per axis), trained on session-style passes with the ringing penalties and, from v14d, under measured noise with a penalty on 61 Hz hold ringing. Each epoch is judged against v13t and band200 on janus's session metrics.

## The controller lineage

| Controller | What it is | Outcome |
|---|---|---|
| v13t, stage 46 | The first deployed neural controller: MLP 24-128-128-3 with integrator taps and hold feedforward, trained on the learned plant. | Holds about 9 nm on the stage, beats the PID on easy moves, but rings during moves: about 200 Hz in -x, -y and +z (up to about 1.4 um at 3 mm/s) and about 80 Hz in +x and -z. |
| v13w to v13z | Retrains on the modal plant with high-frequency and robustness penalties. | None removed the ringing without breaking holds. |
| e125 | Offline fine-tune of v13t on the linearised loop at mid-pass operating points. | Cut 200 Hz ringing about 8x in simulation, but raised 80 Hz ringing on -z. Not deployed. |
| band200 | Offline fine-tune from e125 on time-domain band content of short pass rollouts. | Stage trial: worst line 1405 to 508 nm, sum over 18 lines down 38 percent, holds 9.0 to 7.2 nm, no trips. Deployed. |
| v14a to v14d | v13t with an input history, trained in the full trainer on near-step passes, ringing and hold-ringing penalties. | In training. |

The checkpoints are in `examples/deltabot/runs/frozen/` and the exports in `models/` (both local, not in git).

## What was learned about the ringing

- **The ringing is the controller's, not the stage's.** The stage is close to linear and does not change across its travel. v13t's local gain, though, changes with its speed and direction by up to about 13 dB, so it closes a different loop in each direction. A linear modal model of the stage with the real loop timing reproduces the hardware's direction pattern.
- **Training could not see it.** The learned plant did show the 200 Hz peak, but the old penalties acted only at holds, and the references never contained the stage's sharp-entry constant-speed passes.
- **The 80 Hz ring sits on a coupled x/z mode** (69 Hz open loop, damping ratio 0.055, nearly equal x and z response). Damping it needs coordinated x and z commands, which is why +x and -z are the bad pair.
- **The 200 Hz ring involves the y and z modes** near 180 to 250 Hz. The simulation places it 10 to 30 Hz high and underestimates it on hardware by 1.5 to 3.4 times.
- **Encoder age is real but not the cause.** The interferometer is read every 66 microseconds, which adds lines at 303 Hz and about 4.85 kHz proportional to speed. Judge ringing in its own bands, never by a whole-band measure.
- **Every fine-tune of v13t's architecture moved error between the two rings.** A study fitting linear controllers on the network's own inputs showed the inputs are adequate at rest, but the moving behaviour needs more than a memoryless map, hence the input history in v14.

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

1. Judge each v14c/v14d checkpoint with `noisy_hold.py` and the session-line metrics, and send any that beat band200 without new weak spots to janus for screening.
2. Add +x-z quadrant moves to the training references.
3. Address saturation recovery: train or test with references that briefly exceed the actuator range.
4. Make controller training faster. See [Running on the DGX Spark](../how-to/run-on-dgx-spark.md) for where the time goes.
5. Encoder-age compensation in the FPGA design would remove the 303 Hz and 4.85 kHz lines. It needs the BiSS master's per-report strobe routed out (it is currently left unconnected).
