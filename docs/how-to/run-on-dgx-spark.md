# Running on the DGX Spark

The project's training machine is an NVIDIA DGX Spark: one GB10 chip combining an Arm CPU and a Blackwell GPU, sharing about 120 GB of LPDDR5X memory. This page collects what is specific to that machine. Most of it also matters on any recent NVIDIA GPU.

## Precision: TF32 is on by default, turn it off

NVIDIA's PyTorch container enables TF32 for float32 matrix products and convolutions. TF32 keeps only 10 mantissa bits. For positions of hundreds of micrometres held to nanometres, that is far too coarse (about 300 nm at full travel). Results under TF32 look plausible and are wrong.

- Every CLI command calls `strict_float32()` (`core/precision.py`) on start-up, turning TF32 off. Scripts must call it too. The scripts in `examples/deltabot/scripts/` do.
- A plant training config can opt back in with `allow_tf32`. Training refuses that for plants with a linear branch (`linear_skip`), because the network learns to correct the branch's rounding errors and fails at full precision.
- Compare simulation results only when they were made at the same precision.

## Memory: the GPU shares the host's memory

There is no separate GPU memory. A GPU job that allocates too much does not fail with an out-of-memory error. It exhausts the host and can take the whole development container down, including any training run in it.

- Run one large job at a time. Controller training takes most of the memory.
- Cap evaluation scripts run beside training with `torch.cuda.set_per_process_memory_fraction`. The scripts in `examples/deltabot/scripts/` cap themselves at 25 percent.
- Large linearised-loop probes with gradients (for example 128 rows of a stability analysis) are the usual culprit. Use smaller batches.

## Speed: the machine is bound by memory bandwidth

The GB10's memory bandwidth (about 240 GB/s) is far below a discrete GPU's, while its compute is respectable. Plant training is limited by moving data, not by arithmetic. Levers that reduce bytes moved help, and levers that add parallelism do not.

| Lever | Effect |
|---|---|
| Channels-last convolutions (`run.channels_last`, on by default) | About 1.5x faster plant training. |
| `torch.compile` (`run.compile`, on by default) | Fuses elementwise work. Already on. |
| Larger batches, more CPU workers, CUDA graphs | No gain on this machine. |
| fp8 or bf16 | Not accurate enough for this problem. |

Controller training is bound by something else again: kernel launches. A rollout advances one tick at a time in Python, and each tick launches many small GPU kernels, so a single CPU core runs at 100 percent while the GPU waits. A profile of the current configuration (v14d, about 72 s per batch) shows where the time goes:

| Part of a batch | Share |
|---|---|
| Late holds: half the hold rows first drift for `late_hold_steps` (8000) ticks without gradients | about 54 percent |
| The trained rollout itself (about 3,900 ticks at curriculum stage 47) and its loss terms | about 30 percent |
| Stability analysis (two dense eigendecompositions per checked row, every third batch) | about 8 percent |
| Backward pass, noise, everything else | the rest |

The cost therefore scales with the number of ticks simulated, not the batch size. The levers are fewer ticks (`late_hold_steps`, `late_hold_fraction`, the horizon) and checking less often (`stability_every`). For the eigendecompositions, alternatives were tried and rejected: CPU eigensolvers and ARPACK are slower, and computing the left eigenvectors cheaply (inverse iteration, inverting the right eigenvector matrix) gives inaccurate gradients in float32.

## A CUDA bug to know about

In the container's PyTorch build (25.12), `torch.linalg.eig` on CUDA overwrote its input when given a conjugate-transposed view (`eig(J.mH)`). Code that reused `J` afterwards silently used garbage. `control/stability.py` clones before calling it. Do the same in new code, and treat any GPU eigen-analysis made before 6 November 2026 with suspicion.

## Long jobs

- Start training with `nohup ... &` and record the process ID. Stop it with `kill <pid>`, never `pkill -f <pattern>`: the pattern also matches the shell that issued it.
- An epoch of the current controller configuration (478 batches) takes 10 to 11 hours including validation. Plan switches at epoch boundaries, where checkpoints are written.
- GHDL replays of the VHDL controller take about an hour each. The VHDL repository's simulations are single-threaded, so several can run in parallel with training.
