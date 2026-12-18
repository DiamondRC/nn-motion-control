# Core concepts

This page explains the ideas the project is built on, in plain language. It assumes general software knowledge and no background in control engineering. The deltabot stage, the first system the framework was built for, is used as the running example.

## The problem

A motion stage is a mechanism that moves a sample or a tool to a commanded position. The deltabot is a three-axis (x, y, z) flexure stage: instead of bearings, it moves by bending thin metal flexures, which gives very smooth motion over about a millimetre of travel. Its position is read by an interferometer to a resolution of 0.256 nm, and it is driven by voltages from a digital-to-analogue converter (DAC). Commands are therefore expressed in DAC counts, and positions in nanometres.

Moving such a stage precisely is hard for two reasons:

- **It does not respond instantly or simply.** A flexure stage behaves like a set of springs and masses. When pushed, it lags, overshoots and vibrates at its natural frequencies (its "modes"). The deltabot has a dominant mode near 12 Hz and several weaker ones between about 60 Hz and 250 Hz, some of which couple the axes together.
- **The world is noisy.** The position reading carries sensor noise, the drive carries electrical noise, and the floor and air disturb the stage. Even holding still takes continuous correction.

## Feedback control

A **controller** solves this by running in a loop, many times a second. On every **tick** (10,000 times a second here, a "servo rate" of 10 kHz) it:

1. reads the current position,
2. compares it with the **reference** (the position the stage should be at, at that moment),
3. computes a command to send to the DAC.

The difference between reference and position is the **error**. A good controller keeps the error small while the reference holds still (a **hold**) and while it moves (**tracking**). Because the command depends on the measured position, this is called **closed-loop** or **feedback** control. Sending commands without looking at the position would be **open-loop** control.

The classic controller is the **PID** (proportional, integral, derivative): a fixed formula that adds up the error, its running total and its rate of change, each multiplied by a tuned gain. PIDs are simple and well understood, but a fixed formula cannot exploit everything known about a stage with several interacting modes. This project replaces the formula with a small neural network that learns the mapping from what the controller can see to the best command.

## What the neural controller sees and does

The controller network is a small multilayer perceptron (MLP), deliberately small enough to run on an FPGA within one tick. At each tick it receives, per axis:

- the measured velocity and the reference velocity,
- the error (soft-limited so that a huge error cannot overwhelm it),
- the **command residual**: its own previous command minus the **hold feedforward**, a fixed linear estimate of the command that holds the stage still at the reference,
- **integrator taps**: running averages of the error at several time scales, plus a true running sum. These give a memoryless network the ability to remove a slow, persistent offset, the job of the "I" in a PID,
- optionally, a short **input history**: a few past readings and past commands, spaced a fraction of a millisecond apart. This lets the network see how a vibration is evolving, not just its present size (see [Controller training](controller-training.md)).

Its output passes through a smooth saturating function (tanh) and is scaled into the stage's **safe range**, the per-axis DAC limits that must never be exceeded, then added to the hold feedforward.

## Why a plant model is needed

A neural controller is trained, not tuned by hand, and training means trying millions of commands and observing the result. That cannot be done on the real stage. Instead, the project first learns a **plant model**: in control terminology the **plant** is the thing being controlled, here the stage, and a plant model is a simulator of it. Given the recent history of commands and positions, the plant model predicts the next position.

Plant models are learned from recorded hardware data (see [Datasets](../reference/data-formats.md)). The project supports several architectures, with a **temporal convolutional network (TCN)** with a parallel linear branch as the current champion. A second, physics-based plant, the **modal plant**, is a fitted sum of the stage's vibration modes, exported by a separate tool (janus). It reproduces the stage's behaviour at higher frequencies more faithfully than the learned model and includes the real loop's timing (the command lands 13 microseconds after each tick, and the position reading is up to 66 microseconds old). Controller training now runs on the modal plant.

## Training by rollout

A controller is trained by **rollout**: the controller and the plant model are run together, in a loop, for a few thousand ticks from a realistic starting state (a **seed**, taken from recorded data where the stage was holding still). The **reference generator** supplies the target path: holds, smooth moves, lines, arcs, spirals, helices, raster scans and constant-speed passes, in random directions and sizes. The **loss** scores how far the simulated position strayed from the reference, plus penalties for unwanted behaviour, and gradients flow back through the whole rollout into the network's weights.

Two training aids matter:

- **Curriculum.** Training starts with short rollouts and lengthens them stage by stage, because long rollouts of an untrained controller diverge and give useless gradients.
- **Warm start.** A new run usually starts from a previous good controller's weights rather than from scratch.

## Stability and ringing

A feedback loop can be **unstable**: a small disturbance grows instead of dying away. To catch this, training **linearises** the closed loop at a hold, approximating it by a matrix, and checks the size of that matrix's eigenvalues (the **spectral radius**). Below 1 means disturbances die out. A penalty keeps the radius below a margin, and a **gate** stops the curriculum advancing while the held-out loop is not stable.

A loop can also be stable but poorly damped: it **rings**, oscillating at one of the stage's modes for a while after each disturbance. Ringing is measured in a frequency band, for example the 150 to 250 Hz band where the deltabot's "200 Hz" ring sits, or the 70 to 90 Hz band of its "80 Hz" ring. **Sensitivity** is how much a loop amplifies disturbances at each frequency. A sensitivity peak of a few decibels is normal, and a large peak marks a frequency at which the loop will ring.

## From network to hardware

The trained network runs on a **PandA**, an FPGA-based box from Diamond Light Source, rather than on a computer. The FPGA computes in fixed-point integer arithmetic, so the project includes a bit-exact integer model of the controller, an exporter that writes the weights and constants the FPGA design needs, and test vectors that prove the hardware design computes exactly what the integer model does. See [Deployment pipeline](deployment-pipeline.md).

## Glossary

| Term | Meaning |
|---|---|
| Axis | One direction of motion: x, y or z. |
| Champion | The model currently recorded as the best for a role, in a small JSON registry. |
| Closed loop | Controller and stage (or plant model) running together, the command depending on the measured position. |
| Count | One DAC step (commands) or one interferometer step of 0.256 nm (positions). |
| Curriculum | Training that lengthens its rollouts stage by stage. |
| Error | Reference minus measured position. |
| Feedforward | A command computed from the reference alone, before any feedback. |
| Hold | A reference that stays still. |
| Mode | A natural vibration of the stage at a characteristic frequency. |
| Plant | The system being controlled. A plant model is a simulator of it. |
| Reference | The target position over time. |
| Ringing | A decaying or sustained oscillation at one of the stage's modes. |
| Rollout | Simulating the controller and the plant together over time. |
| Safe range | The per-axis command limits the controller may never exceed. |
| Seed | The recorded starting state a rollout begins from. |
| Servo rate, tick | How often the controller runs (10 kHz), and one such run. |
| Spectral radius | The size of the largest eigenvalue of the linearised loop. Below 1 is stable. |
