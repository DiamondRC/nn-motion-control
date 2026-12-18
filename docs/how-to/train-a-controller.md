# Train a controller

This guide trains a neural controller against a plant model. For what the settings mean, see [Controller training](../explanations/controller-training.md) and the [configuration reference](../reference/configuration.md).

## Before you start

- A plant model is registered as `champion:plant` in the system's champion registry (see [Manage champions](manage-champions.md)), or you know its config and checkpoint paths.
- The dataset the plant was trained on is present, since seeds and normalisation come from it.
- For training on the modal plant, its directory exists (for example `examples/deltabot/plants/modal-20261210`).
- Nothing else large is running on the GPU. On the DGX Spark the GPU shares the host's memory (see [Running on the DGX Spark](run-on-dgx-spark.md)).

## 1. Start from an existing config

Copy the latest controller config and give it a new name:

```bash
cp examples/deltabot/configs/controller_panda_10k_tcn_workspace_v14c.json \
   examples/deltabot/configs/controller_panda_10k_tcn_workspace_v15a.json
```

Then edit at least:

- `model_name`: the run folder and checkpoint names derive from it, so it must be new
- `run.init_checkpoint`: the controller to warm-start from, or remove it to start fresh
- `controller.training.curriculum_start_stage`: the curriculum stage the warm start had reached.

A warm start requires the same architecture, plant checkpoint, integrator settings and safe range. New input features and a new input history are added at zero weight, so the controller starts exactly where the old one was.

## 2. Run the preflight checks

```bash
python -m nn_motion_control preflight examples/deltabot/configs/controller_panda_10k_tcn_workspace_v15a.json
```

This builds the run without training and writes `runs/<model_name>/history/preflight.md`. Read it. A FAIL stops a training run unless `controller.training.preflight` is `warn`. The gradient-tail check commonly fails on the modal plant because one row of a large batch is locally unstable, which the training's per-row gradient bound handles. Set `preflight` to `warn` once you have read the report.

## 3. Train

```bash
nohup python -m nn_motion_control controller \
    examples/deltabot/configs/controller_panda_10k_tcn_workspace_v15a.json \
    > train_v15a.log 2>&1 &
```

Training runs for hours to days. On the DGX Spark an epoch of the current configuration takes 10 to 11 hours. Run it in the background and note the process ID, so that you can stop it with `kill <pid>`. Never stop processes by pattern (`pkill -f`): a pattern that matches the shell running it kills more than intended.

## 4. Follow progress

```bash
grep -E "^Epoch|^Curriculum|^Stable|^Train terms|^Held-out" train_v15a.log
```

Each epoch prints the validation table by reference family, the held-out stability check, the average of each loss term and the curriculum decision (see [Reading the training log](../explanations/controller-training.md#reading-the-training-log)). When a curriculum stage is passed stably, the trainer saves `runs/<model_name>/<model_name>_stage<N>.pth`.

## 5. Keep the checkpoints you want

Copy any checkpoint you intend to evaluate, export or warm-start from into `examples/deltabot/runs/frozen/`. Run folders are overwritten by later runs of the same name.

## 6. Judge the result

Validation loss alone is not enough. Follow [Evaluate a controller](evaluate-controllers.md) before exporting anything.
