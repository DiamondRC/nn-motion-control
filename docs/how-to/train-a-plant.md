# Build a dataset and train a plant model

A plant model is the simulator controllers are trained against. This guide builds a dataset from hardware captures, trains a plant on it and checks it against the stage. See [Core concepts](../explanations/concepts.md) for what a plant model is.

## 1. Build the dataset

Write or reuse a build recipe (see [Data formats](../reference/data-formats.md#dataset-build-recipe)), then:

```bash
python -m nn_motion_control build-dataset examples/deltabot/datasets/panda_10k.json --no-overwrite
```

The build is written to `<output>.partial` and renamed only on success. `--overwrite` is the default, so pass `--no-overwrite` to protect an existing dataset. Inspect the data before training with:

```bash
python -m nn_motion_control analyse     # envelope, statistics, distributions, linearity
python -m nn_motion_control characterise  # spectral, entropy, dynamics measures
```

Both default to `examples/deltabot/system.toml`. Pass the spec for the PandA dataset explicitly.

## 2. Write a plant config

Copy the champion's config, `examples/deltabot/configs/plant_panda_10k_tcn_linskip_fp32.json`, and change `model_name`. Its main parts:

- `architecture.hidden_layers`: the network, as a JSON list of layers (`TemporalConv`, `Linear`, `ReLU`, state-space layers and others, listed in the [configuration reference](../reference/configuration.md))
- `architecture.window_size`: how many past steps the model sees
- `linear_skip`: adds a parallel linear model fitted by least squares, so the network only learns what is nonlinear
- `inputs` and `targets`: channel names, expanded per axis by the system spec
- `training`: batch size, epochs, learning rate, early stopping, and the plant gates (`small_signal`, static holds).

A `rollout` block trains by free-running the model over many steps instead of predicting one step at a time. It gives better long-horizon behaviour at a higher cost.

## 3. Train

```bash
python -m nn_motion_control model examples/deltabot/configs/<your plant config>.json
```

The best epoch is saved to `examples/deltabot/runs/<model_name>/<model_name>.pth` with its normalisation. At the end, on a terminal, you are asked whether to promote it to `champion:plant`. Answer no until it has passed the checks below.

## 4. Check it against the stage

| Command | Question it answers |
|---|---|
| `horizon <config>` | How far does a free-running prediction drift over 1 to 512 steps? |
| `plant-frf <config>` | Does its frequency response match the stage's measured one? |
| `plant-small-signal <config>` | Does it respond correctly to tiny commands? |
| `plant-static <config>` | Does it reach the right position for a held command? |
| `reliability <config>` | Is the one-step map smooth and well behaved? |
| `compare <config> ...` | Several plants side by side. |

`plant-small-signal` and `plant-static` print PASS or FAIL but always exit with status 0, so read their output. `plant-small-signal` evaluates the config's own checkpoint and has no `--checkpoint` option.

A good open-loop predictor is not necessarily a faithful closed-loop simulator. The learned plant predicts the stage well, but a controller can exploit its errors above about 25 Hz. That is why controller training now uses the modal plant for its rollouts (see [Controller training](../explanations/controller-training.md#the-plant-used-in-training)).

## 5. Promote it

If it beats the current champion on these checks, copy its checkpoint to `runs/frozen/` and promote it (see [Manage champions](manage-champions.md)). Controllers warm-start only on the exact plant checkpoint they were trained with.
