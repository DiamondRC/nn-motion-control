# Manage champions

A **champion** is the model currently recorded as the best for a role, such as `plant` or `controller`. Configs can refer to a champion by role instead of by path, so promoting a better model updates every config that uses it.

## The registry

Each system spec has its own registry beside it:

- `examples/deltabot/system.toml` uses `examples/deltabot/champions.json`
- any other spec, such as `system_panda_10k.toml`, uses `champions_<spec name>.json`, here `champions_system_panda_10k.json`.

Keeping one registry per spec stops specs that share a folder (the same stage identified at different rates) from resolving each other's champions. The registry is tracked in git. The checkpoints it names are not, so the registry is the durable record of what was best and why.

An entry looks like this:

```json
{
  "plant": {
    "model": "deltabot_panda_10k_plant_tcn_linskip_fp32",
    "config": "configs/plant_panda_10k_tcn_linskip_fp32.json",
    "checkpoint": "runs/frozen/deltabot_panda_10k_plant_linskip_fp32_e2.pth",
    "promoted": "2026-10-30",
    "metric": "the measurements that justified promotion",
    "note": "anything a future reader needs to know"
  }
}
```

Paths are relative to the registry file. Fill `metric` and `note` honestly: they are the only record of why a model was chosen.

## Using a champion

In a config, write `"plant": "champion:plant"`. The reference is resolved against the registry of the config's system spec, giving the plant's config and checkpoint paths.

Warm starts check the exact plant checkpoint. Promoting a new plant champion therefore stops older controllers from warm-starting under configs that say `champion:plant`. Pin the old plant's paths in those configs if you need to.

## Listing

```bash
python -m nn_motion_control champions --system examples/deltabot/system_panda_10k.toml
```

Each entry is marked `OK` or `MISSING`, depending on whether its checkpoint exists on this machine.

## Promoting

The `model` and `controller` commands offer to promote at the end of a run. Edit the registry by hand to promote a model chosen later (for example after a stage trial), and keep its checkpoint in `runs/frozen/` so that nothing overwrites it.
