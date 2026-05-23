# AGENT Notes

This repo is the `no-representation-no-trust` PPO codebase. Prefer small, explicit changes and verify them in the `nrnt-clean` conda environment when possible.

## Environment

Use:

```bash
conda run -n nrnt-clean <command>
```

Useful checks:

```bash
python -m py_compile src/po_dynamics/modules/models.py src/po_dynamics/modules/metrics.py src/po_dynamics/solve.py
git diff --check
```

For quick Hydra/config checks:

```bash
conda run -n nrnt-clean python -c 'from hydra import compose, initialize_config_dir; from pathlib import Path; cfg_dir=str(Path("src/po_dynamics/configs").resolve());\
with initialize_config_dir(version_base=None, config_dir=cfg_dir):\
    cfg=compose(config_name="solve", overrides=["env=gym-mujoco", "algo=critic-ln"]);\
print(cfg.models.actor.layer_norm, cfg.models.critic.layer_norm)'
```

## Current Experiment Configs

LayerNorm experiment entry points:

```text
algo=ppo-clip    baseline, no LayerNorm
algo=actor-ln    actor LayerNorm only
algo=critic-ln   critic LayerNorm only
algo=ln          actor and critic LayerNorm
```

The MuJoCo aliases under `src/po_dynamics/configs/env_algo/` make these LN algorithms inherit the standard MuJoCo PPO settings.

Critic-only LayerNorm should keep the actor unchanged and build the critic feature path as:

```text
LazyLinear -> LayerNorm -> activation
LazyLinear -> LayerNorm -> activation
LayerNorm on trunk output
LazyLinear value head unchanged
```

## Metrics

Explained variance is implemented in `src/po_dynamics/modules/metrics.py` as:

```text
EV = 1 - Var(value_target_critic - state_value) / Var(value_target_critic)
```

It is logged at batch level as:

```text
batch/start/critic/explained_variance
batch/end/critic/explained_variance
batch/diff/critic/explained_variance
```

## Training Commands

Critic-only LayerNorm example:

```bash
conda run -n nrnt-clean python -m po_dynamics.solve \
  env=gym-mujoco \
  algo=critic-ln \
  env.name=Hopper-v4 \
  wandb.mode=online \
  job_subdir=mujoco-ppo/critic-ln/hopper
```

Baseline and controls:

```bash
conda run -n nrnt-clean python -m po_dynamics.solve env=gym-mujoco algo=ppo-clip env.name=Hopper-v4 wandb.mode=online
conda run -n nrnt-clean python -m po_dynamics.solve env=gym-mujoco algo=actor-ln env.name=Hopper-v4 wandb.mode=online
conda run -n nrnt-clean python -m po_dynamics.solve env=gym-mujoco algo=ln env.name=Hopper-v4 wandb.mode=online
```

## W&B Behavior

`src/po_dynamics/solve.py` passes `config.wandb.mode` to `wandb.init` and uses `wandb.log(...)` during training.

Default mode in `src/po_dynamics/configs/setup.yaml` is `offline`. Use `wandb.mode=online` for automatic W&B upload during training. Use `wandb.mode=offline` to write local offline runs and sync manually later with `wandb sync`. Use `wandb.mode=disabled` for smoke tests with no W&B logging.

## Docs

Relevant experiment notes:

```text
docs/layernorm-actor-critic-theory.md
docs/ppo-collapse-attribution-experiments.md
```
