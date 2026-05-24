# Critic LayerNorm Workflow

## Goal

This experiment asks whether adding LayerNorm to the critic improves PPO degradation during training.

This implementation is a critic-only normalization ablation:

- keep the actor architecture unchanged
- keep PPO loss, target estimators, optimizer settings, and logging unchanged
- make LayerNorm configurable from Hydra
- compare against the current baseline with identical seeds and run settings

This keeps the experiment interpretable. If performance or representation metrics change, the main architectural difference should be the critic feature pipeline.

## Current Project Structure

The relevant source files are:

- `src/po_dynamics/solve.py`
  - main Hydra entry point
  - creates train/eval environments
  - builds actor and critic modules
  - builds target estimators
  - runs rollout collection, PPO updates, logging, model snapshots, and evaluation

- `src/po_dynamics/modules/models.py`
  - defines actor and critic network builders
  - contains `build_features_module(...)`, `build_value_module(...)`, and `build_policy_module(...)`
  - this is the correct place to add network-level LayerNorm behavior

- `src/po_dynamics/modules/losses.py`
  - defines `PPOLoss` and `ValueLoss`
  - `ValueLoss` consumes `state_value`, `value_target_critic`, and existing feature keys
  - this should not need changes for a LayerNorm ablation

- `src/po_dynamics/modules/metrics.py`
  - computes feature rank, feature norms, dead neurons, policy diversity, value diversity, and model differences
  - useful for judging whether LayerNorm changes critic representation collapse

- `src/po_dynamics/configs/solve.yaml`
  - top-level experiment defaults for logging, optimizer, devices, target estimators, and value loss settings

- `src/po_dynamics/configs/env/*.yaml`
  - environment-family defaults
  - `gym-mujoco.yaml` currently defines the default actor/critic model shape for MuJoCo

- `src/po_dynamics/configs/env_algo/*.yaml`
  - algorithm and environment-family overrides
  - `gym-mujoco-ppo.yaml` is the important PPO MuJoCo baseline

## Current Critic Data Flow

The critic is currently built as:

1. `solve.py` calls `modules.models.build_value_module(config.models.critic, ...)`.
2. `build_value_module(...)` calls `build_features_module(..., suffix="_value")`.
3. `build_features_module(...)` builds the feature trunk:
   - optional `ConvNet`
   - TorchRL `MLP`
   - a wrapper that records preactivations into `features_preactivation_value` and `all_preactivations_value`
   - final activation stored as `features_value`
4. `build_value_module(...)` applies `nn.LazyLinear(1)` to `features_value`.
5. The critic writes `state_value`.
6. `ValueLoss` compares `state_value` to `value_target_critic`.

The current logged critic feature keys are important:

- `features_preactivation_value`
- `features_value`
- `all_preactivations_value`
- `state_value`

LayerNorm should preserve these keys unless the metric definitions are intentionally changed.

## Existing `solve.py` Modifications

The current working tree already modifies `solve.py` to support critic target selection:

- `build_target_estimator(...)` supports `gae` and `oracle_mc`
- `compute_oracle_mc_returns(...)` computes backward discounted returns
- `target_estimator_kwargs.critic.type` selects the critic target path
- `target_estimator_kwargs.actor.type` remains restricted to `gae`
- `fix_and_augment_config(...)` enables episodic masking for `oracle_mc`

LayerNorm should be treated as a separate architecture ablation and should not be mixed into this target-estimator logic.

## Recommended Design

Add a critic-only LayerNorm option under `models.critic`, for example:

```yaml
models:
  critic:
    layernorm:
      enabled: false
      eps: 1e-5
      elementwise_affine: true
```

Recommended first placement:

```text
Linear -> LayerNorm -> Tanh
```

For this codebase, that means inserting LayerNorm into the critic feature MLP after each linear feature layer and before the following activation. The final critic feature linear layer is normalized before the existing outer activation writes `features_value`.

Why this placement is the best first test:

- it is critic-only
- it preserves `features_value` as the post-activation representation
- it makes `features_preactivation_value` the normalized final preactivation
- it avoids changing the scalar value head directly
- it should work for MuJoCo MLP critics without changing the actor

Avoid LayerNorm on `state_value` in the first experiment. Normalizing a single scalar value output is usually not meaningful and can directly constrain the value scale the critic needs to learn.

## Implemented Changes

The LayerNorm ablation is now implemented in these files:

- `src/po_dynamics/modules/models.py`
  - added `_build_layernorm_feature_layers(...)`
  - when `models.critic.layer_norm=true`, the critic feature MLP is built as repeated `LazyLinear -> LayerNorm -> activation` blocks
  - the final feature layer is `LazyLinear -> LayerNorm`, then the existing feature activation produces `features_value`
  - no extra LayerNorm is applied to `features_value` after that activation
  - the scalar value head remains `nn.LazyLinear(1)` with no LayerNorm
  - shared-feature mode is rejected when critic LayerNorm is enabled, because inserting critic-only LayerNorm into shared layers would also change the actor

- `src/po_dynamics/configs/env/gym-mujoco.yaml`
  - added `models.critic.layernorm.enabled: False`
  - added `models.critic.layernorm.eps: 1e-5`
  - added `models.critic.layernorm.elementwise_affine: True`
  - actor config is unchanged

No changes were made to:

- `build_policy_module(...)`
- actor config
- PPO loss code
- target-estimator code
- optimizer wiring

LayerNorm parameters are inside `value_module`, so `optimizer_value = Adam(value_module.parameters(), ...)` includes them automatically.

## Current Logging Semantics

The existing keys are preserved:

- `features_preactivation_value`
- `features_value`
- `all_preactivations_value`
- `state_value`

With critic LayerNorm enabled, `features_preactivation_value` is the normalized final critic feature preactivation. `all_preactivations_value` records linear and LayerNorm outputs because the recording wrapper treats non-activation modules as preactivation-producing modules.

## Suggested Config Overrides

Baseline:

```bash
python -m po_dynamics.solve env=gym-mujoco algo=ppo-clip env.name=Hopper-v4 seed=0
```

Critic LayerNorm:

```bash
python -m po_dynamics.solve \
  env=gym-mujoco \
  algo=ppo-clip \
  env.name=Hopper-v4 \
  seed=0 \
  models.critic.layernorm.enabled=true
```

Full Hopper-v4 experiment command:

```bash
python -m po_dynamics.solve \
  env=gym-mujoco \
  algo=ppo-clip \
  seed=25 \
  collector.total_env_steps=7500000 \
  optim.num_epochs=8 \
  models.activation=Tanh \
  env.name=Hopper-v4 \
  models.critic.layernorm.enabled=true
```

Short smoke-test override:

```bash
python -m po_dynamics.solve \
  env=gym-mujoco \
  algo=ppo-clip \
  env.name=Hopper-v4 \
  collector.total_env_steps=2048 \
  collector.agent_steps_per_env=128 \
  env.num_envs=1 \
  eval.log_level=101 \
  logging.save_model_level=101 \
  wandb.mode=disabled \
  models.critic.layernorm.enabled=true
```

If testing with the modified oracle critic target too, keep that as a separate factorial condition:

```bash
target_estimator_kwargs.critic.type=oracle_mc
models.critic.layernorm.enabled=true
```

Do not combine oracle targets and LayerNorm in the first comparison unless the goal is explicitly an interaction experiment.

## Experiment Matrix

Minimum useful matrix:

| Condition | Critic target | Critic LayerNorm | Purpose |
| --- | --- | --- | --- |
| baseline | GAE | off | current PPO reference |
| layernorm | GAE | on | isolated LayerNorm effect |
| oracle | oracle MC | off | isolated target effect |
| oracle + layernorm | oracle MC | on | interaction effect |

Use the same seeds, environment, total steps, optimizer settings, and logging levels across conditions.

## Metrics To Compare

Primary performance metrics:

- `batch/perf/avg_return`
- `batch/perf/max_return`
- `eval/*/perf/avg_return` if evaluation is enabled

Critic-specific diagnostics:

- `batch/start/feature_norms/...features_value`
- `batch/end/feature_norms/...features_value`
- `batch/start/effective_ranks/...features_value`
- `batch/end/effective_ranks/...features_value`
- `batch/diff/...features_value`
- `minibatch/grad_norm/critic`
- `minibatch/grad_norm/critic_applied`
- `minibatch/weight_norm/critic`
- `minibatch/loss/loss_critic`
- `minibatch/loss/features_value_loss_no_coef`

Actor degradation diagnostics:

- policy KL metrics
- policy diversity metrics
- actor feature effective rank
- final return collapse timing

The key question is whether critic LayerNorm improves critic feature stability without masking or worsening actor degradation.

## Main Risks

1. TorchRL `MLP` internals are bypassed for the critic when LayerNorm is enabled.
   - The actor still uses the original TorchRL `MLP`.
   - The critic LayerNorm path uses explicit lazy linear layers so LayerNorm can be placed after every feature linear layer.

2. `features_preactivation_value` semantics may change.
   - If LayerNorm overwrites this key, rank and norm metrics will measure normalized features, not raw preactivations.
   - That is acceptable for a first ablation if documented.

3. Shared actor/critic features can make the ablation ambiguous.
   - Keep `models.share_features: false` for the first experiment.
   - This is already the MuJoCo default.

4. LayerNorm parameters must be included in the critic optimizer.
   - If LayerNorm is inside `value_module`, `optimizer_value = Adam(value_module.parameters(), ...)` will include them automatically.

5. Normalizing value outputs is likely harmful.
   - Do not apply LayerNorm after `nn.LazyLinear(1)` in the first implementation.

## Implemented Scope

The current code implements:

- config switch under `models.critic.layernorm`
- critic feature LayerNorm after each feature linear layer
- no actor LayerNorm
- no value-head LayerNorm
- no PPO training-loop changes
- no target-estimator changes

This gives a clean and reversible critic-only experiment while preserving the current PPO training loop.
