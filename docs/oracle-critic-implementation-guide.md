# Oracle-Critic Implementation Guide

## Goal

You want to change this codebase so that the critic no longer uses GAE targets and instead uses an "oracle" target.

In practice, for this repository, "oracle" should mean a full discounted Monte Carlo return computed from sampled trajectories:

$$
G_t = \sum_{k=t}^{T-1} \gamma^{k-t} r_k
$$

This is not the exact value function $V^\pi(s)$, but it is the cleanest non-bootstrapped target available from data.

This guide explains:

1. which files you should read first
2. exactly where the critic target is wired in
3. how to modify the code with minimal disruption
4. how to train and compare on Hopper-v4

## Files you should read first

Read these in this order.

### 1. `src/po_dynamics/solve.py`

This is the main training entry point and the only file that currently decides how actor and critic targets are created.

Read these sections carefully:

- target-estimator construction
- the training loop section where `value_module(batches)` is called
- the block where `target_estimator_critic(batches)` and `target_estimator_actor(batches)` are executed
- `compute_complete_episode_mask(...)`
- `fix_and_augment_config(...)`

This file is where the real change must happen.

### 2. `src/po_dynamics/modules/losses.py`

You do not need to rewrite the value loss. You need to understand what key it consumes.

The important fact is:

- `ValueLoss` reads whatever is stored in `value_target_critic`
- it can already mask incomplete episodes with `use_episodic_mask`

So once you place the right target tensor into `value_target_critic`, the critic loss will already work.

### 3. `src/po_dynamics/configs/solve.yaml`

This file defines the global target-estimator settings:

- `target_estimator_kwargs.gamma`
- `target_estimator_kwargs.lmbda`
- per-branch settings for `critic` and `actor`

You should extend this config so the critic target type becomes selectable instead of hard-coded.

### 4. `src/po_dynamics/configs/env_algo/gym-mujoco-ppo.yaml`

This is the effective PPO default for MuJoCo, including Hopper-v4.

It tells you the baseline you want to preserve while changing only the critic target:

- `gamma = 0.99`
- `lambda = 0.95`
- `num_epochs = 10`
- `minibatch_size = 64`
- `collector.agent_steps_per_env = 1024`

### 5. `src/po_dynamics/configs/env/gym-mujoco.yaml`

This tells you the MuJoCo environment defaults:

- default env family is MuJoCo v4
- observation normalization is enabled
- reward clipping is disabled
- default collector uses parallel envs

You need this so your Hopper-v4 run stays comparable to the baseline.

## Where the current critic GAE is hard-coded

In `src/po_dynamics/solve.py`, the current code builds two GAE estimators directly:

- one for the critic
- one for the actor

Conceptually it does this:

```python
target_estimator_critic = GAE(...)
target_estimator_critic.set_keys(value_target="value_target_critic", advantage="advantage_critic")

target_estimator_actor = GAE(...)
target_estimator_actor.set_keys(value_target="value_target_actor", advantage="advantage_actor")
```

That is the main reason the critic is forced to use GAE right now.

Later in the training loop, the code computes values and then runs both estimators on the collected batch.

So the critic target path is:

1. collect rollout batch
2. compute current and next state values
3. run `target_estimator_critic(batches)`
4. store result in `value_target_critic`
5. value loss reads `value_target_critic`

This is the only path you need to change for a critic-only oracle ablation.

## Minimal modification strategy

Do not rewrite PPO. Do not touch the loss math first. Just make the critic target pluggable.

The clean minimal strategy is:

1. keep actor target estimation unchanged
2. replace only critic target generation
3. write the new target into `value_target_critic`
4. enable masking for incomplete trajectories when using Monte Carlo returns

## Recommended code changes

## Change 1: make critic target type configurable

Add a new selector to the config, for example in `src/po_dynamics/configs/solve.yaml`:

```yaml
target_estimator_kwargs:
  gamma: 1
  lmbda: 1
  critic:
    type: gae
    gamma: ${target_estimator_kwargs.gamma}
    lmbda: ${target_estimator_kwargs.lmbda}
  actor:
    type: gae
    gamma: ${target_estimator_kwargs.gamma}
    lmbda: ${target_estimator_kwargs.lmbda}
```

For your oracle critic experiment, you would later override:

```yaml
target_estimator_kwargs:
  critic:
    type: oracle_mc
```

You can keep the actor on:

```yaml
target_estimator_kwargs:
  actor:
    type: gae
```

## Change 2: add a small target-estimator factory in `solve.py`

Instead of directly instantiating `GAE(...)`, add a helper such as:

```python
def build_target_estimator(kind_config, value_target_key, advantage_key):
    if kind_config.type == "gae":
        estimator = GAE(gamma=kind_config.gamma, lmbda=kind_config.lmbda, value_network=None)
        estimator.set_keys(value_target=value_target_key, advantage=advantage_key)
        return estimator
    if kind_config.type == "oracle_mc":
        return None
    raise ValueError(...)
```

Then build the estimators using the factory.

Why return `None` for oracle MC:

- GAE is a module you can call directly on `batches`
- your Monte Carlo target is simpler to compute explicitly in the training loop
- this keeps the change local and easy to debug

## Change 3: compute oracle Monte Carlo targets in the training loop

Right now, after values are computed, the code runs:

```python
target_estimator_critic(batches)
target_estimator_actor(batches)
```

Replace that with branching logic:

- if critic type is `gae`, keep the current path
- if critic type is `oracle_mc`, compute full discounted returns manually and write them into `value_target_critic`

Pseudo-code:

```python
if config.target_estimator_kwargs.critic.type == "gae":
    target_estimator_critic(batches)
elif config.target_estimator_kwargs.critic.type == "oracle_mc":
    value_target_critic = compute_oracle_mc_returns(
        batches,
        gamma=config.target_estimator_kwargs.critic.gamma,
    )
    batches.set("value_target_critic", value_target_critic)
else:
    raise ValueError(...)

if config.target_estimator_kwargs.actor.type == "gae":
    target_estimator_actor(batches)
else:
    raise ValueError(...)
```

For the first version, keep actor target generation unchanged. That gives you a clean critic-only ablation.

## Change 4: implement `compute_oracle_mc_returns(...)`

Add a helper in `solve.py` first. If it grows later, move it to a new module.

The function should:

1. read rewards from `batches[("next", "reward")]`
2. read episode termination from `batches[("next", "done")]` or termination logic consistent with the rest of the code
3. compute backward discounted returns over the time dimension
4. stop propagation at true episode boundaries
5. return a tensor shaped like `state_value`

A practical version is:

```python
def compute_oracle_mc_returns(batches, gamma):
    rewards = batches.get(("next", "reward"))
    done = batches.get(("next", "done")).float()
    returns = torch.zeros_like(rewards)
    running_return = torch.zeros_like(rewards[:, -1])

    for t in reversed(range(rewards.shape[1])):
        running_return = rewards[:, t] + gamma * running_return * (1.0 - done[:, t])
        returns[:, t] = running_return

    return returns
```

This gives you per-step full returns within each episode segment present in the batch.

## Change 5: mask incomplete trajectories for the critic in oracle mode

This is the most important detail.

The PPO collector is not episodic by default in MuJoCo:

- `collector.is_episodic: False`

That means some trajectories in a rollout batch are cut mid-episode. For those samples, a plain backward return over the batch is not a true full Monte Carlo return.

The code already contains the right tool:

- `compute_complete_episode_mask(batches)`

And the value loss already supports:

- `use_episodic_mask`

So for the oracle critic condition, you should use both.

Recommended behavior:

- compute `complete_episode_mask`
- attach it to the batch
- set `loss.value.kwargs.use_episodic_mask=True` for the oracle condition

This makes the critic train only on transitions whose episode actually finished inside the batch.

Without this, your so-called oracle target is partly a truncated return and the comparison against GAE becomes muddy.

## Change 6: optional actor-side extension later

Once critic-only oracle works, you can add a second condition where the actor advantage uses the MC target too.

For that condition, after computing `value_target_critic`, define:

```python
advantage_actor = batches.get("value_target_critic") - batches.get("state_value")
batches.set("advantage_actor", advantage_actor)
```

Then keep the PPO clipped actor loss unchanged.

Do not do this in the first implementation if your goal is isolating the critic effect.

## Suggested patch shape

If you want the smallest first change, touch only these files:

- `src/po_dynamics/solve.py`
- `src/po_dynamics/configs/solve.yaml`

If you want a cleaner design, add one new helper module too:

- `src/po_dynamics/modules/targets.py`

In that cleaner design:

- `targets.py` contains `compute_oracle_mc_returns(...)`
- `solve.py` imports and calls it
- config still controls the target type

## What not to change in the first iteration

Do not change these yet:

- actor loss formula
- PPO clipping settings
- model architecture
- optimizer settings
- observation normalization
- reward transforms
- rollout length
- number of environments

If you change those together with the critic target, you will not know what caused any improvement or failure.

## How to build the Hopper-v4 training

## Baseline Hopper-v4 condition

Start from the MuJoCo PPO baseline and only set the environment explicitly.

A clean baseline command is:

```bash
python -m po_dynamics.solve \
  env=gym-mujoco \
  env.name=Hopper-v4 \
  seed=25 \
  collector.total_env_steps=5000000 \
  optim.num_epochs=10 \
  models.activation=ReLU \
  optim.anneal_linearly=False \
  wandb.mode=online \
  outputs_subdir=dev \
  job_subdir=hopper-oracle/baseline
```

This matches the release sweep structure closely enough for a first run.

## Oracle-critic Hopper-v4 condition

After you add the target-type switch, run:

```bash
python -m po_dynamics.solve \
  env=gym-mujoco \
  env.name=Hopper-v4 \
  seed=25 \
  collector.total_env_steps=5000000 \
  optim.num_epochs=10 \
  models.activation=ReLU \
  optim.anneal_linearly=False \
  target_estimator_kwargs.critic.type=oracle_mc \
  target_estimator_kwargs.critic.gamma=0.99 \
  target_estimator_kwargs.actor.type=gae \
  loss.value.kwargs.use_episodic_mask=True \
  wandb.mode=online \
  outputs_subdir=dev \
  job_subdir=hopper-oracle/critic-mc
```

## Recommended pilot matrix for Hopper-v4

Before sweeping everything, run this smaller matrix:

- env: `Hopper-v4`
- seeds: `25, 7, 64`
- critic target: `gae`, `oracle_mc`
- epochs: `10`
- activation: `ReLU`

That gives you a quick read on whether the change is doing anything real.

## Recommended full Hopper-v4 comparison

Once the pilot works, match the paper-style release pattern more closely:

- seeds: `25, 7, 64, 27, 4`
- epochs: `10, 15, 20`
- activations: `Tanh, ReLU`
- total env steps: `5,000,000`
- conditions:
  - baseline critic GAE
  - oracle critic MC
  - optional later: oracle critic MC plus actor MC-based advantage

## What to monitor during Hopper training

Do not judge only from final return.

Watch these metrics already logged by the codebase:

- `batch/perf/avg_return_raw`
- actor feature rank
- critic feature rank
- value diversity
- KL metrics
- clipped fraction
- critic loss

For the oracle condition, you should additionally log or inspect:

- fraction of samples surviving `complete_episode_mask`

If that fraction is very small, the oracle-critic condition may be too data-starved and you may need to reconsider rollout structure.

## Good implementation order

Follow this order.

1. Add config support for `target_estimator_kwargs.critic.type`
2. Add a local helper in `solve.py` to compute MC returns
3. Branch critic target construction in the training loop
4. Enable episodic masking for the oracle condition
5. Run one Hopper-v4 baseline seed
6. Run one Hopper-v4 oracle seed
7. Compare logs and verify target tensors are sane
8. Only then expand to multi-seed runs

## Sanity checks before large training

Before launching the full Hopper experiment, verify these manually on one short run:

1. `value_target_critic` has the same shape as `state_value`
2. oracle targets are larger early in trajectories and decay toward the end as expected
3. completed-episode masking is actually active
4. critic loss decreases without NaNs
5. baseline and oracle runs differ only in the critic target path

## Bottom line

If your goal is only to replace critic GAE with oracle MC return, the main file to modify is `src/po_dynamics/solve.py`.

You do not need to redesign the loss. You only need to:

- make critic target type configurable
- compute Monte Carlo returns for the critic branch
- write them into `value_target_critic`
- mask incomplete episodes in oracle mode

Then train Hopper-v4 by keeping the MuJoCo PPO baseline fixed and varying only the critic target.
