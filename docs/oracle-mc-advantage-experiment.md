# Oracle Monte Carlo Advantage Experiment

## Question

The proposed experiment replaces the GAE advantage used by the actor/critic path with a Monte Carlo return baseline:

$$
G_t = \sum_{k=0}^{T-t} \gamma^k r_{t+k}
$$

and

$$
\hat{A}^{\mathrm{MC}}_t = G_t - \bar{G},
$$

where $\bar{G}$ is the mean Monte Carlo return over the rollout batch.

This document answers two things:

1. whether the current code already supports this exact `oracle_mc` option
2. how to implement it cleanly if it does not

## Current Status

The current structure already includes a partial `oracle_mc` option, but not the exact method above.

Implemented today:

- `src/po_dynamics/solve.py` has `build_target_estimator(...)`.
- `build_target_estimator(...)` accepts `target_estimator_kwargs.critic.type=oracle_mc`.
- `compute_oracle_mc_returns(...)` computes backward discounted returns from sampled rewards.
- The training loop writes those returns into `value_target_critic`.
- The training loop also writes `advantage_critic = value_target_critic - state_value`.
- `fix_and_augment_config(...)` enables the value-loss episodic mask when the critic target is `oracle_mc`.

Not implemented yet:

- `target_estimator_kwargs.actor.type=oracle_mc` is not accepted.
- The policy loss still reads `loss.policy.advantage`, which is currently `advantage_actor`.
- `advantage_actor` is still produced by GAE.
- The implemented MC critic advantage is `G_t - V_\phi(s_t)`, not `G_t - \bar{G}`.
- There is no batch-mean return baseline key such as `advantage_actor = mc_return - mc_return.mean()`.

So the answer is:

> The code already supports MC returns as a critic target, but it does not yet support the requested oracle-MC actor advantage $\hat{A}^{\mathrm{MC}}_t = G_t - \bar{G}$.

## Implementation Plan

Keep the current implementation narrow and explicit. Do not rewrite PPO. Add a second oracle-MC mode for the actor advantage while preserving the existing critic-only MC target.

### 1. Extend the target-estimator config

The current config shape is already suitable:

```yaml
target_estimator_kwargs:
  gamma: 0.99
  lmbda: 0.95
  critic:
    type: gae
    gamma: ${target_estimator_kwargs.gamma}
    lmbda: ${target_estimator_kwargs.lmbda}
  actor:
    type: gae
    gamma: ${target_estimator_kwargs.gamma}
    lmbda: ${target_estimator_kwargs.lmbda}
```

For this experiment, add support for:

```yaml
target_estimator_kwargs:
  critic:
    type: oracle_mc
  actor:
    type: oracle_mc
```

The important distinction:

- `critic.type=oracle_mc` controls the value regression target `value_target_critic`.
- `actor.type=oracle_mc` controls the policy-gradient advantage `advantage_actor`.

This allows three clean ablations:

| Condition | Critic target | Actor advantage |
| --- | --- | --- |
| Baseline PPO | GAE/TD-lambda | GAE |
| MC critic only | MC return `G_t` | GAE |
| Oracle-MC actor | MC return `G_t` | `G_t - mean_batch(G_t)` |

### 2. Reuse `compute_oracle_mc_returns(...)`

The existing helper computes:

```python
G_t = r_t + gamma * G_{t+1} * (1 - done_t)
```

backward over the rollout time dimension.

That is the right core primitive for both:

- critic target: `value_target_critic = G_t`
- actor advantage: `advantage_actor = G_t - batch_mean(G_t)`

### 3. Add actor-side branching in the training loop

The current actor target block only permits GAE. Change it conceptually from:

```python
if actor.type == "gae":
    target_estimator_actor(batches)
else:
    raise ValueError(...)
```

to:

```python
if actor.type == "gae":
    target_estimator_actor(batches)
elif actor.type == "oracle_mc":
    mc_returns = compute_oracle_mc_returns(
        batches,
        gamma=config.target_estimator_kwargs.actor.gamma,
    )
    baseline = mc_returns.mean()
    batches.set("value_target_actor", mc_returns)
    batches.set("advantage_actor", mc_returns - baseline)
else:
    raise ValueError(...)
```

If episodic masking is active, compute the baseline over valid samples only:

```python
mask = batches.get(loss_module_policy.tensor_keys.complete_episode_mask)
baseline = (mc_returns * mask).sum() / mask.sum().clamp_min(1)
advantage_actor = (mc_returns - baseline) * mask
```

For a strict Monte Carlo experiment, this masked version is preferable when rollouts may contain incomplete terminal fragments.

### 4. Avoid recomputing MC returns twice

If both critic and actor use `oracle_mc`, compute the MC returns once:

```python
oracle_mc_returns = None

if critic.type == "oracle_mc" or actor.type == "oracle_mc":
    oracle_mc_returns = compute_oracle_mc_returns(...)
```

Then write:

```python
batches.set("value_target_critic", oracle_mc_returns)
batches.set("value_target_actor", oracle_mc_returns)
```

as needed.

Use the same `gamma` for actor and critic in the first experiment. Supporting different actor/critic gammas is possible but makes interpretation worse.

### 5. Update config validation

`build_target_estimator(...)` already returns `None` for `oracle_mc`. That is fine.

Add two guardrails:

- reject unknown actor target types
- when either actor or critic target type is `oracle_mc`, enable the relevant episodic mask or require full-episode batches

Conceptually:

```python
if actor.type == "oracle_mc" or critic.type == "oracle_mc":
    config.loss.value.kwargs.use_episodic_mask = True
    config.loss.policy.kwargs.use_episodic_mask = True
```

This matters because a rollout ending due only to batch truncation does not contain a full return-to-go.

## Experiment Command Shape

For MuJoCo PPO, the intended override should look like:

```bash
python -m po_dynamics.solve \
  env_algo=gym-mujoco-ppo \
  target_estimator_kwargs.critic.type=oracle_mc \
  target_estimator_kwargs.actor.type=oracle_mc \
  loss.policy.advantage=advantage_actor
```

The `loss.policy.advantage=advantage_actor` setting is already the PPO default, but keeping it visible in experiment configs makes the ablation easier to audit.

## Theoretical Effect

### Policy-gradient identity

For a stochastic policy $\pi_\theta(a|s)$, the episodic objective is:

$$
J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_{t=0}^{T} \gamma^t r_t\right].
$$

The policy-gradient theorem gives:

$$
\nabla_\theta J(\theta)
=
\mathbb{E}\left[
\sum_t \nabla_\theta \log \pi_\theta(a_t|s_t) A^\pi(s_t,a_t)
\right].
$$

A valid baseline $b(s_t)$ may be subtracted without changing the expected gradient:

$$
\mathbb{E}_{a_t \sim \pi_\theta}
\left[
\nabla_\theta \log \pi_\theta(a_t|s_t)b(s_t)
\right]
=
b(s_t)\nabla_\theta \sum_{a_t}\pi_\theta(a_t|s_t)
=
0.
$$

A fixed constant baseline is also action-independent, so in expectation it does not change the policy-gradient direction:

$$
\mathbb{E}\left[\nabla_\theta \log \pi_\theta(a_t|s_t)c\right] = 0.
$$

The batch mean baseline $\bar{G}$ has a small finite-batch subtlety because it is estimated from the same sampled returns. For independent sampled trajectory-time items indexed by $i$, define $g_i = \nabla_\theta \log \pi_\theta(a_i|s_i)$ and $G_i$ as the return-to-go. The batch estimator is:

$$
\hat{g}_{\mathrm{MC}}
=
\frac{1}{N}\sum_{i=1}^{N} g_i\left(G_i - \frac{1}{N}\sum_{j=1}^{N}G_j\right).
$$

Taking expectation:

$$
\mathbb{E}[\hat{g}_{\mathrm{MC}}]
=
\frac{1}{N}\sum_i \mathbb{E}[g_iG_i]
-
\frac{1}{N^2}\sum_i\sum_j \mathbb{E}[g_iG_j].
$$

For $j \neq i$, independence gives:

$$
\mathbb{E}[g_iG_j] = \mathbb{E}[g_i]\mathbb{E}[G_j] = 0.
$$

For $j=i$, the term is $\mathbb{E}[g_iG_i]$. Therefore:

$$
\mathbb{E}[\hat{g}_{\mathrm{MC}}]
=
\left(1-\frac{1}{N}\right)
\mathbb{E}[g_iG_i].
$$

So the same-batch mean baseline introduces an $O(1/N)$ shrinkage of the expected gradient magnitude in this simplified independent-sample setting, but it does not change the expected direction. With large PPO rollout batches this bias is usually small. A leave-one-out batch mean would remove even this shrinkage, but is usually unnecessary for a first ablation.

### Bias comparison with GAE

GAE computes:

$$
\hat{A}^{\mathrm{GAE}}_t
=
\sum_{l=0}^{\infty}(\gamma\lambda)^l\delta_{t+l},
$$

where

$$
\delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t).
$$

This estimator depends on the learned critic. If $V_\phi \neq V^\pi$, then the TD residuals contain approximation error. Smaller $\lambda$ usually lowers variance but increases bootstrap bias.

The oracle-MC estimator:

$$
\hat{A}^{\mathrm{MC}}_t = G_t - \bar{G}
$$

does not bootstrap from $V_\phi$. In full episodes:

$$
\mathbb{E}[G_t \mid s_t,a_t] = Q^\pi(s_t,a_t).
$$

Thus the MC return removes critic bootstrap bias from the actor advantage. It tests whether PPO collapse is caused by critic target bias or by actor-side optimization/representation dynamics.

### Variance comparison

The cost is higher variance. The variance of the return-to-go is:

$$
\mathrm{Var}(G_t)
=
\mathrm{Var}\left(\sum_{k=0}^{T-t}\gamma^k r_{t+k}\right).
$$

When rewards are noisy or horizons are long, this can be much larger than the variance of a bootstrapped estimator. GAE trades bias for variance reduction by mixing value predictions into the target.

Subtracting $\bar{G}$ reduces variance from a constant component of returns, but it does not use state information. A learned value baseline $V_\phi(s_t)$ can reduce variance more strongly because it approximates:

$$
\mathbb{E}[G_t \mid s_t].
$$

So the expected ordering is:

```text
lowest bootstrap bias: MC return
lowest variance: well-fit value baseline / GAE
highest sensitivity to long horizons: MC return
```

### Why performance may improve

Oracle-MC may improve performance if the current critic is a major source of bad actor updates. In that case:

- GAE advantages inherit critic approximation error.
- A collapsing or poorly fit critic can create wrong advantage signs.
- Wrong advantage signs push PPO toward actions that are not actually return-improving.
- Replacing GAE with $G_t - \bar{G}$ removes this learned-critic dependency from the actor update.

Expected signature:

- actor updates become better aligned with realized returns
- critic explained variance may matter less for policy improvement
- collapse is delayed or weakened when `actor.type=oracle_mc`

### Why performance may degrade

Oracle-MC may also reduce performance because PPO is sample-limited and updates each rollout for multiple epochs. High-variance advantages can make the clipped surrogate noisier:

$$
L^{\mathrm{CLIP}}(\theta)
=
\mathbb{E}
\left[
\min\left(
\rho_t(\theta)\hat{A}_t,
\mathrm{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon)\hat{A}_t
\right)
\right].
$$

If $\hat{A}_t$ has large variance:

- minibatch gradients have larger variance
- clipping activates on noisier signs and magnitudes
- policy updates can become less sample-efficient
- more seeds may be required to distinguish real improvement from noise

This is especially important in long-horizon tasks, sparse-reward tasks, and Atari-style environments.

## Interpretation

The experiment should be interpreted as a causal ablation of the advantage source.

If oracle-MC improves return or delays collapse:

- critic-induced bias or advantage-quality errors are plausible contributors
- the claim that collapse is independent of critic quality needs qualification

If oracle-MC does not improve return and actor rank still collapses:

- the evidence favors actor-side representation or PPO update dynamics
- critic bootstrap bias is unlikely to be the primary cause

If oracle-MC improves critic metrics but hurts return:

- MC returns may be statistically cleaner targets but worse policy-gradient estimators under finite batch sizes
- compare variance, KL spikes, clip fraction, entropy, and seed stability before drawing conclusions

## Recommended First Comparison

Run these three conditions with identical seeds:

| Name | `critic.type` | `actor.type` | Policy advantage |
| --- | --- | --- | --- |
| `ppo_gae` | `gae` | `gae` | GAE |
| `critic_oracle_mc` | `oracle_mc` | `gae` | GAE |
| `actor_oracle_mc` | `oracle_mc` | `oracle_mc` | `G_t - mean_batch(G_t)` |

Track:

- return and collapse time
- actor feature effective rank
- critic feature effective rank
- critic explained variance against `value_target_critic`
- advantage mean, standard deviation, and sign stability
- PPO KL, clip fraction, entropy, and gradient norms

This separates "better critic target" from "different policy-gradient advantage", which are different mechanisms.

## Implemented Changes

The oracle-MC actor advantage is now implemented in `src/po_dynamics/solve.py`.

Added:

- `compute_batch_mean_centered_returns(...)`
  - computes `returns - returns.mean()` when no mask is used
  - computes the mean over valid complete-episode samples when an episodic mask is active
  - zeros invalid samples after centering when masked
- actor target branch for `target_estimator_kwargs.actor.type=oracle_mc`
  - computes Monte Carlo returns with `compute_oracle_mc_returns(...)`
  - writes `value_target_actor = G_t`
  - writes `advantage_actor = G_t - mean_batch(G_t)`
  - does not subtract `state_value`
  - therefore bypasses critic output in the actor update
- a small per-batch MC-return cache keyed by `gamma`
  - if both actor and critic use `oracle_mc` with the same `gamma`, returns are computed once
- config fixup
  - if `target_estimator_kwargs.actor.type=oracle_mc`, `loss.policy.kwargs.use_episodic_mask=True`
  - the previous critic-side behavior remains: if `critic.type=oracle_mc`, `loss.value.kwargs.use_episodic_mask=True`

Unchanged:

- `critic.type=oracle_mc` still trains the critic against `value_target_critic = G_t`
- `critic.type=gae` still uses TorchRL GAE for the critic target
- `actor.type=gae` still uses TorchRL GAE for `advantage_actor`
- the PPO loss still reads `loss.policy.advantage`, which should remain `advantage_actor`

Important detail:

The stored oracle-MC actor signal is exactly:

$$
\hat{A}^{\mathrm{MC}}_t = G_t - \bar{G}.
$$

However, the PPO loss may still normalize this signal internally if `loss.policy.kwargs.normalize_advantage=True`. For the exact formula above, disable that option. For a more standard PPO-style run, leave it enabled.

## Hopper-v4 Training Commands

Use the MuJoCo environment config, switch the environment name to Hopper, and use the PPO algorithm config:

```bash
python -m po_dynamics.solve \
  env=gym-mujoco \
  algo=ppo \
  env.name=Hopper-v4 \
  seed=25 \
  collector.total_env_steps=5000000 \
  optim.num_epochs=10 \
  models.activation=ReLU \
  optim.anneal_linearly=False \
  wandb.mode=online \
  outputs_subdir=dev \
  job_subdir=hopper-oracle/ppo-gae
```

Run the critic-only MC control:

```bash
python -m po_dynamics.solve \
  env=gym-mujoco \
  algo=ppo \
  env.name=Hopper-v4 \
  seed=25 \
  collector.total_env_steps=5000000 \
  optim.num_epochs=10 \
  models.activation=ReLU \
  optim.anneal_linearly=False \
  target_estimator_kwargs.critic.type=oracle_mc \
  target_estimator_kwargs.actor.type=gae \
  wandb.mode=online \
  outputs_subdir=dev \
  job_subdir=hopper-oracle/critic-oracle-mc
```

Run the exact oracle-MC actor experiment:

```bash
python -m po_dynamics.solve \
  env=gym-mujoco \
  algo=ppo \
  env.name=Hopper-v4 \
  seed=25 \
  collector.total_env_steps=5000000 \
  optim.num_epochs=10 \
  models.activation=ReLU \
  optim.anneal_linearly=False \
  target_estimator_kwargs.critic.type=oracle_mc \
  target_estimator_kwargs.actor.type=oracle_mc \
  loss.policy.kwargs.normalize_advantage=False \
  wandb.mode=online \
  outputs_subdir=dev \
  job_subdir=hopper-oracle/actor-oracle-mc-exact
```

Run the PPO-normalized oracle-MC variant:

```bash
python -m po_dynamics.solve \
  env=gym-mujoco \
  algo=ppo \
  env.name=Hopper-v4 \
  seed=25 \
  collector.total_env_steps=5000000 \
  optim.num_epochs=10 \
  models.activation=ReLU \
  optim.anneal_linearly=False \
  target_estimator_kwargs.critic.type=oracle_mc \
  target_estimator_kwargs.actor.type=oracle_mc \
  loss.policy.kwargs.normalize_advantage=True \
  wandb.mode=online \
  outputs_subdir=dev \
  job_subdir=hopper-oracle/actor-oracle-mc-normalized
```

For the first full comparison, run at least seeds `25`, `50`, `75`, `100`, and `125` for:

- `ppo-gae`
- `critic-oracle-mc`
- `actor-oracle-mc-exact`
- optionally `actor-oracle-mc-normalized`

The exact condition is the closest match to the requested equation. The normalized condition is useful because the existing PPO baseline normally normalizes advantages, so it isolates the advantage source while preserving PPO's usual scale control.
