# CHAIN-SP: CHAIN Sampling Policy

Implementation of the **CHAIN-SP** auxiliary loss from:

> *Data, Auxiliary Losses, or Normalization Layers for Plasticity? A case study with PPO on Atari*
> Pyatko, Miele, Moalla, Gulcehre — CLAIRE, EPFL (NeurIPS 2024 Workshop, under review)

---

## Background

Deep RL agents suffer from **plasticity loss**: over the course of training, neural networks gradually lose the ability to incorporate new information, leading to a drop in episodic return. In PPO this is amplified by the re-use of stale rollout data across multiple optimisation epochs — each epoch shifts the policy further from the one that collected the data, increasing distribution shift.

**CHAIN** (Tang & Berseth, 2024) addresses this by penalising *output churn* — the change in a model's predictions on held-out data that occurs as a side-effect of each gradient update. It does so by adding an auxiliary loss that pulls the current model back toward a recent reference model.

**CHAIN-SP** (this paper, novel contribution) is a variant that uses the **sampling policy** — the model frozen at rollout-collection time — as the reference, rather than the model from the previous minibatch. This is a strictly stronger regularisation because the sampling policy is older, so CHAIN-SP prevents the model from drifting too far over the entire sequence of minibatch updates within one rollout.

---

## Algorithm

At each PPO iteration, after collecting a rollout batch with parameters $(\theta_t, \varphi_t)$, the following auxiliary losses are added to the standard PPO objective:

### Actor (Policy) Loss

$$\mathcal{L}^{\pi}_{\text{CHAIN-SP}} = \frac{1}{|\tilde{B}_t|} \sum_{s \in \tilde{B}_t} \mathrm{KL}\!\left(\pi_\theta(s) \,\|\, \pi_{\theta_t}(s)\right)$$

- $\pi_{\theta_t}$ — the **sampling policy** (frozen at rollout time)
- $\pi_\theta$ — the **current policy** (being updated)
- Penalises the KL divergence from the current policy to the sampling policy

### Critic (Value) Loss

$$\mathcal{L}^{V}_{\text{CHAIN-SP}} = \frac{1}{|\tilde{B}_t|} \sum_{s \in \tilde{B}_t} \left(V_{\varphi_t}(s) - V_\varphi(s)\right)^2$$

- $V_{\varphi_t}$ — the **sampling policy value function** (frozen at rollout time)
- $V_\varphi$ — the **current value function** (being updated)
- Penalises drift in value predictions from the rollout baseline

The total training objective becomes:

$$\mathcal{L} = \mathcal{L}_{\text{PPO}} + \mathcal{L}_{\text{value}} + \lambda_\pi \cdot \mathcal{L}^{\pi}_{\text{CHAIN-SP}} + \lambda_V \cdot \mathcal{L}^{V}_{\text{CHAIN-SP}}$$

where $\lambda_\pi$ and $\lambda_V$ are fixed scaling coefficients (`chain_sp_coef` in the config).

### Comparison with CHAIN

| | Reference model | Direction |
|---|---|---|
| **CHAIN** | Last minibatch update $(\theta_{i-1})$ | Weaker: reference moves with training |
| **CHAIN-SP** | Sampling policy $(\theta_t)$ | Stronger: reference is fixed for the whole rollout |

---

## Implementation

### Files changed

#### [`src/po_dynamics/modules/losses.py`](src/po_dynamics/modules/losses.py)

**`PPOLoss`** — new parameter `chain_sp_coef: float = 0.0`

Inside `forward`, after computing the standard KL and entropy terms:

```python
# KL(current policy || sampling policy)
kl_chain_sp = kl_divergence(new_dist, prev_dist)
loss_chain_sp_policy = chain_sp_coef * kl_chain_sp.mean()
```

- `prev_dist` is reconstructed from the distribution parameters stored in the rollout TensorDict (i.e. the sampling policy's `loc` and `scale` for continuous actions).
- `new_dist` is the current policy distribution obtained by a fresh forward pass.
- New keys returned: `loss_chain_sp_policy` (included in the gradient), `chain_sp_kl_no_coef` (logged for monitoring).

**`ValueLoss`** — new parameter `chain_sp_coef: float = 0.0`

Inside `forward`, after the critic forward pass:

```python
# (V_sampling - V_current)^2
value_sampling = prev_tensordict.get("state_value_sampling")
chain_sp_value_loss = (value_sampling.detach() - value).pow(2)
loss_chain_sp_value = chain_sp_coef * chain_sp_value_loss.mean()
```

- `state_value_sampling` is a snapshot of the critic's output taken **before any gradient updates** in the current iteration (see `solve.py` below).
- New keys returned: `loss_chain_sp_value` (included in the gradient), `chain_sp_value_loss_no_coef` (logged for monitoring).

Both additions are **backward-compatible**: defaulting `chain_sp_coef=0.0` disables the loss with no overhead.

#### [`src/po_dynamics/solve.py`](src/po_dynamics/solve.py)

After target estimation and before the epoch loop, the sampling policy's value outputs are snapshotted:

```python
if getattr(loss_module_value, "chain_sp_coef", 0.0) > 0.0:
    data.set("state_value_sampling", data.get("state_value").clone())
```

At this point `data["state_value"]` was computed by the unmodified sampling policy (no gradient updates have occurred yet), so it is a faithful record of $V_{\varphi_t}(s)$.

The sampling policy's distribution parameters (`loc`, `scale`) are already stored in `data` by TorchRL's collector during rollout, so no additional snapshotting is needed for the actor side.

### New config files

#### [`src/po_dynamics/configs/algo/chain-sp.yaml`](src/po_dynamics/configs/algo/chain-sp.yaml)

Extends `ppo-clip` with `chain_sp_coef: 1.0` on both losses.

#### [`src/po_dynamics/configs/env_algo/gym-mujoco-chain-sp.yaml`](src/po_dynamics/configs/env_algo/gym-mujoco-chain-sp.yaml)

MuJoCo-specific overrides; defaults to `Hopper-v4`.

---

## Running

```bash
# Hopper-v4
conda run -n nrnt python src/po_dynamics/solve.py \
    env=gym-mujoco algo=chain-sp

# Humanoid-v4
conda run -n nrnt python src/po_dynamics/solve.py \
    env=gym-mujoco algo=chain-sp env.name=Humanoid-v4

# Tune the coefficient (paper swept {0.01, 0.1, 1.0, 10.0})
conda run -n nrnt python src/po_dynamics/solve.py \
    env=gym-mujoco algo=chain-sp \
    loss.policy.kwargs.chain_sp_coef=0.1 \
    loss.value.kwargs.chain_sp_coef=0.1
```

---

## Logged metrics

The following keys are automatically logged to wandb alongside the standard PPO metrics:

| Key | Description |
|---|---|
| `loss/loss_chain_sp_policy` | Scaled actor CHAIN-SP loss ($\lambda_\pi \cdot \mathcal{L}^\pi$) |
| `loss/chain_sp_kl_no_coef` | Raw KL(current \|\| sampling), unscaled |
| `loss/loss_chain_sp_value` | Scaled critic CHAIN-SP loss ($\lambda_V \cdot \mathcal{L}^V$) |
| `loss/chain_sp_value_loss_no_coef` | Raw $(V_{\varphi_t} - V_\varphi)^2$, unscaled |

---

## Notes

- The paper applies the CHAIN-SP loss to **both** actor and critic with a **fixed** coefficient, unlike the original CHAIN paper which applied it only to the actor with a dynamic coefficient.
- The coefficient `chain_sp_coef` is shared between policy and value in the config but can be set independently at the command line.
- The paper found CHAIN-SP to be among the best-performing churn-based interventions, outperforming the original CHAIN on plasticity metrics across most environments.
