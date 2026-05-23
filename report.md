# LayerNorm Implementation Report

Implementation of the **LN** and **LN-NS** interventions from:

> *Data, Auxiliary Losses, or Normalization Layers for Plasticity? A case study with PPO on Atari*
> Pyatko, Miele, Moalla, Gulcehre — CLAIRE, EPFL (NeurIPS 2024 Workshop, under review)

---

## What the Paper Specifies

From Appendix F.3:

> *"LayerNorm, introduced by Ba et al. (2016), is a widely used regularization technique in deep learning... We insert [normalization] layers immediately after each linear transform in both actor and critic networks."*

> *"We apply all modifications to both the actor and the critic."*

Two variants are tested:

- **LN**: LayerNorm with learnable affine parameters γ and β (standard LayerNorm).
- **LN-NS** (No Scaling): LayerNorm with γ fixed to 1 and β fixed to 0 — pure zero-mean, unit-variance normalization with no learned rescaling (`elementwise_affine=False` in PyTorch).

Both are applied as **architecture-only** modifications on top of the PPO-clip baseline, with no changes to the loss function or hyperparameters.

---

## Network Architecture

For MuJoCo (from `configs/env/gym-mujoco.yaml`):
- 2 hidden linear layers of size 64
- Tanh activations
- Separate actor and critic trunks (`share_features: False`)

### Without LayerNorm (baseline)

```
Actor / Critic trunk:
  LazyLinear(obs_dim → 64) → Tanh
  Linear(64 → 64)          → Tanh        ← feature layer output
  LazyLinear(64 → out_dim)               ← output head (no activation)
```

### With LayerNorm (LN)

```
Actor / Critic trunk:
  LazyLinear(obs_dim → 64) → LayerNorm(64) → Tanh
  Linear(64 → 64)          → LayerNorm(64) → Tanh   ← feature layer output
  LazyLinear(64 → out_dim)                           ← output head (unchanged)
```

LayerNorm is inserted **after each hidden linear layer, before the activation**. The output head (`LazyLinear`) is outside `build_features_module` and receives no normalization — consistent with the paper, which normalizes the feature trunk only.

---

## Implementation

### `src/po_dynamics/modules/models.py`

**1. Added `_NORM_CLASSES` and updated `forward_record_preactivations`**

```python
_NORM_CLASSES = (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.GroupNorm, nn.InstanceNorm1d)

def forward_record_preactivations(module, x, activation_class):
    ...
    else:
        x = module(x)
        if not (isinstance(module, activation_class)
                or isinstance(module, SquashDims)
                or isinstance(module, _NORM_CLASSES)):   # ← added
            all_preactivations.append(x)
```

Without this change, the LayerNorm output would also be recorded as a preactivation entry, doubling the number of recorded tensors per layer and breaking the shape of `all_preactivations_policy` / `all_preactivations_value`.

By excluding norm layers from recording, only the **linear output** (pre-norm) is recorded per block — same count and shape as the baseline. This keeps all downstream metrics (feature rank, preactivation norm, dead neurons) consistent across LN and non-LN runs.

> **Why record pre-norm rather than post-norm?**
> Post-LayerNorm outputs have unit variance by construction, so their norm is trivially bounded and uninformative for plasticity tracking. The pre-norm linear output reflects the network's actual representational magnitude and is more meaningful for collapse detection.

**2. Updated `build_features_module` to read `layer_norm` from config**

```python
layer_norm = getattr(model_config, "layer_norm", False)
layer_norm_learnable = getattr(model_config, "layer_norm_learnable", True)
layer_size = model_config.linear_layers.layer_size

norm_class = nn.LayerNorm if layer_norm else None
norm_kwargs = {"normalized_shape": [layer_size]}
if not layer_norm_learnable:
    norm_kwargs["elementwise_affine"] = False

pre_feature_layers.append(
    MLP(
        num_cells=layer_size,
        depth=model_config.linear_layers.num_layers - 1,
        out_features=layer_size,
        activation_class=getattr(nn, model_config.activation),
        activate_last_layer=False,
        device=device,
        norm_class=norm_class,
        norm_kwargs=norm_kwargs if layer_norm else None,
    )
)
```

TorchRL's `MLP` inserts `norm_class` after each linear layer and before each activation when provided. `normalized_shape=[layer_size]` must be passed explicitly because TorchRL cannot infer it from lazy layers. `activate_last_layer=False` ensures no norm is added after the final feature layer output.

The `getattr(..., False)` default makes this fully **backward-compatible**: all existing configs without `layer_norm` continue to work unchanged.

### `src/po_dynamics/configs/env/gym-mujoco.yaml`

Added `layer_norm` and `layer_norm_learnable` at the `models` level with defaults that disable LN, propagated to both `models.actor` and `models.critic` via Hydra interpolation:

```yaml
models:
  layer_norm: False
  layer_norm_learnable: True
  actor:
    layer_norm: ${models.layer_norm}
    layer_norm_learnable: ${models.layer_norm_learnable}
    ...
  critic:
    layer_norm: ${models.layer_norm}
    layer_norm_learnable: ${models.layer_norm_learnable}
    ...
```

Both actor and critic always share the same LayerNorm setting, matching the paper's requirement that all modifications are applied to both networks.

### New config files

**`configs/algo/ln.yaml`** — LN with learnable γ, β:
```yaml
defaults:
  - ppo-clip
  - _self_

algo: ln

models:
  layer_norm: True
  layer_norm_learnable: True
```

**`configs/algo/ln-ns.yaml`** — LN-NS with γ=1, β=0 fixed:
```yaml
defaults:
  - ppo-clip
  - _self_

algo: ln-ns

models:
  layer_norm: True
  layer_norm_learnable: False
```

**`configs/env_algo/gym-mujoco-ln.yaml`** — MuJoCo-specific combination config.

---

## Running

```bash
# PPO + LN (learnable gamma, beta) — Hopper-v4
conda run -n nrnt python src/po_dynamics/solve.py env=gym-mujoco algo=ln

# PPO + LN-NS (fixed gamma=1, beta=0) — Hopper-v4
conda run -n nrnt python src/po_dynamics/solve.py env=gym-mujoco algo=ln-ns

# Humanoid-v4
conda run -n nrnt python src/po_dynamics/solve.py env=gym-mujoco algo=ln env.name=Humanoid-v4
```

---

## Summary of Differences: LN vs LN-NS

| | LN | LN-NS |
|---|---|---|
| Affine parameters | Learnable γ, β | Fixed γ=1, β=0 |
| PyTorch argument | `elementwise_affine=True` (default) | `elementwise_affine=False` |
| Output | Normalized, then rescaled and shifted | Normalized only (zero-mean, unit-variance) |
| Extra parameters | +2 × 64 per layer per network | None |
| Paper finding | Better capacity loss; higher rank | Lower capacity loss than LN; more stable gradients |
