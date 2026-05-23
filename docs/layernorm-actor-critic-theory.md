# LayerNorm Placement in PPO Actor-Critic Networks

This note summarizes the expected mathematical and theoretical effects of adding LayerNorm (LN) to the actor, the critic, or both in this PPO codebase.

## Setup

For a hidden vector `h in R^d`, LayerNorm computes

```text
mu(h) = (1/d) sum_i h_i
sigma(h) = sqrt((1/d) sum_i (h_i - mu(h))^2 + eps)
LN(h)_i = gamma_i * (h_i - mu(h)) / sigma(h) + beta_i
```

With learnable affine parameters, `gamma` and `beta` can recover useful scale and offset while still normalizing sample-wise hidden statistics.

In this repository, when `layer_norm: True`, the MLP trunk is effectively:

```text
Linear -> LayerNorm -> activation
Linear -> LayerNorm -> activation
LayerNorm on trunk output
output head unchanged
```

The final policy or value output head is not normalized directly.

## Actor-Only LayerNorm

The actor parameterizes the policy `pi_theta(a | s)`. PPO updates the actor with a clipped surrogate such as

```text
L_actor(theta) = E[min(r_t(theta) A_t, clip(r_t(theta), 1-eps, 1+eps) A_t)]
r_t(theta) = pi_theta(a_t | s_t) / pi_theta_old(a_t | s_t)
```

Adding LN to the actor changes the mapping

```text
s -> phi_theta(s) -> policy logits or Gaussian parameters
```

by making hidden features less sensitive to absolute activation scale. This can reduce runaway logit or mean changes, improve conditioning of actor gradients, and slow representation rank collapse in the policy trunk. The expected stabilizing effect is direct because PPO collapse is often visible as policy distribution collapse: entropy falls, action diversity shrinks, KL spikes or saturates, and many actor features become low-rank or inactive.

The risk is that LN also removes potentially useful state-dependent feature scale. If the actor used activation magnitude to encode confidence or action amplitude, LN may constrain that signal unless the affine parameters relearn it. With learnable affine LN this risk is smaller, but not zero.

Expected signatures if actor collapse is primary:

```text
actor-only LN improves return stability
actor feature rank / action diversity improve
policy entropy decays more slowly
critic EV may improve indirectly because data distribution is less pathological
```

## Critic-Only LayerNorm

The critic estimates `V_phi(s)` and trains on a target such as GAE/TD-lambda:

```text
L_critic(phi) = E[(V_phi(s_t) - V_target_t)^2]
```

The critic also affects the actor through the advantage estimate:

```text
A_t = V_target_t - V_phi(s_t)
```

or through GAE recursion. Therefore, critic representation quality can affect actor learning even if the actor architecture is unchanged.

Adding LN only to the critic can improve the conditioning of value regression. In particular, it may reduce hidden activation scale drift, keep value features higher-rank, and make the value head see a more stable feature distribution. If the critic previously collapsed to nearly constant features or poorly fit targets, LN can improve explained variance:

```text
EV = 1 - Var(V_target - V_phi(s)) / Var(V_target)
```

Higher EV means the critic explains more target variance. Better EV can reduce advantage noise, which may make actor updates less erratic.

The risk is that critic LN can also constrain scale-sensitive value features. Value functions often need to represent large return differences. Since the scalar value head is not normalized, the head can still learn output scale, but the normalized trunk may alter optimization dynamics.

Expected signatures if critic collapse is primary:

```text
critic-only LN improves EV and critic feature rank
actor network is unchanged, but policy stability improves downstream
returns improve mainly when EV improves
actor feature collapse is delayed only after critic metrics improve
```

## Both Actor and Critic LayerNorm

Adding LN to both networks changes two coupled systems:

```text
actor: pi_theta(a | s)
critic: V_phi(s), A_t
```

This can produce the strongest stabilization if both actor and critic suffer from activation scale drift or low-rank features. It can also obscure causal interpretation because actor-side and critic-side mechanisms change at the same time.

Expected signatures:

```text
both-LN improves more than either single-side LN -> actor and critic both contribute
both-LN similar to actor-only LN -> actor-side collapse likely dominates
both-LN similar to critic-only LN -> critic-side collapse likely dominates
both-LN worse than single-side LN -> interaction effect or over-normalization
```

## Practical Interpretation

Use single-side interventions first. Actor-only LN tests whether stabilizing policy representation is sufficient. Critic-only LN tests whether value representation and advantage quality drive the failure. Both-LN is useful as a performance condition, but less useful as a causal condition unless compared against the two single-side ablations.
