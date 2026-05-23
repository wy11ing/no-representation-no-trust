# Experiments to Attribute PPO Collapse to Actor or Critic

The original claim to test is that PPO collapse is mainly actor-driven. The goal is to distinguish actor representation collapse from critic-induced collapse through controlled interventions and diagnostics.

## Core Factorial LayerNorm Experiment

Run four architecture conditions with identical seeds, environments, rollout settings, optimizer settings, and PPO hyperparameters:

```text
baseline:  actor LN off, critic LN off
actor-ln:  actor LN on,  critic LN off
critic-ln: actor LN off, critic LN on
both-ln:   actor LN on,  critic LN on
```

Interpretation:

```text
actor-ln fixes collapse, critic-ln does not:
  supports actor-primary collapse

critic-ln fixes collapse, actor-ln does not:
  supports critic-primary or advantage-quality-driven collapse

both single-side conditions help:
  both networks contribute, or they share a common activation-scale mechanism

only both-ln helps:
  coupled actor-critic instability; single-side stabilization is insufficient
```

Metrics to compare:

```text
return and collapse time
actor feature effective rank
critic feature effective rank
policy entropy
policy KL and clipping fraction
action diversity
critic explained variance
critic value loss
advantage mean/std
gradient norms for actor and critic
```

## Critic Update Budget Ablation

Vary critic optimization while keeping actor updates fixed:

```text
critic update epochs: 0, 1, 3, 10, 20
actor update epochs: fixed
```

If collapse improves when the critic gets more optimization, poor value fitting may be driving actor failure. If collapse persists across critic budgets while actor metrics collapse similarly, the actor is more likely primary.

Important control: log EV. More critic training should raise EV if critic underfitting is the issue.

## Frozen-Critic and Frozen-Actor Diagnostics

Use two diagnostic interventions:

```text
freeze critic after warmup
freeze actor after warmup
```

Freezing the critic tests whether ongoing critic drift destabilizes advantages. Freezing the actor tests whether critic representation collapses even under a fixed data-generating policy.

Interpretation:

```text
critic collapses under frozen actor:
  critic-side representation problem can occur independently

actor collapses while critic EV remains high:
  actor-side update/representation problem likely dominates

actor destabilizes after EV drops:
  critic quality may be upstream of actor collapse
```

## Oracle or Monte Carlo Critic Target

Replace the critic target with Monte Carlo returns while leaving actor GAE unchanged. This tests whether critic bootstrapping error is important.

Conditions:

```text
critic target: GAE vs Monte Carlo return
actor advantage: unchanged GAE
```

If Monte Carlo critic targets improve EV and reduce collapse without changing actor architecture, then critic target bias or value-learning dynamics are plausible contributors. If actor collapse persists despite improved critic targets, the actor is likely primary.

## Advantage Quality Ablation

Compare actor updates using different advantage sources:

```text
normal GAE advantage
normalized Monte Carlo return minus value
reward-to-go without learned critic
critic advantage with detached/frozen value network
```

This separates critic representation from the advantage signal given to the actor. If actor collapse depends strongly on advantage source, the critic may contribute through noisy or biased advantages. If collapse happens regardless of advantage source, actor optimization or policy representation is more likely responsible.

## Actor-Only Representation Regularization

Apply representation-preserving methods only to the actor:

```text
actor LayerNorm
actor feature trust region
actor spectral norm or weight norm
actor smaller learning rate
actor entropy regularization sweep
```

If these actor-only interventions prevent collapse while critic EV remains similar to baseline, that supports the original actor-primary claim.

## Critic-Only Representation Regularization

Apply representation-preserving methods only to the critic:

```text
critic LayerNorm
critic feature trust region
critic spectral norm or weight norm
critic larger capacity
critic lower learning rate
critic target normalization
```

If these critic-only interventions improve return and delay actor collapse through better EV or more stable advantages, then the critic is a serious candidate cause.

## Temporal Causality Analysis

For each run, estimate which signal degrades first:

```text
time when actor feature rank drops
time when action diversity drops
time when entropy drops
time when critic EV drops
time when critic feature rank drops
time when return drops
```

A useful causal pattern is lead-lag consistency across seeds. For example:

```text
actor rank drop -> entropy/action diversity drop -> return collapse
```

supports actor-primary collapse, while

```text
critic EV drop -> advantage variance spike -> policy KL spike -> return collapse
```

supports critic-mediated collapse.

## Recommended Initial Matrix

Start with the smallest matrix that can answer the causal question:

```text
envs: Hopper-v4, HalfCheetah-v4, Ant-v4
seeds: at least 5
conditions: baseline, actor-ln, critic-ln, both-ln
metrics: return, EV, actor/critic ranks, entropy, KL, action diversity
```

Then add critic update budget and oracle critic target only after the first matrix shows whether critic-only LN has any effect.
