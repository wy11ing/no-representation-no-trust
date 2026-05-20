# Oracle-Critic Experiment Plan for No Representation, No Trust

## Purpose

This note reconstructs how the original authors ran the experiments in this repository and proposes a clean comparison protocol for your new ablation: keep PPO's actor update method fixed, replace the critic-side GAE target with Monte Carlo returns, and optionally use that Monte Carlo-trained critic to define the actor advantage.

A key point up front: in this repository the main paper experiments are run from `src/po_dynamics/solve.py`. The `src/cleanrl/*.py` files are limited replication scripts used to sanity-check the main implementation against CleanRL, not the primary experiment engine.

## What the original authors actually ran

### Main training pipeline

The paper code uses:

- `python -m po_dynamics.solve`
- Hydra configs under `src/po_dynamics/configs/`
- TorchRL collectors and losses
- W&B logging for all main runs

The main training loop in `src/po_dynamics/solve.py` does the following:

1. Builds train and eval environments from config.
2. Builds separate policy and value networks by default.
3. Collects fixed-size on-policy rollout batches.
4. Computes value predictions on the batch.
5. Computes two target estimators:
   - one for the critic
   - one for the actor
6. Optimizes policy and value losses over multiple epochs and minibatches.
7. Logs return, KL, clipping, rank metrics, feature norms, dead neurons, and value diversity.

### PPO variant used in the paper code

The default solver config is PPO-clip, not KL-penalty PPO:

- `src/po_dynamics/configs/solve.yaml` defaults to `algo: ppo-clip`
- `src/po_dynamics/configs/algo/ppo-clip.yaml` enables clipped PPO loss

The project also supports KL and early-stop variants through other config files, but the baseline release sweeps here use PPO with clipping.

### Actor and critic are already separated in the main paper code

The main codebase uses separate actor and critic networks by default:

- `models.share_features: False`
- separate `policy_module` and `value_module`
- separate target estimators for actor and critic

This is important for your ablation because the code already exposes the actor and critic estimation paths independently.

### Where GAE is used

In the main paper code, both actor and critic targets are built through separate GAE estimators:

- `target_estimator_critic = GAE(...)`
- `target_estimator_actor = GAE(...)`

Both are instantiated in `src/po_dynamics/solve.py`, and both default to the shared values from:

- `target_estimator_kwargs.gamma`
- `target_estimator_kwargs.lmbda`

In the baseline configs these are the usual PPO settings:

- Atari: `gamma=0.99`, `lambda=0.95`
- MuJoCo: `gamma=0.99`, `lambda=0.95`

### Environments used by the original authors

#### Atari

The main Atari environment family is configured in `src/po_dynamics/configs/env/gym-atari.yaml`.

Default environment characteristics:

- Gym Atari ALE v5
- default env in config: `ALE/Phoenix-v5`
- sticky actions enabled through `repeat_action_probability: 0.25`
- frame skip `3`
- 84x84 grayscale observations
- frame stack `4`
- reward sign clipping enabled
- no observation normalization
- parallel collection with `8` environments
- training budget `100,000,000` environment steps

The Atari release baseline sweep expands this to six games:

- `ALE/Phoenix-v5`
- `ALE/NameThisGame-v5`
- `ALE/DoubleDunk-v5`
- `ALE/Qbert-v5`
- `ALE/Gravitar-v5`
- `ALE/BattleZone-v5`

Seeds used in the release sweep:

- `25, 7, 64, 27, 4`

Epoch settings swept:

- `4, 6, 8`

#### MuJoCo

The main MuJoCo environment family is configured in `src/po_dynamics/configs/env/gym-mujoco.yaml`.

Default environment characteristics:

- Gym MuJoCo v4
- default env in config: `HalfCheetah-v4`
- continuous control
- frame skip `1`
- observation normalization enabled
- no reward clipping
- parallel collection with `2` environments
- default training budget in env config `2,000,000` env steps

The MuJoCo release baseline sweep expands this to four games and overrides the training budget:

- `Ant-v4`
- `HalfCheetah-v4`
- `Humanoid-v4`
- `Hopper-v4`
- total budget `5,000,000` environment steps

Seeds used in the release sweep:

- `25, 7, 64, 27, 4`

Epoch settings swept:

- `10, 15, 20`

Activation settings swept:

- `Tanh`
- `ReLU`

### Controls the authors compared against

The release sweeps show that the authors did not only run plain baselines. They also studied interventions such as:

- shared trunk vs separate actor and critic features
- optimizer state reset
- feature regularization / trust-region controls
- capacity analysis from checkpoints

That means your oracle-critic experiment should be positioned as a new ablation alongside those controls, not as a replacement for the main baseline.

### CleanRL scripts in this repo

The CleanRL scripts are mainly for replication and sanity checks.

Notable files:

- `src/cleanrl/ppo_atari_2models.py`: separate actor and critic on Atari
- `src/cleanrl/ppo_mujoco_original_collapse.py`: a minimal CleanRL-style MuJoCo collapse script
- `reproducibility-scripts/dev/cleanrl-ppo/replicate-with-cleanrl.sh`: example replication commands

These scripts are useful if you want a fast prototype, but if your goal is to test the paper's claim cleanly, the strongest comparison should be in `po_dynamics.solve`, because that is the actual paper experiment path and logs all the representation metrics.

## What exactly should count as an "oracle critic"

This needs to be defined carefully.

A true oracle critic would mean access to the exact value function $V^{\pi}(s)$ under the current policy. You do not have that in Atari or MuJoCo.

What you can compute is a full discounted Monte Carlo return from sampled trajectories:

$$
G_t = \sum_{k=t}^{T-1} \gamma^{k-t} r_k
$$

This is not an oracle value function. It is a single-sample return target. It has lower bootstrap bias than GAE but much higher variance.

So the precise name of the experiment should be something like:

- Monte Carlo critic target
- full-return critic target
- MC-return advantage baseline

If you call it oracle, document that you mean oracle trajectory return, not oracle expected value.

## How the new experiment should be structured

There are three logically distinct ablations. You should not merge them into one, or the result will be hard to interpret.

### Ablation A: critic-only target swap

Keep the actor exactly as in the baseline PPO setup.

Change only the critic target:

- baseline critic target: GAE/TD-style target
- ablation critic target: full discounted Monte Carlo return

Actor update still uses the original actor-side estimator.

This answers:

- Does collapse persist if the critic is trained on less bootstrapped targets?
- Is the claimed collapse really independent of critic target quality?

This is the cleanest first test.

### Ablation B: Monte Carlo-trained critic used for actor advantage

Keep PPO's clipped actor objective, but define actor advantage from Monte Carlo returns and the critic prediction:

$$
A_t = G_t - V_\phi(s_t)
$$

where the critic is trained against the same $G_t$.

This changes both:

- the critic training target
- the baseline used in the actor advantage

This answers:

- If the critic is aligned to Monte Carlo returns, does a better baseline delay or prevent collapse?

This is likely closest to what you mean by "use oracle critic to estimate the advantage".

### Ablation C: actor-side target swap without using the critic

Use the Monte Carlo return directly in the actor loss, for example as a centered return, without relying on the critic baseline.

This is a much more different algorithm and is less clean as a PPO comparison. I would not start here.

## Recommended experiment design

## Recommendation

Run Ablation A and Ablation B, both compared against the original baseline.

That gives you three conditions:

1. Baseline PPO: actor GAE, critic GAE
2. Critic-only MC: actor GAE, critic MC
3. Critic+advantage MC baseline: actor advantage from $G_t - V(s_t)$, critic target MC

This lets you separate:

- whether better return targets help the critic
- whether actor collapse still happens when the policy baseline comes from an MC-trained critic

## Important methodological issue: incomplete trajectories

This is the most important technical trap in your experiment.

The solver uses fixed rollout batches, not full episodes, because:

- `collector.is_episodic: False` in PPO configs
- batches are collected for a fixed number of steps per environment

That is fine for GAE with bootstrapping. It is not fine for unbiased Monte Carlo returns unless you deal with cut-off trajectories.

The authors already left a hint in `src/po_dynamics/solve.py`:

- there is a comment saying GAE with `lambda=1` can be used to obtain Monte Carlo returns
- there is a `compute_complete_episode_mask(...)`
- the losses support `use_episodic_mask`

This means the codebase already recognizes the issue.

For your experiment, you should choose one of these two approaches and state it explicitly.

### Option 1: strict full-episode Monte Carlo

Collect complete episodes only for target computation.

Pros:

- conceptually cleanest MC target
- no bootstrap leakage

Cons:

- changes the data collection protocol
- makes comparison against baseline less controlled
- may reduce throughput substantially, especially on Atari

### Option 2: fixed rollout batches plus mask incomplete episodes

Keep the same rollout collection as the baseline, but when forming MC targets only use transitions belonging to completed episodes inside the batch.

Pros:

- much fairer comparison to the original paper setup
- preserves collector throughput and batch structure
- closest to the intended use of the existing masking logic

Cons:

- effective sample size changes across batches
- in long-horizon sparse-return domains you may lose many samples

### Recommendation on masking

For a fair comparison to this paper, use Option 2 first.

That means:

- keep the same non-episodic collector settings
- use full discounted returns only on completed trajectories in the batch
- mask incomplete trajectories in both actor and critic losses for the MC conditions
- report the valid-sample fraction per batch

Without this, an MC-vs-GAE comparison will be confounded by bootstrap truncation bias or by a different collection regime.

## Which environments should you use

## Minimum strong comparison set

If you want a focused but credible experiment, start with the environments most aligned with the paper's collapse story and the release sweeps.

Recommended pilot set:

- Atari: `ALE/Phoenix-v5`
- Atari: `ALE/NameThisGame-v5`
- Atari: `ALE/Gravitar-v5`
- MuJoCo: `Hopper-v4`
- MuJoCo: `HalfCheetah-v4`

Why this subset:

- Phoenix and NameThisGame are explicitly used in the repo's extra collapse analyses
- Gravitar appears in the control sweeps
- Hopper is used in the CleanRL replication path
- HalfCheetah is the default MuJoCo config

## Full paper-style comparison set

If compute budget allows, match the release baseline sweeps.

Atari full set:

- Phoenix
- NameThisGame
- DoubleDunk
- Qbert
- Gravitar
- BattleZone

MuJoCo full set:

- Ant
- HalfCheetah
- Humanoid
- Hopper

## How many seeds and hyperparameters

To stay comparable to the paper release setup:

- use seeds `25, 7, 64, 27, 4`
- keep Atari epochs sweep `4, 6, 8`
- keep MuJoCo epochs sweep `10, 15, 20`
- keep MuJoCo activation sweep `Tanh` and `ReLU`
- keep training budgets unchanged from the release sweep

For a cheaper pilot:

- keep the same default hyperparameters
- run 3 seeds first
- run one epoch setting first: `6` on Atari and `10` on MuJoCo
- only expand to the full sweep after you see a consistent trend

## What must stay fixed for a fair comparison

For all conditions, keep these fixed unless they are part of the ablation:

- same environment versions
- same frame skip
- same sticky-action setting in Atari
- same reward clipping policy
- same observation normalization policy
- same model architecture
- same shared-vs-separate trunk setting
- same collector batch size
- same number of PPO epochs and minibatch size
- same optimizer and LR schedule
- same seeds
- same logging and eval cadence

If you change any of these while also changing GAE to MC, the conclusion will be weaker.

## What metrics to compare

The repo already logs much more than return. Use that.

Primary outcomes:

- training episodic return
- evaluation return
- time-to-collapse or post-peak degradation

Mechanistic metrics already supported by the codebase:

- effective rank of actor features
- effective rank of critic features
- feature norms
- dead neuron statistics
- KL and clipping statistics
- value diversity
- capacity analysis from checkpoints via `src/po_dynamics/capacity.py`

For your MC experiment, add interpretation around these comparisons:

- If return collapse persists while critic quality improves, that supports the paper's claim that collapse is not just a critic-target issue.
- If actor rank still degrades under MC critic targets, that supports the representation-collapse story.
- If collapse weakens substantially only when the actor baseline uses MC-trained critic values, then the claim "regardless of the performance of the critic" becomes weaker and should be qualified.

## Concrete hypotheses worth testing

### Hypothesis 1

Changing only the critic target from GAE to MC will improve critic fit but will not remove actor collapse.

If true, this supports the paper's main claim.

### Hypothesis 2

Using an MC-trained critic to compute actor advantages may delay collapse but not remove it.

If true, the critic matters somewhat, but representation/trust-region degradation remains the dominant failure mode.

### Hypothesis 3

Any apparent gain from MC returns on Atari may come with much larger variance and lower sample efficiency.

If true, compare not only final return but also stability across seeds.

## Suggested reporting structure

For each environment, report:

1. Baseline PPO curve
2. Critic-only MC curve
3. Critic+advantage MC curve
4. Actor feature rank over training
5. Critic feature rank over training
6. Critic loss / explained quality proxy
7. Fraction of valid completed-episode samples if masking is used

Then summarize by answering:

- Did the MC critic improve value estimation?
- Did it change the onset or severity of collapse?
- Did actor representation collapse still occur?
- Was any improvement consistent across environments and seeds?

## Practical recommendation for your first run

Start in the main `po_dynamics.solve` path, not in CleanRL.

First run this matrix:

- environments: Phoenix-v5, Gravitar-v5, Hopper-v4, HalfCheetah-v4
- seeds: 25, 7, 64
- conditions: baseline, critic-only MC, critic+advantage MC
- keep all other hyperparameters identical to the baseline release settings

If you see a real difference, expand to:

- full five seeds
- full epoch sweeps
- all release environments

## Implementation map for later code changes

No code is modified in this note, but when you are ready to implement the ablation, the main places to inspect are:

- `src/po_dynamics/solve.py`
  - target estimator creation for actor and critic
  - complete-episode masking logic
  - training loop where targets are computed before minibatch optimization
- `src/po_dynamics/modules/losses.py`
  - policy loss key for `advantage`
  - value loss key for `value_target`
  - episodic masking support
- `src/po_dynamics/configs/algo/*.yaml`
  - whether actor and critic use different target estimator settings
- `src/po_dynamics/configs/env/*.yaml`
  - environment-specific collection budgets and preprocessing

If you later want a quick prototype before touching the main codepath, the closest lightweight baseline is:

- `src/cleanrl/ppo_atari_2models.py`

But treat that only as a fast debugging harness, not as the definitive experiment.

## Bottom line

The authors' primary claim was tested in a TorchRL/Hydra pipeline with separate actor and critic networks, PPO clipping, and GAE-based targets on Atari v5 and MuJoCo v4 tasks.

The cleanest way to test your idea is not to replace the whole algorithm at once, but to run two ablations:

1. critic GAE to Monte Carlo, actor unchanged
2. critic GAE to Monte Carlo, and actor advantage computed from the MC-trained critic baseline

Use the same environments, same seeds, same budgets, and handle incomplete trajectories explicitly. Otherwise the comparison will not be convincing.
