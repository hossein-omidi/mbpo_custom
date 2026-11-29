# Geometry10 SAC Standard-Update Patch v2

Target: repository branch `new-action-space-clean`, pilot commit
`12e4cfa13774ab357d40efb023c9b485c8e446fb`.

This supersedes `Geometry10_ActorCritic_Stability_v1.zip`.
**Do not install v1.** The v1 proposal to set target entropy to `+1` and
`n_train_repeat` to `1` is withdrawn.

## 1. Evidence from the supplied pilot

The two-seed, 100-episode pilot showed a systematic validation deterioration
between episodes 50 and 100. Across the 48 paired scenario/seed/algorithm rows:

- mean net energy change: about `-0.178 kWh/day`;
- mean gross energy change: about `-0.136 kWh/day`;
- mean movement-cost change: about `+0.042 kWh/day`.

This is descriptive paired evidence, not 48 independent statistical
replicates.

I also re-evaluated 200 randomly sampled replay minibatches from each saved
epoch-100 checkpoint using the saved actor/critic weights and replay arrays.
The pre-clipping global critic gradient norm exceeded the code's clipping
threshold of 10 in approximately 91–100% of sampled batches. Mean norms were
about 21.0 and 31.5 for SAC seeds 0 and 1; for MBPO they were about 16–17
(real-only or mixed batches). Actor gradient norms were only about 0.2–0.36
and did not approach the clipping threshold.

Thus the critic's `max_norm=10` clipping is not an occasional emergency
safeguard in these runs: it is active on nearly every sampled critic minibatch.
The actor clipping is inactive in the measured checkpoints.

## 2. What the patch changes

Only the SAC optimizer implementation and additive training diagnostics:

| Item | Before | After |
|---|---|---|
| Twin-critic loss | `MSE(Q1,y) + MSE(Q2,y)` | `0.5 * (MSE(Q1,y) + MSE(Q2,y))` |
| Critic gradient handling | Global norm clipped to 10 | No clipping; record pre-step global norm |
| Actor gradient handling | Global norm clipped to 10 | No clipping; record pre-step global norm |
| Episode diagnostics | Losses, entropy, Q and target means | Adds `critic_grad_norm`, `actor_grad_norm` |

The half-sum critic loss matches the standard convention used by the original
Janner MBPO Softlearning SAC implementation and current Stable-Baselines3 SAC.
The global gradient clipping is removed to match those standard update paths.
Gradient norms are logged so the new run can verify that the gradients remain
finite and do not become unexpectedly large.

The loss metric will be approximately half its previous numerical value for
the same Q residuals. Do not compare the raw critic-loss column across the
old and new runs without accounting for this definition change.

## 3. What the patch deliberately does NOT change

- `target_entropy=-2.0`, `alpha_init=1.0`, `min_alpha=0.001`
- `n_train_repeat=2` / two gradient updates per environment step
- `reward_scale=100`, `gamma=1`, `tau=0.005`, learning rate `3e-4`
- 64x64 actor and critic networks, batch size 256, replay capacity 50,000
- 8,000 initial exploration steps
- Geometry10 10D observation, two-dimensional action and action semantics
- finite-horizon terminal mask and 195 transitions per episode
- physical reward, movement cost and PV simulator
- MBPO 5-model/3-elite ensemble, one-step rollout, 85% real / 15% synthetic mix
- model support rejection and existing held-out day validation
- current uncommitted changes in `MBPO_workspace/src/dynamics.py`,
  `MBPO_workspace/src/trainer.py`, `mbpo/geometry10.py`, and `mbpo/env/pv_tracking.py`
  except for the additive metric-loop change in the MBPO trainer

Why preserve entropy and update ratio? `target_entropy=-2` is the standard
automatic SAC target for two continuous actions. The observed entropy decrease
toward -2 is the temperature controller reaching that target, not a sign error.
A `+1` target is close to the maximum differential entropy `log(4)` of a
distribution supported on `[-1,1]^2` and is too aggressive to adopt without an
ablation. `n_train_repeat=2` is the value in the Geometry10 reference config;
the original MBPO framework explicitly exposes this repeat count. Neither
setting is changed in this isolated critic-update test.

## 4. Install

Extract this directory into the repository root, then run:

```bash
python geometry10_sac_standard_update_v2/install.py --root . --dry-run
python geometry10_sac_standard_update_v2/install.py --root . --apply
python geometry10_sac_standard_update_v2/install.py --root . --dry-run
```

The installer is strict, idempotent and atomic per file. It refuses to patch
if the audited configuration differs or expected source snippets are missing.
It creates no backups and does not overwrite unrelated working-tree changes.

Then run:

```bash
python -m compileall -q \
  SAC_workspace/src/agents/sac_agent.py \
  SAC_workspace/src/training/trainer.py \
  MBPO_workspace/src/trainer.py \
  tests/test_sac_standard_update_v2.py

python -m pytest -q tests/test_sac_standard_update_v2.py

python -m pytest -q \
  tests/test_instantaneous_action_contract.py \
  geometry10_tests/test_target_action_integration.py \
  tests/test_mbpo_full_day_compatibility.py

python check_geometry10_components.py
```

## 5. Fresh controlled pilot

Do not resume old checkpoints. The optimizer update rule and training source
identity have changed. Use a fresh managed experiment:

```bash
NAME=geometry10_sac_standard_v2_200ep_2seed

python -m PV_experiments.train \
  --name "$NAME" \
  --seeds 0,1 \
  --epochs 200 \
  --model-epochs 5 \
  --model-max-train-samples 5000 \
  --device cpu
```

Then:

```bash
python -m PV_experiments.evaluate --name "$NAME" --mode smoke --draws 2
python -m PV_experiments.evaluate --name "$NAME" --mode model
python -m PV_experiments.evaluate --name "$NAME" --mode validation --draws 2

python -m PV_experiments.represent \
  --name "$NAME" --kind collect --scope representative

python -m PV_experiments.represent \
  --name "$NAME" --kind all --with-trajectories --scope representative
```

Do not use the held-out test partition for this tuning pilot.

Inspect the new `critic_grad_norm` and `actor_grad_norm` columns in both
`episodes.csv` files. Also compare validation net energy, gross energy,
movement cost, actor action saturation, alpha, and entropy at epochs 50, 100,
150 and 200.

## 6. Interpretation and remaining investigations

This patch fixes a confirmed non-standard critic optimization choice; it is
not a guarantee that validation returns will improve. The next controlled
investigations, only if needed, are:

1. **Power feature scaling:** current `POWER_NORM=2000 W` yields a replay
   `power_norm` 99th percentile around 0.08 and maximum around 0.10. This is a
   conditioning candidate, but it is kept unchanged here to isolate the critic
   update.
2. **Entropy sensitivity:** if the policy still collapses toward the
   `-2` target and validation degrades, test `target_entropy=-1.0` as a
   separate ablation. Do not use `+1.0` as the default.
3. **MBPO synthetic contribution:** synthetic TD residuals are higher than
   real-data residuals, but only 15% of each mixed batch is synthetic. Keep
   the 85/15 mixture for this first comparison.
4. **Warm-up action distribution:** 8,000 independent uniform target actions
   create high movement costs. This may be worth a separate physically
   correlated exploration study, but is not changed here.

### Important physical-modeling assumption

The current environment applies the target pose at the discrete transition
and calculates next-interval PV energy at that pose, while also charging
actuator energy using finite slew rates. It does not integrate PV generation
during the time spent slewing. This is an idealized instantaneous-target
transition with a finite motor-energy charge. If the intended claim is
physical hardware performance, this timing assumption needs a separate
real/synthetic-consistent sub-step energy-integration treatment. It is not
silently changed by this SAC patch.

## 7. Stable-Baselines3 decision

The project currently uses its own `SACAgent`; the training path does not
instantiate `stable_baselines3.SAC`. The custom implementation already has
the same core SAC-v2 equations: squashed Gaussian actor, twin critics, clipped
double-Q target, automatic entropy tuning, reparameterized actor objective,
and Polyak target updates.

SB3 is a good independent model-free SAC baseline, but not a drop-in MBPO
replacement. SB3 owns its replay buffer and `train()` loop; the current MBPO
trainer calls `SACAgent.update(mixed_batch)` with an explicit 85/15 real/model
batch. Integrating SB3 into MBPO would require a custom subclass or custom
mixed-batch training loop.

For a fair standalone SB3 comparison, align `gamma=1`, `tau=0.005`,
`learning_rate=3e-4`, `batch_size=256`, `buffer_size=50_000`,
`learning_starts=8_000`, `train_freq=1`, `gradient_steps=2`,
`target_entropy=-2`, `ent_coef="auto"`, `net_arch=[64,64]`, and a reward
wrapper multiplying rewards by 100. The environment also needs an explicit
Gymnasium adapter that returns `(obs, info)` from reset and
`(obs, reward, terminated, truncated, info)` from step; the 195-step horizon
must be marked as a true terminal, not an external time-limit truncation.

Recommendation: retain the custom SAC core for both SAC and MBPO, align its
critic update as this patch does, and add SB3 later as an independent
model-free comparator. This preserves an apples-to-apples SAC/MBPO comparison.
