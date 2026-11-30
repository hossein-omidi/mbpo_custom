# Geometry10 multirate V1.2 corrective patch

**Target:** `hossein-omidi/mbpo_custom`, branch `SB3-multirate-v1`  

This is a focused corrective patch. It does not replace SB3 SAC, the Geometry10 actor observation, the PV simulator architecture, or the one-step MBPO design.

## Apply

Extract this directory at the repository root, then run:

```bash
python geometry10_multirate_v1_2/apply.py --root . --check
python geometry10_multirate_v1_2/apply.py --root . --apply
```

The installer verifies exact source anchors before writing and creates timestamped backups under:

```text
geometry10_multirate_v1_2/backups/
```

Rollback the latest installation with:

```bash
python geometry10_multirate_v1_2/apply.py --root . --rollback
```

## What changes

### 1. Multirate simulator and clock

- NSRDB weather interval remains 300 s.
- Agent decision interval remains 300 s.
- Physics quadrature changes from 30 s to 15 s (20 midpoint evaluations per decision).
- `PVTrackingEnv` defaults derive from the canonical clock.
- The simulator, SAC environment adapter and Gymnasium adapter check the same clock contract.
- Interval-average power, integrated gross energy, timestamps and movement feasibility are checked at the environment boundary.
- The stored convergence JSON is updated only because every stored 15 s row passes its declared four-day comparison. The note explicitly limits that claim to those four benchmark days.

### 2. MBPO model acceptance

- Whole-day model-selection and independent-acceptance subsets remain disjoint.
- The empirical GJS disagreement threshold is estimated from selection days, not the independent acceptance days.
- The independent acceptance set is not used for network fitting, early stopping or threshold selection.
- Stochastic one-step predictions are evaluated against persistence for endpoint power and interval-average power.
- Each historical day contributes one paired MSE-improvement value. A one-sided Student-t lower confidence bound is computed across days; transitions and Monte Carlo draws within a day are not treated as independent inferential units. The acceptance fold is rotated by model generation.
- Synthetic data are admitted only when the independent day-level lower bounds for reward-equivalent interval power and endpoint power are positive, and each acceptance day retains at least the configured accepted fraction.
- This is a parametric day-clustered diagnostic under an independent-day assumption. It is not a distribution-free guarantee. The GJS quantile is empirical, not conformal.

Default acceptance settings:

- 16 stochastic draws per acceptance row.
- Up to 32 rows per independent day.
- At least 80% accepted draws per day.
- One-sided 95% Student-t lower confidence bound.
- At least 8 whole days in each selection/acceptance subset.

### 3. Efficient ensemble and synthetic replay schedule

- The ensemble is refitted every five complete episodes rather than every episode.
- The first fit is scheduled at the first complete episode boundary after SAC warm-up; subsequent fits are spaced by five episodes.
- Existing 5-model / 3-elite ensemble, five model epochs, 5,000-sample CLI limit, one-step rollouts, 400 rollout samples, four retained model generations and 85:15 real/synthetic batch target are preserved.
- If the independent acceptance split is not yet large enough, the model update is skipped safely and the next scheduled refit retries after five more episodes.

### 4. Evaluation and representation synchronization

- Evaluation reports, model-validation reports and representation manifests record the exact clock contract.
- Cached reports with a different clock contract are rejected.
- Hard-coded 195-step assumptions in active evaluation/representation modules are replaced with `CLOCK.horizon`.
- The one-seed `--kind all` representation run now produces dataset, training, evaluation and model reports; it records why the paired learning comparison was skipped instead of failing the entire report.

## After applying

**Start a new experiment name. Do not resume checkpoints created before V1.2.** The clock contract, MBPO configuration and runtime source identity change intentionally. Old checkpoints and cached evaluation outputs must not be mixed with V1.2 runs.

Your existing training command remains valid:

```bash
python -m PV_experiments.train \
  --name "$NAME" \
  --seeds 0 \
  --epochs 45 \
  --device cpu \
  --model-epochs 5 \
  --model-max-train-samples 5000 \
  --uncertainty-spec "$SPEC"
```

A 45-episode run remains an integration smoke test. With the new five-episode model refit schedule and the independent-day acceptance requirement, it may not yet have enough distinct days to fit and accept an ensemble. That is expected; the model gate will skip rather than borrow from an inadequately sized validation split.

For a useful initial pilot, use at least two paired seeds and a longer run (for example 100 episodes), then inspect the acceptance diagnostics before committing to long training.

## Tests

From the repository root:

```bash
python -m pytest geometry10_multirate_v1_2/tests -q
```

The patch tests cover the clock, independent day-level acceptance calculations and the no-gain rejection case. They do not replace the repository's complete test suite or a fresh physical convergence run over additional dates.
