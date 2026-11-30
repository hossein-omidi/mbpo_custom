# Geometry10 corrective revision v1.3

Focused corrective patch for the reviewed `SB3-multirate-v1` branch. This is not
an architecture rewrite. It preserves native SB3 SAC, the existing MBPO ensemble,
Geometry10, PVLib, NSRDB, scenario protocol, and evaluation design.

## Audited base

Expected Git HEAD:

`a5c5140e297132946c71885c80417ec244e797e4`

The installer refuses a different base revision and refuses to overwrite locally
modified target files. It creates timestamped backups before applying changes.

## Install

Extract this folder into the repository root, then run:

```bash
python geometry10_corrective_v1_3/apply.py --root . --check
python geometry10_corrective_v1_3/apply.py --root . --apply
```

Optionally run the new focused tests immediately:

```bash
python geometry10_corrective_v1_3/apply.py --root . --apply --verify
```

Rollback the latest installation:

```bash
python geometry10_corrective_v1_3/apply.py --root . --rollback
```

The installer does **not** overwrite the shared clock or force a 15-second
integration interval. The installed integration resolution remains unchanged until
a fresh numerical convergence report selects the coarsest passing resolution.

## Four corrective deliverables

### 1. Clock, multirate simulator, and physical preflight

- Weather sampling remains 300 s.
- SAC/MBPO decision and action-hold intervals remain 300 s.
- The episode remains 195 complete control intervals with 196 boundaries.
- The existing integration resolution (currently 30 s on the audited branch) is
  preserved until a fresh convergence run selects the appropriate value.
- SB3 environment construction now fails if the Geometry10 multirate path is not
  actually active or if the weather/control/integration grid is inconsistent.
- The physical preflight checks the actual `PVTrackingEnv.step()` output: integration
  interval, control interval, number of physical midpoint nodes, and resolved MDP
  clock contract.

The previous v1.2 installer failed because its preflight transform searched for a
report string that was not present in the audited source. v1.3 replaces the actual
source anchor and checks the full downstream report schema.

### 2. Numerically defensible MBPO model acceptance

- Model-selection/early-stopping days and stochastic reward-acceptance days are
  disjoint whole-day partitions.
- The split is deterministic, meteorological-season-stratified, and balanced after stable hashing;
  it no longer relies on independent hash-parity labels that can create accidental
  imbalance.
- Production MBPO explicitly enables this independent acceptance gate.
- Standalone ensemble unit tests and external model-validation fits do not
  accidentally inherit the production gate.
- Stochastic reward skill is evaluated on the independent acceptance days.
- A paired day-cluster bootstrap supplies a one-sided 95% percentile lower-bound diagnostic.
- Synthetic data are admitted only when the bootstrap lower bound is positive,
  acceptance support is adequate, and the existing deterministic/physical checks
  pass.
- The optional GJS threshold is rejected when combined with the production
  two-partition acceptance gate. Leave `gjs_quantile=None`; enabling GJS requires a
  separate third calibration partition.

The bootstrap is a model-acceptance stability diagnostic, not a final policy
generalization confidence interval. Final validation/test days remain separate.

With the default 20% model holdout and eight days required in each partition,
approximately 80 distinct training days are needed before MBPO can activate.
A 45-episode smoke run will normally remain SAC-only. Use a smoke run of at least
100 episodes to exercise the actual MBPO fit/acceptance/rollout path.

### 3. Ensemble and synthetic replay schedule

- Model early-stopping patience defaults to 3 epochs; the maximum epoch count and
  ensemble architecture remain unchanged.
- Synthetic replay has an explicit per-episode average reuse budget, distributed
  across SAC gradient updates.
- Real/model buffers remain separate and the configured real-data fraction remains
  the upper bound on synthetic contribution.
- Episode CSVs and model-validation summaries now expose acceptance split,
  bootstrap, and replay-reuse diagnostics.

The active model-fit frequency is one 195-transition episode (`EPISODE_ACTION_STEPS`);
the trainer validates that this frequency is a positive multiple of the episode
horizon. The old `MBPO_workspace/runs/reference_config.json` is a legacy snapshot,
not the active loader source; runtime configuration is assembled from the SAC
skeleton/base/reference configuration and the current `ModelConfig` defaults.

No changes are made to the five-member ensemble, three elites, model hidden
architecture, one-step rollout horizon, or native SB3 SAC optimizer.

### 4. Evaluation, representation, and provenance synchronization

- The convergence report is bound to the physical source identity, NSRDB dataset
  identity, normalized uncertainty specification, and convergence-script hash.
- The physical preflight requires that exact report and checks its clock and
  scenario coverage.
- The training manager checks the same clock/report identity before reusing a
  cached preflight.
- Run metadata and checkpoint training identity record the clock contract and
  convergence-report hash.
- MC evaluation summaries, model-validation summaries, dataset manifests, and
  trajectory manifests carry the shared clock contract.
- The trajectory collector and renderer both require the same trajectory schema
  and clock contract. This fixes the writer/reader schema mismatch in v1.2.

The daily weather-resource summaries now integrate the same 195 complete
five-minute intervals from 196 reconstructed native boundaries using the
trapezoidal rule. The heatmap retains the 195 post-action response samples.
The manifest records both grids and the active weather-reconstruction assumption.

## Retained training hyperparameters

The patch deliberately leaves the audited SAC and ensemble architecture intact.
The effective settings on this branch are:

| Component | Retained setting | Assessment |
|---|---:|---|
| SAC actor/critic MLP | 64 × 64 | Appropriate starting capacity for the 10-D state and 2-D action |
| SAC learning rate | 3e-4 | Standard stable-baselines3 SAC starting point |
| SAC discount / target update | γ = 1, τ = 0.005 | Consistent with a finite-horizon, undiscounted daily-energy objective |
| SAC batch / replay | 256 / 50,000 | Reasonable for the 195-step daily episodes |
| SAC random warm-up | 8,000 transitions | About 41 complete days before gradient learning |
| SAC updates per environment step | 2 | Moderate update-to-data ratio |
| SAC entropy | target entropy −2; automatic α, initial α = 1 | Matches the two-dimensional continuous action |
| SAC reward scaling | 100 | Keep identical for real and synthetic transitions |
| Physical movement cost | 1.0, geometry-based | Same in train/evaluation; not a free tuning knob |
| MBPO ensemble | 5 networks, 3 elites, hidden width 64 | Retained |
| MBPO model optimizer | Adam, 1e-3; batch 512; at most 6,000 training rows | Retained |
| MBPO model epochs / patience | 5 / 3 | Conservative; inspect validation NLL before increasing |
| MBPO model holdout | 20%; at least 8 independent days in each inner partition | Retained minimum, now used correctly |
| MBPO model-fit frequency | 195 real transitions | One complete episode; trainer validates episode alignment |
| MBPO rollout | 400 starting states, one-step | Conservative model-error control |
| MBPO real-data fraction | 0.85 | Limits synthetic influence to at most 15% of a batch |
| Synthetic pool retention | 4 rollout generations | Retained |
| Effective synthetic pool | 1,600 transitions (4 × 400 × 1) | Derived from rollout batch/retention |
| Synthetic reuse cap | 8 average draws per pool item per episode | Added |

The active model-fit frequency comes from `EPISODE_ACTION_STEPS` in the NSRDB base
configuration and is checked by `validate_model_fit_frequency`. The legacy
`MBPO_workspace/runs/reference_config.json` is not the active loader source.

The five-epoch model budget is intentionally not increased in this patch. With the
current 32-row-per-day balancing, the earliest eligible fit has about 2,000 training
rows. Increasing epochs or removing day balancing without checking held-out NLL,
calibration, and acceptance would be guesswork. If the pilot shows systematic
underfitting, increase model epochs (for example to 10) as a separate, measured
hyperparameter change—not as part of this corrective installer.

## Required numerical-resolution selection

The committed `multirate_convergence.json` is only a four-day, one-draw pilot. It is
not accepted by this revision. It showed that 30 s failed the daily gross-energy
tolerance on one of four days, while 15 s passed those four pilot days. That is
evidence for testing 15 s, not enough evidence to certify it for production.

After installation, run the expanded convergence study. The default selector
chooses six evenly spaced training days per season (24 total), across the available
source years, for the selected uncertainty realization (`--draw`, default 0). The
report records that draw; this is a numerical-resolution check, not a Monte Carlo
uncertainty-coverage study:

```bash
python geometry10_multirate_v1/verify_convergence.py \
    --uncertainty-spec "$SPEC" \
    --out multirate_convergence.json
```

If the current clock fails but the report recommends another eligible resolution,
preview and apply the report-selected change:

```bash
python geometry10_corrective_v1_3/set_resolution.py \
    --root . --report multirate_convergence.json \
    --uncertainty-spec "$SPEC"

python geometry10_corrective_v1_3/set_resolution.py \
    --root . --report multirate_convergence.json \
    --uncertainty-spec "$SPEC" --apply
```

Then rerun the convergence study. Changing the clock invalidates the previous
report by design. To restore the previous clock, use
`python geometry10_corrective_v1_3/set_resolution.py --root . --rollback`.
The physical preflight and `PV_experiments.train` manager will
refuse long training until the regenerated report passes at the active clock and
matches the current code, dataset, uncertainty specification, and 24-day coverage.

## Tests

Run the active SB3 and MBPO tests, not the obsolete compact-state `test_model_math.py`:

```bash
python -m pytest -q SB3_workspace/tests/test_native_runtime.py SB3_workspace/tests/test_multirate_physics.py

python -m pytest -q MBPO_workspace/tests/test_multirate_validation.py MBPO_workspace/tests/test_dynamics_distribution.py MBPO_workspace/tests/test_replay_isolation_and_mixing.py

python -m pytest -q MBPO_workspace/tests/test_corrective_revision.py
```

Also run the standard environment checks:

```bash
python -m pip check
python -c "import stable_baselines3, gymnasium, pvlib, torch; print('SB3', stable_baselines3.__version__, 'Gymnasium', gymnasium.__version__, 'PVLib', pvlib.__version__, 'Torch', torch.__version__)"
```

Use the dependency versions pinned by the repository's SB3 requirements file.
Do not update SB3, Gymnasium, PyTorch, or PVLib independently during a production
experiment.

## Important weather-data assumption

The simulator's current `weather_reconstruction` contract is
`point_linear_closure_residual_v1`. The 15-second (or 30-second) integration nodes
are numerical quadrature points on that reconstructed five-minute weather path;
they are not measured 15-second NSRDB observations.

The exact time semantics of the local NSRDB product must be confirmed from its
metadata. NREL validation literature describes five-minute NSRDB estimates as
five-minute averages centered on satellite timestamps. If the local files use
that same convention, point-linear interpolation is an explicit approximation,
not an exact recovery of sub-five-minute weather. This patch records the
assumption but does not silently replace the physical weather model. The same
simulator is used by SAC and MBPO, so their internal comparison remains controlled;
claims about real-world physical accuracy require checking this assumption and,
if needed, an interval-average-preserving sensitivity analysis.

## Long-training rule

After patching, use a **new experiment name** and fresh checkpoints. The model
configuration, run metadata schema, acceptance procedure, and runtime fingerprints
have changed. Do not resume a pre-v1.3 checkpoint.

Recommended sequence:

1. Apply patch and pass all active unit tests.
2. Run the expanded convergence study and select the coarsest passing resolution.
3. Run the managed physical preflight.
4. Run a 100-episode pilot to verify MBPO actually activates and passes its gate.
5. Inspect model acceptance rate, bootstrap lower bound, ensemble NLL/coverage,
   synthetic/real replay ratio, and validation performance.
6. Only then launch the 2,000-episode multi-seed experiment.

A successful installer run or unit-test suite alone is not a claim that the local
NSRDB data and long-run training have been executed or scientifically validated.
