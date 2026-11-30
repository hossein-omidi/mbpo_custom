# SB3-multirate P0/P1 source-contract patch v1

## Purpose

This is a **source-contract installer**, not a Git diff tied to a particular commit. It does not read or require Git HEAD, a commit SHA, or a branch name. It validates the active repository layout and named source contracts, prepares all changes before writing, parses the resulting Python files, and creates timestamped backups.

It is designed for the current Geometry10 / native SB3 / MBPO architecture. It does not replace SB3, change the PV simulator equations, change Geometry10, change the state/action dimensions, alter SAC losses, or change ensemble architecture.

## Files changed

1. `MBPO_workspace/src/dynamics.py`
   - Imports the existing shared `POWER_NORM` and `CLOCK` constants used by the stochastic reward acceptance calculation.

2. `PostProcessing_MC_patch/tools/verify_mc_environment.py`
   - Imports `CLOCK` at module scope so `one_episode()` can resolve it.

3. `MBPO_workspace/src/ensemble_tools.py`
   - Makes the model-selection/model-acceptance assignment deterministic by scenario name.
   - Uses a stable hash rather than alternating the currently active sorted holdout days; ISO `YYYY-MM-DD` names are salted by calendar season, while other stable scenario identifiers use the fixed scenario-name salt.
   - This prevents a newly observed day or replay eviction from changing the role of an existing day. The existing persistent train/holdout replay assignment is retained.

4. `SB3_workspace/workflow.py`
   - Separates numeric model metrics from text metadata.
   - Prevents the string `model_holdout_bootstrap_role` from being converted to `float`.
   - Removes replay-owned exposure values from the ensemble metric registry so they are not overwritten by missing/stale ensemble metrics.
   - Preserves a stable CSV schema for descriptive metadata.
   - Records per-episode synthetic minibatch fraction and number of updates that used synthetic samples.

5. `mbpo/audit_support.py`
   - Adds raw stochastic accepted-support diagnostics. Predictions are sampled with `clip_to_bounds=False` and out-of-support draws are rejected rather than projected onto physical boundaries.
   - Applies the same learned-channel support checks and optional epistemic/GJS rejection criteria used by production MBPO.

6. `MBPO_workspace/workflows/06_model_validation.py`
   - Adds external one-step validation of the raw stochastic distribution conditional on production acceptance.
   - Retains the existing clipped hierarchical diagnostics, but labels their interpretation separately.
   - Aggregates the synthetic-update count and advances the model-validation report schema to 5.

7. `PV_experiments/evaluate.py`
   - Requires model-validation schema 5, matching the additive accepted-support report.

8. `SAC_workspace/requirements-sac.txt`
   - Declares the existing native SB3/Gymnasium compatibility pins: `stable-baselines3==2.7.1` and `gymnasium==1.2.2`.
   - Keeps legacy `gym==0.26.2`, which is still used by the physical simulator.

9. `SB3_workspace/tests/test_native_runtime.py`
   - Marks the fake reference-grid fixture as multirate-enabled and adds a negative test to ensure the production guard still rejects a non-multirate environment.
   - Adds regression coverage for typed model metrics and replay-owned exposure fields.

10. `MBPO_workspace/tests/test_multirate_validation.py`
    - Adds tests for stable selection/acceptance membership and raw accepted-support rejection.

## Installation

Copy this installer into the repository root, or keep it elsewhere and supply `--root`.

From the repository root:

```bash
python sb3_multirate_p0_p1_source_contract_patch_v1.py --check
```

This is a read-only preflight. It should report the source files that need patching. If a source contract is absent or ambiguous, the installer refuses to write anything; do not force it with manual search-and-replace. Inspect the changed source contract first.

Apply:

```bash
python sb3_multirate_p0_p1_source_contract_patch_v1.py --apply
```

Verify idempotence and Python syntax:

```bash
python sb3_multirate_p0_p1_source_contract_patch_v1.py --verify
```

The installer creates backups under:

```text
.patch_backups/sb3_multirate_p0_p1_<timestamp>/
```

It does not commit, stash, switch branches, or alter Git history.

## Verification commands

Run from the repository root in the active `pv-experiment` environment.

### 1. Undefined-name lint

```bash
ruff check \
    SB3_workspace \
    SAC_workspace/src \
    MBPO_workspace/src \
    MBPO_workspace/workflows/06_model_validation.py \
    MBPO_workspace/workflows/08_monte_carlo_train.py \
    MBPO_workspace/workflows/09_monte_carlo_evaluate.py \
    PV_experiments \
    PostProcessing_MC_patch/tools/verify_mc_environment.py \
    --select F821
```

Expected: no F821 errors in the inspected active paths.

### 2. Installed dependency consistency

```bash
python -m pip check
python -c "import stable_baselines3, gymnasium; print('SB3', stable_baselines3.__version__, 'Gymnasium', gymnasium.__version__)"
```

The reported `pip check` was already clean before this patch. The requirements-file change makes the direct native dependencies explicit for future environment creation; it does not imply that the current environment had a broken dependency graph. If the printed versions do not match the pinned compatibility versions, install the active requirements deliberately rather than blindly upgrading the environment.

### 3. Targeted regression suite

```bash
python -m pytest -q \
    SB3_workspace/tests/test_native_runtime.py \
    SB3_workspace/tests/test_multirate_physics.py \
    MBPO_workspace/tests/test_multirate_validation.py
```

The patch adds three regression tests to this selection. The expected total is therefore three higher than the pre-patch count if no other tests changed.

### 4. Physical convergence and preflight

Do **not** edit the old convergence JSON by hand. The patch changes source fingerprints, so regenerate the convergence evidence against the actual local NSRDB data and the same frozen uncertainty specification used by your experiment.

For example, set `SPEC` to your actual uncertainty-specification file:

```bash
SPEC=PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json

python geometry10_multirate_v1/verify_convergence.py \
    --uncertainty-spec "$SPEC" \
    --out multirate_convergence.json

python -m PostProcessing_MC_patch.tools.verify_mc_environment \
    --uncertainty-spec "$SPEC" \
    --convergence-report multirate_convergence.json \
    --out multirate_physical_audit.json
```

Use your actual spec path; the example path is not a claim that this is necessarily your active experiment's spec.

## Important compatibility note

The patch changes source files that participate in the experiment's source fingerprint. Existing run manifests/checkpoints created before this patch may therefore fail the repository's provenance checks after installation. Keep the old source snapshot for auditing old runs. Start a **new managed experiment** for post-patch training and model-validation reports; do not silently resume an old checkpoint under a changed source identity.

## Deliberately unchanged

- `SB3_workspace/env.py` production multirate guard.
- `SB3_workspace/replay.py` mixed replay algorithm and reuse budget.
- `MBPO_workspace/src/replay.py` persistent train/holdout mechanism.
- `MBPO_workspace/src/trainer.py` rollout policy and model-skill gate.
- SAC actor, twin critics, entropy optimization, target updates and native SB3 lifecycle.
- Dynamics ensemble architecture, Gaussian NLL, optimizer, hidden layers, number of members/elites and one-step rollout.
- PVLib physical backend, interval integration, movement cost, reward equation, weather reconstruction and Geometry10 state/action contract.

The patch adds diagnostics and fixes execution/data-partition/reporting defects; it does not weaken the MBPO acceptance gate or force synthetic data into SAC replay.
