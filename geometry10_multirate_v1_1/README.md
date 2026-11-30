# Geometry10 Multirate V1.1 corrective patch

This is a source-guarded follow-up to the installed `geometry10_multirate_v1` package. It does **not** change the physical clock or integration resolution, the state/action dimensions, the reward definition, the native SB3 SAC optimizer, or the one-step MBPO rollout design.

## What it fixes

1. Corrects the invalid `DynamicsEnsemble(num_models=2, num_elites=1)` test fixture. The production invariant requiring at least two elites is retained.
2. Makes `verify_mc_environment.py` add the repository root to `sys.path`, so direct script invocation works from the repository root.
3. Makes existing experiment provenance checks run during `--dry-run`; a stale or pre-provenance experiment can no longer be silently reported as a valid completed run.
4. Corrects the representation collector argument (`--trajectory-tag`) and separates one-seed descriptive outputs from multi-seed `--kind all` learning comparisons.
5. Replaces the weak one-draw/nonzero-support interpretation with four stochastic draws on a day-balanced selection subset. It reports accepted reward-equivalent RMSE against persistence, requires positive stochastic reward skill, at least eight accepted draws per selection day, and support on every selection day.
6. Requires at least eight independent whole days in both GJS selection and calibration partitions when optional GJS screening is enabled. Selection/calibration day and row counts are logged. The empirical threshold is explicitly not described as conformal coverage.
7. Adds independent-day counts to model-validation summaries and clarifies that the internal holdout is used for early stopping/elite selection, not an untouched final test.
8. Repairs the retained legacy test fixtures that still assumed six-dimensional states, invalid zero observations, or the pre-remaster handwritten SAC API. The native SB3 adapter intentionally does not implement a legacy minimum-alpha projection; tests now assert that unsupported option is rejected, while native optimizer behavior remains covered by the SB3 runtime tests.

The GJS option remains disabled by default (`gjs_quantile=None`). The stochastic reward-quality gate is separate from GJS disagreement screening.

## Apply safely

Run from the root of the local repository, on the installed V1 branch:

```bash
python geometry10_multirate_v1_1/apply.py --root . --check
python geometry10_multirate_v1_1/apply.py --root . --apply
```

The script verifies the complete V1 receipt, including the local-only evaluator fingerprint, checks every exact edit anchor, compiles all modified Python sources before writing, updates the V1 source receipt, and writes `.geometry10_multirate_v1_1.json`. It refuses an unknown or partially modified V1 tree. It does not overwrite mismatching files or bypass source hashes.

Use a **new experiment name** after applying V1.1. Existing completed runs are historical artifacts and must not be resumed under changed source semantics.

## Acceptance sequence

```bash
# Diagnostic only: a pre-existing simple-worm metadata mismatch may remain; inspect it separately.
python -m pip check
python -m compileall -q mbpo SB3_workspace SAC_workspace MBPO_workspace PV_experiments
python -m pytest -q SB3_workspace/tests/test_multirate_physics.py
python -m pytest -q MBPO_workspace/tests/test_multirate_validation.py
python -m pytest -q SAC_workspace/tests/test_sac_math.py geometry10_tests/test_target_action_integration.py MBPO_workspace/tests/test_replay_isolation_and_mixing.py
python check_geometry10_components.py
python PostProcessing_MC_patch/tools/verify_mc_environment.py --uncertainty-spec PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json --out multirate_physical_audit.json
```

Then run the full `PV_experiments` model-validation and representation workflows on the actual local NSRDB data. Do not install the repository-root legacy `requirements.txt` into this SB3 environment: it pins TensorFlow 1.13, Gym 0.12, NumPy 1.15 and Matplotlib 3.0. If `pip check` reports `simple-worm` requiring NumPy >=2/Matplotlib >=3.10, inspect `python -m pip show simple-worm`; `setup.py` in this repository defines the package `mbpo`, not `simple-worm`. Do not blindly upgrade NumPy to silence an unrelated distribution conflict.

The patch itself has been syntax-checked and its new numerical helper tests have been exercised in isolation; a complete local SB3/PVLib/NSRDB runtime has **not** been executed here.

## Important physical-resolution warning

The committed V1 convergence artifact reports that the installed 30 s quadrature fails its own daily gross-energy tolerance on one of the four pilot days; 15 s is only a provisional candidate. V1.1 deliberately does not change this. Re-run convergence on a broader set of training-only dates before production. A new integration interval requires a clean worktree at the audited base commit and a fresh run identity.
