# Geometry10 Patch 1 — runtime and clock synchronization

A small, source-contract-based repair for the current modern SB3-multirate workspace. Reviewed branch: SB3-multirate-v1 (the user's checkout reports 2f05311d697352d057c51f9ebe33da4ce5dc9392). This is documentation, not an installer restriction: no Git command, SHA, branch name, or clean Git tree is required by the installer. It accepts known original/already-repaired source anchors; unfamiliar implementations stop before any writes. It is not a universal patch for unrelated architectures.

## Install

Extract the entire folder in the repository root, activate the dedicated CPU environment, and run:

```bash
conda activate pv-experiment
python -m pip check
python geometry10_patch1_runtime/apply.py --root . --check --diff
python geometry10_patch1_runtime/apply.py --root . --apply --verify
```

Do not also apply the previous `patch1_runtime_and_dependencies.patch`. `--check` does not write anything; `--diff` displays the exact planned changes. The installer does not install packages. It creates timestamped backups of changed files and rolls back completed writes if a subsequent write fails. A failed runtime test does NOT undo the successfully applied patch; retain its traceback for diagnosis. Re-running `--check` should show zero changes. `--apply --verify` also works if all targets already match the repaired forms.

Review changes with `git diff --check` and `git diff --stat`. Do not restore or reset unrelated files. To undo, compare the affected files with the printed backup directory and restore only the intended targets; do not overwrite subsequent local work.

## Scope

- `MBPO_workspace/src/dynamics.py`: imports canonical `POWER_NORM` and `CLOCK`; removes dynamic normalization import from the legacy physical module; requires fake/real horizon and control interval parity; uses the common energy conversion.
- `PostProcessing_MC_patch/tools/verify_mc_environment.py`: fixes missing module-level CLOCK (the existing main-local import is insufficient for one_episode); uses the canonical control interval and gross energy factor.
- `MBPO_workspace/workflows/06_model_validation.py`: derives observed normalized interval power and predicted on-policy/counterfactual gross energy from the same constants as training.
- `PV_experiments/representation/trajectories.py`: retains independent telemetry checks; derives energy conversion, actuator time bound, plot axes and bin edges from the clock and existing time helper.
- `PV_experiments/representation/offline.py`, `PV_experiments/report.py`, `PV_experiments/scientific_checks.py`: reuse shared time axes or canonical clock fields for output timestamps and checks.
- `SAC_workspace/requirements-sac.txt`, `MBPO_workspace/requirements-mbpo.txt`: explicitly declare the existing Gymnasium 1.2.2 and SB3 2.7.1 dependencies. No other dependency changes.

No edits to physical PVLib/NSRDB integration, the clock declaration, episode horizon, action space, observations, SAC losses, dynamics network, model selection/acceptance rules, replay policy, or checkpoints. Existing explicit fixed-protocol dimensions remain. The active weather/control grid is fixed at 300 seconds; only quadrature resolution is configurable. The inspected clock is 15 s, but the patch does not assume 15 or 30 s. The learned interval-average normalized DC power is converted with the full control interval, never the integration substep.

## Verification

The installer checks all targeted Python files before and after transformation using Python compile; a read-only lexical scan checks possible unresolved global CLOCK and POWER_NORM references across the active directories, including managed preflight/convergence. This is not a comprehensive static analysis or a guarantee of runtime correctness. Warnings are printed for review, not silently patched.

`--verify` runs the included offline synthetic contract check (same canonical objects, clock subdivision, decision/response grids, deterministic synthetic hold reward, rejection of mismatched control interval, preflight import), then the existing native SB3 ensemble-fit/mixed-replay integration test. The contract check uses a deliberately minimal fixture, not real weather. The integration test is a model/replay test, not independent-day production acceptance or NSRDB certification.

Installer development tests: compiled both scripts, tested all source transformations against fixtures containing the reviewed source anchors, verified dry-run is read-only, apply/idempotence, backup creation, and fail-closed behavior on incompatible source. The full remote checkout and user's NSRDB data and installed CPU environment were not available for executing the integration tests here. Run the above verification locally and retain the output. No claim of full regression success is made.

## Environment and next stage

The reported dedicated environment already has the desired versions; do not reinstall packages if `python -m pip check` passes. Gym 0.26.2 is still used by the physical simulator. SB3 2.7.1 uses Gymnasium. Keep NumPy 1.26.4 and Matplotlib 3.9.4. Do not install legacy root requirements. No CUDA installation is necessary.

Source and dependency fingerprints change (the physical fingerprint includes the preflight script). Before managed training, regenerate the convergence certificate and run the physical preflight using the same normalized uncertainty specification and the new environment. Use a fresh experiment name; do not reuse old checkpoints or cached preflight reports. Do not begin the long training run yet. Independent-day acceptance and remaining regression fixtures are the next stages.
