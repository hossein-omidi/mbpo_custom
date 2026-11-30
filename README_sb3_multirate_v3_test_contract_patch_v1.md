# SB3-multirate-v3 test-contract patch v1

## Purpose

This patch fixes the single reported pytest failure in:

`MBPO_workspace/tests/test_multirate_validation.py`

The production `calibration_indices()` function returns **transition-row indices** grouped by whole-day scenario. The old test helper incorrectly asserted that a scenario ID could appear only once in the acceptance rows. Since each day has multiple transitions, the second row from the same acceptance day triggered a false failure.

The corrected test reduces the returned row indices to unique scenario IDs and checks:

1. selection-day IDs and acceptance-day IDs are disjoint;
2. their union equals the active scenario-day IDs;
3. stable membership is preserved when the active replay days change.

## Scope and safety

- Changes only the test helper `_calibration_role_map`.
- Does not change `calibration_indices()`.
- Does not change SAC, SB3, MBPO, the ensemble, replay sampling, reward scaling, or the physical simulator.
- Does not change the simulation clock or convergence report.
- Does not depend on Git HEAD, commit SHA, or branch name.
- Uses AST/source-contract checks and refuses unfamiliar source layouts.
- Creates a timestamped backup under `.patch_backups/`.
- Adds `.patch_backups/` to `.gitignore` if it is not already present.

## Installation

Copy the installer into the repository root, then run:

```bash
python sb3_multirate_v3_test_contract_patch_v1.py --root . --check
python sb3_multirate_v3_test_contract_patch_v1.py --root . --apply
python sb3_multirate_v3_test_contract_patch_v1.py --root . --verify
```

## Verify the failed test

```bash
python -m pytest -q MBPO_workspace/tests/test_multirate_validation.py
```

Expected: all tests in that file pass.

Then run the active modern-workspace test suites:

```bash
python -m pytest -q \
    SB3_workspace/tests \
    SAC_workspace/tests \
    MBPO_workspace/tests \
    PostProcessing_MC_patch/tests
```

The repository contains many archived patch directories and historical test trees. Do not treat an unfiltered root-level pytest collection as the authoritative modern-workspace suite.

## Confirm that production sources were not changed

```bash
git diff -- \
    MBPO_workspace/src/ensemble_tools.py \
    MBPO_workspace/src/dynamics.py \
    MBPO_workspace/src/replay.py \
    SB3_workspace
```

The patch should show no changes in these production paths.

Because this is a test-only correction, the already-passed physical convergence and environment audit do not need to be regenerated solely for this patch.
