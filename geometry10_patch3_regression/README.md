# Geometry10 — Stage 3 regression modernization

Reviewed branch: `SB3-multirate-v1`, revision `f012dc7d6f1a734602dcbe0dd7ac7ea851cc5b9f` ("stage2 is applied"). This identifier documents the review; installation does not inspect Git HEAD or depend on Git metadata.

## Scope

18 existing test files; no production code, package requirements, physical constants, training algorithm, acceptance thresholds or experiment configuration changes. The patch adapts obsolete tests to the already implemented Geometry10, Stage A PVLib, native SB3, and persistent day-partition contracts. It adds checks to existing tests for decision/response clocks, UTC midnight rollover, irradiance integrals, and the managed oracle's separate boundary and interval-average power outputs.

The sample-complexity endpoint remains **confirmed attainment**, not retrospective onset. For a sustained crossing beginning at interaction 400 and confirmed at interaction 500, `_threshold_steps` returns 500 and `target_event` returns `(400, 500)`.

## Installation (run from repository root)

```bash
conda activate pv-experiment
# Extract the downloaded ZIP at the repository root before running these commands.
python geometry10_patch3_regression/apply.py --root . --check --diff
python geometry10_patch3_regression/apply.py --root . --apply --verify
```

The first command is read-only. The second applies changes, backs up originals, checks idempotence, and runs the focused suite. No packages are installed. The installer uses unique source anchors; for whole-function replacements it additionally requires the reviewed source content fingerprint, protecting local modifications. It refuses incompatible sources rather than forcing them. If a target has local custom edits, review the conflict instead of discarding it. The fingerprints are compatibility checks, not cryptographic security claims.

Re-run the installer check to confirm no changes remain:

```bash
python geometry10_patch3_regression/apply.py --root . --check
```

Full test suite, including legacy tests, with complete log:

```bash
set -o pipefail
python -m pytest -q -ra SAC_workspace/tests SB3_workspace/tests MBPO_workspace/tests 2>&1 | tee stage3_full_pytest.log
```

Alternatively `python geometry10_patch3_regression/apply.py --root . --apply --full` applies if necessary and runs the same three directories. Tests are not suppressed, skipped or marked xfail by the installer. Existing data-dependent test skip conditions are unchanged; a skip of a required real-physics test is not a pass. The installer propagates pytest's exit status and leaves the patch installed if tests fail.

Rollback latest installation (only if patched files have not since changed):

```bash
python geometry10_patch3_regression/apply.py --root . --rollback
```

Backups are stored under `geometry10_patch3_regression/backups/`. Never commit generated backup directories.

## Verification evidence and limitations

- Reviewed current GitHub branch and relevant production/test interfaces; checked unique original replacement anchors against repository sources. The final direct Stage A parity replacements were checked against the exact retrieved source.
- Executed installer preflight, syntax compilation, application, idempotence, exact-byte rollback and refusal of local modifications on four complete source files whose content fingerprints matched the retrieved GitHub files. Prerequisite production files were stand-ins for this installer-only check.
- All complete replacement function bodies parse. Every complete transformed test file is compiled during local preflight before any writes.
- The full repository and the user's SB3/PVLib/Gym/NSRDB environment were not available for execution here. No full-suite pass, real physics pass, or training pass is claimed. Local verification is mandatory.

## Known remaining scope

The legacy CLI `MBPO_workspace/workflows/03_evaluate.py` is explicitly superseded by `PV_experiments.evaluate`. Its older scientific audit (`07_audit_scientific_results.py`) still assumes 117 transitions and that boundary power equals interval-mean power; this identity is invalid in multirate integration. Those legacy report/workflow tests and the older mocked end-to-end trainer fixture are not rewritten in this patch. They remain visible in the full suite. Do not ignore a failure in a production path merely because a test is old. Use the full log to distinguish remaining defects and obsolete legacy contracts.

The active managed pipeline is tested via existing SB3/Stage 2 tests plus the new clock/oracle assertions. Stage 4 (physical convergence and managed preflight) and Stage 5 (checkpoint/replay recovery and actual training) remain separate. Do not start a long pilot or resume a pre-Stage-2 checkpoint until these gates have passed.
