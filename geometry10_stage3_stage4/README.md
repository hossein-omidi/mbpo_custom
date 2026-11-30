# Geometry10 Stage 3 corrective overlay + Stage 4 physical convergence

This package is an incremental, source-contract-based correction for the active
`SB3-multirate-v1` Geometry10 implementation. It does not depend on Git HEAD,
branch names, commit IDs, or source line numbers.

It preserves:
- Geometry10 (10 observations, 2 continuous actions);
- the 300 s weather/control interval and 195-transition episode;
- the active 15 s midpoint-integration clock;
- the physical reward and PVLib backend;
- native Stable-Baselines3 SAC;
- the Stage 2 independent-day ensemble acceptance design.

It does **not** rewrite the SAC optimizer, MBPO ensemble architecture, action
semantics, reward, replay format, or model-acceptance thresholds.

## What this overlay corrects

### Stage 3
1. Replaces two stale tests that exercised retired 117-step/endpoint-power
   reporting paths with explicit retirement and current-contract tests.
2. Explicitly disables the obsolete `MBPO_workspace` 117-step scientific audit
   CLI. Its old `power_w / 12000` and 117-step assumptions must not be used to
   audit current 195-step Geometry10 results.
3. Replaces the old six-feature/117-step mock-trainer test with current
   Geometry10 clock/configuration contract tests. Actual SB3 optimizer and
   replay integration remain covered by `SB3_workspace/tests`; Stage 5 should
   add a dedicated full `MBPOTrainer` checkpoint-recovery integration test.

### Stage 4
1. Makes `SimulationClock()` default to the selected 15 s production resolution,
   so the class default and singleton `CLOCK` cannot silently disagree.
2. Centralizes the convergence protocol constants in `mbpo/audit_support.py`.
3. Upgrades the convergence certificate to schema 3, adds a deterministic
   certificate digest, validates the full scenario × draw × resolution result
   grid, and requires at least two uncertainty draws.
4. Strengthens the physical preflight:
   - exact clock and report provenance;
   - scenario/date/season/year coverage;
   - result-grid completeness and independently recomputed pass flags;
   - endpoint power versus interval-average power distinction;
   - Geometry10 boundary feature versus physical telemetry consistency;
   - UTC decision/response timestamp alignment;
   - exact 8-column midpoint-weather schema and physical support;
   - direct recomputation of interval energy from midpoint PV power and actuator
     poses.
5. Keeps the managed training manager fail-closed: a stale or invalid
   convergence report cannot authorize a managed run.

## Important: the old convergence report is intentionally not edited

The repository's existing `multirate_convergence.json` identifies a 30 s clock,
whereas the current production singleton uses 15 s. It is also tied to an
older runtime/source identity. Editing its JSON fields would fabricate a
certificate.

After installing this overlay, you **must regenerate** the certificate from
your local NSRDB data and active `pv-experiment` environment. The installer
does not claim that the user's NSRDB/PVLib physical preflight has passed.

## Install

Extract this ZIP at the repository root, then:

```bash
conda activate pv-experiment
cd ~/projects/PVLIB_Paper/mbpo_custom

python geometry10_stage3_stage4/apply.py --root . --check
python geometry10_stage3_stage4/apply.py --root . --check --diff
python geometry10_stage3_stage4/apply.py --root . --apply --verify
```

The installer:
- checks source contracts before changing anything;
- compiles all transformed Python before writing;
- creates timestamped exact-byte backups;
- applies changes transactionally;
- verifies idempotence;
- runs only the focused Stage 3/4 regression tests;
- restores the original files automatically if `--verify` fails.

It does not install or upgrade packages.

## Full regression suite

After the focused verification passes:

```bash
set -o pipefail
python -m pytest -q -ra \
  SAC_workspace/tests \
  SB3_workspace/tests \
  MBPO_workspace/tests \
  2>&1 | tee stage3_stage4_full_pytest.log

git diff --check
git diff --stat
```

The full suite is the acceptance gate. Do not ignore or skip failures.

## Stage 4: regenerate numerical convergence

The convergence script uses the frozen tolerance protocol:
- maximum daily relative gross-energy error: 0.1%;
- step-level absolute-energy error: p95 ≤ 0.05 Wh;
- no reversal of action-reward ordering for meaningful gaps ≥ 0.05 Wh.

It uses at least 24 distinct TRAIN days, at least six dates per meteorological
season, at least four source years, and at least two deterministic uncertainty
draw IDs (default `0,1`). These are engineering coverage requirements, not
statistical confidence guarantees.

```bash
SPEC=PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json

python geometry10_multirate_v1/verify_convergence.py \
  --uncertainty-spec "$SPEC" \
  --draw-ids 0,1 \
  --out multirate_convergence.json
```

A nonzero exit means the installed quadrature resolution did not pass. Do not
change `installed_resolution_pass` by hand. If the default scenario selection
does not meet year/season coverage, provide explicit **TRAIN-only** IDs using
`--scenario-ids`.

Then run the real-data managed physical preflight:

```bash
python PostProcessing_MC_patch/tools/verify_mc_environment.py \
  --uncertainty-spec "$SPEC" \
  --convergence-report multirate_convergence.json \
  --out multirate_physical_audit.json
```

The physical preflight requires the exact source, dependency, dataset,
uncertainty, clock, convergence-script, and convergence-certificate identities.
It also runs deterministic repeated-day checks and a second uncertainty draw.

Only after both commands pass should a new managed experiment be started:

```bash
NAME=geometry10_stage4_cpu_pilot
python -m PV_experiments.train \
  --name "$NAME" \
  --seeds 0 \
  --epochs 45 \
  --device cpu \
  --model-epochs 5 \
  --model-max-train-samples 5000 \
  --uncertainty-spec "$SPEC"
```

Use a new experiment name after this source/clock/preflight correction. Do not
resume checkpoints produced under a different source or physical identity.

## Scientific limitation: weather sampling semantics

The current internal weather reconstruction is explicitly a
`point_sample_assumption`: it linearly reconstructs internal values between
native five-minute boundary records while preserving the GHI closure residual.
The convergence experiment evaluates numerical quadrature **conditional on
that assumption**. It cannot determine from code whether a particular NSRDB
product field is a point sample or a five-minute interval average. Confirm this
against the exact NSRDB product metadata before interpreting the interpolation
as a physical reconstruction. If the source values are interval averages, a
separate average-preserving reconstruction is required before claiming
physical validity.

The 1 s reference is itself a numerical approximation. Passing this gate is
not proof of exact physics, field accuracy, or controller performance.
