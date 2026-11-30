# Geometry10 Stage 4B — Full-precision actuator audit correction

This is a small follow-on correction to the already-installed integrated Stage 3/4 package. It does not replace Stage 3/4 and does not change the simulator, reward, action semantics, state representation, clock, PVLib backend, SAC, MBPO ensemble, replay buffer, or acceptance thresholds.

## Diagnosis

The failed assertion compared movement duration computed from the environment's full-precision internal actuator pose with an expected duration reconstructed from a float32 Geometry10 observation. `pose_transition` casts the float32 tilt feature to float64 before decoding it to degrees. The physical simulator retains the exact target angle generated from the previous float32 action. These values can differ by a few millionths of a degree. The resulting duration discrepancy is around microseconds, larger than the preflight's 1 ns comparison tolerance.

The movement-cost discrepancy is much smaller and remains inside its existing energy tolerance. The combined assertion therefore reports a movement cost/duration mismatch even though the simulator's actuator equations agree.

The previous preflight also reconstructed midpoint actuator poses from the lossy observation. That path is corrected at the same time.

## Correction

The patch:
1. Captures `u.tilt` and `u.azimuth` before each action.
2. Uses the existing `target_orientation_from_action` function to derive the exact target and executed angular displacements.
3. Uses the existing `actuator_movement_cost_kwh` function and the existing sequential tilt-first slew-rate convention.
4. Compares simulator telemetry (`delta_tilt_deg`, `delta_azimuth_deg`, `movement_seconds`, `movement_cost`) and the post-action physical pose against those expectations.
5. Retains the independent Geometry10 observation transition check, allowing only the expected float32 encoding discrepancy.
6. Reconstructs midpoint panel poses and independently recomputes PV power using the full-precision pre-action physical pose.

No tolerance is relaxed. No production actuator or reward calculation is changed.

## Install

Extract this ZIP into the repository root:

```bash
conda activate pv-experiment
cd ~/projects/PVLIB_Paper/mbpo_custom

python geometry10_stage4b_actuator_precision/apply.py --root . --check
python geometry10_stage4b_actuator_precision/apply.py --root . --check --diff
python geometry10_stage4b_actuator_precision/apply.py --root . --apply --verify
```

The installer is source-contract based, independent of Git HEAD, creates exact-byte backups, checks Python syntax, verifies idempotence, and rolls back automatically if its focused regression tests fail.

Manual rollback:

```bash
python geometry10_stage4b_actuator_precision/apply.py --root . --rollback
```

## Required verification after installation

The physical preflight script is part of the convergence certificate's source/runtime identity. Therefore, the certificate produced before this Stage 4B change is stale by design. Regenerate it; do not edit the JSON manually.

```bash
SPEC=PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json

python geometry10_multirate_v1/verify_convergence.py \
  --uncertainty-spec "$SPEC" \
  --draw-ids 0,1 \
  --out multirate_convergence.json

python PostProcessing_MC_patch/tools/verify_mc_environment.py \
  --uncertainty-spec "$SPEC" \
  --convergence-report multirate_convergence.json \
  --out multirate_physical_audit.json
```

Then rerun the complete regression suite:

```bash
set -o pipefail
python -m pytest -q -ra \
  SAC_workspace/tests \
  SB3_workspace/tests \
  MBPO_workspace/tests \
  2>&1 | tee stage3_stage4b_full_pytest.log

git diff --check
git diff --stat
```

The four new tests exercise the exact precision discrepancy, the canonical movement-cost calculation, the zero-cost/positive-duration case, and the use of the full-precision pose in the full episode audit.

## Verification boundary

The package was syntax-checked, its source-contract installer was tested for dry-run/apply/idempotence/rollback on an isolated source fixture, and its four new regression tests passed in an isolated dependency-compatible harness. This is not a claim that the user's full NSRDB physical preflight has passed. The real-data convergence and managed physical audit must be rerun locally.
