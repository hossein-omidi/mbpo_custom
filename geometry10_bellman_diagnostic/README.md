# Geometry10: interleaved three-day SAC ablation and read-only replay audit

Reviewed branch: SB3-focused-day-blocks-v2, commit 244db763ab0e3f02de99c02d377ed937676e8c14.

This package is intentionally external to the repository. The only patch changes focus_episodes=100 to focus_episodes=1 in the existing TRAINING_BLOCKS configuration. It retains the existing three dates, zero rehearsal, fixed draw/pose, 200000 replay reference, SAC optimizer, physical MDP and native replay. It is an experimental ablation, not a confirmed learning fix. Do not apply to a different configuration blindly.

## 1. Audit existing run before any source changes

From the repository root in the existing pv-experiment environment, extract this package outside the repo (e.g. $HOME/geometry10_bellman_diagnostic). Substitute your actual strict run directory and uncertainty specification.

```bash
D="$HOME/geometry10_bellman_diagnostic"
OLD=outputs/strict_three_day_sac_v3
python "$D/audit_replay.py" --run "$OLD" --trusted-local-checkpoint
```

Only use a trusted locally generated checkpoint; torch and pickle deserialization may execute code. Prefer a stopped/paused run with a stable checkpoint. The audit uses the exact CSV prefix committed by latest.pt, even if additional CSV lines exist. It will report how much uncommitted tail was excluded, the actual warm-up day counts, replay occupancy by date, and checks on native FIFO position, terminal flags, timeout flags, remaining-time coordinates, within-episode next/current observations, bounded actions, MBPO scenario labels, and fully retained episode energy sums. It does not prove that the simulator physics or critic approximation is correct. It neither mutates the run nor loads a new optimizer. No need to install additional dependencies.

Optional physical reset verification (existing corrected inspector):

```bash
SPEC=PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json
python geometry10_block_schedule_v2/inspect_schedule.py --reset-check 2023-04-02 2020-02-14 --uncertainty-spec "$SPEC" --seed 0
```

Use the actual uncertainty specification from the prior experiment. The example is hypothetical, not calibrated. Repeat for the third day if desired. If either audit fails, diagnose before new training.

## 2. One-line experimental change

Do not change source during active training. Save the original branch/configuration and physical certificate if you intend to resume the old run (its frozen identity must remain unchanged). Apply from the repo root:

```bash
git apply --check "$D/interleave_three_days.patch" && git apply "$D/interleave_three_days.patch"
git diff -- SAC_workspace/src/config/config.py
python -m pytest -q SB3_workspace/tests/test_native_runtime.py SB3_workspace/tests/test_day_block_schedule_v2.py MBPO_workspace/tests/test_stage5_training_recovery.py MBPO_workspace/tests/test_stage7_native_model_connection.py
python geometry10_block_schedule_v2/inspect_schedule.py --epochs 900 --seed 0 --csv interleaved_three_day_plan.csv
```

Expected: three days, 900 focus episodes, zero rehearsal, 300 repetitions per date, no MBPO feasibility. The first 41 complete episodes plus 5 steps of episode 42 contain the 8000 native warm-up transitions; because every three episodes are one balanced pass, the warm-up is distributed across all three days. Keep capacity 200000, reward scale 100, gamma=1, batch size 256, 2 updates/step, start_steps 8000, all other settings unchanged. Compare at episodes 300/600/900 (matched exposure counts), not only the first 100-episode checkpoint. The 12 validation days are unchanged and must never be used for training.

Regenerate physical certification under the revised source fingerprint:

```bash
python geometry10_multirate_v1/verify_convergence.py --uncertainty-spec "$SPEC" --draw-ids 0,1 --out multirate_convergence.json
python -m PostProcessing_MC_patch.tools.verify_mc_environment --uncertainty-spec "$SPEC" --convergence-report multirate_convergence.json --out multirate_physical_audit.json
```

Start a fresh SAC-only run, with planned pause at 300:

```bash
RUN=outputs/strict_three_day_interleaved_v1
PV_AUDIT_EXPECTED_CONVERGENCE="$(sha256sum multirate_convergence.json | cut -d' ' -f1)" \
python -m MBPO_workspace.workflows.08_monte_carlo_train --algorithm sac --uncertainty-spec "$SPEC" --run-dir "$RUN" --seed 0 --epochs 900 --device cpu --pause-after 300
python "$D/audit_replay.py" --run "$RUN" --trusted-local-checkpoint
```

Inspect periodic_evaluation/evaluations.csv and evaluation_days.csv plus evaluation_references.csv; compare per-date paired gains vs astronomical, and compare the old strict run at matched budgets. If justified, resume with the original same config and certificate:

```bash
PV_AUDIT_EXPECTED_CONVERGENCE="$(sha256sum multirate_convergence.json | cut -d' ' -f1)" \
python -m MBPO_workspace.workflows.08_monte_carlo_train --algorithm sac --uncertainty-spec "$SPEC" --run-dir "$RUN" --seed 0 --epochs 900 --device cpu --resume "$RUN/latest.pt"
```

After completion, use the existing standalone retention utility (requires sealed complete run):

```bash
python geometry10_block_schedule_v2/evaluate_retention.py --run "$RUN" --out outputs/interleaved_three_day_retention_v1
```

If interleaving improves shared training and validation, repeat with paired seeds and a broader training cohort. If it does not, investigate action-conditioned Q accuracy, state aliasing (unobserved weather/temperature/wind), and action-ranking before further architecture changes. Three distinct days are structurally insufficient for the current MBPO independent-day model gate. Do not bypass it.

## Verification

Four synthetic fixture tests passed (unfilled and wrapped FIFO, partial episode eviction, corrupt terminal/timeout/clock/continuity/reward/action/day label, and wrong optimizer counts). The one-line Git patch applied and reverse-checked against the exact reviewed configuration context fragment. The full repository checkout, actual checkpoint, SB3 and NSRDB physical runtime were not available in this environment. No claim of full native regression or improved tracking performance is made. Run the above native tests locally. No remote changes made.
