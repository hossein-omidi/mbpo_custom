# Focused-day V2 correction (incremental)

Reviewed branch `SB3-focused-day-blocks-v2`, commit `769345eac0a5f9487c4351bd1c8e0801de5a769f`. V2 must already be installed. This is not a new scheduler or replacement installer. No new files are installed in the repository: the patch modifies six existing files, four of which are configuration/logging only. The original learning, physical and replay equations, checkpoint schemas, scenario ordering, validation/test partitions and probabilistic gate are untouched.

## Why

The committed configuration is `TRAINING_BLOCKS = None`. The old SAC run's saved protocol does not contain `training_blocks`; it is not a valid test of focused blocks. The missing MBPO run can be explained by sequential managed launching (SAC before MBPO), an incorrect path or an incomplete/failed run. This patch makes the intended hybrid schedule active, prints the frozen schedule and daily scenario IDs, audits old IID histories without claiming exact reconstruction, and reports missing run artifacts cleanly. The existing diagnostic scripts gain a controlled TRAIN-only A-B-A reset check and sealed standalone SAC retention support.

## Install

From the repository root in `pv-experiment`, put the patch file somewhere convenient, then:

```bash
PATCH=./focused_day_v2_correction.patch  # adjust to the actual downloaded file
# Stop running training processes before modifying sources.
git apply --check "$PATCH" && git apply "$PATCH"
python -m pytest -q SB3_workspace/tests/test_day_block_schedule_v2.py
python -m pytest -q SAC_workspace/tests SB3_workspace/tests MBPO_workspace/tests geometry10_tests/test_scientific_representation.py
```

If the first command fails, do not force application. The patch targets the exact reviewed V2 branch. If the sole difference is an intentional local edit to `TRAINING_BLOCKS`, the config hunk may be excluded using `git apply --check --exclude=SAC_workspace/src/config/config.py "$PATCH"` followed by `git apply --exclude=SAC_workspace/src/config/config.py "$PATCH"`, after inspecting the current config. No remote writes have been made.

Changing hashed source/configuration files invalidates old experiment resume identities. Do not edit old manifests or checkpoint files to bypass this. Preserve the old source revision and matching certificate if continuing old runs is necessary; use fresh experiment names for all new runs.

## Inspect old run / verify new plan

```bash
P=geometry10_block_schedule_v2
EXP=focused100_rehearsal150_pilot_v2
python "$P/inspect_schedule.py" --run "outputs/paper_experiments/$EXP/runs/sac_seed0" --csv sac_schedule_audit_v3.csv
python "$P/inspect_schedule.py" --epochs 250 --seed 0 --csv hybrid_plan_v3.csv
```

`iid_history_observed` means the saved protocol was IID and the observed rows passed basic chronological and partition checks. It is not a reconstruction of the random RNG stream or a checkpoint seal. `history_matches` checks exact scheduled days and fixed weather seed consistency. Audit at a stable pause or completion. New CSV paths must not exist. The preview should show 150 rehearsal and 100 focus episodes, 151 unique days for one full block, assuming the actual TRAIN catalogue is large enough. This is not an ensemble acceptance guarantee.

## Recommended first scientific diagnostic: strict SAC-only

In `SAC_workspace/src/config/config.py`, set:

```python
TRAINING_BLOCKS = dict(
    focus_episodes=100,
    rehearsal_episodes=0,
    fixed_draw=0,
    fixed_initial_orientation=True,
    focus_ids=['2023-04-02', '2020-02-14', '2020-09-03'],
)
```

These are candidate dates from the report; use the actual three successful single-day TRAIN dates if different. Their local catalogue membership and meteorological labels are not independently verified. Do not move reserved validation/test dates to training. The preview and reset check reject nontraining dates.

For the controlled retention diagnostic, optionally set `max_size` from 50000 to 200000 in `examples/config/pv_tracking/conf_geometry10.py`. This avoids eviction of all 175500 transitions collected over 900 episodes. It is a separate experimental factor, not a bug fix or guarantee of convergence. For a schedule-only comparison use the same replay size in both runs. Keep 50000 for normal hybrid paired runs unless a controlled comparison justifies a larger capacity.

```bash
P=geometry10_block_schedule_v2
SPEC=PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json
python "$P/inspect_schedule.py" --epochs 900 --seed 0 --csv strict_three_day_plan_v3.csv
python "$P/inspect_schedule.py" --reset-check 2023-04-02 2020-02-14 --uncertainty-spec "$SPEC" --seed 0
```

A-B-A uses the actual training environment, forced fixed initial orientation, draw 0 and the native astronomical evaluator. It checks matching weather hash, absolute times, seed, initial pose, weather, interval/boundary power, reward trajectories and total energies. It does NOT prove all possible orientation trajectories are identical, nor test replay/optimizer correctness. Existing V2 native regression tests exercise terminal/reset and checkpoint recovery. If A-B-A fails, investigate before training. The reset check is read-only apart from normal simulator resources; no training output is changed.

Regenerate the source-bound physical certificate after config changes. The hypothetical uncertainty file is not calibrated NSRDB measurement accuracy. Replace it with the intended specification when appropriate.

```bash
python geometry10_multirate_v1/verify_convergence.py --uncertainty-spec "$SPEC" --draw-ids 0,1 --out multirate_convergence.json && \
python -m PostProcessing_MC_patch.tools.verify_mc_environment --uncertainty-spec "$SPEC" --convergence-report multirate_convergence.json --out outputs/strict_three_day_preflight_v3.json
```

Proceed only if both checks pass. Use the existing standalone native trainer to avoid wasting computation on MBPO, whose independent-day model gate cannot open with only three historical days:

```bash
RUN=outputs/strict_three_day_sac_v3
PV_AUDIT_EXPECTED_CONVERGENCE="$(sha256sum multirate_convergence.json | cut -d' ' -f1)" \
python -m MBPO_workspace.workflows.08_monte_carlo_train --algorithm sac --uncertainty-spec "$SPEC" --run-dir "$RUN" --seed 0 --epochs 900 --device cpu
```

This explicit certificate digest is recorded by the native trainer; unlike the managed launcher the standalone workflow does not itself run physical preflight. Run the above verifier first and do not change sources between verification and training.

```bash
python "$P/inspect_schedule.py" --run "$RUN" --csv strict_three_day_actual_v3.csv
python "$P/evaluate_retention.py" --run "$RUN" --out outputs/strict_three_day_retention_v3
```

The retention tool requires a complete sealed SAC run, the current matching protocol/configuration/physical identity and trusted local snapshots. It reuses the existing actor loader and writes TRAIN-only per-day learning/retention CSVs and figures. It does not create a managed paired manifest; the standard paired report suite cannot consume a standalone run. Native periodic validation remains available in `$RUN/periodic_evaluation/`. Do not tune against final test days.

## Return to paired hybrid training

Restore the patch's initial `TRAINING_BLOCKS` value (100 focus, 150 rehearsal, fixed draw 0, fixed initial orientation, `focus_ids=None`) and 50000 replay if it was changed. Re-run the convergence certificate, preview and existing managed training with a new name. The manager runs its own preflight.

```bash
python "$P/inspect_schedule.py" --epochs 1000 --seed 0
EXP=focused100_rehearsal150_pilot_v3
python -m PV_experiments.train --name "$EXP" --seeds 0:1 --epochs 1000 --device cpu --uncertainty-spec "$SPEC" --pause-after 450
```

Inspect both histories after the pause plan actually completes. Resume with `python -m PV_experiments.train --name "$EXP" --resume` under unchanged sources. Standard evaluation, reporting and representation remain unchanged. The existing `evaluate_retention.py --name "$EXP" --seed 0 --out ...` paired route is preserved.

## Verification scope

GitHub source excerpts and full diagnostic files reviewed. The diagnostic files exactly matched Git blob SHAs 862addf47e5949e24b8aa987fa3840a92aced504 and ece6ef7a14fe0ac7cae1414d37ebefdda601fe2e. `git apply --check`, apply, byte comparison against expected edits and reverse check passed on an exact-context fixture (full diagnostic sources, excerpts of four production files). Python syntax compiled for both complete modified diagnostic scripts. Eleven schedule/audit/reset fixture checks passed using the existing V2 schedule code and mocked physical/config interfaces; standalone retention output passed a mocked interface fixture. Full repository test suite, real NSRDB physical A-B-A and native training/retention were not executed here. Local checks above are mandatory. The cause of any remaining multi-day performance deficit is not established by these changes.
