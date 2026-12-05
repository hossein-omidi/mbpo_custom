# Thermal6 v2 — native SAC observation mode and regression corrections

Reviewed source revision: `SB3-focused-day-blocks-v2` / `7daeeeea8a99c19a0cc793d2dc0578ac3e5ca4ab`.

This package adds a **real six-input SAC mode**. Geometry10 stays the physical simulator contract and remains the default policy mode. It is not a new physics model or a replacement SAC implementation. Thermal6 MBPO is deliberately not enabled: the present ensemble predicts irradiance and boundary/interval power but not cell temperature, and its context uses solar position and remaining time. No synthetic temperature is invented and no model gate is bypassed. The existing Geometry10 paired workflow is preserved. The compact SAC mode has the native standalone trainer, periodic evaluation, checkpoint/resume, single-day diagnostic, retention and a standalone held-out evaluator; the paired PV_experiments manager is explicitly rejected when Thermal6 is selected.

## Install

Stop running experiments before edits. Preserve the old branch/config/certificate if you intend to resume old runs. Extract this folder in the repository root or elsewhere, then from the repository root:

```bash
conda activate pv-experiment
D="$PWD/thermal6_mode_v2"   # adjust to extracted location
python "$D/apply.py" --check --diff
python "$D/apply.py" --apply --verify
```

This is a full replacement for V1, intended for the original source after V1 rollback (as reported in your log). Do not apply V1 first. No Git revision, branch name or Git metadata is required. A previously installed V1 or partial install is rejected rather than overwritten. The installer checks unique source anchors and compiles transformed files before writing. `--verify` runs the full existing active suites and the new native Thermal6 tests; if verification fails, the installer restores previous source bytes. Default Geometry10 must remain enabled for this complete default-mode suite. The `--check` after install reports marker-based idempotence, not proof of runtime correctness. Do not force changes to incompatible files. Review `git diff --stat` and `git diff --check`.

## Corrections relative to V1

The supplied local log showed 212 passes and three failures, then rollback. The reference-resolution test accidentally depended on the active block schedule: the training pose was correctly fixed by configuration, but the test expected randomization. The corrected test pins `TRAINING_BLOCKS=None` and `POLICY_OBSERVATION_MODE='geometry10'` locally, then separately verifies that an explicit single-day fixed-pose schedule overrides only the training pose and leaves evaluation unchanged. The shared Stage 6 pause fixture now provides the required `scenario_id`, preserving both SAC and MBPO logging and all original pause/resume assertions. No tests are skipped, no user schedule is reset, no production logger requirement is relaxed.

Thermal6 additionally validates step temperature against the physical info field, checks native restored replay space and separate current/next observation arrays, and adds a managed native SAC day-switch/resume equivalence test plus a temperature-metadata rejection test. Atomic source replacement preserves bytes and permissions for rollback during an ordinary installation or verification failure. No new dependencies, no new production modules, no change to SB3 loss/optimizer or to Geometry10 physical equations. Full verification runs in the default Geometry10 configuration (the focused new test explicitly exercises Thermal6); after opt-in run the focused test as shown below.

## Select observation mode and scenario schedule

Edit only the existing `SAC_workspace/src/config/config.py`:

```python
POLICY_OBSERVATION_MODE = 'thermal6'
TRAINING_BLOCKS = dict(
    focus_episodes=1,
    rehearsal_episodes=0,
    fixed_draw=0,
    fixed_initial_orientation=True,
    focus_ids=['2023-04-02'],
)
```

For the controlled three-day experiment, change only `focus_ids` to `['2023-04-02', '2020-02-14', '2020-09-03']`. These dates are candidate training days from prior experiments; preview verifies membership, not weather classification. All external validation/test dates remain frozen. The existing scheduler now accepts one explicit focus date. One episode per focus visit yields a balanced shuffled pass for multiple dates, with no scheduler reset or optimizer reset between historical dates. Keep 200,000 replay capacity, 64x64 actor/critic, 8,000 warm-up, batch 256, 2 updates per real interaction, gamma=1, and other existing parameters. This isolates representation and schedule. For a fair observation comparison use exactly the same settings, seed and cohort in a fresh Geometry10 SAC run.

The exact normalized policy observation is `[DNI/2000, DHI/2000, P/2000, tilt/90, (panel_azimuth-180)/135, (cell_temperature_c-25)/100]`, using the existing Geometry10 normalized irradiance/power and tilt values. The last feature is affine and unclipped; nonfinite/missing temperature fails. The current cell temperature is read from the same boundary PVWatts/SAPM PowerResult that produced the observed DC power. No ambient-temperature substitution or future weather lookup. The existing absolute azimuth domain 45–315 degrees makes a single scalar continuous on the mechanical interval. Action mapping, energy, physics and clock remain unchanged. Internal Geometry10 time and geometry remain in the physical adapter only and are not passed into the Thermal6 policy/replay. Terminal metadata remains independent of the observation. `run_metadata.json` and snapshots identify physical Geometry10 separately from `policy_state_dim=6`; the native checkpoint stores six dimensions and the mode in its spec.

## Verify and train using the existing native entry point

Use your actual uncertainty specification. Example is explicitly hypothetical. Recertify each changed config. Preserve existing convergence certificate if needed for old runs. Before launching, preview the frozen schedule and optionally use the reset check already in your inspector.

```bash
SPEC=PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json
export MPLBACKEND=Agg
python -m pytest -q SB3_workspace/tests/test_thermal6_mode.py
EPOCHS=300  # single day; use 900 for three-day configuration
python geometry10_block_schedule_v2/inspect_schedule.py --epochs "$EPOCHS" --seed 0
python geometry10_multirate_v1/verify_convergence.py --uncertainty-spec "$SPEC" --draw-ids 0,1 --out multirate_convergence.json
python -m PostProcessing_MC_patch.tools.verify_mc_environment --uncertainty-spec "$SPEC" --convergence-report multirate_convergence.json --out thermal6_physical_audit.json
```

Require all checks to succeed. Use a fresh run directory and exact certificate digest:

```bash
RUN=outputs/thermal6_single_day_sac_seed0_v2  # change name for three-day run
PV_AUDIT_EXPECTED_CONVERGENCE="$(sha256sum multirate_convergence.json | cut -d' ' -f1)" \
python -m MBPO_workspace.workflows.08_monte_carlo_train --algorithm sac --uncertainty-spec "$SPEC" --run-dir "$RUN" --seed 0 --epochs "$EPOCHS" --device cpu
```

Single day: 300 episodes, 58,500 real transitions. Three days: 900 episodes, 175,500 real transitions, exactly 300 per date. For three days you can add `--pause-after 300`, then resume with the identical command/settings and `--resume "$RUN/latest.pt"` (omit pause). Do not resume a Geometry10 checkpoint as Thermal6. Keep the sources/config/certificate unchanged for recovery and evaluation. Use separate Git branches/worktrees or separate commits for each configuration if evaluating multiple runs.

## Evaluate and represent

```bash
python geometry10_block_schedule_v2/inspect_schedule.py --run "$RUN"
python geometry10_block_schedule_v2/evaluate_retention.py --run "$RUN" --out "${RUN}_retention"
python "$D/evaluate_sac.py" --run "$RUN" --stage validation --draws 3 --out "${RUN}_validation_mc" --trusted-local-checkpoint
```

The latter reuses the physical same-day evaluator, sealed checkpoint loader and existing nested Monte Carlo summary. It writes daily paired results, draw-zero trajectories and fixed-day uncertainty summary for SAC, astronomical, fixed and horizontal methods. It does not create a paired managed manifest or all paired report figures. Use `--stage test --confirm-test` only after freezing the design. Native periodic evaluation is available under `periodic_evaluation/`. Training-cohort retention is not external generalization. For the existing single-day detailed trajectory, critic surface, learning and loss figures, use the alternative diagnostic:

```bash
python -m PV_experiments.single_day --name thermal6_clear_diagnostic_v2 --day 2023-04-02 --epochs 300 --seed 0 --uncertainty-spec "$SPEC" --preflight thermal6_physical_audit.json
```

Do not use the old Geometry10 replay auditor on Thermal6 (it assumes ten features and tau in replay). The new native callback checks the separate clock/terminal and verifies the actual native terminal replay row after SB3 auto-reset; regression tests cover terminal storage and mode-specific checkpoint recovery. The standard paired manager, model validation and MBPO reports still require Geometry10. Restore `POLICY_OBSERVATION_MODE='geometry10'` and select a sufficiently diverse schedule for paired MBPO. A practical paired starting schedule is interleaving all TRAIN days (`focus_episodes=1, rehearsal_episodes=0, focus_ids=None, fixed_draw=0, fixed_initial_orientation=True`), or original IID (`TRAINING_BLOCKS=None`) as a separate reference. Do not disable the model admission gate. To implement Thermal6 MBPO correctly later, retain latent geometry/time context in real/model replay, fit and validate a probabilistic temperature target from physical next-boundary labels, and project real and synthetic states identically before the SAC optimizer. That extension is intentionally outside this package.

## Verification scope

V1's 43 replacement anchors were previously reviewed against the pinned source; the three new fixture anchors and the two strengthened production anchors were rechecked against the current branch via GitHub. The provided V1 local run reported 212 passing and three failing tests; this is not a V2 test result. V2 installer, evaluator and tests compile. Eight offline numerical/fixture tests passed in this sandbox, including the two fixture corrections and exact-byte atomic write/restore. Native SB3/Gymnasium/PVLib and the real NSRDB data are not installed here. The V2 full regression suite, new managed native resume test and real-data physical preflight must pass on your computer. No claim of complete native verification or improved generalization is made. The installer runs the full previous test selection, including the new tests, with no deselections. V2 targets compatible original source contracts, not arbitrary repository versions.
