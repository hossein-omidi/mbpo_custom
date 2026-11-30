# Geometry10 multirate corrective migration V1

Target: `hossein-omidi/mbpo_custom`, SB3 commit `e0392b65540d6e500bf4dace2239e8913e3c52a3` (the audited V4.1-era native SB3 tree). This is an incremental migration, not another SB3 remaster. No remote branch or commit is modified. No old trained checkpoint can resume under the new reward/model semantics.

## What changes

* Common immutable clock: 300 s native weather, 300 s control, 30 s candidate midpoint integration, 195 decisions, 196 boundary timestamps. Only the internal quadrature resolution is configurable. No additional policy observations, actions, random draws, replay transitions, optimizer steps or model fit events are introduced.
* `interval_physics.py` analytically executes signed tilt-first slew then hold. Preserve the signed `180*a[1]` from the existing action decoder, including the +180/-180 alias. The two paths have equal endpoint geometry and motor cost but need not have equal gross energy.
* Original endpoint PVLib power remains the Geometry10 power feature. Numerical gross energy uses internal PV power, evaluated with a vectorized equivalent of the scalar isotropic/PVWatts/SAPM backend. The existing linear kWh-per-degree motor cost is unchanged. The native weather profile is not mutated. Cache common solar/weather nodes per realized episode, not per action.
* MBPO stores real interval-average power as a slot-aligned scalar label. Conditional power models have two Gaussian outputs (boundary delta and absolute interval mean), weather has two deltas as before. Synthetic reward uses the interval mean and exact movement cost. Keep one-step rollout, 85/15 desired mixing, sticky whole-day selection roles, and native SB3 SAC. The raw stochastic support-acceptance fraction is only a physical-domain feasibility diagnostic, not a reward-accuracy gate. V1.1 evaluates four stochastic draws on up to 32 chronological rows per selection day, compares accepted reward-equivalent RMSE with persistence, and requires positive stochastic reward skill plus at least eight accepted draws on every selection day. These remain model-selection diagnostics, not independent final-model estimates or a statistical guarantee. Optional GJS disagreement screening is disabled by default; when enabled it requires at least eight whole days for both selection and calibration.
* Preserve native SB3 actor, twin critics, Adam, entropy tuning, target update, real collection and native replay sampling. No core SAC optimization changes. Extra label is MBPO-only; ordinary SAC replay remains stock SB3. Replay labels are saved with native replay and scientific export; require fresh checkpoints. New dynamics schema 7, model validation schema 3, rich trajectory schema 2.
* MC power curves and existing `power_w` rich-field index now refer to interval-mean W (response-labelled); endpoint power is retained separately in rich trajectories. Net/gross daily statistics sum actual step energies. Baselines execute identical finite-rate motion. Gross oracle evaluates the same quadrature nodes and checks PVWatts monotonicity. Substep pose plots and time-weighted occupancy reconstruct signed trajectories; boundary plots remain. Counterfactual +180/-180 probes distinguish endpoint aliases from energy contrast. No test partition used for tuning.

## Installation: CPU, from the audited source

Extract the package in the repository root. Inspect `git status --short` and `git rev-parse HEAD`. Keep the prior branch/results as the physical endpoint reference. Do not apply V3/V4 installers again.

```bash
cd ~/projects/PVLIB_Paper/mbpo_custom
conda activate simple-worm
git switch -c SB3-multirate-v1
P=geometry10_multirate_v1
python "$P/install.py" --root . --dry-run
```

Only apply if dry-run passes. The installer verifies exact Git blob fingerprints for the audited sources, strict edit anchors and compilation of the entire transformed Python source before writing. It is idempotent and rolls back a failed write; no hash bypass or overwrite of mismatching source. It also checks the actual local-only SAC evaluator `SAC_workspace/src/evaluation/evaluation.py`. That file is imported in the public repo but missing from the audited Git tree. Its native checkpoint loader is preserved; if a recognized legacy `run_episode` exists, the installer preserves complete info and signed travel, and delegates recognized baseline helpers. An unexpected local producer layout is a stop condition; send its source, not a modified fingerprint.

```bash
python "$P/install.py" --root . --apply
python "$P/install.py" --root . --dry-run
python -m pip check
export CUDA_VISIBLE_DEVICES=""
python -m pytest -q "$P/tests/test_math_offline.py"
python -m compileall -q mbpo SB3_workspace SAC_workspace MBPO_workspace PV_experiments
python -m pytest -q SB3_workspace/tests/test_multirate_physics.py
python -m pytest -q MBPO_workspace/tests/test_multirate_validation.py
python -m pytest -q SAC_workspace/tests/test_sac_math.py geometry10_tests/test_target_action_integration.py MBPO_workspace/tests/test_replay_isolation_and_mixing.py
python check_geometry10_components.py
```

Retain the installed compatible SB3 2.7.1/Gymnasium 1.2.2/PyTorch/PVLib dependencies. No new package is required. Do not install the repository-root legacy `requirements.txt` into the SB3 environment: it pins TensorFlow 1.13, Gym 0.12, NumPy 1.15 and Matplotlib 3.0. If `pip check` reports `simple-worm` requiring newer NumPy/Matplotlib, inspect `python -m pip show simple-worm` first; it is not the V1 package (`setup.py` defines `mbpo`). Do not blindly upgrade NumPy in the legacy mixed environment. Do not skip any failed physical or active-runtime check. Historical manual/instantaneous-target tests that assert endpoint gross-energy equality must be reviewed rather than silently weakened; this package updates the active native and managed validators.

## Numerical convergence gate — before training

The default 30 s is a candidate, not an experimentally selected optimum. The data are assumed to be point samples; verify your exact NSRDB product metadata before interpreting this approximation. If the records are interval averages, freeze an average-preserving reconstruction first. Internal interpolation does not create actual high-frequency weather measurements. GHI closure residual is interpolated, direct irradiance zeroed below horizon at internal nodes, GHI bounded below by DHI. The measured/perturbed boundaries themselves remain unchanged. Sequential tilt-first constant-speed motion and steady-state thermal response are modeling assumptions, not hardware measurements.

```bash
SPEC=PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json
python "$P/verify_convergence.py" --uncertainty-spec "$SPEC" --out multirate_convergence.json
python PostProcessing_MC_patch/tools/verify_mc_environment.py --uncertainty-spec "$SPEC" --out multirate_physical_audit.json
```

Use your actual previous frozen uncertainty spec if different. The convergence script selects one calendar-middle training day per season by default, holds actions and weather fixed, and compares 60/30/15/10/5/1 s quadrature. Supply `--scenario-ids` with additional clear/cloudy training dates for coverage. It computes daily gross relative error, daily net absolute error (Wh), per-step p95/max error and counterfactual action-gap RMSE and ordering against the finest candidate. Initial thresholds: 0.1% daily gross, 0.05 Wh step p95, no inversion of pairwise reward gaps >=0.05 Wh. These are proposed engineering thresholds and must be justified against the minimum effect size in the study; inspect the full output. A nonzero exit means installed resolution did not pass. The 1 s reference is itself a numerical approximation. The committed `multirate_convergence.json` is only a four-day, one-draw pilot: it fails the installed 30 s setting and provisionally selects 15 s. It is not enough to certify 15 s. Re-run with explicit training-only scenario IDs spanning months, years, and clear/partly-cloudy/overcast conditions before production. If a different resolution is warranted, use a clean worktree at the audited base commit `e0392b65540d6e500bf4dace2239e8913e3c52a3`, not the already-installed `SB3-multirate-v1` branch. Copy the V1 and V1.1 patch folders into that worktree, restore the ORIGINAL pre-V1 local-only `SAC_workspace/src/evaluation/evaluation.py` from backup, then run the V1 installer with `--integration-step 15` for both dry-run and apply, followed by the V1.1 patch. Do not copy a post-V1 evaluator blindly. Never edit installed hashes or continue a run with changed quadrature.

Example (run from the existing repository after extracting both patch folders):

```bash
BASE=e0392b65540d6e500bf4dace2239e8913e3c52a3
git worktree add ../mbpo_custom_h15 -b SB3-multirate-v1-h15 "$BASE"
cp -a geometry10_multirate_v1 ../mbpo_custom_h15/
cp -a geometry10_multirate_v1_1 ../mbpo_custom_h15/
# Restore the ORIGINAL pre-V1 local evaluator from your backup; do not copy the patched postimage.
mkdir -p ../mbpo_custom_h15/SAC_workspace/src/evaluation
cp /path/to/original/evaluation.py ../mbpo_custom_h15/SAC_workspace/src/evaluation/evaluation.py
cd ../mbpo_custom_h15
P=geometry10_multirate_v1
python "$P/install.py" --root . --integration-step 15 --dry-run
python "$P/install.py" --root . --integration-step 15 --apply
python geometry10_multirate_v1_1/apply.py --root . --check
python geometry10_multirate_v1_1/apply.py --root . --apply
```

If the original local evaluator is unavailable, stop and recover it before using this route.

## Managed integration pilot

Use a new experiment name whenever source identity or integration resolution changes. A completed run is immutable. `--dry-run` only plans/skips work; it does not execute the physical preflight or training. Run the physical verifier explicitly. The manager runs its own physical audit during a real run. Do not use `--skip-verification` to hide failures.

```bash
NAME=geometry10_multirate_30s_45ep_v1
python -m PV_experiments.train --name "$NAME" --seeds 0 --epochs 45 --device cpu --model-epochs 5 --model-max-train-samples 5000 --uncertainty-spec "$SPEC" --dry-run
python -m PV_experiments.train --name "$NAME" --seeds 0 --epochs 45 --device cpu --model-epochs 5 --model-max-train-samples 5000 --uncertainty-spec "$SPEC"
python "$P/verify_managed.py" --name "$NAME" --seeds 0 --epochs 45
python -m PV_experiments.status --name "$NAME"
python -m PV_experiments.evaluate --name "$NAME" --mode smoke --draws 2
python -m PV_experiments.evaluate --name "$NAME" --mode model
python -m PV_experiments.evaluate --name "$NAME" --mode validation --draws 2
# One-seed pilot: collection uses --trajectory-tag (not --tag).
# Do not call --kind all with one seed: it includes paired learning/sample-complexity analysis.
python -m PV_experiments.represent --name "$NAME" --kind collect --stage validation --scope representative --trajectory-tag multirate --tag pilot
python -m PV_experiments.represent --name "$NAME" --kind trajectories --stage validation --scope representative --trajectory-tag multirate --tag pilot
python -m PV_experiments.represent --name "$NAME" --kind training --stage validation --tag pilot
python -m PV_experiments.represent --name "$NAME" --kind evaluation --stage validation --tag pilot
python -m PV_experiments.represent --name "$NAME" --kind model --stage validation --tag pilot
# After a matched multi-seed run (at least two paired seeds), the complete suite is valid:
python -m PV_experiments.represent --name "$NAME" --kind all --stage validation --with-trajectories --scope representative --trajectory-tag multirate --tag final
```

Expected per algorithm: 8,775 real interactions and 1,550 gradient updates. Four eligible model fit boundaries (episodes 42–45), subject to scenario and model gates. If no synthetic optimizer samples are drawn, the pilot did not exercise the model branch fully. Do not disable the model-quality gate. Inspect fit/selection skill, label/support acceptance and counterfactual error; increase pilot budget only as necessary. For behavioral comparison use a fresh matched 100–200 episode multi-seed run after software gates. Compare SAC and MBPO under identical corrected physics, report real interactions, operating days, actual synthetic batch exposure, wall-clock and paired net energy. Do not interpret 45 episodes as evidence of stable or unstable final learning.

## Verification status / limitations

See `VERIFICATION.txt` and `TECHNICAL_SPEC.md`. The local offline test suite passed and the package compiles. The public source pins and principal transformation anchors were checked through the GitHub connector, but a full local checkout is unavailable here (DNS access failed), and the actual local SAC evaluator is absent remotely. PVLib, Gymnasium, Gym and SB3 are unavailable in this execution environment. Therefore the transformed complete files, local dry-run/application, actual PVLib vector parity, real NSRDB convergence, native training/checkpoint continuation, actual ensemble quality and end-to-end report generation are not yet executed here. This is a source-anchored implementation candidate with executable local acceptance gates, not a certified production release. The patch changes physical reward semantics intentionally; performance improvement is not guaranteed.
