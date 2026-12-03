# Geometry10: single-day SAC diagnostic and probabilistic MBPO acceptance v1

Reviewed source revision: `f1fa186611c21c24d514fb41c61fa9b4b122596f` on `SB3-multirate-v1`. Requires the bounded absolute action semantics `geometry10_bounded_absolute_tilt_0_90_azimuth_45_315_v1`. The guarded installer does not require the exact HEAD; it requires matching source anchors and refuses to overwrite new files.

## Install

From the repository root in `pv-experiment`, with no training jobs using this checkout:

```bash
P=geometry10_diagnostic_gate_v1/apply.py
python "$P" --root . --check --write-patch geometry10_diagnostic_gate_v1.patch
python "$P" --root . --apply --verify
```

The second command installs and runs the active SAC, SB3, MBPO and focused scientific representation suites. On a failure it restores the exact original bytes and removes only newly created source files. Do not also apply the generated Git diff. Use a fresh branch/worktree if preserving old experiment reproducibility. The installer does not delete checkpoints, data, certificates or outputs. No dependency changes.

The physical model/configuration, simulation clock, action/observation contracts and uncertainty specification are unchanged; an existing matching physical convergence certificate remains valid. The training source fingerprint changes: **new managed experiment names are mandatory**. Do not resume old SAC or MBPO runs or re-audit old accepted-fit histories under the new gate. Preserve the old branch for old-run evaluation.

## A. Single-day diagnostic (SAC only)

```bash
SPEC=PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json
python -m PV_experiments.single_day --name clear_sac_v1 --regime clear --epochs 300 --seed 0 --uncertainty-spec "$SPEC"
python -m PV_experiments.single_day --name overcast_sac_v1 --regime overcast --epochs 300 --seed 0 --uncertainty-spec "$SPEC"
python -m PV_experiments.single_day --name variable_sac_v1 --regime variable --epochs 300 --seed 0 --uncertainty-spec "$SPEC"
```

Each selects a training-only day from a deterministic candidate sample (default four per calendar month), ranks clear/overcast candidates by daily integrated diffuse fraction, and selects the variable candidate by mean absolute daylight DNI ramp among mixed diffuse fractions 0.2–0.8. These are selection heuristics, not exhaustive catalogue extrema or ground-truth cloud labels. All inspected candidates and their measures are saved. To compare settings without changing days, use the exact `scenario_id` recorded in the first diagnostic's metadata with `--day YYYY-MM-DD`. Held-out validation/test days are refused.

The reference configuration is unchanged by default, including 8,000 warm-up steps, 2 updates per transition, and 195 transitions/episode. 300 episodes gives 58,500 training transitions and 101,000 updates. The optimizer is the existing `SB3_workspace.policy.NativePolicy`, using native SAC, ordinary replay, and the existing physical simulator/Gymnasium adapter. Train on one frozen historical day and weather draw 0; evaluate deterministically on that exact draw and initial pose. There is no model-based learning in this diagnostic. The same-day evaluation intentionally overlaps training and is not evidence of generalization or sample-complexity superiority. Extra draws (default IDs 1–3) are evaluated only after training, and are not independent historical days.

Physical preflight is executed by default using the existing verifier and convergence report. To reuse an already successful audit for the identical sources, dataset, convergence report and exact spec JSON, add `--preflight multirate_physical_audit.json` (or a managed experiment's `preflight/environment_audit.json`). Mismatching audits fail closed. Existing named diagnostic directories are never overwritten; choose a fresh name after an interruption. This diagnostic intentionally has no resume or managed experiment promotion path.

Optional settings:
- `--day YYYY-MM-DD` instead of `--regime`
- `--epochs 600`, `--eval-every 25`, `--extra-draws 3`, `--seed 1`, `--threads 1`
- `--reward-scale 300`, `--target-entropy -3`, `--alpha-init 0.1`: controlled single-factor alternatives, not validated optima. Changing reward scale changes SAC's numerical/entropy trade-off but not the physical energy objective or baseline evaluation. Do not change several factors at once.

Output `outputs/single_day_diagnostics/<name>/` contains `diagnostic_metadata.json`, `day_candidates.csv` (when automatically selecting), `episodes.csv`, `learning.csv`, `final_by_draw.csv`, `trajectories_draw0.csv`, `critic_grid.csv`, `training.png`, `learning.png`, `trajectories.png`, `critic_surfaces.png` (where daylight exists), native SAC ZIP, uncertainty specification and the audit if generated. Fixed mounting and astronomical tracker use the same physical simulator. An additional horizontal target reference moves from the common initial pose to tilt zero, then holds (its motor consumption is counted). The added reference is evaluation-only, not an actor heuristic. The `episodes.csv` exploratory returns are native Monitor rounded physical returns. The checkpoint comparison is in physical kWh. Critic surfaces are native twin-critic minimum values, representing scaled entropy-regularized cumulative return; they do not prove physical action optimality. No continuation rollouts are supplied in this patch.

Interpretation: failure on clear and overcast single days suggests an optimization/action-value/reward-scale problem; success on those but failure on diverse days suggests cross-regime approximation/generalization difficulties. Repeat promising tests across seeds before conclusions. The default 300 episodes are a diagnostic budget, not proof of convergence.

## B. Corrected MBPO acceptance

The existing model architecture, real replay, synthetic one-step rollouts, adaptive replay budget, optimizer, day roles, physical support tests, minimum coverage thresholds, and selection skill requirements are retained. The change concerns the independent-day forecasting gate. All 16 iid forecast draws are scored at each acceptance row (previously four). For interval-power predictions converted into kWh, deterministic persistence is the observed current endpoint power converted to interval energy. The exact action-specific actuator cost cancels from forecast errors when the same action is evaluated.

Forecast-mean RMSE compares the Monte Carlo mean with the actual interval energy. Fair CRPS estimates the raw marginal predictive distribution's score:

`CRPS_fair = mean_m |x_m-y| - sum_{m!=j}|x_m-x_j| / (2 M(M-1))`.

A point persistence forecast has CRPS equal to its absolute error. All rows and all finite raw interval predictions are scored, including physically rejected draws. Nonfinite raw interval forecasts fail closed. Rows are averaged within historical day and days are equally weighted. Paired day bootstrap yields one-sided lower skill bounds for both mean RMSE and fair CRPS. The gate requires both skills and lower bounds to be strictly positive, at least eight independent days in each role, complete accepted/scored day coverage, at least 16 draws and all existing support/selection criteria. This is intentionally a stability screen, not an independent final hypothesis test (days are reused over refits). The finite 16-draw mean is not the exact conditional mean. Fair CRPS corrects the finite-ensemble pair term for independent forecast draws.

The old sampled-transition RMSE and its bootstrap bound remain as legacy discrepancy diagnostics; they no longer determine whether a stochastic model is statistically useful. It is not a blanket relaxation: an inaccurate, underdispersed, overdispersed, unsupported, or nonfinite model can still fail. The new marginal score does not validate joint weather dependence, counterfactual action ranking near the optimum, or calibration of the distribution after physical rejection; these are remaining research issues. More acceptance draws add inference cost (not additional network fits).

The nine new numeric fields enter the standard `episodes.csv`, readiness audit and external model-validation training summary. `T04_probabilistic_gate` and `probabilistic_gate_history.csv` report the new metrics; T03 preserves legacy discrepancy. The production gate and readiness audit both call the same function. Historic runs without new fields are not relabeled as having new scores.

## C. Fresh paired managed pilot

After diagnostic tests, run a new paired pilot using the existing runner or native manager:

```bash
Q=./pv_experiment_runner_v2/quick_pv.sh
bash "$Q" pilot probabilistic_gate_pilot_v1
```

If the helper is not present in your checkout, use the native manager:

```bash
SPEC=PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json
PILOT=probabilistic_gate_pilot_v1
python -m PV_experiments.train --name "$PILOT" --seeds 0:1 --epochs 200 --device cpu --uncertainty-spec "$SPEC" --pause-after 150
python -m PV_experiments.train --name "$PILOT" --resume
python -m PV_experiments.evaluate --name "$PILOT" --mode smoke --draws 3
python -m PV_experiments.evaluate --name "$PILOT" --mode model --realization-id 0
python -m PV_experiments.evaluate --name "$PILOT" --mode validation --draws 10
python -m PV_experiments.represent --name "$PILOT" --kind all --stage validation --tag v1
python -m PV_experiments.readiness --pilot "$PILOT"
```

Do not use the test partition during development. A pilot verifies whether synthetic augmentation becomes active; it does not demonstrate long-term sample savings. Compare actual fit acceptance, CRPS, mean-RMSE skill, support, cumulative synthetic draw fraction, independent action-dependent regret, and paired energy at the same real interaction count. A pass cannot guarantee improvement. If model quality remains inadequate, test weather histories/physical structured models before increasing synthetic participation. For the next larger paired evaluation, consider extending pilot budget to 400 episodes under a fresh custom name, since the old acceptance collapse occurred after ~377 episodes. Keep the existing 200-episode pilot as a functionality check.

## Verification boundary

The affected source interfaces and exact replacement anchors were checked against the GitHub revision above. The new numerical and contract tests passed in an isolated harness (six tests); syntax of installer/payload was checked. This container lacks the complete native Gym/Gymnasium/SB3/PVLib/NSRDB environment, so actual end-to-end single-day training, full source migration and native regression suite have not been executed here. The installer is fail-fast and local `--verify` is required. No empirical improvement is claimed. This package deliberately leaves catalogue partition redesign, lagged/GRU ensembles, hybrid physics power models, and full continuation-value diagnostics to separate experiments.
