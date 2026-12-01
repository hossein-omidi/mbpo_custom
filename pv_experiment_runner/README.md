# Geometry10 CPU experiment runner

Reviewed branch: `SB3-multirate-v1`, commit `39d1c72ddd21a1b29d8f101808b9ad03b5bc4d33`.

## Install once

Extract this folder into the repository root (or put `run_pv_experiment.sh` and `postprocessing_schema3.patch` there). Run from the repository root in the existing CPU environment. Do not edit the source while a training/evaluation process is running. The patch changes only a postprocessing loader and adds three regression tests; it does not change the training runtime identity in the inspected revision. No dependency changes.

```bash
conda activate pv-experiment
cd ~/projects/PVLIB_Paper/mbpo_custom

# If extracted as pv_experiment_runner/:
RUNNER=./pv_experiment_runner/run_pv_experiment.sh
PATCH=./pv_experiment_runner/postprocessing_schema3.patch

# Apply once. If already applied, reverse --check should succeed instead.
git apply --check "$PATCH" && git apply "$PATCH"
python -m pytest -q MBPO_workspace/tests/test_postprocessing_schema3.py
bash "$RUNNER" --phase check --scientific-tests
```

The `--scientific-tests` option includes `geometry10_tests/test_scientific_representation.py` in addition to the three active workspace suites. It does not collect every historical patch/test directory. If `git apply --check` fails, inspect the current file, or run `git apply --reverse --check "$PATCH"` to verify whether it is already applied; do not force the patch. The source change is `run_schema != 2` to `run_schema != 3`, preserving the existing seal validation. The new tests prove schema-3 dispatch reaches the original verifier, unsealed schema-3 runs still fail, and legacy schema-2 runs remain rejected.

To remove only this patch after checking it is unchanged:

```bash
git apply --reverse --check "$PATCH" && git apply --reverse "$PATCH"
```

## Choose a workflow

`--dry-run` prints shell-escaped commands only; it creates no experiment outputs and does not execute native modules. Actual commands enforce the repository's CPU/runtime, dataset, uncertainty, source, checkpoint, and artifact validation. `--help` describes all options.

### 1. Smoke (5 episodes; one seed; two validation days)

```bash
bash "$RUNNER" --name smoke_g10_v1 --profile smoke --hypothetical --dry-run
bash "$RUNNER" --name smoke_g10_v1 --profile smoke --hypothetical
```

This checks both algorithms and the evaluation interface. Five episodes are only 975 real steps per algorithm, below the 8,000-step exploration phase; losses, model skill, and sample-complexity figures are not claimed. Default smoke output includes training plots and the explicit fitted/unfitted model status. Full partition, catalogue, and rich trajectory figures are omitted for efficiency. If desired, generate eligible full-validation figures for the completed smoke experiment:

```bash
bash "$RUNNER" --name smoke_g10_v1 --profile smoke --phase post \
    --evaluation full --draws 3 --tag smoke_full_v1 --trajectory-tag smoke_full_v1
```

Single-seed figures omit seed SD; learning/legacy cross-seed reports are not requested.

### 2. Pilot (200 episodes; two paired seeds)

```bash
PILOT=pilot_g10_v3
bash "$RUNNER" --name "$PILOT" --profile pilot --hypothetical \
    --pause-after 150 --phase train
bash "$RUNNER" --name "$PILOT" --phase status
bash "$RUNNER" --name "$PILOT" --profile pilot --resume --phase all \
    --draws 10 --scope representative --tag v1 --trajectory-tag v1
bash "$RUNNER" --name "$PILOT" --phase readiness
```

Replace `--hypothetical` with `--uncertainty-spec path/to/spec.json` if you choose another uncertainty assumption. The hypothetical specification is not a calibrated measurement-error model. A pause is a deliberate checkpoint-recovery exercise, not a shortened experiment. Do not repeat `--pause-after` when resuming to the full budget. Readiness requires a completed, recovered, paired pilot, model validation realization 0, and nonzero accepted and actually sampled synthetic experience for each MBPO seed. It is not a proof of policy superiority.

### 3. Long production (2,000 episodes; five paired seeds)

```bash
PROD=paper_g10_v3
bash "$RUNNER" --name "$PROD" --profile long --pilot "$PILOT" \
    --phase train --dry-run
bash "$RUNNER" --name "$PROD" --profile long --pilot "$PILOT" --phase train
# Resume after interruption (same name and accepted pilot):
bash "$RUNNER" --name "$PROD" --profile long --pilot "$PILOT" \
    --phase train --resume
# Once training is complete:
bash "$RUNNER" --name "$PROD" --profile long --phase post \
    --draws 100 --scope representative --tag v1 --trajectory-tag v1
```

The long profile uses `PV_experiments.readiness` and inherits the accepted pilot's uncertainty and reference model configuration. It requires the same source, data and dependency identity. The readiness module does not expose a production pause flag; use the standard managed checkpoint recovery. Long profile training/resume requires the pilot name. For exploratory budgets, use the explicit custom profile.

### 4. Custom settings

```bash
bash "$RUNNER" --name custom_g10_v1 --profile custom --phase train \
    --seeds 0:2 --epochs 300 --hypothetical \
    --model-epochs 5 --model-max-train-samples 5000
```

Model overrides are for exploratory comparisons; the readiness production launcher intentionally rejects pilots with such overrides. The underlying managed CLI supports only these model overrides, seeds, epochs and uncertainty selection. To change network widths, reward scaling, gamma, action mapping, physics, etc., edit the actual reference/configuration code, run tests, and choose a new experiment name. Do not invent flags or reuse a checkpoint under a changed training fingerprint.

### 5. Final held-out test (after validation and methodological decisions are frozen)

```bash
bash "$RUNNER" --name "$PROD" --phase post --stage test --confirm-test \
    --draws 100 --scope full --tag final_v1 --trajectory-tag final_v1
```

Test mode first verifies/runs the two-day smoke evaluation, then the full test evaluation, Monte Carlo report, physical figures, rich trajectories, and advanced calendar heatmaps. Training/learning/ensemble figures are validation diagnostics, not test results; the default test workflow does not regenerate them. Model evaluation always uses policy-validation days. `--model` explicitly includes that validation diagnostic even in test mode. Never tune against final test outcomes. If you request an explicit learning figure in a test invocation, the runner writes it in the validation namespace.

## Selective operations and safe reuse

```bash
# Full validation evaluation, without plotting:
bash "$RUNNER" --name "$PILOT" --phase eval --draws 10
# Model only (smoke check also retained):
bash "$RUNNER" --name "$PILOT" --phase eval --evaluation smoke --model --realization-id 0
# Replot already evaluated results; reuse raw collection and publish new figures:
bash "$RUNNER" --name "$PILOT" --phase figures --tag v2 \
    --trajectory-tag v1 --scope representative --reports none
# Only rich trajectory plots (reuse a compatible collection or collect missing days):
bash "$RUNNER" --name "$PILOT" --phase figures --figures trajectories \
    --reports none --advanced none --scope full --trajectory-tag full_v1 --tag full_v1
# Only advanced learning and calendar reports:
bash "$RUNNER" --name "$PILOT" --phase figures --figures none \
    --reports none --advanced all --tag v3
# Catalogue only, no completed training required:
bash "$RUNNER" --phase dataset --tag weather_catalog_v2
# Selected seeds with tagged representation, no fixed-path legacy reports:
bash "$RUNNER" --name "$PILOT" --phase figures --seeds 0 \
    --figures evaluation,model --reports none --advanced calendar --tag seed0_v1
```

- `--phase figures` does not generate MC/model evaluations; the native renderer checks existing input seals and fails if anything is missing or stale. Rich trajectory collection may still perform physical replay when requested and not already collected.
- `--figures all` selects every scientifically eligible representation. Full validation with enough seeds/checkpoints and model diagnostics uses `represent --kind all` and `--with-trajectories` after collection. Other cases use individual eligible kinds. `--figures none` does not disable independent `--reports` or `--advanced` options.
- `--reports auto` requests fixed-path legacy reports only for the full frozen seed set and enough seeds/checkpoints; `--advanced auto` chooses eligible learning/calendar suites. Use `--reports none --advanced none` to avoid overlapping reports or speed up exploratory plots.
- Existing evaluation draw counts are immutable for each experiment/mode/seed. If a count is omitted, the runner reuses any existing consistent count across selected seeds; explicitly conflicting counts are rejected. Decide on final draw counts before evaluating. Changing `--tag` does not change evaluation draws.
- Figure tags are immutable. Replot with a fresh `--tag`; `--trajectory-tag` can remain unchanged to reuse a compatible collection. Changing scope, seed set, evaluation identity, or collector source may require a new trajectory tag. The old report paths (`reports/sample_complexity`, `reports/monte_carlo_*`) are untagged and reject incompatible source/seed sets; use tagged representations with `--reports none` instead of overwriting.
- No automatic deletion or repair of incomplete outputs. Native managers reject incomplete/corrupt caches. Inspect the error and retain scientific evidence; use a new name/tag or repair the precise interrupted transaction according to the original manager contract.

## After modifying the repository

1. Stop/finish running processes. Review `git status --short` and `git diff`.
2. Activate `pv-experiment`; run `bash "$RUNNER" --phase check --scientific-tests`.
3. If physics, weather data, uncertainty, or relevant dependencies changed, regenerate the physical convergence certificate with the intended spec before launching training:

```bash
SPEC=PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json
python geometry10_multirate_v1/verify_convergence.py \
    --uncertainty-spec "$SPEC" --draw-ids 0,1 --out multirate_convergence.json
```

The existing managed train entry point performs or verifies its own exact physical preflight. No skip option is used by this runner. Be aware that the convergence certificate is a shared root file checked against frozen run provenance; preserve old certificates and avoid overwriting while another experiment depends on them. If maintaining incompatible source/data/certificates simultaneously, use separate Git worktrees/checkouts with their corresponding outputs and verified certificate.

4. Any change to training sources, dependencies or data that changes the native frozen identity requires a **new experiment name** and, for production, a new accepted pilot. A reporting-only change can often reuse training and evaluation inputs, subject to native provenance; use a new figure tag. An evaluation-source change may invalidate an existing evaluation seal. Do not bypass these checks.
5. Run a small smoke or paired pilot, review validation metrics, then decide on production/test.

## Statistical audit and figure definitions

Reviewed the current `PV_experiments/evaluate.py`, `report.py`, `represent.py`, `scientific_checks.py`, `advanced_report.py`, `advanced_learning.py`, `calendar_heatmaps.py`, `representation/{statistics,offline,training,trajectories,dataset,common}.py`, and the active `MBPO_workspace` evaluator/model validator/sample-complexity modules.

- Raw physical daily records are paired by historical scenario, weather realization and controller; weather fingerprints, UTC grid, pose and energy identities are verified. Final validation draw zero is independently compared with periodic physical evaluation. Evaluation uses the actual physical simulator, not synthetic model outputs.
- Mean net energy uses equal weight for selected historical days and weather draws within a seed, and equal seed weighting. It is not annual energy or a population-weighted climate estimate.
- Across-training-seed SD uses `ddof=1` on seed means. For one seed, SD is undefined (blank/omitted, not zero). The total empirical seed/day/weather mixture SD uses `ddof=0`. Weather-conditional SD uses `ddof=1`. Pooled variance reconstructs within-day population variance using `(M-1)/M` times the conditional sample variance, then adds between-day/seed mean spread. This does not treat the crossed design as independent random effects.
- Pairwise gains are formed before averaging/variance calculation. Cumulative gross/net/actuator paths are integrated per trajectory before aggregation, preserving temporal covariance. A pointwise power SD is never summed to obtain cumulative energy SD. Azimuth uses circular mean and resultant length, not an ordinary linear angle SD.
- Mean interval power is in W; multiply by `300/3,600,000` for interval gross kWh. Net = gross minus actuator kWh. Command plots use decision times; response plots use post-action boundary timestamps. The 15-second node trajectory is an analytic reconstruction on the actual actuator path. The ideal POA/DC oracle is a gross-only upper reference, not a feasible net controller.
- Learning uses frozen validation days, draw zero, matched real interaction budgets and update counts. The target is a fixed fraction between fixed and astronomical net energy; target confirmation is the last checkpoint of the sustained sequence. Failed attainment is censored at the measured budget, not extrapolated. Advanced reports include conditional sample savings, all-seed restricted budget, AUC and logged compute costs. Bootstrap intervals are sensitivity summaries, not universally calibrated CIs with only two seeds.
- Model validation checks predictive errors/coverage and counterfactual action differences; unfitted models are explicitly labeled, not assigned zero error. The current model-readiness gate checks observed accepted/consumed synthetic replay and valid external reports, not a guaranteed threshold on control ranking or policy superiority.
- Rich `R07_diffuse_regime_gain` conditions on the perturbed day/draw diffuse-fraction regime using response-grid sums and MBPO minus SAC only. This is a descriptive radiation-regime diagnostic, not a fixed historical cloud classification or a direct cloudy-day RL-versus-astronomical result. Use full scope for partition-wide regime analysis; a future historical-regime comparison should join original `historical_day_weather.csv` and paired daily energies, include both learned-versus-astronomical contrasts, and report independent-day counts. No thresholds/extra baselines were silently introduced in this runner.

### Figure families

| Source | Outputs |
|---|---|
| `represent --kind dataset` | Dataset coverage, irradiance, weather profiles and diffuse/clear-sky ratio |
| `represent --kind training` | Returns, actor/critic losses, entropy, synthetic generation and consumption |
| `represent --kind learning` | Paired learning curves, target attainment, AUC and compute cost |
| `represent --kind evaluation` | Gross/net/movement, month/season/year comparisons, paired gains and distributions, power mean/SD |
| `represent --kind model` | Model status, skill vs persistence, counterfactual errors |
| `represent --kind collect` | Validated compressed raw trajectory files, weather and oracle data, audit and manifests |
| `represent --kind trajectories` | Individual trajectories, commands, cumulative energy, paired response, oracle gap, occupancy, diffuse regime, travel, power heatmap, substep movement |
| `advanced_report --kind learning` | Censor-aware learning efficiency, sample saving, AUC, computation |
| `advanced_report --kind calendar` | Calendar heatmaps for mean gross/net/effort and paired gain; absent dates stay absent |
| `report` | Legacy managed cross-seed summaries and learning reports |

Main outputs are under `outputs/paper_experiments/<name>/`: `runs/`, `evaluations/`, `reports/`, `representation/<stage>/`, and `representation_trajectories/<stage>/`. Figure sets contain PDFs, PNGs, CSV tables, and manifests. The advanced reports have their own tagged output directories. Full rich collection replays all selected seed/day/draw/controller combinations; representative collection only selects an outcome-blind day per available season. For example, 5 seeds, 24 test days, 100 draws and 4 controllers require 9,360,000 control transitions for full MC evaluation and approximately that many again for full rich replay, before oracle computation. Prefer representative scope unless full scope is required by the estimand.

## Verification limits

The Bash script was checked with `bash -n` and `test_runner.py` (14 fixture-based orchestration checks, including a simulated child-process failure). The Git patch passed check/apply/reverse-check against an isolated fixture containing the exact inspected source context, and the added regression test compiles. These are command-routing and compatibility checks, not scientific execution. The complete checkout/NSRDB data and SB3/Gymnasium/PVLib dependencies are not available in the artifact-generation environment; run the supplied local tests and actual pilot/evaluation before interpreting figures. No GitHub source was changed remotely.
