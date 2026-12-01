# Geometry10 smoke diagnostics: minimal postprocessing correction

Reviewed source revision: 39d1c72ddd21a1b29d8f101808b9ad03b5bc4d33 (SB3-multirate-v1).

The attached smoke report has exactly equal SAC/MBPO daily energy and motion across its 12 paired records. The default 5-episode smoke budget is 975 transitions, less than the frozen 8,000-step warm-up. No optimizer updates or ensemble fitting can occur under these defaults. Confirm actual counts in episodes.csv; the submitted archive contains representation CSVs, not training histories/checkpoints/raw NPZ paths.

## Apply

From the repository root with pv-experiment activated:

```bash
PATCH=/absolute/path/to/smoke_motion_diagnostics.patch
git apply --check "$PATCH" && git apply "$PATCH"
python -m pytest -q MBPO_workspace/tests/test_smoke_motion_diagnostics.py
python -m pytest -q -ra SAC_workspace/tests SB3_workspace/tests MBPO_workspace/tests geometry10_tests/test_scientific_representation.py
```

This patch touches only two PV_experiments representation renderers, a new diagnostic helper, and a numerical test module. It does not change any policy, action or observation definition, physics, optimizer, ensemble, data split, uncertainty specification, or gate. No new dependencies. It is not tied to HEAD, but exact context guards must match. If `git apply --check` fails, do not force it; inspect local changes. To reverse only this patch after checking local modifications: `git apply --reverse --check "$PATCH" && git apply --reverse "$PATCH"`.

## Regenerate an existing completed experiment without replay or retraining

Use the existing experiment name and its actual collection tag and scope. The attached artifact is representative scope with tag v1; confirm your actual raw collection folder.

```bash
EXP=your_existing_smoke_name
python -m PV_experiments.represent --name "$EXP" --kind trajectories --stage validation --scope representative --trajectory-tag v1 --tag motion_v2
python -m PV_experiments.represent --name "$EXP" --kind training --stage validation --tag motion_v2
```

Direct rendering is intentional: changing trajectories.py changes the collector source hash even though collection logic is untouched. Re-running collection with an old tag may be rejected by the frozen collection-plan check. Existing verified completed NPZ collections are accepted by the current direct renderer when all source identities, clocks and energy checks match. If the raw collection is missing, collect using a fresh trajectory tag and render using that tag; do not modify old manifests or bypass provenance checks.

## What the outputs mean

- R01/R11: continuous mechanical azimuth, lifted from signed executed travel and canonical substep reconstruction. A 350 -> 10 wrapped display is +20 physical degrees when the recorded travel is +20. Both signs of 180 remain distinct. All winding is retained; no smoothing or clipping. Identical raw SAC/MBPO trajectories get one explicitly labeled curve. Wrapped occupancy and circular statistics are preserved.
- optimizer_status.json: actual recorded optimizer updates, with warm-up-only status when zero. T01 explicitly labels unavailable pre-update losses and the initial entropy coefficient; T02 labels the undefined synthetic minibatch fraction before optimization.
- T03, model_fit_history.csv, model_fit_diagnostics_status.json: per-episode requests versus completed fits versus gate passes; distinguish deferred requests from completed rejected fits. Show independent-day counts and measured interval-power/reward skill only when available. Gate pass does not imply actual synthetic replay use. T02 still measures actual minibatch exposure.

## Next experiment

Use your existing runner V2. A 60-episode single-seed check exercises native SAC updates but is not expected to guarantee ensemble readiness:

```bash
R=./pv_experiment_runner_v2/run_pv_experiment.sh
bash "$R" --name smoke_optimizer_g10_v1 --profile smoke --epochs 60 --seeds 0 --hypothetical --evaluation full --draws 3
```

For meaningful paired development, use the standard pilot:

```bash
Q=./pv_experiment_runner_v2/quick_pv.sh
bash "$Q" pilot pilot_g10_motion_v1
```

The report-only patch does not change frozen training identity. An already-running matching pilot need not be restarted. Do not infer trained policy behavior from a warm-up-only deterministic evaluation.

## Verification boundary

Three numerical tests passed in an isolated anchor fixture; forward application and reverse-check passed on that fixture. Source contexts were reviewed via GitHub. Full native execution and real trajectory regeneration require your local checkout, dependencies, and stored raw NPZ data. No claim is made that the untrained policy is improved by the plotting correction.
