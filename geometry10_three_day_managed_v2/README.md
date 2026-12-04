# Geometry10 configurable managed cohort diagnostic — V2

V2 generalizes V1 without introducing another learner, simulator, scheduler, runner, dependency or runtime module. It retains the existing `THREE_DAY_DIAGNOSTIC` name, `three_day_*` experiment-name prefix and output paths for compatibility. "Three day" is now a historical name, not a limit.

## Install or upgrade once

Upload/extract the archive in `$HOME`, outside the repository. Stop active experiments before editing source/configuration. Save important local changes and the original physical certificate; use a separate Git branch for diagnostics.

```bash
cd ~/mbpo_custom
conda activate pv-experiment
git status --short
P=$HOME/geometry10_three_day_managed_v2
python "$P/apply.py" --root . --check
python "$P/apply.py" --root . --apply --verify
```

The installer detects the existing V1 configuration automatically. On V1 it changes only `SAC_workspace/src/config/config.py`, `SAC_workspace/src/training/experiment_protocol.py`, and `PV_experiments/three_day_eval.py`. The active reference configuration, trainer, original runner and native environment adapter are untouched. It checks the exact V1 helper blocks, exact V1 evaluator hash, expected routing anchors and original single-day source hash. A repeated upgrade or unexpected local edits to those blocks fail closed. For fresh installation it uses the original V1 exact reviewed source-blob guards and installs the generalized helpers directly. It appends the default configuration only on fresh installation. `--check` does not write. The installer preserves persistent backups and rolls back its writes if `--verify` fails. Do not force a rejected install.

## Edit one existing configuration

After installation, edit only the literal at the bottom of `examples/config/pv_tracking/conf_geometry10.py`. Do not edit the package's example snippet expecting runtime changes. No need to reapply the installer when changing dates.

Single-day example:

```python
THREE_DAY_DIAGNOSTIC = {
    'train_days': ['2023-04-02'],
    'eval_days': ['2021-03-02'],
    'settings': 'reference',
    'fixed_draw': 0,
    'fixed_initial_orientation': True,
}
```

Three-day example (V1 default):

```python
THREE_DAY_DIAGNOSTIC = {
    'train_days': ['2023-04-02', '2020-02-14', '2020-09-03'],
    'eval_days': ['2021-03-02', '2020-12-16', '2020-08-15'],
    'settings': 'reference',
    'fixed_draw': 0,
    'fixed_initial_orientation': True,
}
```

Lists can have different lengths and can include multiple days of the same weather type. Both must be nonempty and contain unique ISO dates. Training dates must belong to the original TRAIN partition; evaluation dates to the original VALIDATION partition. Neither may include the reserved final test dates. The original catalogue has 2,520 eligible training days and 12 validation days; actual membership is checked on your local catalogue. The evaluator automatically evaluates the training dates too, so do not duplicate training dates in `eval_days`. No positional weather labels are assumed: descriptive low/intermediate/high diffuse-fraction bins are computed on draw 0 (thresholds .35 and .70); DNI ramp is reported separately. These bins are not formal cloud classifications. Figures are keyed by role/date, and large panel sets paginate at 12 panels.

`settings='reference'` reproduces the successful 64x64, 50k-replay single-day settings: 8,000 warm-up transitions, two updates per real interaction, lr=.0003, batch size 256, gamma=1, tau=.005, reward scale 100, alpha initial 1, target entropy -2. `settings='current'` uses configured production hyperparameters. `fixed_draw=0` fixes the perturbed training weather realization; `None` uses original random weather realizations. `fixed_initial_orientation=True` fixes the training pose; `False` randomizes it. Evaluation pose remains fixed. Native periodic evaluation remains every 50 episodes on the full original validation partition, draw 0. Final diagnostic evaluation uses the explicitly selected training and validation dates and all requested MC draws.

The protocol retains the original full training partition and masks probabilities: selected training dates have probability `1/N`; other eligible dates zero. The original IID `Generator.choice` operation, seed, native SB3 learner, shared actor/critics/replay, and checkpoint/resume transactions are unchanged. For one date, every episode visits that date. For N>1, `300*N` total episodes give an expected 300 visits per date, not guaranteed exact counts. Full physical certification still uses the original catalogue. MBPO is intentionally unavailable for these diagnostics, regardless of cohort size; the ensemble gate is untouched. No paired production report or readiness promotion is generated.

## Before each new configuration run

Check selected days and the effective schedule (read-only):

```bash
python - <<'PY'
from SAC_workspace.src.config.config import load_config
from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol
cfg=load_config()
p=build_scenario_protocol(cfg.manifest,cfg.protocol)
print(p['three_day_diagnostic'])
print([(s,w) for s,w in zip(p['train_ids'],p['train_probabilities']) if w>0])
print(cfg.algo)
PY
```

Any edit to the fingerprinted configuration (including just dates) changes runtime identity. Use a fresh experiment name and regenerate the applicable physical convergence certificate. Do not bypass physical preflight. Preserve the old exact certificate if you intend to resume an old run.

```bash
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PV_PARALLEL_JOBS=1 PV_THREADS_PER_JOB=1
SPEC=PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json
# Back up certificate to a unique file, if it exists.
if [ -f multirate_convergence.json ]; then
  cp -p multirate_convergence.json "$P/multirate_convergence.$(date -u +%Y%m%dT%H%M%S%N).json"
fi
python geometry10_multirate_v1/verify_convergence.py \
  --uncertainty-spec "$SPEC" --draw-ids 0,1 --out multirate_convergence.json
```

Stop if convergence verification fails. The managed runner conducts its own experiment-specific physical preflight. If it fails, inspect the experiment's `logs/physical_preflight.log`.

## Same original runner for every cohort size

```bash
R=./pv_experiment_runner_v2/run_pv_experiment.sh
bash "$R" --name three_day_single_clear_v2 --profile custom \
  --epochs 300 --seeds 0 --hypothetical --evaluation full --draws 10
```

For three training dates, use a fresh name and `--epochs 900`; for six use `--epochs 1800` if targeting approximately 300 visits per date. `--dry-run` prints routing; `--phase train` trains only; `--phase eval` evaluates a completed run (omit `--epochs` and `--hypothetical`); `--phase status` inspects progress. `--resume` requires the same exact config, certificate and name and a valid committed checkpoint. `--figures none` skips plotting. Do not change draw count or figure selection when reusing an existing sealed evaluation. Use `THREE_DAY_DIAGNOSTIC = None` to disable diagnostics; for resuming a pre-patch production run restore exact original sources/config/certificate too.

## Outputs

Same existing native run layout: `outputs/paper_experiments/<name>/runs/sac_seed0/`. Final evaluation: `outputs/paper_experiments/<name>/evaluations/three_day/seed0/`. CSVs and manifests retain V1 names, including `training_visits.csv`, `selected_days_weather.csv`, `final_by_draw.csv`, `summary_by_day.csv`, `nested_summary.json`, `trajectories_draw0.csv`, `critic_grid.csv` (when daylight critic states exist). Figure names include date and role, e.g. `train_2023-04-02_draw0.png`. The evaluator audits every completed episode against the native sampler, fixed draw if configured, and transition/update counters. One training seed and a small set of development validation days do not establish population-level performance.

## Verification

During packaging: compiled updated Python; passed isolated literal validation, probability masks, partition leakage and provenance tests for 1/1, 1/3, 3/1, 3/3, 6/2 and 24/12 train/validation sizes. Tested upgrade planning against exact V1 payload blocks and evaluator with a fixture, preserving the active literal and rejecting repeated upgrade. Rendered synthetic figures for 1/1, 3/3, 6/2, 13/1, including repeated weather categories and pagination. The installer runs the existing native regression tests plus expanded cohort tests when `--verify` is used. Full actual repository installation, real SB3 training, physical convergence and prepared NSRDB evaluation have not been executed in this packaging environment. Run `--check` and `--apply --verify` on the server before training. No training was executed or remote source modified here.
