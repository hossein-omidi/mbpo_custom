# Geometry10 three-day managed SAC diagnostic v1

This opt-in experiment reuses the actual `pv_experiment_runner_v2/run_pv_experiment.sh`, `PV_experiments.train`, managed `SACTrainer`, `SB3_workspace.workflow.run_native_episode`, native SB3 SAC, replay, learning schedule, logs, checkpoint/resume transactions, periodic evaluator and physical preflight. There is no additional training loop or dependency. The sole new runtime module is a SAC-only final evaluator; if the reviewed single-day module is absent it is installed from the included exact original copy.

## Design

| Regime | Training date | Independent development validation date |
|---|---|---|
| Clear | 2023-04-02 | 2021-03-02 |
| Overcast | 2020-02-14 | 2020-12-16 |
| Variable/partial cloud | 2020-09-03 | 2020-08-15 |

Training dates match the successful single-day experiments. Evaluation dates were chosen from the archived catalogue's validation partition by diffuse fraction (0.161, 0.991, 0.613 respectively, nominal historical profiles), not policy performance. The variable label is provisional; the output records the observed DNI ramp. All dates are checked against the locally reconstructed split. No final-test dates are used.

One shared policy, one replay buffer, one warm-up, 900 episodes. The original managed `Generator.choice` with replacement remains unchanged. The protocol keeps the original 2,520 eligible training IDs, assigns zero probability to every day except the three dates, and gives each selected date probability 1/3. This preserves the full partition for numerical convergence and physical checks. `train_ids` still denotes *eligible* days; `three_day_diagnostic.train_days` and nonzero `train_probabilities` identify actual training support. The exact counts are random, not guaranteed 300 each. The archived catalogue and seed-0 schedule predict 284/340/276 clear/overcast/variable episodes, conditional on unchanged catalogue and sampler. The actual history is audited against the same RNG and probabilities.

Defaults reproduce single-day settings: (64,64), 50,000 replay, warm-up 8,000 transitions, two SAC iterations per interaction, learning rate 0.0003, batch size 256, gamma 1, tau .005, reward scale 100, alpha initial 1, target entropy -2. Training has fixed draw 0 and fixed pose. A fixed draw is a reproducible perturbed weather trajectory, not no uncertainty. `settings: current` preserves the repository's configured network/replay settings. `fixed_draw: None` restores production weather randomization; `fixed_initial_orientation: False` restores training-pose randomization, while evaluation stays fixed for paired comparison. Each change requires fresh run and certificate. Keep all other parameters untouched.

Native periodic evaluation remains every 50 episodes on all original 12 validation days (draw 0). This deliberately preserves the native evaluation, snapshot, and completion-seal logic. Final evaluation uses exactly 3 chosen independent validation dates plus 3 in-sample dates, with the same draws for SAC, astronomical, fixed, horizontal. The remaining reserved test dates are untouched. One seed and three held-out days are a diagnostic, not statistical evidence of deployment-wide superiority.

MBPO is deliberately not trained: three days cannot meet the existing minimum of eight independent model-selection and eight acceptance days. The patch never changes, disables or bypasses the ensemble gate. The original paired report/model/representation managers are not invoked for this SAC-only run. The new evaluation module uses the original `09_monte_carlo_evaluate.load_policy` verified checkpoint loader and `nested_summary`, plus original `single_day.evaluate`, pairing checks, and critic-grid routines. It writes its own diagnostic figures rather than pretending a paired run exists.

## Installation (on a separate local Git branch)

Upload this archive to the server, extract outside the repository, and activate your existing environment. Do not modify the source while any experiment is running. Commit or independently save your current local changes before switching branches. The installer will also persist exact pre-install backups. Back up the current convergence certificate separately because the patched source fingerprints are different.

```bash
cd ~/mbpo_custom
conda activate pv-experiment
git status --short
git switch -c SB3-three-day-diagnostic-v1

P=$HOME/geometry10_three_day_managed_v1
# Extract the ZIP into $HOME first.
python "$P/apply.py" --root . --check
python "$P/apply.py" --root . --apply --verify
```

The `--check` operation writes nothing. The installer verifies exact Git blob hashes of the six edited infrastructure files on the reviewed `SB3-V1-Server` branch; the user's existing `conf_geometry10.py` is preserved, and only the literal from `three_day_config.py` is appended. If already present, the existing single-day module must match the reviewed copy. Any mismatch fails closed before writes. Do not force the patch onto a changed branch. `--verify` runs focused native tests including original SB3 tests, masked scheduler, fixed-draw reset/recovery, and real native learner auto-reset on the repository's small numerical fixture; source writes roll back if a test fails. Backups remain in the installer's `backups/` directory. Full real-data training was not executed in the packaging environment.

The active configuration is at the bottom of `examples/config/pv_tracking/conf_geometry10.py`. Edit that literal only if necessary. `three_day_config.py` in the package is the source snippet, not a separately imported runtime configuration. Once installed, change the active reference file, not the package snippet. The literal is fingerprinted by the existing runtime identity. While active, only names beginning `three_day_` are accepted by the managed train/runner; paired readiness and final test are rejected.

## Verify effective settings, dates and schedule

```bash
python - <<'PY'
from SAC_workspace.src.config.config import load_config
from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol
from collections import Counter
import numpy as np
cfg=load_config()
p=build_scenario_protocol(cfg.manifest,cfg.protocol)
d=p['three_day_diagnostic']
print('Diagnostic:',d)
print('Active training support:',[(s,w) for s,w in zip(p['train_ids'],p['train_probabilities']) if w>0])
print('Effective algorithm:',cfg.algo)
print('Random training pose:',cfg.train_env['randomize_initial_orientation'])
rng=np.random.default_rng(2026+17)
print('Seed 0 predicted visits:',Counter(p['train_ids'][int(rng.choice(len(p['train_ids']),p=p['train_probabilities']))] for _ in range(900)))
PY
```

## Regenerate required physical certificate

Do not bypass preflight or reuse the pre-patch certificate. The physical checks continue to use the original full training partition; they are not restricted to just three days.

```bash
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PV_PARALLEL_JOBS=1 PV_THREADS_PER_JOB=1
SPEC=PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json
# Save the original certificate outside the repo if it exists.
if [ -f multirate_convergence.json ]; then
  cp -p multirate_convergence.json "$P/multirate_convergence.before_three_day.json"
fi
python geometry10_multirate_v1/verify_convergence.py \
  --uncertainty-spec "$SPEC" --draw-ids 0,1 --out multirate_convergence.json
python -m PostProcessing_MC_patch.tools.verify_mc_environment \
  --uncertainty-spec "$SPEC" --convergence-report multirate_convergence.json \
  --out "$P/three_day_physical_audit.json"
```

Stop if either command fails. The managed runner will also perform its own experiment-bound preflight. If it fails, inspect the experiment's `logs/physical_preflight.log`.

## Run with your original command-line interface

```bash
R=./pv_experiment_runner_v2/run_pv_experiment.sh
bash "$R" --name three_day_production_v1 --profile custom \
  --epochs 900 --seeds 0 --hypothetical --evaluation full --draws 10 --dry-run
```

The dry-run shows `PV_experiments.train` and `PV_experiments.three_day_eval`. It does not execute native modules. Optional short real-data smoke before the long run (50 episodes crosses warm-up):

```bash
bash "$R" --name three_day_smoke_v1 --profile custom --phase train \
  --epochs 50 --seeds 0 --hypothetical
```

Then use a fresh name:

```bash
bash "$R" \
    --name three_day_production_v1 \
    --profile custom \
    --epochs 900 \
    --seeds 0 \
    --hypothetical \
    --evaluation full \
    --draws 10
```

900 x 195 = 175,500 real transitions and (175,500-8,000) x 2 = 335,000 native optimization iterations. A single policy is retained for all episodes. To resume an incomplete committed run, keep the same exact config, certificate and name:

```bash
bash "$R" --name three_day_production_v1 --profile custom --resume --evaluation full --draws 10
```

If training has completed but evaluation failed, use `--phase eval` instead of `--resume` and omit training settings. `--phase train` and native `--pause-after` remain supported. `--phase status` uses the native single-run inspector. `--figures none` skips diagnostic figures; keep the same figure choice and draw count on repeat evaluations. Existing sealed results are reused only if provenance and output hashes match. No cross-seed paired reports, model diagnostics, or final-test analysis are supported in this mode.

## Outputs

`outputs/paper_experiments/three_day_production_v1/runs/sac_seed0/` is the actual native managed run, including `episodes.csv`, `config.json`, `scenario_split.json`, `latest.pt`, native periodic validation, policy snapshots and completion metadata. Final evaluation is under `evaluations/three_day/seed0/`, with:

- `training_visits.csv`, `selected_days_weather.csv`, `final_by_draw.csv`, `summary_by_day.csv`, `nested_summary.json`
- `trajectories_draw0.csv`, `critic_grid.csv`
- `energy_comparison.png`, `training.png`, `validation_learning.png`, six date-specific trajectory plots
- `diagnostic_manifest.json` binding exact checkpoint, protocol, evaluation source, uncertainty and output file hashes.

Read `summary_by_day.csv` separately for `role=train` and `role=validation`. Compare net energy, gross energy, actuator energy and movement; do not conclude generalization from training days. Native periodic learning is available for all 12 validation dates. The selected three evaluation dates are development validation, not a new held-out final test.

## Return to ordinary production

Keep this diagnostic on its separate branch. Setting `THREE_DAY_DIAGNOSTIC = None` restores the original routing and sampling behavior, but the edited sources still have different runtime hashes. To resume a previous production experiment, return to its exact original source/configuration and matching physical certificate, using the branch or persistent installer backups. Do not mix checkpoints across configurations or silently edit certificates. Preserve diagnostic outputs if desired. Neither patch installation nor switching branches deletes experiment outputs.

## Verification during packaging

Reviewed exact GitHub blob IDs and all 11 unique replacement anchors; the patched attached runner was syntax-checked and exercised in mocked dry-run routing with active/disabled mode; Python payloads compiled; synthetic probability-mask, leakage, provenance checks passed; archived seed-0 schedule calculated. Gymnasium, SB3 and prepared NSRDB data were not available in the packaging environment, so full native execution and convergence certification remain required on your server.
