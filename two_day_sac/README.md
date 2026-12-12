# Two-day native SAC–Weather-GRU diagnostic

This package adds a diagnostic runner without changing the simulator, SAC core,
Weather-GRU extractor, replay buffer, action space, or reward implementation.

## Design

- Two random, distinct scenarios are selected from the existing TRAIN partition
  of the NSRDB catalogue. The existing validation and test partitions are not used
  for training.
- Total training budget: 800 complete-day episodes.
- Allocation: 400 episodes on each selected day.
- Weather realization: fixed draw 0 for each selected day.
- Initial panel orientation: fixed across episodes.
- Algorithm: existing `SACTrainer` -> `SB3_workspace.workflow.run_native_episode`
  -> existing `NativePolicy` / Stable-Baselines3 SAC.
- Policy: `thermal6_solar_relative` + existing `weather_gru`.
- Evaluation: same two days and same weather draw, SAC deterministic action versus
  the existing astronomical controller, with paired initial pose and weather.
- Periodic validation during training remains on the existing independent
  validation partition.

The two selected days are drawn uniformly without replacement from the frozen
TRAIN IDs. They are not sampled from validation/test IDs. This protects the
repository's existing held-out partitions.

## Install

Extract the `two_day_sac` directory into the repository root, next to
`PV_experiments`, `SAC_workspace`, `SB3_workspace`, and `mbpo`.

## Run

```bash
conda activate pv-experiment
cd /path/to/mbpo_custom

bash two_day_sac/run_two_day_sac.sh two_day_gru_800
```

The default uncertainty file is:

```text
PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json
```

It is an explicitly hypothetical sensitivity assumption, not calibrated NSRDB
measurement accuracy. The runner requires an enabled uncertainty specification
because the existing fixed-draw block scheduler records and audits the weather
realization. Supply a different enabled JSON as the second shell argument if
needed.

Equivalent explicit commands:

```bash
python -m two_day_sac.train \
  --name two_day_gru_800 \
  --seed 0 \
  --episodes 800 \
  --uncertainty-spec PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json

python -m two_day_sac.evaluate \
  --name two_day_gru_800 \
  --extra-draws 0

python -m two_day_sac.plot \
  --name two_day_gru_800
```

Dry-run day selection and schedule validation:

```bash
python -m two_day_sac.train \
  --name two_day_gru_800_preview \
  --seed 0 \
  --episodes 800 \
  --dry-run
```

Resume an interrupted training run with the same name, seed and episode budget:

```bash
python -m two_day_sac.train \
  --name two_day_gru_800 \
  --seed 0 \
  --episodes 800 \
  --resume
```

To evaluate additional uncertainty realizations for the same two dates:

```bash
python -m two_day_sac.evaluate \
  --name two_day_gru_800 \
  --extra-draws 3
```

Draw 0 is the training realization. Additional draws are robustness checks, not
additional training days.

## Output

```text
outputs/two_day_sac/<name>/
    two_day_metadata.json
    uncertainty_spec.json
    physical_audit.json
    day_selection.csv
    native_sac_final.zip
    sac_run/
        config.json
        resolved_mdp.json
        scenario_split.json
        run_metadata.json
        training_identity.json
        latest.pt
        episodes.csv
        periodic_evaluation/
        policy_snapshots/
    evaluation/
        evaluation_by_day.csv
        trajectories_draw0.csv
        summary.json
    plots/
        training_curves.png
        net_energy_comparison.png
        orientation_trajectories.png
        plot_manifest.json
```

## Interpretation

This is a two-day controlled overfitting/learning diagnostic. If SAC exceeds the
astronomical tracker on both training days, it demonstrates within-sample
performance on those two fixed trajectories. It does not establish generalization
to unseen weather days or prove global optimality.

The astronomical tracker is a useful physical baseline, not a mathematical
upper bound on net energy. The comparison uses the same physical simulator,
movement-cost accounting, weather realization and initial pose for both methods.
