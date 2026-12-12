# Two-day Native SAC / Weather-GRU diagnostic

This folder adds an isolated diagnostic runner to the `RNN` branch of
`hossein-omidi/mbpo_custom`. It does **not** modify the simulator, SAC algorithm,
SB3 adapter, GRU extractor, replay buffer, or existing training core.

## What it tests

Can the current native SB3 SAC policy, using the existing
`thermal6_solar_relative` observation and `weather_gru` feature extractor, learn
a control policy on only two historical NSRDB training days and outperform the
repository's astronomical tracking controller in daily net energy?

The runner:

1. Builds the repository's existing train/validation/test scenario split.
2. Selects two distinct days uniformly at random from `train_ids` only.
3. Uses the existing `DayBlockSchedule` with `focus_ids=[day_a, day_b]`,
   `rehearsal_episodes=0`, and `fixed_draw=None`.
4. Trains through the existing `SACTrainer` and `SB3_workspace.workflow` path.
5. Evaluates SAC and the existing astronomical, fixed, and horizontal
   controllers on the same selected days, initial pose, and weather draws.
6. Produces CSV summaries and plots for learning, net energy, actuator motion,
   panel orientation, power, cumulative energy, and optional critic Q surfaces.

The two selected days are training days. Validation days remain separate and
are used only by the trainer's existing periodic evaluator.

## Episode budget

The default is **800 episodes per day**, therefore 1,600 episodes per training
seed:

```bash
--episodes-per-day 800
```

If the intended budget is **800 episodes total across both days**, use:

```bash
--episodes-total 800
```

This gives 400 episodes per day. The two-day schedule requires an even total
episode count.

Each episode uses the horizon from the repository's shared simulation clock.
The script does not hard-code the transition count.

## Prerequisites

Run from the root of the checked-out `RNN` branch, in the repository's existing
`pv-experiment` CPU environment. The repository's NSRDB catalogue, dependencies,
and `multirate_convergence.json` must already be present.

Use an enabled uncertainty specification. For example, the repository contains
a hypothetical 5% sensitivity specification:

```text
PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json
```

That specification is a hypothetical sensitivity assumption, not calibrated
NSRDB measurement uncertainty. Supply a calibrated or otherwise approved
specification if your experiment requires one.

## Run the complete experiment

From the repository root:

```bash
conda activate pv-experiment

python two_day_sac_test/run_two_day_sac_test.py \
  --name two_day_gru_800_each \
  --uncertainty-spec PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json \
  --episodes-per-day 800 \
  --seeds 0 \
  --selection-seed 2026 \
  --draws 4
```

For 800 episodes total instead:

```bash
python two_day_sac_test/run_two_day_sac_test.py \
  --name two_day_gru_800_total \
  --uncertainty-spec PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json \
  --episodes-total 800 \
  --seeds 0 \
  --selection-seed 2026 \
  --draws 4
```

For five independent training seeds on the same two selected days:

```bash
python two_day_sac_test/run_two_day_sac_test.py \
  --name two_day_gru_800_each_5seeds \
  --uncertainty-spec PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json \
  --episodes-per-day 800 \
  --seeds 0:4 \
  --selection-seed 2026 \
  --draws 4
```

The selection seed determines the two historical days. Training seeds control
independent SAC initialization, action sampling, and schedule order. Reusing
the same selection seed preserves the same two days across training seeds.

## Separate commands

Training only:

```bash
python two_day_sac_test/two_day_sac_train.py \
  --name two_day_gru_800_each \
  --uncertainty-spec PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json \
  --episodes-per-day 800 \
  --seeds 0
```

Evaluation only:

```bash
python two_day_sac_test/two_day_sac_evaluate.py \
  --experiment-dir outputs/two_day_sac/two_day_gru_800_each \
  --draws 4 \
  --tag final_v1
```

Plot only:

```bash
python two_day_sac_test/two_day_sac_plot.py \
  --experiment-dir outputs/two_day_sac/two_day_gru_800_each \
  --tag final_v1
```

Resume an interrupted training run with the same frozen settings:

```bash
python two_day_sac_test/two_day_sac_train.py \
  --name two_day_gru_800_each \
  --resume
```

The runner refuses to silently overwrite an existing experiment or evaluation
tag. Use a new experiment name or evaluation tag for a new run.

## Outputs

```text
outputs/two_day_sac/<experiment>/
    experiment.json
    selected_days.json
    uncertainty_spec.json
    physical_audit.json

    seed0/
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
        seed0/final_v1/
            summary.json
            evaluation_manifest.json
            daily_by_draw.csv
            paired_differences.csv
            trajectories_draw0.csv
            critic_grid.csv

    plots/final_v1/
        seed0/
            training_diagnostics.png
            validation_learning_curve.png
            final_net_energy_comparison.png
            trajectories_<day-id>.png
            movement_diagnostics.png
            critic_surfaces_<day-id>.png
```

## How to interpret the comparison

- `net_kwh` is the physical simulator's daily net DC energy after the
  configured actuator movement cost.
- The astronomical controller is the repository's existing astronomical
  target controller, passed through the same actuator and physical simulator.
- Every SAC/baseline pair uses the same historical day, weather realization,
  and initial panel pose. The evaluator checks this pairing.
- Draw 0 is included, followed by additional weather realizations. Report
  per-day results and weather-draw variability separately.
- Periodic validation curves are on the independent validation partition.
  They are not measurements on the two training days.
- Critic Q surfaces describe learned action preference at selected states;
  they are not physical optimization certificates.

Beating the astronomical controller on these two days would show that SAC
learned a policy that outperforms that baseline under the tested conditions.
It would **not** prove a global optimum or generalization to unseen days.
For that, follow this diagnostic with independent validation/test days and
multiple training seeds.

## No core/configuration edits

The training wrapper overrides `SAC_workspace.src.config.config.TRAINING_BLOCKS`
in memory before loading the configuration. The selected days and schedule are
then frozen in each run's `scenario_split.json` and `config.json`. No source
configuration file needs to be edited.
