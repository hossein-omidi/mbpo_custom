# RNN-SAC recovery and evaluation package — 17 December 2026

## Scope and reviewed repository state

Repository: `hossein-omidi/mbpo_custom`  
Branch: `RNN`  
Reviewed source commit: `d62ad7754a337af33698878a4a97400c2a3ab2ad`  
Parent of the reviewed commit: `37827e3736e5735709c5a100e0f3a59ad4ac0398`

The previously supplied `apply_rnn_repo_repairs_20261217.py` is superseded. Do not run it.
Its exact-string replacement assumed that a test fixture occurred once; your checkout
demonstrated that assumption was false. It also proposed unnecessary test-fixture edits.
More importantly, that installer proposed changing files such as the SAC config loader,
MBPO config and training workflow, all of which are included in the frozen training
runtime fingerprint. Applying those changes before recovering this run could make the
existing run fail its source-identity check and would turn it into a different experiment.
The older `PV_experiments_rnn_pipeline_fix_20261217_final.py` targets the parent commit,
not the reviewed RNN tip. Neither is the installation source for this package.

This package does not change:
- the trained actor, critic, Weather-GRU weights, replay buffer, optimizer or checkpoint;
- reward scaling, action semantics, actuator constraints, the 195-step horizon or PV model;
- weather uncertainty specifications, train/validation/test partitions or training episodes.

It adds a guarded finalization-recovery tool and a standalone calendar/weather report,
plus a small source patch for two existing standalone reporting defects.

## 1. Why the training run stopped

Your log shows that episode 10,080 completed, the final validation call returned, and
the exception occurred in `finish_run_metadata()` while checking the periodic evaluation
grid. This is not proof that the learned actor is invalid.

The audit currently requires:
- one aggregate evaluation row at every scheduled evaluation epoch;
- a complete daily evaluation grid for every such epoch;
- a completion marker and actor snapshot for each scheduled epoch;
- an exact final checkpoint / final actor match.

The previous exception message does not identify which epoch or table is defective.
The recovery tool below reports missing, duplicate and unexpected epochs, daily scenario
coverage, missing snapshots and marker-to-snapshot hash mismatches.

A missing historical evaluation is reconstructed only from the actor snapshot for that
same epoch, and only if its existing completion marker authenticates that snapshot.
The final epoch may also be reconstructed from `latest.pt`, which is the independently
committed source of truth for the final actor.

It never substitutes the final actor for a missing historical actor, never deletes
unexpected epochs, never weakens `completed_training_files()`, and never marks a run
completed if the original audit still fails.

## 2. Install the three files

Copy these files into the repository:

| Download | Destination inside repository |
|---|---|
| `recover_sac_finalization_20261217.py` | `PV_experiments/recover_sac_finalization.py` |
| `standalone_calendar_report_20261217.py` | `PV_experiments/standalone_calendar_report.py` |
| `standalone_sac_reporting_fix_20261217.patch` | repository root |

The Python files have been syntax-compiled. The calendar aggregation module's built-in
mathematical self-test has passed. They have not been executed against your local run
directory; the repository-specific checks below must be run on your machine.

Apply the small reporting patch from the repository root:

```bash
git apply --check standalone_sac_reporting_fix_20261217.patch
git apply standalone_sac_reporting_fix_20261217.patch
```

It fixes two actual standalone workflow defects:
1. `require_full_validation()` was called for held-out test evaluation/representation but
   was not defined in `PV_experiments/standalone_sac.py`.
2. The standalone representation path always called `render_multiseed_evaluation()`,
   even when only one training seed was present. A one-seed run can produce valid
   per-seed plots, but it cannot estimate between-seed SD. The patch records that
   multi-seed inference is not estimable instead of fabricating it or failing.

## 3. Recover the existing 10,080-episode run — do not retrain first

Your log path suggests the run directory is:

```text
outputs/paper_experiments/sac_multiday_relact_v4_1_extend_10080_seed0/runs/sac_seed0
```

Confirm the directory exists. If its location differs, use the actual directory.

### 3.1 Read-only diagnosis

```bash
python -m PV_experiments.recover_sac_finalization \
  --run outputs/paper_experiments/sac_multiday_relact_v4_1_extend_10080_seed0/runs/sac_seed0 \
  --diagnose
```

This verifies:
- frozen experiment/config/runtime identity;
- `latest.pt` episode, transition, update and episode-history commit;
- the physical MDP and scenario protocol;
- the expected evaluation schedule derived from the frozen interval and checkpoint;
- aggregate and daily evaluation row counts;
- daily scenario coverage;
- completion-marker and policy-snapshot presence;
- marker-to-snapshot SHA-256 consistency.

For 10,080 episodes, a 195-step horizon gives:

\[
10{,}080\times195=1{,}965{,}600
\]

The report will derive the actual evaluation cadence from the run metadata; do not assume
that the cadence is 50 unless the report confirms it.

### 3.2 Guarded recovery

Only after reviewing the diagnosis, run:

```bash
python -m PV_experiments.recover_sac_finalization \
  --run outputs/paper_experiments/sac_multiday_relact_v4_1_extend_10080_seed0/runs/sac_seed0 \
  --repair
```

Recovery is allowed only if:
- the checkpoint and frozen source/configuration identities match;
- the episode history is contiguous and matches the checkpoint;
- the physical baseline references reproduce from the same environment;
- every missing/corrupt intermediate evaluation can be rebuilt from a marker-authenticated
  actor snapshot;
- the final actor matches the committed final checkpoint;
- the original strict release audit passes after reconstruction.

The tool backs up every file it can modify under the experiment's
`recovery_backups/` directory. It rolls back CSVs, markers, snapshots and run metadata
if any recovery or final audit step fails.

If an intermediate epoch has no authenticated actor snapshot, the tool stops. This is
intentional: evaluating that epoch with the final policy would fabricate a learning
curve and invalidate sample-efficiency analysis.

### 3.3 Verify the recovered run

```bash
python -m PV_experiments.evaluate \
  --name sac_multiday_relact_v4_1_extend_10080_seed0 \
  --mode smoke --draws 3
```

Then the complete validation set:

```bash
python -m PV_experiments.evaluate \
  --name sac_multiday_relact_v4_1_extend_10080_seed0 \
  --mode validation --draws 100
```

The `validation: mean_net=... (12 fixed days; 18.0s)` line in the training log is the
periodic checkpoint audit: it uses the frozen validation realization (weather draw ID 0)
over the 12 validation days. It is not the final 100-draw Monte-Carlo estimate.

A successful smoke evaluation is not the final result. The 100-draw validation run
is the first substantive evaluation of the recovered final checkpoint.

## 4. Produce the unified standalone RNN-SAC representation

After the validation evaluation is sealed:

```bash
python -m PV_experiments.represent \
  --name sac_multiday_relact_v4_1_extend_10080_seed0 \
  --kind all --stage validation --tag rnn_seed0_validation_v1
```

Then produce the seasonal weather specification and month/day calendar views:

```bash
python -m PV_experiments.standalone_calendar_report \
  --name sac_multiday_relact_v4_1_extend_10080_seed0 \
  --stage validation --tag rnn_seed0_validation_v1
```

For the richer physical trajectory set, collect four outcome-blind representative days
(one per season) using the existing collector, then render the saved trajectories:

```bash
python -m PV_experiments.represent \
  --name sac_multiday_relact_v4_1_extend_10080_seed0 \
  --kind collect --stage validation --scope representative \
  --trajectory-tag rnn_validation_v1
```

```bash
python -m PV_experiments.represent \
  --name sac_multiday_relact_v4_1_extend_10080_seed0 \
  --kind trajectories --stage validation --scope representative \
  --trajectory-tag rnn_validation_v1 --tag rnn_validation_v1
```

The physical episode window is 195 five-minute steps (16.25 hours, from 08:45 UTC
through 01:00 UTC the following day); the reported kWh values are per episode window,
not full 24-hour energy totals.

The calendar report produces:
- seasonal weather specification by role and season (DJF/MAM/JJA/SON), plus separate
  mean ± sample-SD figures for each weather variable;
- monthly weather specification;
- month × day-of-month heatmaps for GHI, DNI, DHI, temperature, wind, diffuse/clear-sky
  indicators and available albedo fields, with explicit coverage counts;
- a separate irradiance-input integrity table for GHI-closure residuals and values
  exceeding the configured irradiance normalization range;
- seasonal mean GHI daily-window profiles with between-day sample SD;
- month × 195-step GHI response-window heatmaps;
- net, gross and actuator-energy calendar heatmaps for SAC and each physical baseline;
- paired SAC-minus-baseline calendar heatmaps, formed before aggregation;
- seed-level estimates, within-day Monte-Carlo standard errors and training-seed t intervals.

Weather profiles are the actual 195 post-action five-minute response samples. Daily
irradiation metrics are integrated on the simulator's native 196 boundary samples.
Missing calendar cells remain missing; the report does not interpolate them.

For the validation report, weather descriptions include only the training and validation
roles. The held-out test role is excluded until the test stage is explicitly confirmed.

## 5. Strong multi-seed evaluation

### Scientific comparison boundary

The current branch supports two different policy observation architectures, and the
managed training entry point enforces their separation:

| Policy | Observation / temporal encoder |
|---|---|
| Standalone SAC | Thermal6 solar-relative + eight-step Weather-GRU |
| MBPO | Geometry10 + MLP |

`PV_experiments.train` rejects MBPO unless the active configuration is Geometry10 + MLP.
Therefore, RNN-SAC versus Geometry10-MBPO is not a controlled algorithm-only comparison.
Do not pool those results or describe their difference as caused solely by the learning
algorithm. Keep the RNN-SAC study standalone; if you later compare MBPO, use its own
Geometry10/MLP experiment and report the policy-observation difference explicitly.

For the RNN study, the valid primary comparison is:
- Weather-GRU SAC;
- slew-limited astronomical tracking;
- fixed mounting at the common initial pose;
- horizontal mounting.

The controllers must share the same physical simulator, weather realization, initial
pose, episode horizon, actuator limits and energy accounting. The existing standalone
evaluation pipeline enforces common day/draw pairing and deterministic-baseline checks.

### Recommended seed and Monte-Carlo design

- Five independently trained seeds: 0, 1, 2, 3, 4.
- Same 10,080-episode training budget for every seed.
- Same frozen policy encoder, action bounds, reward, PVWatts/SAPM parameters and weather
  uncertainty specification.
- Validation: 12 fixed days (one per month), 100 common weather draws per day.
- Test: 24 held-out days (two per month), 100 common weather draws per day, only after
  architecture/hyperparameters are frozen.
- Four physical methods evaluated on the same day/draw.
- Four representative seasonal days for rich trajectory collection; use the complete
  day/draw grid for energy statistics and calendar summaries.

Monte-Carlo draws estimate within-day weather uncertainty. Independently trained seeds
estimate between-training-seed variability. Do not count the 100 weather draws or the
12/24 historical days as 100 or 12/24 independent training replications.

The calendar report calculates paired SAC-minus-baseline differences at the same
seed/day/draw before taking means. Its t intervals use training seeds as the independent
unit; with five seeds they are descriptive and should be interpreted cautiously.

### Reuse seed 0 without copying its checkpoint

First recover and seal the existing seed-0 run. Then create a new immutable experiment
with five seeds and the same frozen uncertainty file. Example:

```bash
export PV_POLICY_OBSERVATION_MODE=thermal6_solar_relative
export PV_POLICY_ENCODER=weather_gru

python - <<'PY'
from pathlib import Path
from PV_experiments.core import initialize_experiment

old_name = "sac_multiday_relact_v4_1_extend_10080_seed0"
new_name = "rnn_sac_multiseed_10080"
uncertainty = (
    Path("outputs/paper_experiments") / old_name / "uncertainty_spec.json"
)

cfg = initialize_experiment(
    new_name,
    seeds=[0, 1, 2, 3, 4],
    epochs=10080,
    uncertainty_file=str(uncertainty),
    device="cpu",
    root=Path.cwd(),
    dry_run=False,
    algorithms=["sac"],
)
print("Created:", cfg["name"])
print("Seeds:", cfg["seeds"])
print("Episodes:", cfg["epochs"])
print("Observation mode:", cfg["policy_observation_mode"])
print("Encoder:", cfg["policy_encoder"])
PY
```

Before creating the symlink, run this exact compatibility check:

```bash
python - <<'PY'
import json, os
from pathlib import Path
from PV_experiments.core import load_experiment
from SAC_workspace.src.config.config import load_config
from SAC_workspace.src.training.trainer import config_hash
from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol

old_name = "sac_multiday_relact_v4_1_extend_10080_seed0"
new_name = "rnn_sac_multiseed_10080"
os.environ["PV_POLICY_OBSERVATION_MODE"] = "thermal6_solar_relative"
os.environ["PV_POLICY_ENCODER"] = "weather_gru"

root = Path.cwd()
old_run = root / "outputs/paper_experiments" / old_name / "runs/sac_seed0"
new_exp = root / "outputs/paper_experiments" / new_name
old_meta = json.loads((old_run / "run_metadata.json").read_text())
new_manager = load_experiment(new_name, root)
spec = json.loads((new_exp / "uncertainty_spec.json").read_text())
sac = load_config(weather_uncertainty=spec)

assert config_hash(sac) == old_meta["config_sha256"], "SAC config hash mismatch"
saved = json.loads((old_run / "config.json").read_text())
current = json.loads(json.dumps(sac.to_dict(), sort_keys=True))
assert saved == current, "Frozen run config differs from the new experiment"
protocol = build_scenario_protocol(sac.manifest, sac.protocol)
assert protocol["protocol_sha256"] == old_meta["scenario_protocol_sha256"], "Scenario protocol mismatch"
assert new_manager["epochs"] == old_meta["final_epoch"] == 10080
print("EXACT CONFIG + PROTOCOL MATCH: seed 0 can be reused.")
PY
```

Do not create the symlink if any assertion fails. A different uncertainty file, encoder,
action contract, physical parameter or scenario protocol makes it a different experiment.

A Linux symlink avoids copying a potentially large checkpoint/replay directory:

```bash
OLD=outputs/paper_experiments/sac_multiday_relact_v4_1_extend_10080_seed0/runs/sac_seed0
NEW=outputs/paper_experiments/rnn_sac_multiseed_10080/runs/sac_seed0

mkdir -p "$(dirname "$NEW")"
test -d "$OLD"
test ! -e "$NEW"
ln -s "$(realpath "$OLD")" "$NEW"
```

Only do this after the exact config-hash comparison succeeds and the old run is sealed.
The training manager should then recognize seed 0 as completed and train only seeds 1–4.

```bash
export PV_POLICY_OBSERVATION_MODE=thermal6_solar_relative
export PV_POLICY_ENCODER=weather_gru

python -m PV_experiments.train \
  --name rnn_sac_multiseed_10080 \
  --algorithm sac --seeds 0:4 --epochs 10080 \
  --uncertainty-spec outputs/paper_experiments/rnn_sac_multiseed_10080/uncertainty_spec.json
```

Do not mix seeds trained with different episode budgets or policy/physics configurations
in one multi-seed estimate. If the seed-0 config hash does not match, train all five seeds
under the new experiment rather than forcing reuse.

## 6. Final validation and held-out test

After all five seeds have completed:

```bash
python -m PV_experiments.evaluate \
  --name rnn_sac_multiseed_10080 \
  --mode smoke --draws 3
```

```bash
python -m PV_experiments.evaluate \
  --name rnn_sac_multiseed_10080 \
  --mode validation --draws 100
```

Then:

```bash
python -m PV_experiments.represent \
  --name rnn_sac_multiseed_10080 \
  --kind all --stage validation --tag rnn_5seed_validation_v1
```

```bash
python -m PV_experiments.standalone_calendar_report \
  --name rnn_sac_multiseed_10080 \
  --stage validation --tag rnn_5seed_validation_v1
```

Only after freezing the model and analysis plan:

```bash
python -m PV_experiments.evaluate \
  --name rnn_sac_multiseed_10080 \
  --mode test --draws 100 --confirm-test
```

```bash
python -m PV_experiments.represent \
  --name rnn_sac_multiseed_10080 \
  --kind all --stage test --confirm-test --tag rnn_5seed_test_v1
```

```bash
python -m PV_experiments.standalone_calendar_report \
  --name rnn_sac_multiseed_10080 \
  --stage test --confirm-test --tag rnn_5seed_test_v1
```

Do not tune the model, select a seed or change the reporting choices based on held-out
test results.

## 7. What is and is not verified

Verified during package preparation:
- the recovery module compiles;
- the standalone calendar module compiles;
- its self-test checks equal weighting over seeds/days/draws, paired subtraction,
  sample SD and no fabricated calendar cells;
- the reporting patch is a syntactically valid unified diff.

Not yet verified:
- whether your local run has missing, duplicated or unexpected evaluation epochs;
- whether all intermediate actor snapshots are present and marker-authenticated;
- whether recovery will pass the repository's full release audit;
- the full pytest suite, PVWatts integration, multi-seed training or final evaluation;
- any scientific performance claim.

The first required output is the read-only `--diagnose` report. If recovery stops because
an intermediate snapshot is absent or unauthenticated, do not bypass the audit and do not
retrain automatically. The final checkpoint may still be usable in a separately labelled final-checkpoint-only
evaluation if its own config, source, physical-MDP and checkpoint identities pass. That
evaluation must not mark the training run completed and must not be used for historical
learning-curve or sample-efficiency claims. If recovery stops, send the complete diagnostic
JSON before proceeding; do not bypass the audit or retrain automatically.
