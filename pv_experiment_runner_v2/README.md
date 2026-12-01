# Geometry10 experiment runner V2 — incremental follow-up

Reviewed source: `SB3-multirate-v1`, commit `39d1c72ddd21a1b29d8f101808b9ad03b5bc4d33` plus the successfully installed schema-3 postprocessing patch shown in the user's log.

## Install in the existing repository

Extract `pv_experiment_runner_v2/` into the repository root. Stop active processes before editing source. Use the existing CPU environment; no dependencies change. The earlier schema-3 patch is included for a clean checkout only. In the reported checkout it is **already applied**: do not reapply it.

```bash
conda activate pv-experiment
cd ~/projects/PVLIB_Paper/mbpo_custom
V2=./pv_experiment_runner_v2
git apply --check "$V2/scientific_fixture.patch" "$V2/sample_acquisition_hours.patch" && \
    git apply "$V2/scientific_fixture.patch" "$V2/sample_acquisition_hours.patch"
python -m pytest -q geometry10_tests/test_scientific_representation.py MBPO_workspace/tests/test_sample_acquisition_hours.py
bash "$V2/run_pv_experiment.sh" --phase check --scientific-tests
```

If a patch is already applied, `git apply --reverse --check "$V2/<patch>"` should pass. Do not force it; inspect any source mismatch. Both patches are independent of Git HEAD and change only a test fixture and postprocessing analysis/tests. No changes to the physical or training runtime identity in the inspected source. They do not require retraining or regenerating the physical convergence certificate. New advanced reports require a new tag if an older report already exists.

## Simple presets

```bash
Q=./pv_experiment_runner_v2/quick_pv.sh
bash "$Q" smoke smoke_g10 --dry-run
bash "$Q" smoke smoke_g10
bash "$Q" pilot pilot_g10
bash "$Q" long paper_g10
```

- Smoke: 5 episodes, one seed, physical smoke + full validation (3 weather draws), all applicable figures, representative trajectory collection, model status. Too short for optimization or ensemble fitting; no seed SD or learning efficiency is fabricated.
- Pilot: 200 episodes, seeds 0 and 1, pauses at 150 and resumes to 200 automatically, then smoke, model validation, full validation (10 draws), statistical reports, all applicable figures, trajectories and calendar heatmaps. Readiness runs last; it may legitimately reject an unaccepted ensemble. This is not a guarantee of scientific performance.
- Long: 2,000 episodes, seeds 0 through 4, accepted pilot required (default name `pilot_g10`); all applicable validation figures and reports, 100 draws. For a different pilot use `PV_PILOT=my_accepted_pilot bash "$Q" long paper_g10`. No test data are opened automatically.
- `post NAME`: existing completed experiment, use existing evaluation draw count or 10 if none; all eligible validation figures.

The smoke/pilot shortcuts deliberately opt into the repository's hypothetical 5% uncertainty assumption. To choose another explicit spec use `PV_SPEC=path/to/spec.json bash "$Q" pilot other_pilot`. Long inherits the accepted pilot's uncertainty. `PV_TAG=v2` changes the output tag; `PV_TRAJECTORY_TAG=v2` changes the raw collection tag. The shortcut refuses to initialize an existing experiment name. `--dry-run` prints only plans (for pilot, the second-stage resume is printed as a command rather than attempting to inspect a nonexistent manifest). All real execution is delegated to the canonical manager.

## Existing run / interruptions / custom settings

The full runner is unchanged from the previous package. `bash "$V2/run_pv_experiment.sh" --help` lists its flags. Example if the pilot was interrupted before the scheduled pause has completed for all runs:

```bash
R=./pv_experiment_runner_v2/run_pv_experiment.sh
bash "$R" --name pilot_g10 --profile pilot --phase train --pause-after 150 --resume
bash "$R" --name pilot_g10 --profile pilot --resume --phase all --draws 10
bash "$R" --name pilot_g10 --phase readiness
```

Only repeat the pause command if the experiment has not already progressed beyond 150. If interrupted after resuming from the pause, omit `--pause-after`. If training is complete but reports were interrupted, use `--phase post` and a fresh `--tag` as needed, retaining the compatible existing `--trajectory-tag`. A long experiment resume requires `--profile long --pilot <accepted-pilot> --resume`. Do not resume under changed training/physics/data identities.

```bash
# Reuse existing validated data, regenerate figures with a new tag.
bash "$R" --name pilot_g10 --phase figures --tag v2 --trajectory-tag v1 --reports none
# Only new acquisition-hours / advanced learning report, without replay or training.
bash "$R" --name pilot_g10 --phase figures --figures none --reports none --advanced learning --tag acquisition_v2
# Final test only after freezing choices:
bash "$R" --name paper_g10 --phase post --stage test --confirm-test --draws 100 --scope full --tag final_v1 --trajectory-tag final_v1
```

## Mathematical sample efficiency

A real sample is one physical-simulator control transition (300 seconds, 195 per episode). Accepted synthetic transitions are model-generated, and replay minibatch samples may be reused; neither is an independent new physical interaction. Native SAC and MBPO use the same gradient-update budget per external interaction. MBPO replaces part of the batch by model-generated one-step transitions, potentially exploring new state/action combinations at the same real sample budget; it can accelerate learning if predictions retain useful action-dependent rewards, or hurt it if they do not. It does not mechanically reduce the number of real transitions in a fixed-epoch run.

The frozen target is fixed mean + 0.9*(astronomical mean - fixed mean), confirmed at the end of the first two consecutive scheduled validation checkpoints at/above target. The original advanced estimator pairs seeds and uses identical fixed validation days, real interaction counts, and weather realization 0. Conditional reduction = 100*(1 - N_MBPO/N_SAC) among seeds where both confirm; restricted cost = min(N, B) with non-attainment assigned B. Report attainment counts together with restricted savings; failure at the final budget is not successful attainment. No interpolation or extrapolation. Checkpoint resolution is 50 episodes = 9,750 transitions = 812.5 simulated acquisition hours. This is a grid-based confirmed endpoint, not the exact unobserved crossing time. Two seeds are only a pilot; five or more independent paired seeds recommended. Neither increased weather draws nor repeated replay draws increase training-seed N.

New advanced learning outputs (same verified input data, same estimator):

- `acquisition_hours_by_seed.csv`: confirmed/restricted active acquisition hours per algorithm, seed and target, and logged CPU/wall compute hours to confirmation separately.
- `paired_acquisition_hours.csv`: matched conditional and budget-restricted hour savings, percentages and status.
- `acquisition_hours_summary.json`: target-specific paired counts and means/sample SDs, `null` when no both-confirmed pair. The frozen target stays primary; astronomical parity (mean astronomical net energy) is a separate secondary target. It is not a test-tuned threshold and must be fixed before final test evaluation.

At 5 minutes per sample, active acquisition hours = N/12. For a serial single-tracker equivalent, 195 transitions = 16.25 hours = one modeled day. These are **equivalent active measurement hours**, not actual elapsed field or compute hours; historical simulation uses existing data, reset gaps and overnight time are excluded, parallel hardware can reduce elapsed time, validation and recovery/repeated samples are separate. If SAC confirms at 97,500 and MBPO at 58,500, illustrative savings are 39,000 steps = 3,250 active hours = 200 modeled days = 40%. This is not a result from your experiment. CPU time is separately logged; MBPO may have larger computational cost despite lower sample requirement.

## Verification scope

The traceback confirms the earlier schema patch passes its three tests and 178 other tests in the combined suite, except the obsolete fixture. The new fixture retains the production interval-power/reward identity and adds a negative corruption assertion. The new acquisition test checks exact known reduction, nonattainment, secondary parity and physical-clock conversion. Bash syntax, existing 14 command-routing checks, new preset dry-run routing, and isolated exact-anchor patch application/reversal were checked locally. The acquisition-hours regression passed in an isolated numerical harness using the transcribed current compute/target-event functions, canonical clock fixture, and exact new helper; this is not execution against the full repository. Full native test execution requires the user's checkout/runtime; do not treat these checks as actual scientific outcomes.
