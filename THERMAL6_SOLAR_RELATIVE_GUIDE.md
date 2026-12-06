# Thermal6D — 10D solar-relative native SAC

## Exact reviewed baseline

Repository: https://github.com/hossein-omidi/mbpo_custom/tree/Thermal6D

Branch: `Thermal6D`

Commit: `27bda87ac9d037d84547220b1bf2d940295b4d5e` (`test2`)

Apply only `thermal6_solar_relative.patch` to this revision. Earlier GHI and diffuse-management changes are already present in the baseline. This is a unified Git patch, not an installer. It does not create backups, change the branch, or push to GitHub.

## Observation and information contract

Select `PV_POLICY_OBSERVATION_MODE=thermal6_solar_relative` before launching any Python command for the new experiment. The default remains `thermal6_ghi`. The old modes remain available.

The observation is the exact seven existing raw-GHI policy features followed by three relative solar-direction components:

```
0  dni_norm                        DNI / 2000 W/m²
1  dhi_norm                        DHI / 2000 W/m²
2  power_norm                      boundary DC power / 2000 W
3  panel_tilt_norm                 tilt / 90 degrees
4  panel_azimuth_bounded_norm       (panel azimuth - 180) / 135
5  cell_temperature_norm           (cell temperature Celsius - 25) / 100
6  ghi_norm                        current episode-realized GHI / 2000 W/m²
7  solar_up                        cos(z)
8  solar_forward                   sin(z) cos(solar azimuth - panel azimuth)
9  solar_cross                     sin(z) sin(solar azimuth - panel azimuth)
```

All angles inside trigonometric functions are radians. The three direction components form a unit vector. Solar zenith is signed through its cosine (including below-horizon values). There is no division by DNI, no angle discontinuity, no optimal-action signal, no future weather, no explicit time/calendar/horizon, no new action clipping, and no new hardware requirement in the simulation. A deployed physical tracker would need the corresponding irradiance estimates/measurements, pose encoders, DC power, cell temperature estimate/measurement, and a current location/time ephemeris. The new feature vector does not make the finite-horizon partially observable process fully Markov.

The first seven features retain the existing scaling. Inherited Geometry10 DNI/DHI saturation and power validation are intentionally not changed. GHI and temperature retain their existing unclipped contracts. The new mode validates current DNI/DHI against the physical observation, the relative vector's unit norm, and post-action geometry/pose against physical metadata. The current synchronized ephemeris is decoded directly from the physical observation, without recomputing solar position during policy inference. Actual GHI remains separate from theoretical closure.

Under isotropic diffuse irradiance and negligible DNI, horizontal tilt maximizes instantaneous POA if DHI > albedo × GHI. Azimuth becomes irrelevant for that diffuse irradiance term. This is a physical rationale, not a hardcoded controller rule or proof of minimum motion. The existing net-energy reward remains the objective. Native SAC still explores stochastically; assess chattering using deterministic evaluation.

## Scope and compatibility

- Physical Geometry10 simulator: 10 dimensions; policy: 10 different dimensions; actor input: 10; each critic input: 12; real replay: 10; action: 2.
- SAC and MBPO are not interchangeable. This new observation mode is SAC-only. MBPO keeps Geometry10 and its original ensemble.
- Old 10D Geometry10 weights/replay are semantically incompatible. Do not resume them even though the shapes match. Existing policy and replay mode identities, plus the new environment/agent mode check and retention snapshot check, enforce separation.
- Preserve the exact existing schedule, reward, action mapping, NSRDB synchronization, physical integration, PVWatts/SAPM, optimizer, network architecture and hyperparameters. No dependency added.
- The latest branch already has standalone `PV_experiments.train`, `evaluate`, `represent` and `status` support. This patch registers the new policy through the existing feature registry and fixes managed SAC retention by experiment name. Existing paired-specific MBPO model/sample-complexity reports remain paired-specific, not replaced with dummy results.
- Existing dataset representation adds a TRAIN-only albedo/closure/scaling audit; original NSRDB weather is used, not uncertainty draws. Existing sealed evaluation representation adds `cloud_response_draw0.csv` with tilt, motion and energy by decision-boundary irradiance regime. Existing all-draw motion/reversal output remains. Regime thresholds are descriptive, not policy inputs or control rules.

## 1. Apply

Copy the `.patch` file into the actual repository root. Stop active training before changing source files.

```bash
cd ~/projects/PVLIB_Paper/mbpo_custom
conda activate pv-experiment

git branch --show-current
git rev-parse HEAD
git status --short
```

Expected HEAD: `27bda87ac9d037d84547220b1bf2d940295b4d5e`. If it differs, do not force the patch. Preserve local NSRDB and simulator edits; do not use `git reset --hard` or `git clean`.

```bash
git apply --check --whitespace=error-all thermal6_solar_relative.patch && \
  git apply --whitespace=error-all thermal6_solar_relative.patch && \
  git diff --check
```

Use a new experiment name and a fresh checkpoint/replay after this source revision. Do not reapply earlier patches.

## 2. CPU environment and regression tests

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2 BLIS_NUM_THREADS=2
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
export PV_POLICY_OBSERVATION_MODE=thermal6_solar_relative

python -m pytest -q \
  SB3_workspace/tests/test_thermal6_solar_relative_mode.py \
  SB3_workspace/tests/test_thermal6_ghi_mode.py \
  SB3_workspace/tests/test_thermal6_diffuse_mode.py \
  SAC_workspace/tests/test_standalone_sac_reporting.py \
  SB3_workspace/tests/test_day_block_schedule_v2.py
```

Then use Geometry10 explicitly for the broader paired-legacy workspace regression suite; the new tests themselves instantiate/monkeypatch the appropriate reduced observation mode.

```bash
PV_POLICY_OBSERVATION_MODE=geometry10 python -m pytest -q \
  SB3_workspace/tests SAC_workspace/tests MBPO_workspace/tests
```

The command-scoped override does not change the exported solar-relative mode in the calling shell. Stop if tests fail. The new mode and source identity must be checked in the actual installed environment, with CPU PyTorch, SB3 2.7.1, Gymnasium, pvlib and the real data.

## 3. Dataset audit and physical verification

```bash
export PV_POLICY_OBSERVATION_MODE=thermal6_solar_relative
SPEC=PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json
EXP=thermal6_solar_relative_three_day_v1
```

Use your actual uncertainty specification in place of the example if appropriate. The example is a hypothetical sensitivity assumption, not calibrated measurement uncertainty.

Optional but recommended before selecting any additional feature: generate the existing dataset representation with the new audit. Use a fresh tag.

```bash
python -m PV_experiments.represent --kind dataset --tag solar_relative_input_audit_v1
cat outputs/paper_experiments/dataset_catalog/solar_relative_input_audit_v1/train_observation_input_audit.json
```

It reports albedo range and availability, GHI closure residual RMSE/maximum, and irradiance counts above the inherited normalization scale on TRAIN original weather boundaries. No new feature is automatically selected. No local NSRDB measurements were accessible when preparing this patch. Weather uncertainty realizations are not covered by this raw-data audit; the real physical preflight remains mandatory.

Recreate the source-dependent physical convergence certificate after patching. Do not reuse the certificate from the previous source revision.

```bash
python geometry10_multirate_v1/verify_convergence.py \
  --uncertainty-spec "$SPEC" --draw-ids 0,1 \
  --out multirate_convergence.json

python geometry10_block_schedule_v2/inspect_schedule.py --epochs 900 --seed 0
```

The manager runs the existing real NSRDB/PVLib physical preflight and supplies the source/data/certificate fingerprints to the trainer. Do not bypass these checks or replace `multirate_convergence.json` while a run is in progress.

## 4. Train with the existing PV_experiments manager

```bash
python -m PV_experiments.train --name "$EXP" --algorithm sac \
  --seeds 0 --epochs 900 --device cpu --uncertainty-spec "$SPEC" --dry-run

python -m PV_experiments.train --name "$EXP" --algorithm sac \
  --seeds 0 --epochs 900 --device cpu --uncertainty-spec "$SPEC"
```

The active schedule remains three days (2023-04-02, 2020-02-14, 2020-09-03), one focus episode per visit, fixed draw 0, no rehearsal. 900 episodes = 175,500 real transitions and 300 visits per focus day, if the original schedule is unchanged. This is a controlled learning/retention experiment, not full-catalogue training.

```bash
python -m PV_experiments.status --name "$EXP"
```

If interrupted, restore the same environment variables and exact source/configuration/data/certificate, then:

```bash
python -m PV_experiments.train --name "$EXP" --algorithm sac --resume
```

Audit the actual schedule after completion:

```bash
RUN="outputs/paper_experiments/$EXP/runs/sac_seed0"
python geometry10_block_schedule_v2/inspect_schedule.py --run "$RUN"
```

## 5. Evaluation, representation, retention

```bash
python -m PV_experiments.evaluate --name "$EXP" --mode smoke --draws 3
python -m PV_experiments.evaluate --name "$EXP" --mode validation --draws 3
python -m PV_experiments.represent --name "$EXP" --kind all --stage validation --tag v1
```

Existing native evaluator uses common weather draws and initial poses for SAC, astronomical, fixed and horizontal references. Existing representation functions produce training, validation, dataset and evaluation reports; no fake MBPO artifacts. New reporting files are under `outputs/paper_experiments/$EXP/representation/validation/all_v1/evaluation/seed0/`. Training-cohort retention is optional and is not held-out evaluation:

```bash
python geometry10_block_schedule_v2/evaluate_retention.py \
  --name "$EXP" --seed 0 --max-days 3 \
  --out "outputs/paper_experiments/$EXP/retention_seed0_v1"
```

Only after freezing the model and analysis design:

```bash
python -m PV_experiments.evaluate --name "$EXP" --mode test --draws 100 --confirm-test
python -m PV_experiments.represent --name "$EXP" --kind all --stage test --tag v1 --confirm-test
```

Use `--seeds 0:4` on fresh, separately named baseline and solar-relative experiments for a five-seed comparison. Keep all other settings equal. The raw-GHI baseline is selected by `export PV_POLICY_OBSERVATION_MODE=thermal6_ghi`. The same patched physical certificate is reusable only if its source/data/uncertainty identity is unchanged. Evaluate each run using its own frozen observation mode. Compare net energy, actuator consumption, diffuse azimuth travel and reversals, mean tilt by irradiance regime, and held-out weather performance. Smooth trajectories alone do not establish superiority.

## Verification status

- Retrieved the latest branch source and matched the old content and positions of all 21 modified Git hunks against that exact revision. New test file did not exist in the reviewed tree.
- Git parsed the complete patch, applied it with strict whitespace checking to a reconstructed source-context fixture and verified reversibility. This was not a full repository clone.
- The new test module passed Python syntax compilation.
- Executed the actual new geometry function for 20,000 random angle cases, checking unit norm, incidence identity and tolerance after the existing float32 physical-angle representation. Maximum observed errors: 5.96e-8 (norm), 4.10e-8 (incidence cosine), 4.03e-7 (float32 boundary geometry). Signed cross-axis, angular periodicity and nighttime behavior checked.
- Executed the inserted cloud-response reporting calculations on a small synthetic table and checked regime labeling, tilt accounting and net-energy totals.
- Full native runtime tests, real NSRDB/PVLib physical preflight, real dataset audit, actual managed training and complete figure generation remain unexecuted here. This environment lacks Gymnasium, SB3 and pvlib and cannot clone GitHub directly; source was inspected using the GitHub connector. No remote repository changes were made.
