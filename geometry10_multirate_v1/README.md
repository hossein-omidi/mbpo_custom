# Geometry10 multirate corrective migration V1

> **Current-branch correction:** the active production clock is 15 s. The old commit-specific `simple-worm` installation steps and historical 30 s/default, four-day and one-draw convergence instructions are superseded by `geometry10_stage3_stage4/README.md`. Do not reuse the old convergence JSON as a Stage 4 certificate.

Target: `hossein-omidi/mbpo_custom`, SB3 commit `e0392b65540d6e500bf4dace2239e8913e3c52a3` (the audited V4.1-era native SB3 tree). This is an incremental migration, not another SB3 remaster. No remote branch or commit is modified. No old trained checkpoint can resume under the new reward/model semantics.

## What changes

* Common immutable clock: 300 s native weather, 300 s control, 15 s production midpoint integration, 195 decisions, 196 boundary timestamps. Only the internal quadrature resolution is configurable. No additional policy observations, actions, random draws, replay transitions, optimizer steps or model fit events are introduced.
* `interval_physics.py` analytically executes signed tilt-first slew then hold. Preserve the signed `180*a[1]` from the existing action decoder, including the +180/-180 alias. The two paths have equal endpoint geometry and motor cost but need not have equal gross energy.
* Original endpoint PVLib power remains the Geometry10 power feature. Numerical gross energy uses internal PV power, evaluated with a vectorized equivalent of the scalar isotropic/PVWatts/SAPM backend. The existing linear kWh-per-degree motor cost is unchanged. The native weather profile is not mutated. Cache common solar/weather nodes per realized episode, not per action.
* MBPO stores real interval-average power as a slot-aligned scalar label. Conditional power models have two Gaussian outputs (boundary delta and absolute interval mean), weather has two deltas as before. Synthetic reward uses the interval mean and exact movement cost. Keep one-step rollout, 85/15 desired mixing, sticky whole-day selection roles, and native SB3 SAC. The raw stochastic support-acceptance fraction is only a physical-domain feasibility diagnostic, not a reward-accuracy gate. V1.1 evaluates four stochastic draws on up to 32 chronological rows per selection day, compares accepted reward-equivalent RMSE with persistence, and requires positive stochastic reward skill plus at least eight accepted draws on every selection day. These remain model-selection diagnostics, not independent final-model estimates or a statistical guarantee. Optional GJS disagreement screening is disabled by default; when enabled it requires at least eight whole days for both selection and calibration.
* Preserve native SB3 actor, twin critics, Adam, entropy tuning, target update, real collection and native replay sampling. No core SAC optimization changes. Extra label is MBPO-only; ordinary SAC replay remains stock SB3. Replay labels are saved with native replay and scientific export; require fresh checkpoints. New dynamics schema 7, model validation schema 3, rich trajectory schema 2.
* MC power curves and existing `power_w` rich-field index now refer to interval-mean W (response-labelled); endpoint power is retained separately in rich trajectories. Net/gross daily statistics sum actual step energies. Baselines execute identical finite-rate motion. Gross oracle evaluates the same quadrature nodes and checks PVWatts monotonicity. Substep pose plots and time-weighted occupancy reconstruct signed trajectories; boundary plots remain. Counterfactual +180/-180 probes distinguish endpoint aliases from energy contrast. No test partition used for tuning.

## Historical V1 installation notes (not the current Stage 3/4 installation)

Extract the package in the repository root. Inspect `git status --short` and `git rev-parse HEAD`. Keep the prior branch/results as the physical endpoint reference. Do not apply V3/V4 installers again.

```bash
cd ~/projects/PVLIB_Paper/mbpo_custom
conda activate simple-worm
git switch -c SB3-multirate-v1
P=geometry10_multirate_v1
python "$P/install.py" --root . --dry-run
```

Only apply if dry-run passes. The installer verifies exact Git blob fingerprints for the audited sources, strict edit anchors and compilation of the entire transformed Python source before writing. It is idempotent and rolls back a failed write; no hash bypass or overwrite of mismatching source. It also checks the actual local-only SAC evaluator `SAC_workspace/src/evaluation/evaluation.py`. That file is imported in the public repo but missing from the audited Git tree. Its native checkpoint loader is preserved; if a recognized legacy `run_episode` exists, the installer preserves complete info and signed travel, and delegates recognized baseline helpers. An unexpected local producer layout is a stop condition; send its source, not a modified fingerprint.

```bash
python "$P/install.py" --root . --apply
python "$P/install.py" --root . --dry-run
python -m pip check
export CUDA_VISIBLE_DEVICES=""
python -m pytest -q "$P/tests/test_math_offline.py"
python -m compileall -q mbpo SB3_workspace SAC_workspace MBPO_workspace PV_experiments
python -m pytest -q SB3_workspace/tests/test_multirate_physics.py
python -m pytest -q MBPO_workspace/tests/test_multirate_validation.py
python -m pytest -q SAC_workspace/tests/test_sac_math.py geometry10_tests/test_target_action_integration.py MBPO_workspace/tests/test_replay_isolation_and_mixing.py
python check_geometry10_components.py
```

Retain the installed compatible SB3 2.7.1/Gymnasium 1.2.2/PyTorch/PVLib dependencies. No new package is required. Do not install the repository-root legacy `requirements.txt` into the SB3 environment: it pins TensorFlow 1.13, Gym 0.12, NumPy 1.15 and Matplotlib 3.0. If `pip check` reports `simple-worm` requiring newer NumPy/Matplotlib, inspect `python -m pip show simple-worm` first; it is not the V1 package (`setup.py` defines `mbpo`). Do not blindly upgrade NumPy in the legacy mixed environment. Do not skip any failed physical or active-runtime check. Historical manual/instantaneous-target tests that assert endpoint gross-energy equality must be reviewed rather than silently weakened; this package updates the active native and managed validators.

## Numerical convergence gate — current Stage 4 contract

The active branch clock is 15 s integration, 300 s native weather/control,
195 decisions and 196 boundary timestamps. The class default and singleton
must agree. The Stage 4 certificate is schema 3 and is tied to the exact
physical source, dependencies, NSRDB dataset, uncertainty specification,
convergence script and active clock.

The managed certificate requires:
- at least 24 distinct TRAIN days;
- at least six dates in each meteorological season;
- at least four source years;
- at least two deterministic uncertainty draws (default IDs `0,1`);
- the complete canonical candidate grid `60,30,15,10,5,1` seconds plus the
  active integration resolution;
- the frozen engineering tolerances: 0.1% maximum daily relative gross-energy
  error, step-level absolute-energy p95 ≤ 0.05 Wh, and no action-reward ordering
  reversal for meaningful gaps ≥ 0.05 Wh.

Run from the repository root after installing the Stage 3/4 overlay:

```bash
SPEC=PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json

python geometry10_multirate_v1/verify_convergence.py \
  --uncertainty-spec "$SPEC" \
  --draw-ids 0,1 \
  --out multirate_convergence.json

python PostProcessing_MC_patch/tools/verify_mc_environment.py \
  --uncertainty-spec "$SPEC" \
  --convergence-report multirate_convergence.json \
  --out multirate_physical_audit.json
```

The convergence script selects TRAIN-only days by season. If the manifest
cannot provide the required source-year/season coverage, supply explicit
TRAIN-only dates with `--scenario-ids`. A nonzero exit means the installed
resolution did not pass. Never edit `clock`, `recommended_seconds`,
`installed_resolution_pass`, the result rows or the certificate digest by
hand. A 1 s reference is itself a numerical approximation, not exact physics.
The action-ordering test uses a finite set of probes and is not a global
optimality guarantee.

**Weather reconstruction remains conditional on the point-sample assumption.**
The code linearly reconstructs internal values between the native five-minute
boundary records and preserves the GHI closure residual. The convergence
experiment cannot determine whether a particular NSRDB product stores point
samples or five-minute interval averages. Confirm the semantics from the exact
product metadata. If the records are interval averages, use an
average-preserving reconstruction before interpreting the internal values as
physical weather. Internal interpolation does not create actual high-frequency
weather measurements.

The managed physical preflight independently checks the exact Geometry10
boundary features, UTC decision/response timestamps, 8-column midpoint weather
nodes, actuator movement, endpoint power, interval-average power and integrated
gross energy. It also runs repeated fixed-day/fixed-draw determinism checks and
a distinct second uncertainty draw. The managed `PV_experiments.train` entrypoint
reuses a preflight audit only when its full runtime/data/clock/spec/convergence
identity still matches; otherwise it runs the verifier and fails closed.

## Managed pilot — interpret SAC and MBPO gates correctly

Use a new experiment name after any source, clock, certificate or physical
preflight change. A completed run is immutable. The manager performs the
physical preflight automatically and will reject a stale schema-2 or
source-mismatched convergence report.

```bash
SPEC=PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json
NAME=geometry10_stage4_cpu_pilot

python -m PV_experiments.train \
  --name "$NAME" \
  --seeds 0 \
  --epochs 45 \
  --device cpu \
  --model-epochs 5 \
  --model-max-train-samples 5000 \
  --uncertainty-spec "$SPEC"
```

With the current 8,000-transition SAC warm-up, a 45-episode run contains
8,775 real transitions and schedules 1,550 SAC optimizer updates (2 updates
for each of the 775 post-warm-up real transitions). The model-fit cadence is
reached at four episode boundaries (42–45), but these are **scheduled fit
attempts, not guaranteed ensemble fits**.

Stage 2 requires at least eight active selection days and eight active
acceptance days within the 20% outer model holdout. That requires at least
16 distinct active holdout days, approximately 80 distinct historical days
under the nominal 20% split. Episodes can revisit the same weather day, so
80 episodes are not a guarantee of 80 unique days. A 45-episode run cannot
normally satisfy this gate; expect the ensemble to remain unfitted and the
synthetic pool empty. This is an intentional fail-closed behavior, not proof
that MBPO has learned or that its model is defective.

Therefore:
- treat 45 episodes as a CPU integration/SAC pilot and a check that MBPO
  correctly refuses unsupported synthetic data;
- inspect distinct training days, persistent selection/acceptance counts,
  fit attempts, model fits, accepted synthetic transitions and actual
  synthetic minibatch draws;
- do not weaken the Stage 2 gate to force a model fit;
- plan a longer pilot only after the physical preflight passes and enough
  distinct days have accumulated for both holdout roles;
- compare SAC and MBPO on matched seeds and weather realizations, reporting
  real interactions, distinct operating days, actual synthetic batch
  exposure, wall-clock time and paired net energy.

For a one-seed pilot, use the individual training, model and physical
evaluation representations. Do not request the complete paired learning or
sample-complexity analysis with only one seed. Multi-seed scientific claims
require paired seeds and a separate untouched test partition.

## Historical V1 verification status (not a Stage 4 certificate)

See `VERIFICATION.txt` and `TECHNICAL_SPEC.md`. The local offline test suite passed and the package compiles. The public source pins and principal transformation anchors were checked through the GitHub connector, but a full local checkout is unavailable here (DNS access failed), and the actual local SAC evaluator is absent remotely. PVLib, Gymnasium, Gym and SB3 are unavailable in this execution environment. Therefore the transformed complete files, local dry-run/application, actual PVLib vector parity, real NSRDB convergence, native training/checkpoint continuation, actual ensemble quality and end-to-end report generation are not yet executed here. This is a source-anchored implementation candidate with executable local acceptance gates, not a certified production release. The patch changes physical reward semantics intentionally; performance improvement is not guaranteed.
