# Geometry10 SB3/MBPO multirate V5 — implementation candidate

Target: `hossein-omidi/mbpo_custom`, branch `SB3`, commit
`e0392b65540d6e500bf4dace2239e8913e3c52a3` (V4.1-based native workflow).

This is an executable source-guarded installer, not a design document. It changes the
physical MDP and therefore requires a **fresh experiment**. No prior checkpoint
or evaluation can be reused. It does not change installed packages or require GPU.
The supported scope is the managed `PV_experiments` pipeline using native SB3.
Retired standalone/legacy training and evaluation programs are not migrated.

## Design

| Quantity | Value |
|---|---|
| Weather data interval | 300 s, native NSRDB rows |
| Control decision interval | 300 s |
| Physics quadrature resolution | at most 30 s by default, configurable at installation |
| Episode | 195 control decisions, 196 boundaries, 58,500 s |
| State/action | Geometry10 and continuous 2-D Box unchanged |
| Actuator | analytic tilt-first, then azimuth, then target hold |
| Power | same isotropic POA / PVWatts DC / SAPM temperature equations |
| Reward | integrated gross kWh minus physical motor kWh |
| SB3 | native learn, sampling, gradient updates, target updates and entropy unchanged |
| MBPO | 2 weather deltas, boundary-power delta, normalized interval-mean power |

Uniform composite midpoint quadrature uses the same exogenous time nodes for all
controllers and the gross-only upper reference. If requested numerical resolution
is not an exact divisor of 300, `ceil(300 / resolution)` equal-duration cells are
used. No weather or action samples are added to the RL replay on physics substeps.
The native weather profile is not modified: linear interpolation of the realized
five-minute weather is a reconstruction assumption, not new measured data. DNI
is zeroed at reconstructed nodes below the horizon. Solar geometry is cached per
scenario date, meteorology rebuilt after reset; no extra RNG draws. No future
weather is exposed to the policy. The actual NSRDB product time-label convention
must be confirmed before treating this reconstruction as field-calibrated.

The state power feature is instantaneous at the decision boundary. The five-minute
reward uses interval-average power. The real replay sidecar stores unscaled watts
at the corresponding ring slot; native SB3 real rewards and synthetic sampled
rewards retain the existing scale exactly once. Synthetic rewards use the model's
interval-mean prediction and analytically computed actuator cost, not endpoint power.
The same 195-step horizon and terminal flags are retained. The model skill gate
adds interval-power skill against persistence of the current boundary power.
Fresh dynamics scalers and GJS calibration are required for the fourth output;
old thresholds/checkpoints are incompatible. The first run should use the existing
canonical configuration, without enabling a new GJS profile.

MC power tables retain their established names but now represent **interval-average
DC W indexed by interval end**, not instantaneous boundary power. Rich trajectory
schema 2 includes boundary power, actual motor runtime and initial pose; R11 adds
boundary-power and motion-duration curves. R06 occupancy uses equal-duration
midpoint poses (movement and hold). The gross-only oracle is integrated on the
same grid. Model-validation schema 3 includes integrated energy, interval-mean
power prediction and coverage, and reward parity. New source/physics fingerprints
invalidate older artifacts. No code change to native SB3 optimizer or schedule.

## Install on your machine

Extract the folder into `patches/` inside the repo (or set P to its actual path).

```bash
cd ~/projects/PVLIB_Paper/mbpo_custom
conda activate simple-worm
export CUDA_VISIBLE_DEVICES=""
P="$PWD/patches/geometry10_multirate_v5"
python -m pytest -q "$P/tests/test_offline.py"
git rev-parse HEAD
git status --short
# optional: preserve the V4.1 branch; only if not already on your new branch
# git switch -c SB3-multirate-v5
python "$P/install.py" --root . --dry-run --integration-seconds 30
python "$P/install.py" --root . --apply --integration-seconds 30
python "$P/install.py" --root . --dry-run
```

The base commit must be present in your local Git object database and all tracked
active source files must match the pinned commit. The installer uses Git's actual
blob hashes, not manually entered hashes. A mismatch aborts without applying.
It checks every transformation anchor and compiles every changed Python postimage
before writing. Subsequent dry-runs verify the receipt. Do not rerun previous V4/V4.1
installers after this intentional migration. If you need 10 s or 5 s instead,
install with that resolution in a separate clean checkout of the same base (and
new experiment name); don't modify the receipt or silently change an existing MDP.

## Acceptance on your machine (mandatory)

```bash
python check_geometry10_components.py
python "$P/verify_physical.py" --root . --days 4
```

The second command checks direct/Gymnasium parity for 195 transitions on four
seasonal training scenarios, no early termination, identical resets and actions,
units, target pose, scalar/vector pvlib, sampled oracle, and 30/10/5-second energy
convergence. Defaults of 0.001 kWh/day and 0.0001 kWh/step versus 5 s are
provisional numerical tolerances, not empirical measurement error limits. Choose
resolution against the magnitude of the scientific performance differences you
intend to report. If the check fails, stop and investigate; don't weaken the test
merely to pass. Use `--days 1` for an initial quick local test.

## Managed CPU pilot, validation and all figures

The existing warm-up is 8,000 control steps; a 45-episode run is only an integration
smoke run. A 100-episode paired two-seed run is a more informative first pilot.
`run_pilot.sh` contains the complete workflow; it does not install anything.
Run it only after both acceptance tests pass:

```bash
NAME=geom10_multirate_v5_100ep_2seed DRAWS=3 bash "$P/run_pilot.sh"
```

The script uses 100 episodes, seeds 0 and 1, CPU, five ensemble epochs and 5,000
maximum training samples. Full validation uses the declared number of weather
draws. Representative trajectories keep computation modest. The complete figure
suite includes dataset/training/learning/evaluation/model and R01–R11, plus advanced
calendar and learning reports. Existing outputs are not overwritten. Use a new
experiment name for changed source, integration resolution, or training budget.
A fitted model and accepted synthetic experience are not guaranteed: inspect the
skill gate and actual synthetic minibatch fraction. If the optional advanced
learning report refuses a comparison due to insufficient valid checkpoints or
attainment data, preserve the underlying results and investigate that condition.
Do not use the test partition during development.

## Verification status

See `VERIFICATION.md`. This package passed dependency-light offline numerical and
installer tests. Source transformations were checked against the pinned source
anchors; the complete real repository, SB3/pvlib runtime and NSRDB data were not
available in the execution sandbox. It is not a certified production release.
The installer and local acceptance steps are the remaining execution gates.
