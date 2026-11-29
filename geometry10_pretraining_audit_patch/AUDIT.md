# Pre-training audit findings

## Scope and evidence

- Repository branch: `new-action-space-clean`, commit `12e4cfa13774ab357d40efb023c9b485c8e446fb`.
- Pilot: 100 episodes per run, 195 transitions/episode, 19,500 real transitions/seed, 8,000 initial random-exploration transitions, two seeds for SAC and two for MBPO.
- SAC/MBPO receive approximately 23,000 gradient updates per seed after warm-up (two updates per real transition).
- Periodic evaluation: 12 fixed validation days, one deterministic weather realization per checkpoint.
- Monte Carlo evaluation: 12 validation days, three weather realizations per day, two policy seeds.
- Raw trajectory archive: representative subset of four days, three draws, two seeds. The bundle manifest identifies these four selected raw days. The embedded trajectory manifest still says `scope=full` and lists 12 days; treat the bundle manifest and the actual NPZ inventory as authoritative for the included raw files. The derived switching summary is therefore a four-day representative analysis, not a complete 12-day movement analysis.

## Pilot performance

### Periodic deterministic validation

| Algorithm | Seed | Episode 50 | Episode 100 |
|---|---:|---:|---:|
| SAC | 0 | 0.919 | 0.762 |
| SAC | 1 | 0.932 | 0.820 |
| MBPO | 0 | 0.948 | 0.703 |
| MBPO | 1 | 0.899 | 0.748 |

Mean net energy in kWh/episode. All four runs deteriorate from episode 50 to episode 100. This is a reason not to extrapolate the current training configuration blindly to 2,000 episodes; it is not proof of a specific optimizer defect.

### Full 12-day / three-draw Monte Carlo validation at the final pilot checkpoint

| Controller | Mean net energy (kWh/episode) |
|---|---:|
| Fixed, no motion | 0.7823 |
| Instantaneous dual-axis astronomical | 1.0017 |
| SAC, seed 0 | 0.7552 |
| SAC, seed 1 | 0.8108 |
| MBPO, seed 0 | 0.6974 |
| MBPO, seed 1 | 0.7422 |

The astronomical controller is a dual-axis sun-pointing heuristic with movement cost. It is not the instantaneous POA oracle. The POA oracle is a separate gross-generation reference and has no actuator-cost interpretation.

### Representative four-day trajectory analysis

Across the included four representative days, three draws and two seeds:

| Controller | Tilt travel (°/day) | Azimuth travel (°/day) | Tilt reversals/day | Azimuth reversals/day |
|---|---:|---:|---:|---:|
| Astronomical | 155 | 264 | 2 | 1 |
| SAC | 3,040 | 7,103 | 104 | 97 |
| MBPO | 1,639 | 11,461 | 101 | 101 |

These are descriptive movement statistics, not a formal stability test. The policies were evaluated deterministically; the oscillation is therefore not simply evaluation-time action noise. The low azimuth command-boundary fractions (about 0.9% SAC and 5.7% MBPO in the representative set) do not suggest that tanh endpoint saturation is the main cause. The actor is issuing substantial relative azimuth commands: mean absolute normalized azimuth command is about 0.20 for SAC and 0.33 for MBPO, corresponding to roughly 36° and 59° mean absolute commanded offsets per step under the current 180° scale.

## Critical MBPO sample-generation finding

The existing model sample path performed two projections:

1. `DynamicsEnsemble.predict_delta` projected raw sampled DNI/DHI and power into `[0,1]`.
2. `StructuredFakeEnv.step` clipped the reconstructed next-state channels again.

The first projection is consequential; the second is redundant. In the 100-episode pilot:

| Diagnostic | Seed 0 | Seed 1 |
|---|---:|---:|
| Attempted model samples | 23,600 | 23,600 |
| Accepted model samples | 23,600 | 23,600 |
| Raw weather-outside rows | 7,964 (33.7%) | 7,558 (32.0%) |
| Raw power-outside rows | 3,561 (15.1%) | 3,102 (13.1%) |
| Approximate envelope violations among projected samples | 1,872 (7.9%) | 1,799 (7.6%) |

The weather and power counts overlap and must not be added as if they were disjoint. The approximate operational envelope is not a rigorous support set and remains diagnostic only. In the separate external one-step validation (2,340 real transitions per seed and 128 hierarchical predictive draws per transition), real operational-envelope violations were 0/2,340 for both seeds; predicted-mean violations were 52/2,340 for seed 0 and 95/2,340 for seed 1; hierarchical projected-sample envelope violations were 10,582/299,520 for seed 0 and 15,582/299,520 for seed 1. These are envelope diagnostics, not raw normalized-support rejection counts.

The model-fit skill gate passed in the pilot. External one-step power skill versus persistence was positive (0.119 for seed 0 and 0.389 for seed 1); counterfactual action-pair ordering agreement was 0.923 and 0.931, respectively. That does not establish that synthetic samples are harmless to the actor/critic. The current acceptance rate of 100% is misleading because raw out-of-support predictions were projected and accepted. The patch therefore rejects unprojected synthetic samples outside the normalized state support. It does not use the approximate power envelope as a hard filter.

## SAC nonlinearities and bounds audit

| Mechanism | Finding | Patch decision |
|---|---|---|
| `tanh` squashing | Standard squashed-Gaussian SAC action parameterization for Box actions | Retain |
| `log_std` clamp `[-20,2]` | Standard numerical range; archive does not include actor checkpoints/logging needed to measure clamp activation | Retain |
| Gradient norm clipping at 10 | Standard safeguard; pilot logs do not record pre-clip gradient norms, so activation rate is unknown | Retain |
| Automatic entropy tuning | Standard update; `min_alpha=0.001` | Retain |
| Alpha floor | `min_alpha=0.001`; final alpha values were 0.01159/0.01143 (SAC) and 0.01291/0.00626 (MBPO) for seeds 0/1 | Not binding in this pilot; retain |
| Input normalization | `geometry10.build` clips DNI/DHI into `[0,1]`; real irradiance saturation count is zero in the pilot. The current unit test incorrectly expected DNI above 2,000 W/m² to raise, while the implementation intentionally clips it; power above `POWER_NORM` is rejected. | Retain the encoder behavior and correct the test to match it |
| Physical tilt range and azimuth wrap | Required physical domain and circular coordinate handling | Retain |
| PV nonnegativity clamps | Physical numerical safeguards; valid values should not be affected | Retain |
| Dynamics output projection | High raw out-of-support rate; creates boundary mass in synthetic replay | Disable only for MBPO training samples; reject invalid rows |
| Approximate power envelope | Assumption-dependent diagnostic | Do not use as a hard rejection rule |

No change is made to SAC actor/critic architecture, loss equations, entropy tuning, reward, state, action semantics, exploration distribution, or policy trajectory. No smoothing, dead zone, reversal penalty, or trajectory-shaping function is introduced.

## Physical and pipeline checks

- The current action mapping is retained: absolute tilt target `45*(a_tilt+1)` and relative azimuth offset `180*a_az`, with circular wrap.
- The full action domain requires at most `90/1.5 + 180/2 = 150` seconds under the configured sequential actuator model; the control interval is 300 seconds. The added constructor check validates this physical contract and does not restrict the policy's action set.
- Real and fake environments continue to use the same pose transition, solar ephemeris, terminal clock and actuator-energy equation.
- The fake environment now requires the Geometry10 geometry movement-cost mode. This prevents a direct constructor from silently pairing Geometry10 target actions with the legacy movement-cost formula.
- The 10-dimensional state, 2-dimensional action, gamma=1 finite-horizon target masking, reward scaling, five-network/three-elite ensemble, one-step rollouts, 85% nominal real-data ratio, whole-day model split, and model-skill gate are retained.
- The existing DNI/DHI normalization clip is inactive on the supplied real pilot data (zero saturated real irradiance observations). The patch changes only the contradictory unit-test expectation; it does not change real-observation normalization.
- The patch bumps the dynamics checkpoint schema and tags the action semantics. A fresh run is required; old MBPO checkpoints are not compatible with the revised sample-generation semantics.

## What remains unresolved

1. The pilot demonstrates poor policy performance and severe representative-day movement, but does not identify a unique cause of SAC's policy oscillation. The deterministic actor is oscillatory; it is not caused by an evaluation-time noise process.
2. The current action contract uses a large relative azimuth action scale (up to ±180° per step). This is an existing action-space design choice, not a tanh bug. The patch deliberately does not change it or add a hand-designed movement limiter. It should be reconsidered only as a separate, preregistered action-space experiment if the clean SAC/MBPO pilot still fails.
3. The current PV energy model applies the new pose at the next discrete sample and assigns that sample's power to the full 5-minute interval, while charging movement energy for the transition. This is an explicit discrete-time approximation, not continuous integration of PV output during motor travel. The physical baseline audit found the full action-domain movement duration fits the interval, but the approximation should be stated in the paper.
4. `astronomical_action` points at the **decision-time** sun. `PVTrackingEnv.step` then advances the clock and evaluates reward at the next timestamp. The astronomical reference is therefore a reactive sun-pointing heuristic with a one-step ephemeris lag relative to the reward sample, not a next-timestamp sun-pointing controller. This does not affect SAC/MBPO training, but it affects the benchmark definition. Keep the existing baseline for continuity; if a next-timestamp tracker is also reported, add it as a separately named reference and regenerate cached reference/evaluation artifacts rather than silently replacing the current one.
5. The model-validation workflow retains bounded/projected predictive samples for its interval and envelope summaries. The new `episodes.csv` raw-support/rejection counters describe the actual MBPO training rollouts. Do not interpret the existing projected validation intervals as evidence that the raw model distribution stays inside support.
6. The 10D state omits ambient temperature, wind and albedo. The current power transition is therefore partially observed from the policy/model perspective. State expansion is outside this patch and contrary to the current fixed-state requirement.
7. The supplied hypothetical weather-uncertainty realization is a robustness scenario, not evidence that the uncertainty distribution is calibrated to measured forecast errors.

## Decision

Do not start the 2,000-episode run from the uncorrected code. Apply the patch, run the fresh 100-episode two-seed pilot, inspect support-rejection and actual synthetic-sample usage, and compare deterministic validation and full Monte Carlo net energy. If accepted model samples become too scarce, diagnose model calibration/uncertainty; do not restore silent clipping just to maintain a nominal 15% synthetic batch share.
