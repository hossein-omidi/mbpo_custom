# Geometry10 SB3 Native Workflow V4 — Technical Specification

## 1. Scope

V4 is a source-guarded correction of the V3 native SB3 migration. It preserves the V3 architecture and project-level experiment protocol. It does not redesign the PV physics, Geometry10 observation, target-action semantics, factorized MBPO ensemble or the net-energy objective.

The target repository is `hossein-omidi/mbpo_custom`, branch `SB3`, base commit `65cfd5da23c6ef6c54c02829aca0f5eb8ae1d07b`, with the canonical V1 remaster receipt present. The user's local SAC evaluator is a required local dependency because it is absent from the public snapshot.

## 2. Colleague's V2 report: assessment

The supplied `SB3_MBPO_native_v2_reviewed_spec(1).zip` contains six Markdown documents. It is an architecture and migration specification, not an executable patch or installer.

Its central recommendations are sound:
- make `SAC.learn()` the only active SAC collection/training lifecycle;
- use stock SB3 replay for SAC-only;
- keep MBPO as a minimal replay/callback extension;
- retain the factorized PyTorch dynamics model and scenario-level holdout;
- migrate evaluation, checkpoint and audit consumers together;
- preserve true finite-horizon termination and scale real/synthetic rewards exactly once.

The report's first GJS criticism is explicitly corrected later in the same report. The current Bhattacharyya expression is a valid reverse-KL geometric-JS symmetrization; it is not the forward-KL version. V3's canonical profile leaves GJS filtering disabled, so V4 does not change it. If GJS is enabled in a separate experiment, the convention and independent KL-based test must be explicit.

The report recommends a single long `SAC.learn(195 * epochs)` call. V3 instead invokes native `SAC.learn(195, reset_num_timesteps=False)` once per episode transaction. This still delegates every real transition, replay operation and gradient update to SB3, preserves `_last_obs` across chunks, and allows the existing manager to commit post-update episode checkpoints. The outer manager no longer calls `env.step`, samples SAC minibatches or invokes `SAC.train`. This chunking is retained to minimize downstream checkpoint/reporting changes.

The report's actor-initialization concern is valid and is addressed in V4: SB3's default `log_std_init=-3` would start with much lower policy variance than the prior unconstrained log-standard-deviation head. V4 explicitly uses `0.0`. This is a migration candidate, not exact equivalence; initial action dispersion should be measured on representative Geometry10 observations.

## 3. Native RL ownership

### SAC-only
- `stable_baselines3.SAC`
- `SAC.learn()`
- stock SB3 `ReplayBuffer`
- stock actor, twin critics, target critics and automatic entropy tuning
- standard Adam optimizers
- native warm-up, replay sampling, Bellman updates and Polyak updates

### MBPO
- same native SB3 SAC lifecycle;
- one `ReplayBuffer` subclass that stores real transitions natively and holds a second native-backed synthetic pool;
- one callback that fits the existing ensemble and injects validated one-step samples at configured episode boundaries;
- 85% real / 15% synthetic when enough accepted model samples exist, otherwise use available synthetic rows and fill the batch from real replay;
- no external `mix_batches`, no supplied-batch SAC update bridge, no custom SAC loss, no custom SAC optimizer.

The ensemble remains a separate supervised-learning problem. Its PyTorch Adam optimizer and Gaussian NLL are not a second SAC optimizer.

## 4. Policy initialization and SAC configuration

- state dimension: 10;
- action dimension: 2;
- actor/critic hidden layers: 64, 64;
- activation: ReLU;
- twin critics: 2;
- learning rate: 3e-4;
- gamma: 1.0;
- tau: 0.005;
- target update interval: 1;
- batch size: 256;
- replay capacity: 50,000;
- learning starts: 8,000 real transitions;
- train frequency: one real environment step;
- gradient steps: 2 per real step after warm-up;
- entropy: `auto_1.0`;
- target entropy: -2;
- `log_std_init`: 0.0;
- no alpha floor;
- no custom SAC gradient clipping;
- CPU is the reference device.

The old minimum-alpha projection is intentionally removed because it is not part of standard SB3 automatic entropy tuning. This is a declared configuration change and must be considered when comparing with V1. Before long-run training, measure stochastic action dispersion for the native actor and the prior legacy actor on the same representative Geometry10 observation set; `log_std_init=0.0` is a closer initialization candidate, not an exact parameterization match.

## 5. Geometry10 observation/action contract

Observation:

\[
s_t=[DNI/2000,DHI/2000,P/2000,\beta/90,
\sin\phi,\cos\phi,z/180,\sin\psi,\cos\psi,\tau].
\]

The representation module remains an identity encoder with validation. The offline `PV_experiments/representation` package remains a reporting/trajectory pipeline. Geometry10 is not proven fully Markov because future weather and some thermal/meteorological variables are omitted. Preserve this POMDP/reactive-policy interpretation; do not silently add state variables during migration.

Action:

\[
a_t=(a_{\beta,t},a_{\gamma,t})\in[-1,1]^2
\]

\[
\beta_{t+1}=45(a_{\beta,t}+1),\qquad
\gamma_{t+1}=(\gamma_t+180a_{\gamma,t})\bmod360.
\]

The first component is absolute target tilt; the second is relative circular azimuth displacement. The action is a continuous-valued target command sampled once per decision interval, not a continuous-time control trajectory.

## 6. Unified sample-time contract

The reference episode has:
- 195 transitions;
- 196 timestamps;
- exactly 300 seconds between consecutive timestamps;
- `interval_hours = 1/12`;
- `gamma = 1`.

V4 validates all of these conditions against the actual physical environment before attaching native SAC. A 195-step episode with a different sampling interval is rejected.

Gross energy for one step is:

\[
E_t=P_{t+1}\frac{300}{3.6\times10^6}
=\frac{P_{t+1}}{12000}
\quad [\mathrm{kWh}],
\]

where \(P_{t+1}\) is in watts.

The final step returns `terminated=True`, `truncated=False`. The critic must not bootstrap past the daily horizon.

## 7. Linear time-invariant actuator energy

### Previous formulation

The existing simulator uses sequential axes and a shared active motor power:

\[
t_{\mathrm{move},t}
=
\frac{|\Delta\beta_t|}{\omega_\beta}
+
\frac{|\Delta\gamma_t|}{\omega_\gamma},
\]

\[
C_{\mathrm{move},t}
=
\lambda P_{\mathrm{act}}
\frac{t_{\mathrm{move},t}}{3.6\times10^6}
\quad [\mathrm{kWh}].
\]

This formula does not contain the five-minute decision interval. It uses movement duration, derived from angular displacement and actuator speed. It is already linear in absolute angular travel.

### V4 explicit per-degree formulation

V4 writes the same quantity as:

\[
C_{\mathrm{move},t}
=
\kappa_\beta|\Delta\beta_t|
+
\kappa_\gamma|\Delta\gamma_t|,
\]

\[
\kappa_\beta=
\frac{\lambda P_{\mathrm{act}}}
 {3.6\times10^6\omega_\beta},
\qquad
\kappa_\gamma=
\frac{\lambda P_{\mathrm{act}}}
 {3.6\times10^6\omega_\gamma}.
\]

The coefficients are constant kWh per degree. There is no `interval_hours`, `dt`, or sample-time multiplier in the movement-cost function.

With the current reference parameters:
- \(P_{\mathrm{act}}=30\) W;
- \(\omega_\beta=1.5\) deg/s;
- \(\omega_\gamma=2.0\) deg/s;
- \(\lambda=\texttt{movement_penalty}=1.0\);

the coefficients are:

\[
\kappa_\beta=5.5555556\times10^{-6}\;\mathrm{kWh/degree},
\]

\[
\kappa_\gamma=4.1666667\times10^{-6}\;\mathrm{kWh/degree}.
\]

For the maximum target displacement (90 degrees tilt and 180 degrees azimuth):

\[
t_{\max}=90/1.5+180/2=150\;\mathrm{s},
\]

\[
C_{\max}=90\kappa_\beta+180\kappa_\gamma
=0.00125\;\mathrm{kWh}=1.25\;\mathrm{Wh}.
\]

The 300-second interval remains relevant to:
1. gross PV energy integration;
2. confirming that the full target-action domain can physically complete within one control interval.

It is not a multiplier in actuator energy. `validate_target_actuation` retains the 150 s <= 300 s feasibility check.

### Important physical assumption retained

The simulator computes next-step power using the target pose and credits that power over the next five-minute interval. It does not integrate PV generation along the movement trajectory or subtract time spent moving from generation time. The actuator energy is charged separately. This is an explicit discrete-time approximation, not a continuous-time slew-integrated simulator.

The V4 algebraic refactor preserves the previous numerical movement costs exactly. Changing \(\lambda\), motor power, axis rates, simultaneous/sequential movement assumptions, or generation during slew would change the physical objective and requires a separate calibrated study.

## 8. Reward and scaling

Raw physical reward:

\[
r_t^{\mathrm{raw}}=E_t-C_{\mathrm{move},t}\quad[\mathrm{kWh}].
\]

The finite-horizon policy objective is:

\[
J(\pi)=\mathbb E_\pi\left[\sum_{t=0}^{194}r_t^{\mathrm{raw}}\right].
\]

Training reward is scaled by 100 exactly once using `TransformReward(Monitor(PVEnv))`. The monitor records raw physical reward. Synthetic pool stores raw kWh and applies the same factor once when native SAC samples the synthetic rows. All evaluation and reporting remain in raw kWh.

No VecNormalize or adaptive reward scaling is introduced.

## 9. Ensemble and MBPO

Retain the factorized one-step model:

\[
p(w_{t+1},P_{t+1}\mid s_t,a_t)
=
p_w(w_{t+1}\mid x_t^w)
p_P(P_{t+1}\mid s_t,a_t,w_{t+1}).
\]

Weather is exogenous to the tracking action. Power depends on the action and next weather. Keep five probabilistic members and three elites per factor, Gaussian NLL, bootstrap training, early stopping, whole-day sticky train/holdout roles, real-only fitting, train-only rollout starts, one-step synthetic rollouts, exact solar/pose/time reconstruction, support rejection, skill gate and generation expiry.

The canonical V4 baseline does not enable GJS. Existing reverse-KL/Bhattacharyya formulation remains available only as a separately specified experiment. Model disagreement is not a formal prediction-error bound. Stochastic support rejection changes the accepted synthetic distribution; validate accepted samples, not only clipped conditional means.

## 10. Checkpoints and continuation

- SB3 `model.save()` archive for policy, critics, target critics, entropy state and optimizers;
- SB3 `save_replay_buffer()` archive for native replay;
- MBPO/environment sidecar for ensemble state/optimizers, scenario roles, generation metadata, all RNG states and next auto-reset context;
- exported actor weights for existing release and periodic-evaluation identity checks;
- trusted local checkpoint loading only.

Because `DummyVecEnv` auto-resets terminal episodes, V4 retains the pre-next-reset scenario and simulator RNG states. On resume, SB3's forced reset replays the same next episode selection and initial state. Full NSRDB uninterrupted/resumed equivalence remains a required local test.

## 11. Installer integrity

The V3 installer had a fingerprint-order defect: paths appearing in both the base Git pin table and the canonical V1 postimage table were checked against the base Git blob first. V4 checks V1 postimage SHA-256 first for those paths and checks Git blob SHA-1 only for untouched base files. The audit-support base pin is corrected as well.

The installer:
- requires the canonical V1 receipt;
- rejects an existing V3 receipt rather than layering;
- verifies the local-only evaluator loader;
- compiles all transformed Python source before writing;
- applies files atomically and rolls back if a write fails;
- records a V4 receipt with postimage and unchanged-file hashes.

A fingerprint mismatch is a stop condition. Never edit the expected hashes to force installation.

## 12. Acceptance gates

1. Offline installer tests, including overlapping-fingerprint precedence.
2. Python compilation.
3. Gymnasium environment checker.
4. Actual 195 x 300-second physical grid validation.
5. Exact direct-simulator / Gymnasium adapter parity for state, action, raw reward and terminal semantics.
6. Per-degree cost parity with the previous motor-duration formula.
7. Native `.learn()` update, actor/critic/alpha changes, target Polyak update and finite parameters.
8. Native replay insertion and terminal observation correctness.
9. MBPO 85/15 replay composition and real-only ensemble fit.
10. Generation expiry and real fallback.
11. Native checkpoint and replay round-trip, including next reset reproduction.
12. NSRDB-backed managed run, periodic evaluation, model validation, release audit and representation.
13. A 45-episode one-seed integration pilot before multi-seed/long-run training.

Offline installer tests are not evidence of SB3 runtime or real NSRDB integration. Those must be run on the user's pinned `simple-worm` environment.
