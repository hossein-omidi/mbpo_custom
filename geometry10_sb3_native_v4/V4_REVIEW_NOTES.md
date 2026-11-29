# V4 review notes

## Verdict on the colleague's package

`SB3_MBPO_native_v2_reviewed_spec(1).zip` is a specification package, not an executable patch. Its core architecture recommendations are valid and largely agree with V3. V3 already implements native `SAC.learn()`, native SAC replay, an MBPO replay extension, a pre-update rollout-end callback, native SB3 save/load and the existing downstream checkpoint/report contract.

The report's GJS discussion corrects itself: the current Bhattacharyya expression is a valid reverse-KL geometric-JS symmetrization. V3 disables GJS in the canonical profile, so no GJS formula change is required for this migration.

The report's actor-initialization point is valid: SB3's default `log_std_init=-3` is a materially lower initial standard deviation than the prior unconstrained output head. V4 makes `log_std_init=0.0` explicit, records it in the checkpoint spec and tests the initialized bias. It is a closer candidate, not exact weight/distribution equivalence; measure initial action dispersion before committing to a long run.

The recommendation to run one uninterrupted `SAC.learn(195*epochs)` is not a correctness requirement. V3's episode-sized calls to native `SAC.learn(195, reset_num_timesteps=False)` preserve native step collection, warm-up, replay, gradient updates and `_last_obs`, while allowing the project manager to commit post-update daily checkpoints. The outer loop does not perform manual RL collection or SAC optimization. V4 retains this lower-risk integration.

## Critical V3 installer defect

The V3 installer checked base Git blob pins before checking canonical V1 postimage SHA-256 values. Some source paths are in both tables. A valid V1-installed source file can therefore fail the base-commit check before the installer reaches the correct V1 postimage check. The V3 `audit_support.py` base pin also contained a malformed hash.

V4 fixes the precedence:
- if a path has a V1 postimage pin, validate that SHA-256 first;
- otherwise, validate its base Git blob SHA-1.

V4 includes a regression test that deliberately makes the overlapping base pin disagree while the V1 postimage matches. It also refuses to layer over a V3 receipt.

## Reward review

The previous actuator formula was already linear in angular displacement and did not multiply by the five-minute interval. It calculated motor energy from motor power times sequential movement duration. V4 exposes the same formula as constant kWh-per-degree coefficients and records them in `resolved_mdp`. The numerical cost is unchanged for the existing actuator parameters.

For the current defaults:
- \(k_{\mathrm{tilt}}=5.5555556\times10^{-6}\) kWh/degree;
- \(k_{\mathrm{azimuth}}=4.1666667\times10^{-6}\) kWh/degree;
- maximum move time = 150 s;
- maximum movement energy = 0.00125 kWh.

The 300-second interval is used for gross PV energy and actuator feasibility, not movement-cost scaling. Continuous Box actions are continuous-valued setpoints at discrete five-minute decisions, not a continuous-time control trajectory. The existing next-target-pose power approximation is retained and documented.

## What remains unverified

No V4 code has been installed into the user's local repository. The offline installer tests and source transformations were run in this review environment. The pinned SB3/Gymnasium runtime, local NSRDB data, local-only evaluator and full end-to-end checkpoint/evaluation/representation workflow must still pass locally.
