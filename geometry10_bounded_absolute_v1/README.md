# Geometry10 bounded absolute joint-position MDP — V1

Reviewed base: `hossein-omidi/mbpo_custom`, branch `SB3-multirate-v1`, commit `84b795ebe8d967421979917132907bbda46acf4d`.

This is a **new experimental MDP**, not a checkpoint migration. The package is a source-anchored patch generator/installer. It reads your actual files, validates the old anchors and generates an ordinary unified Git patch on request. It does not depend on the exact Git HEAD, change the remote repository, install dependencies, alter historical datasets or delete previous experiments. It fails before writing if a source anchor has changed or an active one-argument `hold_action` call remains. `--apply --verify` restores original source bytes if a test or installation fails. The backup is intentionally retained after success for guarded rollback.

## Physical and scientific contract

- Keep native SB3 `Box(-1,1,(2,),float32)` and the existing 10-dimensional observation.
- Absolute targets: tilt = 45*(a0+1), azimuth = 180+135*a1. Physical positions are 0–90 and 45–315 degrees respectively. Both target coordinates are independent continuous actions. No clipping of a policy to an ad hoc tracking trajectory; invalid commands are rejected. Only endpoint floating-point roundoff is clipped/snap-corrected.
- Direct non-circular mechanical displacements = target minus current. The maximum sequential motion is 90/1.5 + 270/2 = 195 seconds, under 300 seconds. A constant command no longer produces accumulating rotations. Repeated changes between targets can still yield large daily total absolute travel; total travel is not a position.
- Sun azimuth follows pvlib east-of-north convention. At latitude 40.72 degrees N, the approximate geometric annual daylight envelope is 58.4–301.6 degrees. The 45–315 sector is a proposed hardware assumption, not measured hardware limits. It contains ordinary sun-facing targets at this site. Local test checks a whole 2024 year on the 5-minute ephemeris grid with pvlib; actual boundary and integration-node solar positions are checked for every prepared day. If daylight sun falls outside the range, fail rather than clip the astronomical baseline.
- A fixed sector does **not** make every exploratory orientation front-facing. pvlib v0.13.1 calculates `poa_direct = max(DNI*cos(AOI),0)`. Rear-facing direct beam earns zero; diffuse and ground reflection remain physical. No artificial tracking rule, no mandatory sun-facing projection, no privileged weather. For strict AOI <= 90 at every target, a different state-dependent constrained action MDP is required. That would change hold feasibility and the comparison protocol and is deliberately not included.
- Fixed mounting uses exact two-coordinate hold and zero motor consumption; darkness holds in astronomical tracking. Both feasible baselines and learned policies use the same domain and finite-rate path. The unconstrained instantaneous gross oracle remains only an upper reference, never a feasible net controller.
- Weather/power ensemble still uses native training, and `StructuredFakeEnv` uses the common `pose_transition` and analytic motor energy. Both learned algorithms preserve original entropy, reward, optimizer, replay and model acceptance settings. No model acceptance relaxation.
- Model counterfactual catalogue uses independent joint probes, interior movements toward each stop, and upper/lower azimuth endpoints. Distinct endpoint reward contrast replaces the obsolete halfturn contrast. Producer, scientific validator and metric definitions use matching names.
- R01/R11 show direct bounded mechanical azimuth, not cumulative winding. R02 labels normalized absolute targets; R10 remains executed travel. Stored rich telemetry verifies normalized actions, actual positions and signed displacements. `daily_effort_and_oracle.csv` adds response-boundary daylight front-facing fraction, DNI-weighted front-facing fraction and DNI-weighted cosine projection. These are boundary orientation diagnostics, not interval-energy estimates. Missing denominator is reported as unavailable. Do not compare old and new angle paths using the same output tag.
- A new ACTION_SEMANTICS value is propagated through the existing replay, model, policy and experiment identity mechanisms. Explicit mechanical range/path is recorded in `resolved_mdp.json`. Old experiments and checkpoints cannot be reused under the new MDP; retain their original code and convergence certificate in a separate branch/worktree.

## Install once

Finish/stop active training and evaluation processes. Preserve your old Git branch and output directories. Extract this folder into your repository root, then:

```bash
conda activate pv-experiment
cd ~/projects/PVLIB_Paper/mbpo_custom
# Create a distinct experimental branch; do not overwrite the old one.
git switch -c SB3-bounded-absolute-v1
PATCH=geometry10_bounded_absolute_v1/apply.py
# Read-only anchor/syntax check; also emit a standard Git patch for this checkout.
python "$PATCH" --root . --check --write-patch geometry10_bounded_absolute_v1.patch
git apply --check geometry10_bounded_absolute_v1.patch
# Apply via the transactional installer, NOT git apply a second time.
python "$PATCH" --root . --apply --verify
```

If a verification step fails, the installer rolls back its source changes. Inspect the exact traceback; do not bypass the suite. If the branch diverged since review, the anchor check may fail before mutation. The installer does not claim compatibility with arbitrary future source changes. Archived historical migration tests outside the active workspace suites are not a supported current-MDP test suite.

`--verify` runs the existing active SAC/SB3/MBPO regression suites, the focused geometry schema tests, baseline integration tests, scientific representation checks and two dense/real-physics angular tests. The seven new tests cover repeat-command invariance and inverse mapping, complete mechanical domain and both direct paths, real/fake geometry and motor cost parity, bounded telemetry, daylight guard, pvlib site/beam, and native counterfactual catalogue and astronomical controller. Existing test fixtures for old relative-action semantics are changed to test the new contract, rather than skipped. Real-data tests can skip if the NSRDB data is absent; such a skip is not end-to-end verification.

## Mandatory re-certification before training

The source changes invalidate your previous physical convergence and environment audit. Keep old certificates for old experiment reproducibility. Use the same frozen uncertainty assumption for the new experiment unless making a separate study.

```bash
SPEC=PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json
# Preserve both old reports outside the active filenames (or in the old worktree).
cp -n multirate_convergence.json multirate_convergence_relative_archived.json
if [ -f multirate_physical_audit.json ]; then
    cp -n multirate_physical_audit.json multirate_physical_audit_relative_archived.json
fi
python geometry10_multirate_v1/verify_convergence.py \
  --uncertainty-spec "$SPEC" --draw-ids 0,1 --out multirate_convergence.json
python PostProcessing_MC_patch/tools/verify_mc_environment.py \
  --uncertainty-spec "$SPEC" --convergence-report multirate_convergence.json \
  --out multirate_physical_audit.json
```

Both must pass. If 15-second quadrature is not certified for the new longer motion paths, do not relax error thresholds or launch training. Inspect the recommended finer quadrature result; recertify after changing the integration resolution if justified. Training automatically runs its managed preflight again.

## Experiment sequence

Use existing runner V2 with fresh names. First verify software wiring with the quick smoke. A five-episode smoke is untrained (975 < 8000 initial interactions); do not infer policy or ensemble convergence. Next run one seed with 60 episodes for 7,400 native updates. The independent-day gate may still defer ensemble fitting at 60. The 200-episode paired pilot is the proper first learned-model comparison.

```bash
Q=./pv_experiment_runner_v2/quick_pv.sh
R=./pv_experiment_runner_v2/run_pv_experiment.sh
bash "$Q" smoke bounded_abs_smoke_v1
bash "$R" --name bounded_abs_optimizer_v1 --profile smoke --epochs 60 --seeds 0 \
  --hypothetical --evaluation full --draws 3
bash "$Q" pilot bounded_abs_pilot_v1
# Only after the new pilot actually passes readiness and shows useful performance:
PV_PILOT=bounded_abs_pilot_v1 bash "$Q" long bounded_abs_production_v1
```

The 60-episode command is optional and is an early diagnostic, not sufficient for final performance. Existing quick runner defaults remain unchanged; no edits to runner or training hyperparameters. Do not resume a relative-action experiment with this patch. Only use `--resume` within the same frozen new MDP/name.

Inspect physical net energy, actual tilt and azimuth travel, motor costs, front-facing/beam-projection diagnostics, alpha and critic loss, fitted-model status, independent-day acceptance, counterfactual regret and actual synthetic replay. Compare SAC and MBPO on the same bounded domain. To compare the new action design against the former relative formulation, run the two MDPs in separate branches with matching seeds, training budgets, weather and hardware assumptions; explicitly identify that the physical domain has changed. Do not claim model-based sample savings from equal fixed training lengths or from synthetic replay proportions. Measure confirmed common-target attainment.

## Rollback

Stop all running processes first. Only use rollback while the patched files are unchanged since installation:

```bash
python geometry10_bounded_absolute_v1/apply.py --root . --rollback
```

This restores exact original source bytes and removes only the newly added test file. It does not restore the regenerated root-level convergence report; retain the old report and restore it from the old worktree/archived copy before using the old MDP. It never removes experiment outputs. Do not rollback into a modified checkout blindly; the rollback hashes prevent overwriting later source edits.

## Verification boundary

- Reviewed the named GitHub revision and checked the exact original production/test source anchors (96 checks); all matched.
- Inspected pvlib 0.13.1 source: https://pvlib-python.readthedocs.io/en/v0.13.1/_modules/pvlib/irradiance.html (nonnegative front-surface direct POA). Existing PVWatts/SAPM backend remains unmodified.
- Installer and new regression file compile successfully; five data-free numerical tests passed in an isolated harness containing the proposed geometry/motion code and the reviewed unchanged numerical helpers. The harness is not a full native SB3 run.
- The full Git checkout cannot be cloned into this execution container (network/DNS restriction); it lacks the repository's pvlib, Gymnasium, Gym and SB3 runtime and NSRDB dataset. Consequently the whole-checkout transformation, actual pvlib annual test, native end-to-end regression, real-data convergence and physical preflight have not been executed here. Local `--check`, `--apply --verify`, and re-certification are required. No claim of already-certified 15-second convergence, trained optimality, or MBPO superiority is made.
