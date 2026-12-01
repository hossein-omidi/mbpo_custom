# Revision 2 — checkpoint test fixture correction

This archive supersedes `geometry10_stage5_7_final.zip` after the reported
local execution of 150 passing tests and one failing test. The prior installer
rolled back all six changes. This revision applies the same production changes
and the same four new tests, plus a source-guarded update to the existing
Stage 5 ensemble recovery test. Both test models now have three members and
two elites; distinct ordered subsets `[2, 0]` and `[1, 2]` are serialized and
restored. No production validation is relaxed. Expected local result: 151
passing tests, assuming the same baseline. The new fixture transformation was
syntax-checked, tested for idempotence and incompatible-source rejection on
exact reviewed statements, and compared to the prior installer. The complete
native suite has not been rerun here.

Stop any running pilot before applying this patch. Wait until its training
process exits; keep its output directory intact. Use a new immutable experiment
name (`pilot_g10_cpu_final_200_v2`) because the old pilot started after the
previous installer rolled back. Do not resume that run under changed source
fingerprints. No dependency changes are necessary for this correction.

# Geometry10 — final Stage 5–7 integration correction

**Reviewed branch:** `SB3-multirate-v1`  
**Reviewed commit:** `6d401ef97859de3beb4dbae7f92848fea11a9e7c`

This is an incremental patch for the branch that already contains Stages 1–4B
and the earlier Stage 5–7 CPU/recovery/readiness implementation. Do not reapply
those earlier packages. No GitHub writes were made. The installer does not
require a specific Git HEAD; it requires the inspected source contracts.

## Findings and scope

The production code already connects the model to native SB3 SAC 2.7.1:

1. `PV_experiments.train` launches the existing Monte Carlo trainer under a
   frozen experiment identity, dataset and uncertainty specification.
2. `PVEnv` adapts the physical Gym simulator to Gymnasium. Native SAC collects
   one 300-second control transition at a time; the physical simulator uses
   20 internal 15-second midpoint quadrature nodes and 195 transitions/day.
3. `MixedReplay.add` stores the real transition and independently checks the
   gross interval-energy, actuator cost, scaled reward and terminal contracts.
4. Native SB3 calls `EpisodeCallback._on_rollout_end` after real storage and
   before optimization. A scheduled refit occurs at the complete real day.
5. The ensemble fits only native real rows. Historical-day roles are sticky;
   model training, elite selection and independent model acceptance are
   separated. The model learns two weather deltas, endpoint-power delta and
   absolute interval-average normalized power. The weather model does not see
   actions. The power network is conditional on the state, action and next
   weather; it is teacher-forced during fitting and uses predicted weather in
   one-step rollout.
6. `MBPOTrainer._fit_and_rollout` generates one-step trajectories only from
   eligible real train-role origins and only after the existing skill gate.
   `StructuredFakeEnv` reconstructs solar ephemeris, panel target pose, time
   and terminal status; support-invalid samples are rejected, not projected.
   Its net reward is predicted interval-average power multiplied by the shared
   control-interval energy conversion, minus analytic movement energy.
7. The callback binds the current synthetic pool to `MixedReplay`. Its native
   SB3 sample method returns real and synthetic tensors in one shuffled batch,
   with synthetic rewards scaled once. SB3 itself updates twin critics, actor,
   entropy coefficient and target critics. The ensemble is not differentiated
   through SAC; model-generated targets enter the standard Bellman loss.

The native optimization is not disconnected. The principal remaining issue
was lack of a targeted regression proving the causal software dependence of
native critic gradients on ensemble-generated reward, plus two replay-accounting
issues:

- The configured full-day update count was used even on the first partial
  post-warm-up episode. Derive the exact update count from native timesteps
  and the learning-start budget before each episode. This is especially
  relevant to a model refit immediately before the final native update.
- `model_sample_draws_per_pool_item` divided by the end-of-day pool size. At a
  terminal refit the old pool may be replaced/cleared after it has already
  supplied samples. The new denominator is the largest pool actually available
  at an optimizer sampling call (`model_peak_sampling_pool_size`). This is
  an aggregate usage diagnostic, not a guarantee of an individual row's
  maximum reuse; native sampling is with replacement.

The new readiness checks also reject impossible fit/generation counts,
synthetic use before any accepted generation, pool-capacity violations,
incorrect aggregate reuse, and stale pools after skipped as well as rejected
refits. They report the realized synthetic draw fraction and accepted-fit
fraction. A restored ensemble must have exactly the configured number of
unique elites in each network group.

The patch changes **six existing files and adds one test file**:

- `SB3_workspace/replay.py`
- `SB3_workspace/workflow.py`
- `MBPO_workspace/src/dynamics.py`
- `PV_experiments/readiness.py`
- `MBPO_workspace/tests/test_stage5_training_recovery.py` (valid elite subset fixture; all recovery assertions retained)
- `MBPO_workspace/tests/test_stage6_readiness.py` (fixture adds required fields;
  previous assertions retained)
- `MBPO_workspace/tests/test_stage7_native_model_connection.py` (four test cases)

It does not replace native SAC, change the ensemble architecture, acceptance
thresholds, real/synthetic target ratio, state or action space, simulator, clock,
uncertainty specification, or dependency versions. The existing physical
certificate was recorded as passed at 15 seconds, with 24 days and two draws;
this patch does not change the physical-runtime source list. Local preflight
still verifies the certificate identity rather than relying on this statement.

## What the tests establish

The new integration test runs the actual `MBPOTrainer._fit_and_rollout`, native
rollout-end callback, `StructuredFakeEnv`, actual Gaussian network forward
passes, `MixedReplay.sample`, and SB3 `SAC.learn`. It supplies a controlled
model-fit result (using the existing numerical acceptance fixture) rather than
claiming that a randomly trained model passes a scientific gate. It initializes
two identical numerical histories and policies and changes only the Gaussian
interval-average-power mean. It requires the same states/actions/next states,
real replay, actual sample count and differing synthetic rewards and native
critic loss/Adam first moments. It explicitly checks terminal synthetic
geometry and interval energy. Another case verifies that an unsuccessful
model fit clears previously stored synthetic rows before native optimization.
The existing Stage 2 tests separately exercise actual neural fitting, day
partitioning, acceptance and rejection. Existing Stage 5 tests exercise native
checkpoint continuation and ensemble state recovery. The pilot is still required
to establish actual fit quality and consumption on real NSRDB data.

## Verification performed for the original candidate (prior to Revision 2)

- Fifteen exact source anchors matched once in the five current GitHub files.
- Python syntax compilation of the installer and new test module passed.
- Installer dry-run, apply, idempotence, exact-byte rollback, and rollback
  on a simulated failed regression status passed on compilable source fixtures.
- Nine isolated numerical readiness-accounting cases passed (including
  a cleared terminal pool and an aggregate budget violation).
- The complete native tests were NOT run in the preparation container:
  the repository is accessible through the GitHub connector, but a full local
  checkout, Gym/Gymnasium, SB3 and PVLib are unavailable here. No actual NSRDB
  pilot or long experiment was executed. The package is a source-reviewed
  final corrective candidate; it is accepted only when the local gates pass.

## Install in the existing repository

Extract the package in the root of the current branch. Preserve existing
working CPU dependencies; do not force-reinstall or install the legacy stack.

```bash
conda activate pv-experiment
cd ~/projects/PVLIB_Paper/mbpo_custom
python -m pip check
python -c 'import sys, torch, stable_baselines3, gym, gymnasium; assert sys.version_info[:2]==(3,11); assert torch.version.cuda is None and not torch.cuda.is_available(); assert getattr(torch.version,"hip",None) is None; assert stable_baselines3.__version__=="2.7.1"; assert gym.__version__=="0.26.2"; assert gymnasium.__version__=="1.2.2"; print(torch.__version__)'
python geometry10_stage5_7_final_v2/apply.py --root . --check --diff
python geometry10_stage5_7_final_v2/apply.py --root . --apply --verify
```

`--verify` runs the three active suites, including the new native optimizer
connection tests. A nonzero exit restores the original file contents. The
installer makes exact-byte backups and refuses ambiguous source anchors or
conflicting new files. Review `git diff --check` and `git diff --stat` after
successful installation. Manual rollback: `python geometry10_stage5_7_final_v2/apply.py --root . --rollback`.

The installer requires a source tree already containing the previous Stage 5–7
code. It does not silently adapt a pre-Stage-5 tree. The changed training source
fingerprint requires **new experiment names**; do not resume pre-patch training
under the new source. Reusing the physical certificate is fine only if the
existing physical verifier accepts its exact identity and chosen uncertainty.
If it fails, regenerate with the existing convergence CLI. Never edit the
certificate or override its checks.

## Stage 6 — real-data CPU pilot and recovery

Specify the intended uncertainty assumptions explicitly. Example only for a
scientifically intentional hypothetical 5% sensitivity experiment:

```bash
SPEC=PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json
PILOT=pilot_g10_cpu_final_200_v2
python PostProcessing_MC_patch/tools/verify_mc_environment.py --uncertainty-spec "$SPEC" --convergence-report multirate_convergence.json --out outputs/stage4_final_physical_audit.json
```

If the certificate is stale, regenerate it first and rerun the verifier:

```bash
python geometry10_multirate_v1/verify_convergence.py --uncertainty-spec "$SPEC" --draw-ids 0,1 --out multirate_convergence.json
```

Use the unchanged reference ensemble configuration. A 150-episode pause is
recommended here (rather than 50), since it gives more opportunity for the
independent-day acceptance gate to open before testing checkpoint recovery.
The pause must remain an existing checkpoint/evaluation boundary. It is not
a guarantee that the model has been accepted by then.

```bash
python -m PV_experiments.train --name "$PILOT" --seeds 0:1 --epochs 200 --device cpu --uncertainty-spec "$SPEC" --pause-after 150 --dry-run
python -m PV_experiments.train --name "$PILOT" --seeds 0:1 --epochs 200 --device cpu --uncertainty-spec "$SPEC" --pause-after 150
python -m PV_experiments.status --name "$PILOT"
python -m PV_experiments.train --name "$PILOT" --resume
python -m PV_experiments.evaluate --name "$PILOT" --mode smoke --draws 3
python -m PV_experiments.evaluate --name "$PILOT" --mode model --realization-id 0
set -o pipefail
python -m PV_experiments.readiness --pilot "$PILOT" | tee "outputs/paper_experiments/$PILOT/stage7_readiness.log"
```

Every pilot seed must demonstrate actual fits, independently accepted fits,
accepted rollouts, and synthetic rows consumed by native optimization. Reported
utilization may be substantially below the nominal 15% model share because
of the reuse budget, model-pool availability, and acceptance/rejection. A
blocked gate is evidence to investigate, not an instruction to relax the
thresholds. A longer pilot requires a fresh experiment name and unchanged
methodology. Examine validation-day policy energy, model diagnostics, and
actual synthetic draw fraction before approving the production run. This
software gate cannot establish that MBPO outperforms SAC or that the learned
model is a true physical model.

## Stage 7 — production and independent evaluation

After the pilot passes, choose a distinct production name. The following is
an example of the existing reference budget (five paired seeds, 2,000 days
per run), not an automatic launch from this package:

```bash
PROD=paper_g10_cpu_final_2000_v2
python -m PV_experiments.readiness --pilot "$PILOT" --production-name "$PROD" --seeds 0:4 --epochs 2000 --dry-run
python -m PV_experiments.readiness --pilot "$PILOT" --production-name "$PROD" --seeds 0:4 --epochs 2000
# If interrupted, repeat the last command with --resume.
python -m PV_experiments.evaluate --name "$PROD" --mode smoke --draws 3
python -m PV_experiments.evaluate --name "$PROD" --mode model --realization-id 0
python -m PV_experiments.evaluate --name "$PROD" --mode validation --draws 100
python -m PV_experiments.report --name "$PROD" --kind all --stage validation
python -m PV_experiments.represent --name "$PROD" --kind all --stage validation --tag v1
```

Use the independent final test split only once methodological decisions are
frozen, not to choose architecture or gate thresholds:

```bash
python -m PV_experiments.evaluate --name "$PROD" --mode test --draws 100 --confirm-test
python -m PV_experiments.report --name "$PROD" --kind all --stage test --confirm-test
python -m PV_experiments.represent --name "$PROD" --kind all --stage test --tag v1 --confirm-test
```

## Scientific limits

The 10-dimensional observation does not fully specify future weather or all
physical PV inputs (temperature, wind, GHI closure residual and recorded
albedo). Therefore the learned transition is a conditional approximation, not
an exact fully observed Markov kernel. The power distribution's reported
analytic variance is conditional on mean weather; stochastic rollouts do
propagate sampled weather into the power model. Its calibration and
counterfactual action ranking must be assessed separately; the acceptance
criterion tests observed actions and repeatedly used internal historical days,
not an untouched final policy test or formal guarantee of policy improvement.
The aggregate reuse cap is not a strict per-transition cap. The simulator's
15-second quadrature certificate tests numerical convergence under interpolated
five-minute weather, not measurement accuracy at 15-second resolution.

Do not change uncertainty, model architecture, physical clock, or hyperparameters
mid-experiment. Retain all failed/blocked pilot reports and use independent
validation before exposing test results.
