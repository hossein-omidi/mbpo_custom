# Geometry10 CPU long-training preparation — Stages 5–7

Reviewed branch: `SB3-multirate-v1`, commit `a898db29e8155b9409962460bb40c486e3a98359`.
The user's failed Stage 5 installation restored the Stage 4 baseline (142 passed, one failed on a literal import assertion). Apply this replacement **instead of** the rolled-back Stage 5 archive. It assumes Stages 1–4 and the Stage 4b actuator corrections already present in the passing 135-test baseline. Do not reapply historical installers.

## What changes

- Retains the exact architecture-test import in both trainers; imports the new exploration RNG helper separately. No regression check is removed or weakened.
- Restores the actual active SB3 action-space RNG and cross-checks complete native and exported MBPO replay snapshots. Retains ensemble, scaler, optimizer and elite checkpoint state.
- Preserves Geometry10, true day termination, 195 real transitions/day, multirate integrator, actuator objective, native SB3 SAC, independent-day model selection and acceptance, and mixed replay.
- Requires CPU-only PyTorch; freezes dependency manifests and explicit weather uncertainty assumptions. Retains existing numerical dependency constraints, not a mandatory new Torch version.
- Adds `--pause-after` for managed training. It is an absolute scheduled checkpoint/evaluation boundary strictly before the frozen final epoch. It pauses each selected SAC/MBPO run without falsely completing the experiment or introducing extra evaluations. Resumption verifies the pause checkpoint and records its history prefix; completed metadata seals the recovery receipt.
- Adds `PV_experiments.readiness` to audit complete paired pilots and gate an explicit production launch. It verifies optimizer schedules, finite metrics, energy identity, train-only collection, mixed replay counts, real model acceptance evidence, recovery receipts, physical smoke evaluation and external model diagnostics. It refuses to certify an MBPO pilot that has no accepted model or no synthetic samples consumed. It compares production source, installed dependency versions, data, uncertainty and model settings against the accepted pilot.
- No test partition is exposed during the pilot. Long-run reporting and representation reuse the existing commands. There is no new learner or simulator.

## 1. Environment and installation

Work from the repository root with no training jobs running. Keep the existing `pv-experiment` environment if it already passes. Do not install root `requirements.txt`, legacy `environment/pv-env.yml`, TensorFlow, Ray, CUDA packages or `simple-worm`. Keep both Gym 0.26.2 and Gymnasium 1.2.2.

Extract this ZIP into the repository root. For the existing environment:

```bash
conda activate pv-experiment
python -m pip check
python geometry10_stage5_7_cpu_ready/apply.py --root . --check
python geometry10_stage5_7_cpu_ready/apply.py --root . --check --diff
python geometry10_stage5_7_cpu_ready/apply.py --root . --apply --verify
```

The full active regression suites are `SAC_workspace/tests`, `SB3_workspace/tests`, and `MBPO_workspace/tests`. Historical installer snapshots and legacy tests are not silently treated as modern active tests. If verification fails, the installer restores pre-install source bytes, subject to rollback safety checks. The user had 135 baseline tests; the replacement retains the eight Stage 5 cases and adds four Stage 6 cases (expected 147 if the baseline is unchanged).

After applying, synchronize direct dependencies without a forced upgrade:

```bash
python -m pip install -r MBPO_workspace/requirements-mbpo.txt
python -m pip check
python -m pytest -q -ra SAC_workspace/tests SB3_workspace/tests MBPO_workspace/tests
```

`requirements-mbpo.txt` includes the SAC requirements. The existing working CPU Torch installation is not forcibly replaced. For a fresh environment only, apply without `--verify` first, create `conda env create -f environment/pv-experiment.yml`, activate it, install a CPU wheel first (`python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.3,<3'`), then install the MBPO requirements and run the complete suite. SB3 must resolve its own compatible Torch requirement; if an existing CPU installation does not meet it, install a compatible CPU wheel first rather than letting an ordinary PyPI install pull a GPU wheel.

Verify the installed packages:

```bash
python - <<'PY'
import sys, torch, numpy, pandas, scipy, pvlib, gym, gymnasium, stable_baselines3
from SB3_workspace.policy import require_cpu_runtime
assert sys.version_info[:2] == (3, 11)
require_cpu_runtime('cpu')
assert gym.__version__ == '0.26.2'
assert gymnasium.__version__ == '1.2.2'
assert stable_baselines3.__version__ == '2.7.1'
for m in (torch,numpy,pandas,scipy,pvlib,gym,gymnasium,stable_baselines3): print(m.__name__,m.__version__)
print('CPU runtime: PASS')
PY
```

Record the exact resolved environment outside the source package if desired (`python -m pip freeze > <new output path>`). Do not change dependencies or code during a frozen experiment. New source/dependency fingerprints mean that experiments created before this patch may be deliberately incompatible. Do not change their saved identity files; use new names.

Manual rollback (before any new training):

```bash
python geometry10_stage5_7_cpu_ready/apply.py --root . --rollback
```

## 2. Physical convergence (Stage 4 gate)

Select the intended uncertainty file explicitly. The following example is ONLY the repository's hypothetical sensitivity scenario, not a measurement-calibrated uncertainty model. Replace it with your intended physical assumption file if different.

```bash
SPEC=PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json
python geometry10_multirate_v1/verify_convergence.py \
  --uncertainty-spec "$SPEC" --draw-ids 0,1 --out multirate_convergence.json
```

A previous certificate can be reused only when accepted by the current verifier for the exact physical sources, dependencies, dataset and uncertainty assumptions. Regenerate it after changes affecting that identity (including Stage 4b or package versions). Do not manually edit a certificate to pass. The manager runs its own preflight automatically; do not use `--skip-verification` to bypass checks. If the installed resolution fails, stop and resolve it before training.

## 3. Stage 6: paired CPU pilot and real recovery

Use **new unique names**. A five-episode smoke does not cross the reference warm-up of 8,000 real interactions. The proposed pilot is 200 complete days for each algorithm and each of two seeds, using the unmodified reference model configuration. This budget is a proposed pilot, not a guarantee of accepted models. The eight-day-per-partition requirement and stochastic reward skill gate are unchanged. The pause at day 50 is after warm-up and at a normal checkpoint/evaluation boundary.

```bash
PILOT=pilot_g10_cpu_200_v1
python -m PV_experiments.train --name "$PILOT" --seeds 0:1 --epochs 200 \
  --uncertainty-spec "$SPEC" --device cpu --pause-after 50 --dry-run
python -m PV_experiments.train --name "$PILOT" --seeds 0:1 --epochs 200 \
  --uncertainty-spec "$SPEC" --device cpu --pause-after 50
python -m PV_experiments.status --name "$PILOT"
# All four runs should be paused at the scheduled boundary. Restart the manager:
python -m PV_experiments.train --name "$PILOT" --resume
python -m PV_experiments.status --name "$PILOT"
python -m PV_experiments.evaluate --name "$PILOT" --mode smoke --draws 3
python -m PV_experiments.evaluate --name "$PILOT" --mode model --realization-id 0
python -m PV_experiments.readiness --pilot "$PILOT"
```

If a pause invocation is interrupted before all four runs pause, rerun with the original name, `--pause-after 50 --resume`. Already committed pauses are discovered automatically. After all runs pause, omit `--pause-after` on resume. A missing pause receipt or mismatched history remains a blocker for pilot readiness; do not fabricate one. If a failure occurs before an epoch-zero checkpoint exists, inspect the incomplete directory and use a new name rather than inventing a checkpoint.

The readiness gate requires: two completed paired seeds, correct committed history and update count, valid energy identities and finite training metrics, train-only real data, real checkpoint recovery after warm-up, actual fitted and accepted ensembles, nonzero accepted synthetic transitions and nonzero synthetic SAC samples for **each** MBPO seed, and provenance-verified physical smoke plus external model diagnostics. It does not require MBPO to outperform SAC in a short pilot. If a model is rejected, the original training code falls back to real-only replay; a pilot with no demonstrated synthetic contribution is blocked, not automatically tuned or artificially passed.

If model skill does not pass, inspect the per-seed readiness report, independent-day counts and the model diagnostic summaries; distinguish insufficient coverage from true predictive skill failure. A larger pilot must have a new immutable name and repeat the same protocol; do not relax the gate to obtain a pass.

## 4. Stage 7: long-term scientific experiment

Only after readiness reports `passed`, launch production with a **separate immutable name**, same uncertainty, source/dependency and data identity, and unchanged reference hyperparameters. Proposed production: five paired seeds, 2,000 days per run.

```bash
PROD=paper_g10_cpu_2000_v1
python -m PV_experiments.readiness --pilot "$PILOT" --production-name "$PROD" \
  --seeds 0:4 --epochs 2000 --dry-run
python -m PV_experiments.readiness --pilot "$PILOT" --production-name "$PROD" \
  --seeds 0:4 --epochs 2000
```

After an interruption, repeat the production command with `--resume`. The manager discovers completed runs and resumes incomplete runs from their own `latest.pt` only; no pilot replay or weights are reused in production. Keep environment and all code/data unchanged during the production experiment. The default 50-episode checkpoint interval is retained. An unexpected interruption can require repeating uncommitted interactions; the existing history recovery ledger accounts for known repeated transitions.

Outputs: `outputs/paper_experiments/<name>/` (run directories, checkpoints, logs, evaluation/report/representation results). Monitor with `python -m PV_experiments.status --name "$PROD"`.

Once **all** production seeds complete:

```bash
python -m PV_experiments.evaluate --name "$PROD" --mode smoke --draws 3
python -m PV_experiments.evaluate --name "$PROD" --mode model --realization-id 0
python -m PV_experiments.evaluate --name "$PROD" --mode validation --draws 100
python -m PV_experiments.report --name "$PROD" --kind all --stage validation
python -m PV_experiments.represent --name "$PROD" --kind all --stage validation --tag v1
```

Review validation, predeclare final reporting decisions and freeze method choices before opening the test partition. Final evaluation (explicit approval):

```bash
python -m PV_experiments.evaluate --name "$PROD" --mode test --draws 100 --confirm-test
python -m PV_experiments.report --name "$PROD" --kind monte-carlo --stage test --confirm-test
python -m PV_experiments.represent --name "$PROD" --kind all --stage test --tag v1 --confirm-test
```

Optional separate rich trajectory collection/representation (expensive, representative scope by default):

```bash
python -m PV_experiments.represent --name "$PROD" --kind collect --stage test --trajectory-tag v1 --scope representative --confirm-test
python -m PV_experiments.represent --name "$PROD" --kind trajectories --stage test --trajectory-tag v1 --scope representative --tag v1 --confirm-test
```

Do not repeatedly inspect test results to tune the model. Report paired independent seed variability and day-level variability; 100 weather realizations are not 100 independent historical days. Actual long-run scientific performance and superiority are not established by this preparation patch.

## Verification limits

The prior user execution demonstrated 142 passing tests and one formatting-sensitive architecture failure. The replacement corrects that import without altering the test. The delivered Python syntax, the exact logged MBPO trainer's pause transformation and idempotence, the inspected child workflow transformation, two pure history-audit tests and a mocked actual MBPO train-loop pause/resume test have been checked in isolation. This environment has no full checked-out repository or SB3/Gym/NSRDB runtime; the full post-patch suite and real training/evaluation cannot be claimed as executed here. The local `--apply --verify`, current physical convergence, real pilot, and production acceptance gates are mandatory. Do not treat Stage 6 or Stage 7 as empirically completed until their outputs exist and pass the checks.
