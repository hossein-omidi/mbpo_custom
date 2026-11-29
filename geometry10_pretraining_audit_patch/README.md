# Geometry10 / MBPO pre-training audit correction

**Target repository:** `hossein-omidi/mbpo_custom`  
**Target branch:** `new-action-space-clean`  
**Exact source revision:** `12e4cfa13774ab357d40efb023c9b485c8e446fb`  
**Action contract retained:** `instantaneous_target_tilt_absolute_azimuth_relative_v1`

This is a minimal pre-training correction for the current Geometry10 branch. It is not a new controller, not a trajectory-shaping patch, and not a change to the SAC/MBPO algorithms.

## What changes

1. **MBPO synthetic-sample support handling.** The current `DynamicsEnsemble.predict_delta` clips sampled DNI, DHI and power deltas into `[0,1]`. In the supplied 100-episode pilot, raw weather predictions were outside the normalized support in approximately 32–34% of attempted rows, and raw power predictions were outside support in approximately 13–15%. Those samples were then silently projected onto the boundaries and accepted. The patch adds an explicit `clip_to_bounds` switch. The MBPO training path disables projection and rejects out-of-support synthetic transitions instead. Invalid rows are returned as `NaN` sentinels and must be excluded using the returned mask. The bounded projection remains available for the existing deterministic/diagnostic validation path.

2. **Explicit rejection accounting.** `episodes.csv` gains `model_support_rejected`, `model_invalid_prediction_rejected`, and `model_uncertainty_rejected`. Existing attempted/accepted/rejected and raw-outside counters remain. The configured 85/15 ratio is not forced: if fewer valid model samples are available, `mix_batches` naturally fills the batch with real samples.

3. **Geometry10 actuator contract validation.** Direct construction of a Geometry10 environment now requires the existing geometry-based movement-energy mode and verifies that the complete existing action domain can physically traverse within one control interval. With the current rates (1.5°/s tilt, 2°/s azimuth), the worst-case sequential movement is 150 seconds in a 300-second interval. This check does not restrict individual policy actions, add a slew limiter, or alter the reward.

4. **Checkpoint compatibility.** The dynamics schema advances from 5 to 6 and stores the action-semantics identifier. Old MBPO dynamics checkpoints must not be resumed under the new synthetic-sample semantics.

5. **Normalization test consistency.** The existing Geometry10 encoder clips DNI/DHI to the documented normalized `[0,1]` feature range, while it rejects power above `POWER_NORM`. The current unit test incorrectly expected DNI above 2,000 W/m² to raise. The patch corrects that test to match the implemented and pilot-inactive normalization behavior; it does not change the encoder.

## What deliberately does not change

- Ten-dimensional state and two-dimensional action.
- The current absolute-tilt / relative-azimuth action mapping.
- SAC actor, twin critics, target critics, Gaussian policy, tanh squashing, log-standard-deviation bounds, automatic entropy tuning, target entropy, alpha floor, gradient-norm clipping, optimizers or update equations.
- `gamma=1`, terminal masking, reward scaling, reward definition or actuator-energy equation.
- Five dynamics networks, three elites, model architecture, one-step rollout, 85% nominal real-data ratio, model-skill gate, model fitting schedule or optimizer update-to-data ratio.
- The approximate operational power envelope remains a **diagnostic only**. It is not used to reject samples because its isotropic, albedo and temperature assumptions are not a rigorous universal support set.
- No action smoothing, moving average, dead zone, reversal penalty, tracking target, trajectory filter, artificial action bound, or policy-dependent restriction is added.

The standard `tanh` in SAC is retained because it is the squashed-Gaussian action distribution for the bounded continuous action space. The physical tilt bound, circular azimuth wrapping, nonnegative PV power, and normalized observation-domain checks are also retained. They do not reshape valid policy trajectories.

## Install

Extract this folder directly into the repository root, or provide `--root` explicitly. The installer does not use Git status, does not create backups, does not start training, and does not modify remote repositories.

```bash
conda activate simple-worm
python geometry10_pretraining_audit_patch/install.py --root . --dry-run
python geometry10_pretraining_audit_patch/install.py --root . --apply
python geometry10_pretraining_audit_patch/install.py --root . --dry-run
```

The installer checks the exact source blob hashes for six modified files and fifteen unchanged dependencies, applies exact anchored transformations, compiles all proposed Python sources in memory, and performs 20,000 randomized action/actuator-contract checks. It recognizes only the exact postimage it creates. Unknown edits, a different commit, or a partial installation are refused. The final dry-run should report all six files as `already-installed`.

The patch is pinned to commit `12e4cfa...`. Do not apply it to the older `f123ed...` base used by the supplied template ZIP. The template is used for installation design only; this patch is generated for the current pilot branch.

## Verify after installation

```bash
python -m compileall -q mbpo SAC_workspace MBPO_workspace PV_experiments
python -m pytest -q tests/test_instantaneous_action_contract.py geometry10_tests/test_managed.py
python -m pytest -q tests/test_mbpo_full_day_compatibility.py
python check_geometry10_components.py
```

The NSRDB-backed integration tests require the local manifest and all referenced year CSV files. A skipped data-backed test is not a pass. The model-validation workflow continues to use bounded diagnostic predictions by default; the actual MBPO rollout path explicitly uses unprojected predictions plus support rejection.

## Required short pilot before long training

Use a fresh experiment name because the training source identity and dynamics checkpoint schema have changed. Keep the existing configuration and two paired seeds. A 100-episode run is the smallest scheduled pilot with checkpoints at episodes 50 and 100 and enough transitions to pass the 8,000-step exploration phase.

```bash
NAME=geometry10_support_audit_v2
python -m PV_experiments.train --name "$NAME" --seeds 0:1 --epochs 100 --device cpu --dry-run
python -m PV_experiments.train --name "$NAME" --seeds 0:1 --epochs 100 --device cpu
python -m PV_experiments.status --name "$NAME"
python -m PV_experiments.evaluate --name "$NAME" --mode smoke --draws 3
python -m PV_experiments.evaluate --name "$NAME" --mode validation --draws 3
python -m PV_experiments.evaluate --name "$NAME" --mode model
python -m PV_experiments.represent --name "$NAME" --kind collect --stage validation --scope representative --tag v2
python -m PV_experiments.represent --name "$NAME" --kind all --stage validation --with-trajectories --scope representative --trajectory-tag v2 --tag v2
python -m PV_experiments.advanced_report --name "$NAME" --kind all --stage validation --tag v2
```

Before authorizing a 2,000-episode run, verify:

- `model_support_rejected` is recorded and finite.
- The accepted synthetic pool still supplies a meaningful number of samples; if it does not, do not disable support checks to force 15% model data.
- No invalid transition enters model replay.
- Model validation and counterfactual checks complete.
- Periodic validation no longer shows a systematic collapse in net energy.
- Movement and trajectory metrics are collected for all intended validation days, not only the representative four-day subset.

A successful install or unit test does not establish that the policy has learned a good controller. The fresh pilot is the final gate before long training.
