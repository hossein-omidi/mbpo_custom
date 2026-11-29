# Geometry10 SB3 + structured MBPO remaster v1

In-place patch candidate, targeted to the exact source provenance of `geometry10_sac_standard_v2_200ep_2seed.zip` (instantaneous-target action semantics). **Read TECHNICAL_SPEC.md before training.** This package does not claim successful SB3 execution or full NSRDB integration in the authoring runtime. These are explicit local acceptance gates.

## Apply to your actual repository

Extract the ZIP at the root of `mbpo_custom` so the directory `geometry10_sb3_mbpo_remaster/` is present. Use your existing `simple-worm` environment. Do not apply to the old `PostProcessing` incremental-action source or another source fingerprint. No backup directory, no remote mutation, no training or deletion by the installer. Existing manual `SACAgent` is renamed and retained as `LegacySACAgent` for historical reference; active managed learning always uses native SB3. New files are added to existing packages, not to another project workspace.

```bash
conda activate simple-worm
cd ~/projects/PVLIB_Paper/mbpo_custom
P=geometry10_sb3_mbpo_remaster
python "$P/install.py" --dry-run --profile canonical
python "$P/install.py" --apply --profile canonical
python "$P/install.py" --dry-run --profile canonical
python -m pip install -r "$P/requirements-sb3.txt"
python -m pip check
```

The installer checks all active training source fingerprints from the previous pilot. If your working source has changed, **stop and do not edit the pins or force the patch**. The mismatch output is an actionable list of source paths/hashes. The complete current source tree is needed to adapt safely to a different revision. On successful application, the receipt identifies the precise installed profile and postimages. Repeating the same dry-run verifies those postimages. Atomic per-file writes and rollback on caught write exceptions are provided; no guarantee against machine/process failure mid-install.

`--profile canonical` (default) is the controlled first migration. `--profile gjs` enables the independent whole-day calibration gate. Both profiles include native SAC, SB3-backed replay, model primitives and model-generation expiry. To compare profiles, apply each to a pristine matching source checkout/branch, keep their experiment names distinct and preserve provenance. Do not attempt to switch profile in an already installed tree or resume an old checkpoint. The installer does not create any duplicate workspace. This profile mechanism deliberately does not pretend the current manager exposes a GJS CLI switch.

## Local verification — required before pilot

Run from the actual patched repository root:

```bash
python -m compileall -q mbpo SAC_workspace MBPO_workspace PV_experiments
python -m pytest -q "$P/tests/test_math_offline.py" "$P/tests/test_installer.py"
python -m pytest -q "$P/tests/test_runtime_sb3.py"
python "$P/verify_physical.py"
python check_geometry10_components.py
```

The SB3 tests intentionally fail, rather than silently skip, if SB3/Gymnasium are unavailable. They test actual library use, terminal target, one update, gradient and alpha diagnostics, RNG-aligned checkpoint continuation, ring capacity/expiry, real/synthetic mixture and Gymnasium checker. `verify_physical.py` compares two actual physical environments for a complete paired NSRDB day: exact observations, terminal flags, energy, movement and raw reward. The last command exercises the existing project component checks. If existing tests introspect handwritten SAC internals (`actor.net`, `q1`, custom critic loss implementation), they may need updating to test native APIs rather than old internals. Do not treat such failures or any skipped physical tests as a verified release; send the failing output. Existing reports use the agent facade and original episode schema, but full data/report compatibility needs the managed pilot below.

## Controlled managed pilot

Use a new name. These flags reproduce the last pilot's model-fit budget, not an unverified hyperparameter optimization. Keep the same uncertainty spec used in your previous experiment if it differs from the manager default; pass `--uncertainty-spec` explicitly on the first run in that case.

```bash
NAME=geom10_sb3_canonical_200ep_v1
python -m PV_experiments.train --name "$NAME" --seeds 0:1 --epochs 200 --device cpu --model-epochs 5 --model-max-train-samples 5000 --dry-run
python -m PV_experiments.train --name "$NAME" --seeds 0:1 --epochs 200 --device cpu --model-epochs 5 --model-max-train-samples 5000
python -m PV_experiments.status --name "$NAME"
python -m PV_experiments.evaluate --name "$NAME" --mode smoke --draws 3
python -m PV_experiments.evaluate --name "$NAME" --mode validation --draws 3
python -m PV_experiments.evaluate --name "$NAME" --mode model
python -m PV_experiments.represent --name "$NAME" --kind collect --stage validation --scope representative --tag v1
python -m PV_experiments.represent --name "$NAME" --kind all --stage validation --with-trajectories --scope representative --trajectory-tag v1 --tag v1
python -m PV_experiments.advanced_report --name "$NAME" --kind all --stage validation --tag v1
```

The existing manager controls both SAC and MBPO. The library version pin is deliberate, not a request to upgrade all packages. Keep previous result directories intact. Re-run the same workflow under the GJS profile only after canonical passes; use a different immutable experiment name. If the manager refuses source provenance, a source fingerprint is mismatched, the new replay/agent checks fail, or evaluation refuses a native checkpoint, stop and send the full traceback. Do not change the reward, disable validity gates, bypass preflight or alter data to get a run to finish.

## Contents

- `TECHNICAL_SPEC.md`: frozen physical, mathematical, software and statistical contracts.
- `install.py` / `source_pins.json`: checked in-place transformations for latest pilot.
- `payload/sb3_backend.py`: native SAC, optimizer constraints, supplied replay contract and Gymnasium adapter.
- `payload/replay_buffer.py`: native SB3-backed real/model storage and generation expiry.
- `payload/ensemble_tools.py`: standard PyTorch likelihood/sampling and optional GJS calibration.
- `requirements-sb3.txt`: verified API version targets.
- `tests/`: offline and native-library acceptance tests.
- `verify_physical.py`: local paired real-environment check.
- `VERIFICATION.txt`: actual authoring-runtime results and explicit limitations.
