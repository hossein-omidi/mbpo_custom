# Geometry10 native SB3 SAC + MBPO V3

This candidate supersedes Remaster V1 and Target Contract V2. Apply it directly to the **canonical V1** tree at GitHub SB3 commit `65cfd5da23c6ef6c54c02829aca0f5eb8ae1d07b`. Do not apply V2 first. No remote changes are made. The installer refuses mismatching sources; it does not force changes onto a different checkout.

## What changes

- `SB3_workspace`: Gymnasium adapter, native SAC construction/serialization, MBPO replay extension, callback and scientific episode transaction.
- Both managed trainers call `SAC.learn()` in 195-real-step chunks. SB3 itself owns action sampling, collection, real replay insertion, optimizer sampling, both critic losses, actor/temperature updates, and target updates. The outer loop remains only to commit scientific artifacts after each complete episode.
- Standalone SAC uses the exact official SB3 `ReplayBuffer` class. MBPO extends it to record persistent real scenario IDs and mix native real/synthetic samples. The existing dynamics model and generation-aware synthetic storage remain; there is no manually supplied SAC minibatch or optimizer update.
- Vanilla SB3 Adam, auto temperature, no alpha floor and no SAC gradient clipping. These are explicit experimental configuration differences from V1. `target_entropy=-2`, initial alpha=1, gamma=1, tau=.005, 64x64, batch=256, warm-up=8000, replay=50000, updates per real step=2, reward scale=100 remain.
- Native SB3 `save/load` and `save_replay_buffer/load_replay_buffer` provide serialized model/replay blobs in the existing trusted `latest.pt` envelope. Scientific metadata, existing actor exports, and MBPO raw real replay export remain for audited evaluation. Old manual and V1 optimizer checkpoints cannot resume. The explicit `min_alpha=None` and new backend ID are included in run config. The old alias remains solely for archival compatibility, not active managed training/evaluation imports.
- Both old `check_geometry10_components.py` entry points dispatch the substantive native runtime suite. The V1 tests that assert its old agent interface, and older legacy SAC internals tests, are historical tests; do not interpret their incompatibility as a native optimizer defect. Do not delete physical or scientific integrity tests. Unavailable old optimizer telemetry columns are explicit NaN, not fabricated data.

## Install (CPU)

From the repository root, before any new experiment:

```bash
conda activate simple-worm
P=geometry10_sb3_native_v3
python "$P/install.py" --dry-run && python "$P/install.py" --apply && python "$P/install.py" --dry-run
python -m pip install -r "$P/requirements-sb3.txt"
python -m pip check
```

The local `SAC_workspace/src/evaluation/evaluation.py` is required. It is not present at the public branch tree inspected, despite imports from active evaluators. The installer requires the file and a recognizable `load_agent` using `load_state_dict`; if missing or structurally different, stop and supply the actual file. A successful dry-run confirms structural compatibility, not runtime evaluation. V1's receipt remains historical: do not run the V1 or V2 installer afterward. V3 tracks its own postimages. Use a fresh branch/commit to preserve V1 reproducibility.

SB3 2.7.1 and Gymnasium 1.2.2 are pinned. SB3 requires torch >=2.3,<3. Existing CPU-compatible PVLib, NumPy, Pandas and SciPy versions remain. `--device cpu` is sufficient even with a CUDA-enabled torch build; a CPU-only PyTorch wheel is preferable for a dedicated CPU environment. Do not modify the NVIDIA driver for this experiment. Legacy Gym stays in the unchanged physical simulator; the Gymnasium adapter is the active RL boundary.

## Verification gates (all mandatory before long training)

```bash
export CUDA_VISIBLE_DEVICES=""
python -m pytest -q "$P/tests/test_installer_offline.py"
python -m compileall -q SB3_workspace SAC_workspace MBPO_workspace PV_experiments mbpo
python check_geometry10_components.py
python "$P/verify_physical.py"
python -m pytest -q tests/test_instantaneous_action_contract.py geometry10_tests/test_target_action_integration.py tests/test_mbpo_full_day_compatibility.py
```

The last group includes older project tests; if a specific test imports a V1/legacy optimizer or replay API, inspect its traceback and update that test to the native contract rather than weaken it. Never skip a failed physical, scenario, terminal, or provenance invariant. The new native suite requires actual SB3 and covers native learn, target update/optimizer isolation, native real replay, actual callback order, 85/15 mixing, real-only ensemble fit, NLL gradient, checkpoint roundtrip and synthetic pool alias restoration, and finite-horizon terminal observations. The physical verifier exercises 195 actual NSRDB transitions.

## Managed integration pilot

45 episodes exercise warm-up and post-warmup optimization with the original 8,000-real-transition warmup. If model skill/holdout gates mean no synthetic data are accepted, the integration pilot has not exercised MBPO fully; inspect the metrics or run a larger fresh pilot. Do not disable the gate.

```bash
NAME=geom10_sb3_native_45ep_v3
python -m PV_experiments.train --name "$NAME" --seeds 0 --epochs 45 --device cpu --model-epochs 5 --model-max-train-samples 5000 --dry-run
python -m PV_experiments.train --name "$NAME" --seeds 0 --epochs 45 --device cpu --model-epochs 5 --model-max-train-samples 5000
python "$P/verify_managed.py" --name "$NAME" --seeds 0 --epochs 45
python -m PV_experiments.status --name "$NAME"
python -m PV_experiments.evaluate --name "$NAME" --mode smoke --draws 2
python -m PV_experiments.evaluate --name "$NAME" --mode model
python -m PV_experiments.evaluate --name "$NAME" --mode validation --draws 2
python -m PV_experiments.represent --name "$NAME" --kind collect --stage validation --scope representative --tag v3
python -m PV_experiments.represent --name "$NAME" --kind all --stage validation --with-trajectories --scope representative --trajectory-tag v3 --tag v3
```

Use the same explicit uncertainty specification as the preceding pilot if your manager defaults have changed. Expected: 8,775 real interactions and 1,550 gradient updates per algorithm. Evaluate on validation only. A complete 200-episode/two-seed native pilot is the next scientific comparison, after successful integration. It is not guaranteed to improve net energy or sample complexity.

## Verification limitations

Source review was against the public SB3 branch and pinned SB3 source. This container lacks Gymnasium, SB3 and your NSRDB data and cannot install the dependencies through its package source. Three offline fixture tests pass, Python sources compile, and archive integrity is checked. Full local installer application, actual native `.learn()`, ensemble integration through native replay, NSRDB checkpoint resume and end-to-end report generation remain acceptance gates, not already-proven results. No claim of production readiness or mathematical performance guarantee is made.
