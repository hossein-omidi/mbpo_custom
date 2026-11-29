# Geometry10 SB3 Native Workflow V4.1 corrective patch

**Purpose:** apply a narrowly scoped corrective update over an already-installed,
integrity-verified V4 workspace.

**This patch does not change the SAC or MBPO algorithm.** It does not change
SAC losses, actor/critic architecture, target updates, Adam optimizers,
automatic entropy tuning, replay sampling, the factorized ensemble structure,
model fitting objective, synthetic-data gates, Geometry10 state/action,
physical reward, or episode horizon.

## Corrections

1. **Correct the V4 `log_std_init` assumption.** In Stable-Baselines3 2.7.1,
   `log_std_init` is used by the generalized state-dependent exploration
   (gSDE) policy path. V4 explicitly uses standard SAC (`use_sde=False`), whose
   `log_std` head is a regular PyTorch `Linear` layer. Therefore, the V4 test
   requiring `actor.log_std.bias == 0` was invalid, and the V4 `log_std_init=0`
   setting did not control that layer. V4.1 removes this ineffective setting,
   records `log_std_init: null` / `use_sde: false` in the policy spec, and tests
   finite, bounded distribution parameters instead. It does **not** enable
   gSDE or manually overwrite SB3 layer weights.

2. **Isolate ensemble initialization RNG.** `DynamicsEnsemble` creates its
   `Linear` layers on CPU and then moves them to the selected device. V4.1
   initializes those networks inside `torch.random.fork_rng(devices=[])` using
   the ensemble's own `seed`. This makes ensemble initialization repeatable
   and prevents it from consuming the global CPU PyTorch RNG stream used by
   native SAC initialization. The ensemble architecture, optimizer, Gaussian
   NLL, training sampler, and model rollouts are unchanged.

3. **Add regression coverage.** The installed runtime test now checks the
   actual SB3 distribution contract and verifies that ensemble construction
   preserves the global PyTorch RNG and that paired SAC/MBPO construction
   produces identical initial SAC actor parameters for the same seed.

4. **Preserve installation integrity.** The installer requires a valid V4
   receipt, verifies all V4-managed source fingerprints, compiles all patched
   Python files before writing, updates the V4 receipt hashes, writes a V4.1
   receipt, and rolls back on write failure. It refuses to overwrite local
   source edits.

## Apply

Extract this archive somewhere convenient. From the repository root:

```bash
P=/path/to/geometry10_sb3_native_v41

python -m pytest -q "$P/tests/test_patch_contract.py"

python "$P/install.py" --root . --dry-run

python "$P/install.py" --root . --apply

python "$P/install.py" --root . --dry-run
python "$P/verify_v41.py" --root .
```

Then run the installed runtime and physical checks:

```bash
python -m pytest -q SB3_workspace/tests/test_native_runtime.py

python check_geometry10_components.py
```

Use the V4 package's `verify_physical.py` for the physical parity check if it
is part of your extracted V4 package. V4.1 does not replace that verifier.

## Important operational notes

- Do not rerun V1, V2, V3, or V4 installers.
- Do not edit fingerprints to force an installation.
- Use a **new experiment ID** for V4.1 runs.
- Do not resume a V4 checkpoint under V4.1. The policy specification changes
  from an ineffective `log_std_init=0.0` marker to the accurate
  `log_std_init=null, use_sde=false` declaration. Keep old V4 runs for
  historical comparison.
- Keep `--device cpu`. V4.1 does not alter CUDA or package dependencies.
- The reported `pip check` conflicts (`simple-worm` requiring newer NumPy and
  Matplotlib) are environment metadata conflicts, not repaired by this patch.
  Do not upgrade NumPy/Matplotlib as part of this algorithm correction.
- The old Gym warning and CUDA-driver warning are not fixed here. They are
  separate dependency/runtime matters; CUDA is not needed for this CPU pilot.

## Scope of verification

The bundled tests verify the patch transformations, source guards, and RNG
isolation. They do not execute the user's local NSRDB simulator. The installed
`SB3_workspace/tests/test_native_runtime.py` must pass in the user's pinned
environment before the 45-episode pilot.
