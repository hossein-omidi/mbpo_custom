# Geometry10 V1.2.1 installer and environment preflight

This bundle fixes the **installer anchor mismatch** in the existing
`geometry10_multirate_v1_2/apply.py`. It does not redesign the simulator,
SAC/SB3, PVLib, or the MBPO ensemble.

## Required placement

Extract this folder into the root of `mbpo_custom`, beside the existing
`geometry10_multirate_v1_2/` directory:

```text
mbpo_custom/
  geometry10_multirate_v1_2/
    apply.py
    tests/
  geometry10_multirate_v1_2_1/
    apply_v1_2_1.py
    preflight.py
    README.md
```

## Why V1.2 failed

The old installer expected the `frozen=.../uncertainty_spec.json` line to
follow the `dataset_identity` check in `PV_experiments/core.py`. In the actual
base commit, that `frozen` block occurs earlier and the function ends with
`return cfg`. The installer therefore found zero occurrences.

V1.2.1 inserts the clock-contract check immediately before the actual
`return cfg` line. It does this in memory; the original V1.2 installer file is
not modified.

The wrapper accepts only the inspected source base commits:
- `a5c5140e297132946c71885c80417ec244e797e4` (SB3-multirate-v1)
- `3e6de6f56d23b7290ccb6034955b5b225a646c9d` (v2, which adds patch files only)

## 1. Check the Python environment (no installation)

From the repository root:

```bash
python geometry10_multirate_v1_2_1/preflight.py
```

The script checks the intended versions, imports, PVLib solar-position
calculation, PyTorch CPU/CUDA operations when available, a small SB3 SAC
training run, and `pip check`. It does not install, uninstall, upgrade, or
downgrade packages.

The expected project constraints are:

```text
Python                 3.10–3.12
NumPy                  >=1.24,<2
pandas                 >=1.5,<2.3
SciPy                  >=1.10,<1.14
PVLib                  >=0.10.4,<0.14
Gym                    ==0.26.2
Gymnasium              ==1.2.2
Stable-Baselines3      ==2.7.1
PyTorch                >=2.3,<3
Matplotlib             >=3.7,<3.10
```

The PyTorch CUDA wheel is deliberately not reinstalled by this bundle.
Choose a CUDA/CPU wheel separately only if the existing PyTorch runtime test
fails or you intentionally change hardware configuration.

**Do not install the repository-root `requirements.txt` or
`environment/requirements-pv.txt` into this Python 3.12 environment.** Those
files describe the legacy TensorFlow 1.x / Ray / Python 3.7 stack.

If `pip check` reports the `simple-worm` requirements, inspect that
distribution before changing NumPy or Matplotlib:

```bash
python -m pip show simple-worm
python - <<'PY'
from importlib.metadata import distribution
d = distribution("simple-worm")
print("location:", d.locate_file(""))
print("direct_url:", d.read_text("direct_url.json"))
print("requirements:", d.requires)
PY
```

The repository's root `setup.py` names its distribution `mbpo`, not
`simple-worm`. Do not force NumPy 2.x or Matplotlib 3.10+ into this workspace
just to satisfy an unidentified separate distribution.

## 2. Check the source patch

```bash
python geometry10_multirate_v1_2_1/apply_v1_2_1.py --root . --check
```

Proceed only if the check passes and lists the intended files. It must not
report a source-anchor mismatch.

## 3. Apply

```bash
python geometry10_multirate_v1_2_1/apply_v1_2_1.py --root . --apply
```

The original installer creates timestamped backups under
`geometry10_multirate_v1_2/backups/` and an applied manifest. The source patch
does not alter installed Python packages.

## 4. Test

```bash
python -m pytest geometry10_multirate_v1_2/tests -q
python -m pytest SB3_workspace/tests MBPO_workspace/tests -q
```

Also run the project's existing physical/scientific validation workflow
before training. The four-day stored convergence artifact supports 15 s for
those four benchmark days only; it is not a universal seasonal convergence
claim.

## 5. Training policy

Use a **new experiment name**. Do not resume checkpoints or reuse cached
evaluation/representation outputs produced with the 30 s clock.

The V1.2 configuration keeps 300 s weather observations and 300 s policy
decisions, with 15 s internal midpoint integration. It also retains the
five-episode MBPO refit interval and the independent whole-day acceptance
gate. The model gate may remain closed until the replay buffer contains
enough distinct training days for the train, selection, and independent
acceptance subsets.

A 45-episode run is an integration smoke test, not evidence that the MBPO
ensemble has become eligible. Inspect model-fit and acceptance diagnostics
before starting the full multi-seed run.

## Rollback

```bash
python geometry10_multirate_v1_2_1/apply_v1_2_1.py --root . --rollback
```

Rollback uses the backup created by the original installer.
