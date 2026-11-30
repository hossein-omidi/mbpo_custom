# Geometry10 corrective repair v1.3.1

This is a small follow-up repair for the already-installed `geometry10_corrective_v1_3`.
It fixes the malformed generated docstring in `MBPO_workspace/src/ensemble_tools.py`
and corrects the v1.3 installer template so it cannot regenerate that defect.

It also adds a compile-only syntax preflight to v1.3 `build_plan()`: every existing
and transformed Python target plus the new regression test is compiled before the
installer writes any file.

## 1. Repair the existing v1.3 installation

Extract this folder into the repository root. Then run:

```bash
python geometry10_corrective_v1_3_1/repair.py --root . --check
python geometry10_corrective_v1_3_1/repair.py --root . --apply --verify
```

The repair changes only:

- `MBPO_workspace/src/ensemble_tools.py`
- `geometry10_corrective_v1_3/apply.py`

It backs up both files before changing them. It does not roll back or reapply the
other 18 v1.3 transformations. It does not install or modify Python packages.

## 2. Read-only dependency audit

Run:

```bash
python geometry10_corrective_v1_3_1/dependency_audit.py --root .
```

This reports the installed `simple-worm` distribution metadata, its editable source
location if present, package versions, reverse dependencies on legacy Gym, and
whether the project source directly imports `gym` rather than `gymnasium`.

The `simple-worm==0.0.1` requirements in `pip check` are distribution metadata.
They do not by themselves prove that PVLib, SB3, or PyTorch require NumPy 2.0.
Identify the source of that metadata before changing it.

## 3. Dependency compatibility assessment

The current reported stack is:

| Package | Current version | Decision |
|---|---:|---|
| Python | 3.12.13 | Keep |
| NumPy | 1.26.4 | Below `simple-worm` metadata requirement |
| pandas | 2.2.3 | Keep; pandas 2.2.2+ supports NumPy 2 |
| SciPy | 1.13.1 | Keep; supports NumPy 2, with NumPy `<2.3` |
| PyTorch | 2.14.1+cu130 | Keep; do not reinstall |
| Gym | 0.26.2 | Legacy; not the Gym API used by inspected SB3 modules |
| Gymnasium | 1.2.2 | Keep |
| PVLib | 0.13.1 | Keep |
| Stable-Baselines3 | 2.7.1 | Keep |
| Matplotlib | 3.9.4 | Below `simple-worm` metadata requirement |

### If the `simple-worm` metadata is intentional

A conservative pair to satisfy its two reported constraints while retaining SciPy 1.13.1 is:

- `numpy==2.2.6`
- `matplotlib==3.10.9`

SciPy 1.13.1 supports NumPy 2 and declares an upper bound below 2.3.0. pandas 2.2.3 is NumPy-2-compatible. PVLib 0.13.1 requires NumPy, pandas, and SciPy but does not impose a conflicting NumPy upper bound. SB3 2.7.1 uses Gymnasium and requires PyTorch >=2.3; the reported Torch/Gymnasium versions exceed those minimums.

Do not upgrade Torch, SB3, Gymnasium, pandas, SciPy, or PVLib as part of this repair.

### Legacy Gym warning

Gym 0.26.2 is unmaintained and does not support NumPy 2 reliably. The inspected active files
`SB3_workspace/env.py` and `SAC_workspace/src/training/replay_buffer.py` use
`gymnasium`, not `gym`.

Before upgrading NumPy, run the included source scan. If it finds no direct legacy
Gym imports and no installed distribution requires Gym, you may remove Gym:

```bash
python -m pip uninstall gym
```

If any active code imports `gym`, migrate that code to `gymnasium` first. Do not
silence the warning by monkey-patching NumPy aliases.

### Preview the package transaction before installing

Because this is a Conda environment, first ask Conda to solve without changing
anything:

```bash
conda install --dry-run -c conda-forge numpy=2.2.6 matplotlib=3.10.9
```

Review the proposed transaction. Do not proceed if it plans to replace or upgrade
Torch/CUDA, SB3, Gymnasium, PVLib, pandas, or SciPy. If the Conda solver cannot
produce a small compatible transaction, stop and inspect the environment rather
than mixing package managers blindly.

An alternative pip resolver preview is:

```bash
python -m pip install --dry-run --report numpy-matplotlib-plan.json \
    "numpy==2.2.6" "matplotlib==3.10.9"
```

Do not execute the installation if the report proposes changes to the core ML/PV
stack.

### If you want to retain NumPy 1.26.4 and Matplotlib 3.9.4

Do not force the upgrades. First inspect the `simple-worm` editable source location
and its `pyproject.toml` / `setup.cfg` / `setup.py`. If those lower bounds are stale
and the project code does not use NumPy-2-only or Matplotlib-3.10-only APIs, correct
the project metadata and reinstall that local project in editable mode. Do not
lower declared requirements without checking the code and tests.

## 4. Post-change verification

After any approved dependency transaction:

```bash
python -m pip check

python - <<'PY'
import numpy, pandas, scipy, torch, gymnasium, pvlib
import matplotlib
import stable_baselines3
from pvlib.irradiance import get_total_irradiance

x = numpy.array([1.0, 2.0, 3.0], dtype=numpy.float64)
t = torch.from_numpy(x)
assert numpy.allclose(t.numpy(), x)

poa = get_total_irradiance(
    surface_tilt=30.0,
    surface_azimuth=180.0,
    dni=800.0,
    ghi=900.0,
    dhi=100.0,
    solar_zenith=30.0,
    solar_azimuth=180.0,
)
assert numpy.isfinite(float(poa["poa_global"]))

print("NumPy", numpy.__version__)
print("pandas", pandas.__version__)
print("SciPy", scipy.__version__)
print("Torch", torch.__version__, "CUDA available:", torch.cuda.is_available())
print("Gymnasium", gymnasium.__version__)
print("PVLib", pvlib.__version__)
print("Matplotlib", matplotlib.__version__)
print("SB3", stable_baselines3.__version__)
print("NumPy/PyTorch/PVLib smoke checks: PASS")
PY
```

Then rerun the SB3 and MBPO tests. A successful `pip check` alone is not proof of
binary ABI or application-level compatibility.

## Scope

This repair does not alter the Geometry10 physics, integration clock, action/state
semantics, SAC optimizer, MBPO model architecture, NSRDB data, or training
hyperparameters. It is intentionally limited to the syntax defect, installer
preflight, and a read-only dependency audit.
