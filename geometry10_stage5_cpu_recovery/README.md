# Stage 5 — CPU-only end-to-end training and checkpoint recovery

This patch is scoped to the managed modern Geometry10 workflow. It does **not**
change the PV simulator, multirate integrator, action/state definitions, SAC
objective, SB3 optimizer, ensemble architecture, MBPO acceptance gates, replay
sampling objective, or scientific evaluation protocol.

Reviewed base branch: `SB3-multirate-v1`  
Reviewed Git commit: `a87dc181dc5eca1ac1c14ca9ce7a12c0aa6a0d31`  
The installer does not require this exact Git HEAD; it uses source-contract
checks and refuses to overwrite unexpected local edits.

## What this stage corrects and enforces

1. **CPU-only execution**
   - Requires a CPU-only PyTorch build.
   - Rejects CUDA device requests in managed workflows and direct modern trainers.
   - Adds a dedicated Python 3.11 Conda environment without TensorFlow, Ray,
     CUDA, or GPU packages.
   - Keeps the legacy `environment/pv-env.yml` and root `requirements.txt`
     untouched.

2. **Native SAC and MBPO checkpoint recovery**
   - Restores the exploration RNG on the active SB3 model action space after
     SB3 reconstructs the model during checkpoint loading.
   - Tests continuation across the random-action warm-up boundary.
   - Exercises both native SAC and MBPO's mixed real/synthetic replay using a
     deterministic five-step numerical fixture. This is a software integration
     test, not a physical-simulation validation.

3. **Mixed-replay checkpoint integrity**
   - Compares the complete restored real replay snapshot with the independent
     exported real-pool snapshot.
   - Compares the complete restored synthetic replay snapshot with its
     independent export, including arrays, generation labels, day roles,
     capacities, indices, and RNG states.
   - Rejects a checkpoint if the duplicated snapshots disagree; it no longer
     accepts equality of counts and one interval-power column as sufficient.

4. **Experiment provenance and uncertainty selection**
   - Hashes the modern Conda and pip dependency manifests into each new
     immutable experiment configuration.
   - Prevents creating a new experiment inside a nonempty orphaned output
     directory.
   - Requires an explicit uncertainty file for a new experiment, or the
     explicit `--use-default-hypothetical-uncertainty` opt-in.
   - Existing experiments reuse their frozen uncertainty copy on resume.
   - Distinguishes the default hypothetical sensitivity specification from
     user-supplied assumptions; the runner does not infer that a supplied
     specification is calibrated.

5. **Managed output and recovery safety**
   - Keeps managed runs under `outputs/paper_experiments/<name>/`.
   - Requires the original run metadata, training identity, scenario split,
     configuration, resolved MDP, and latest checkpoint before attempting
     recovery of an incomplete run.
   - Keeps the existing experiment lock, episode-boundary checkpoint commits,
     history-prefix hashes, validation snapshots, and recovery ledger.

## Install the CPU environment

Run from the repository root if the environment does not already exist:

```bash
conda env create -f environment/pv-experiment.yml
conda activate pv-experiment
python -m pip install -r SAC_workspace/requirements-sac.txt
```

If `pv-experiment` already exists, do not recreate it unnecessarily; activate
it and install the pinned CPU-only requirements:

```bash
conda activate pv-experiment
python -m pip install --upgrade pip
python -m pip install --force-reinstall -r SAC_workspace/requirements-sac.txt
```

Verify the runtime:

```bash
python - <<'PY'
import sys, torch, stable_baselines3, gym, gymnasium
print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("PyTorch CUDA build:", torch.version.cuda)
print("SB3:", stable_baselines3.__version__)
print("Gym:", gym.__version__)
print("Gymnasium:", gymnasium.__version__)
assert sys.version_info[:2] == (3, 11)
assert torch.version.cuda is None
assert not torch.cuda.is_available()
assert stable_baselines3.__version__ == "2.7.1"
assert gym.__version__ == "0.26.2"
assert gymnasium.__version__ == "1.2.2"
PY
```

Do not install `requirements.txt`, `environment/pv-env.yml`, TensorFlow, Ray,
or the legacy root package into this modern environment.

## Review and apply

Extract this ZIP into the repository root, then:

```bash
conda activate pv-experiment
cd ~/projects/PVLIB_Paper/mbpo_custom

python geometry10_stage5_cpu_recovery/apply.py --root . --check
python geometry10_stage5_cpu_recovery/apply.py --root . --check --diff
python geometry10_stage5_cpu_recovery/apply.py --root . --apply --verify
```

`--verify` runs the full active regression suites:

```bash
python -m pytest -q -ra \
  SAC_workspace/tests \
  SB3_workspace/tests \
  MBPO_workspace/tests
```

The installer makes exact backups, validates Python syntax, checks idempotence,
and restores original bytes automatically if the regression suite fails.

Manual rollback:

```bash
python geometry10_stage5_cpu_recovery/apply.py --root . --rollback
```

## New experiment selection

For a new experiment with your own uncertainty assumptions:

```bash
python -m PV_experiments.train \
  --name paper_cpu_001 \
  --seeds 0 \
  --epochs 2 \
  --uncertainty-spec path/to/your_uncertainty_spec.json \
  --device cpu \
  --dry-run
```

To deliberately use the repository's 5% hypothetical sensitivity assumption:

```bash
python -m PV_experiments.train \
  --name paper_hypothetical_5pct \
  --seeds 0 \
  --epochs 2 \
  --use-default-hypothetical-uncertainty \
  --device cpu \
  --dry-run
```

The default file is not changed by this patch and is not represented as
empirically calibrated NSRDB measurement uncertainty.

After the physical convergence certificate and managed physical preflight have
passed, remove `--dry-run` to train. Resume an incomplete experiment with:

```bash
python -m PV_experiments.train --name paper_cpu_001 --resume
```

For an existing experiment, the frozen uncertainty specification is reused;
do not pass a different file during resume.

## Verification boundary

The package includes:
- CPU runtime and uncertainty-selection tests;
- full replay snapshot mismatch tests;
- an end-to-end native SB3 episode-boundary resume test for SAC and MBPO mixed
  replay, including the random-action warm-up boundary;
- dynamics-ensemble recovery checks for network weights, Adam optimizer moments,
  elite membership, calibration metadata, and the ensemble RNG;
- syntax and installer-contract checks.

The numerical test fixture does not replace the real NSRDB physical preflight.
The full active pytest suite and real-data managed training must be executed in
the user's `pv-experiment` Conda environment before Stage 5 is accepted.
