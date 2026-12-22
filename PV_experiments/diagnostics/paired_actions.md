# Paired action values and temporal exploration for PV SAC

Use this replacement patch once on a clean [experiment/v3 at de4b8e1](https://github.com/hossein-omidi/mbpo_custom/tree/de4b8e11c4e1eb8d6a5a9d163aca0a921009a17a). The base already contains dueling SAC and CUDA support. Leave original experiments in their original worktrees. Training source fingerprints change even for controls. Use fresh experiment names and checkpoints for all arms.

## Study design

Start with two runs using the same seed, data, uncertainty file, device and schedule. Change only the variant and run name. The manager's separate `--algorithm paired` option launches an SAC/MBPO comparison. Use `--algorithm sac --critic-architecture dueling` for every arm below.

| Arm | Additional flags | What changes |
|---|---|---|
| Dueling control | omit the variant | Existing SB3 SAC |
| Paired | `--sac-variant paired` | One optional simulator step and a critic loss |
| Temporal | `--sac-variant temporal` | Autocorrelated behavior noise after warm-up |
| Interaction | `--sac-variant both` | Both mechanisms |

## Prepare a separate worktree

In WSL, extract the package outside the repo. Adjust the package path and the directory of your existing clone if necessary. If you already have a clean v3 worktree at the stated commit, use it and skip creation. Otherwise these commands create a local study branch.

```bash
cd ~/projects/PVLIB_Paper/mbpo_custom-dev
git fetch origin experiment/v3
BASE=de4b8e11c4e1eb8d6a5a9d163aca0a921009a17a
test "$(git rev-parse FETCH_HEAD)" = "$BASE" &&
  git worktree add -b study/pv-paired-v3 ../mbpo_custom-v3 "$BASE"
```

If the base differs, review the new head before applying. In the clean worktree, use the final patch alone. The following command stages all changes including new files.

```bash
cd ~/projects/PVLIB_Paper/mbpo_custom-v3
conda activate pv-experiment
PKG="$HOME/Downloads/paired_sac_de4b8e1"
PATCH="$PKG/paired_sac_de4b8e1.patch"
test "$(git rev-parse HEAD)" = de4b8e11c4e1eb8d6a5a9d163aca0a921009a17a &&
  test -z "$(git status --porcelain)" &&
  git apply --index --check --whitespace=error "$PATCH" &&
  git apply --index --whitespace=error "$PATCH" &&
  git diff --cached --check && git diff --cached --stat
```

## WSL environment and checks

Use the same exports in every new shell. The paired training code targets the pinned SB3 2.7.1. Expose one GPU. Avoid reinstalling a CPU wheel over an existing working CUDA installation.

```bash
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export PV_POLICY_OBSERVATION_MODE=thermal6_solar_relative PV_POLICY_ENCODER=weather_gru
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python - <<'PY'
import torch, torch.nn, stable_baselines3 as sb3
print(torch.__version__, torch.version.cuda, sb3.__version__)
assert sb3.__version__ == '2.7.1'
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
print(torch.cuda.get_device_name(0))
PY
python -m pytest -q -rs SB3_workspace/tests/test_{paired_actions,dueling_critic,sac_device,weather_gru}.py
python -m PV_experiments.diagnostics.bellman_probe
```

The CUDA transfer tests should run on your GPU. The broader `bash PV_experiments/diagnostics/check.sh` includes CPU-only MBPO tests. For a fresh worktree generate the local catalog once from the repository's raw weather files. Use the same enabled uncertainty JSON as the control. The example below explicitly selects the repository's hypothetical sensitivity scenario. Replace it for both arms if your original study used a different file.

```bash
python scripts/prepare_nsrdb_newyork_catalog.py
SPEC="$PWD/PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json"
python -m PV_experiments.diagnostics.paired_gate --uncertainty-spec "$SPEC"
```

Expect two matched TRAIN days including their terminal steps. Stop on any error. Keep managed physical preflight enabled. The CUDA manager generates a per-experiment convergence certificate. For CPU, use `--device cpu` throughout and generate a matching certificate in the dedicated worktree with `python -m geometry10_multirate_v1.verify_convergence --uncertainty-spec "$SPEC" --out multirate_convergence.json` before launch. This replaces that worktree's root certificate. Preserve any previous one first. The new variant module is included in runtime identity through `mbpo/audit_support.py`, which also affects certificate provenance.

## First paired run and recovery

5040 episodes is an example budget. A pause at 50 is an integration check. Run each command after its predecessor succeeds. For the dueling control choose a different NAME and remove the final two array entries `--sac-variant paired`.

```bash
NAME=sac_v3_dueling_paired_5040_seed0
args=(--name "$NAME" --algorithm sac --seeds 0 --epochs 5040 --device cuda --critic-architecture dueling --sac-variant paired)
python -u -m PV_experiments.train "${args[@]}" --uncertainty-spec "$SPEC" --pause-after 50 --dry-run
python -u -m PV_experiments.train "${args[@]}" --uncertainty-spec "$SPEC" --pause-after 50
RUN="outputs/paper_experiments/$NAME/runs/sac_seed0"
python - "$RUN" <<'PY'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1]+'/episodes.csv')
print(d[['epoch','env_steps','updates','paired_branches','paired_updates','paired_mse','paired_zero_mse']].tail(10))
print(pd.read_csv(sys.argv[1]+'/periodic_evaluation/evaluations.csv').tail(1).T)
PY
```

At 50 days expect 9750 live steps, 3500 SB3 update iterations and about 2438 extra branch calls. The last number varies by seed. The two error columns can be undefined before learning starts. Verify finite errors and increasing paired updates afterward. Check the managed pause status and latest.pt. To continue, recreate the exports, NAME and args if needed. Run only one trainer per directory.

```bash
python -u -m PV_experiments.train "${args[@]}" --resume-only --dry-run
python -u -m PV_experiments.train "${args[@]}" --resume-only
```

Strict resume requires the original plan, variant, runtime, device, data and checkpoint. It restores the last committed episode boundary, which can be earlier than the last log line. An epoch-zero checkpoint has no learned updates. Keep the same experiment name only for a true continuation. Avoid moving checkpoints across arms.

## Validation after completion

```bash
python -m PV_experiments.evaluate --name "$NAME" --mode smoke --seeds 0 --draws 2
python -m PV_experiments.evaluate --name "$NAME" --mode validation --seeds 0 --draws 100
python -m PV_experiments.represent --name "$NAME" --kind collect --stage validation --seeds 0 --scope representative --trajectory-tag v1
python -m PV_experiments.represent --name "$NAME" --kind all --stage validation --seeds 0 --tag v1 --with-trajectories --trajectory-tag v1
python -m PV_experiments.diagnostics.advantage_probe --name "$NAME" --seed 0 --states-per-day 3 --pairs-per-state 2 --rollouts 8 --out "${NAME}_contrasts.csv"
```

The last command is a separate, potentially expensive validation diagnostic. Compare net Wh/day on identical dates and draws, averaging draws within dates and weighting dates equally. Repeat across independent training seeds. Track movement costs, travel, reversals, clipping, wall time and total simulator calls. At 5040 episodes there are 982800 live steps plus about 245700 branch calls in paired modes. Keep the test split sealed through model selection.

The native critic loss reports ordinary TD. The training report adds `paired_td_diagnostics.csv`. Positive `paired_zero_mse - paired_mse` means the predicted gaps track bootstrapped training targets better than zero. Confirm rankings using frozen-policy continuation estimates and compare actual physical energy on validation days. Probe states depend on the policy being evaluated.
