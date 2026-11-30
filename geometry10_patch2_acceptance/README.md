# Geometry10 Stage 2 — permanent day partitions and ensemble acceptance

## Scope

For the active `SB3-multirate-v1` Geometry10 workflow, following Stage 1. Inspected
baseline: `2f05311d697352d057c51f9ebe33da4ce5dc9392`. The installer does **not**
require that commit, a branch name, Git metadata, or a particular integration
resolution. It validates source contracts and compiles complete proposed files
before writing. Stage 1's canonical `POWER_NORM` and `CLOCK` imports must already
be installed in `MBPO_workspace/src/dynamics.py`.

Five existing files are corrected and one regression test is added:

| File | Change |
|---|---|
| `MBPO_workspace/src/ensemble_tools.py` | Permanent balanced inner day roles, finite and complete model admission, chronological ring-buffer day sampling, integrity checks, accurate selection counts |
| `MBPO_workspace/src/dynamics.py` | Keep every selection day under the selection sample cap, apply the same configured uncertainty cutoff to acceptance draws, correctly label non-independent diagnostics |
| `MBPO_workspace/src/trainer.py` | Pass the cutoff, enforce the fail-closed gate, expose readiness counts under the correct diagnostic fields |
| `SB3_workspace/workflow.py` | Serialize the textual bootstrap-role field without converting it to float; preserve direct episode replay counters |
| `MBPO_workspace/workflows/06_model_validation.py` | Clarify that combined internal holdout diagnostics are adaptive development data |
| `MBPO_workspace/tests/test_stage2_acceptance.py` | Focused regression tests |

No new production module, new replay storage, checkpoint fields, dependencies,
physics changes, action changes, clock changes, policy optimizer changes, or
ensemble architecture changes. All existing thresholds and hyperparameters remain
unchanged. The native SB3 callback already synchronizes a replaced model pool
before SAC sampling; retain it unchanged.

## Install

Extract the ZIP into the existing repository root. Do not run while a training or
evaluation process is writing to the workspace.

```bash
conda activate pv-experiment
cd ~/projects/PVLIB_Paper/mbpo_custom

python geometry10_patch2_acceptance/apply.py --root . --check
python geometry10_patch2_acceptance/apply.py --root . --apply --verify
```

Optional: preview all changes with `--check --diff`. The second application or a
subsequent `--check` must report zero files requiring changes. No Git SHA is
required. No package is installed or upgraded.

The `--verify` option runs:

```bash
python -m pytest -q \
  MBPO_workspace/tests/test_stage2_acceptance.py \
  MBPO_workspace/tests/test_corrective_revision.py \
  MBPO_workspace/tests/test_multirate_validation.py
```

Additionally, rerun the Stage 1 integration test if not already successful:

```bash
python -m pytest -q \
  SB3_workspace/tests/test_native_runtime.py::test_ensemble_fits_only_native_real_rows_and_supplies_mixed_updates
```

If installation fails during the check, no repository source is changed. If
pytest fails after application, the patch remains installed with a backup. Keep
the complete traceback. Do not bypass source checks or weaken the model gate.

```bash
# Restore the latest Stage 2 installation, provided its files have not since changed.
python geometry10_patch2_acceptance/apply.py --root . --rollback
```

Rollback verifies the current and backed-up file hashes before restoring. It does
not reset Git, erase other work or restore Stage 1.

## Permanent model-day roles

The existing native ScenarioView and exported ScenarioReplayBuffer retain
`scenario_names` in first-encounter order and `_validation_roles` for every
historical day, even after its rows are evicted. These fields are already saved.

Reconstruct inner roles in that same order, assigning each new holdout day to the
historically smaller group. When the total counts tie, prefer the season's
smaller group; if that also ties, use a stable SHA-256 bit. ISO dates are parsed
with `datetime.date.fromisoformat`; generic non-calendar fixture IDs are treated
as unstratified. Historical totals differ by at most one. Membership is never
reassigned because of a new day, ring-buffer eviction, or restoration of an old
day. Active counts may differ; insufficient active days cause a safe skip.

The outer replay split stays sticky and its 20% holdout target is unchanged.
For production, at least eight active selection days and eight active acceptance
days are required, plus the existing minimum train-day and row requirements.
The approximate 80 distinct-day expectation is not a guaranteed activation
point; hash allocation, repeated dates and eviction matter. Generic replay
fixtures without role history are accepted only when every known scenario is
represented in the current outer split; incomplete history without roles fails.

Model fitting and normalization use train rows, early stopping and elite
selection use selection rows, and stochastic reward acceptance uses acceptance
rows. The selection sample cap preserves every selected day. Existing per-day
acceptance subsampling retains at most 32 rows per day, in chronological FIFO
order. The four stochastic draws per row and bootstrap settings are unchanged.

Real SAC replay is intentionally not restricted to the model-training subset.
The inner partitions prevent leakage in ensemble weight/elite development;
they are not untouched policy-test days. The acceptance data are consulted across
refits, historical weather days may be correlated, and a bootstrap lower bound
is a screening diagnostic rather than a formal policy-performance guarantee.

## Gate and energy consistency

For the same observed state/action the known movement cost cancels from the
prediction error, so normalized interval-power error times `POWER_NORM *
CLOCK.kwh_per_w` is the reward error in kWh. Persistence and model error are
compared on exactly the same accepted stochastic draws. Day-cluster bootstrap
resampling is unchanged.

Admission requires finite positive deterministic skills, finite positive
stochastic reward skill, positive bootstrap lower bound, explicit independent
split marker, sufficient selection and acceptance day counts, every acceptance
day represented among accepted/bootstrap days, at least eight accepted draws
per day, and the configured minimum acceptance fraction (default 0.25) on every
day. If `uncertainty_max_std` is configured, acceptance applies it as rollout does;
`None` remains the default. No new uncertainty threshold is introduced.

Rejected model fits clear retained synthetic transitions using the existing
trainer and callback handoff. Positive fits still admit only supported rows,
prune by the existing generation schedule, and use the same SB3 SAC optimizer.
The optional GJS path remains separate; it is not enabled jointly with the
production acceptance gate. The source `ModelConfig` already rejects that
combination.

## Local verification and limitations

- Reviewed the named branch and the user's reported baseline via the GitHub
  connector. The four core files match between those references. All 18 targeted
  old text anchors were individually confirmed exactly once in the baseline.
- Installer preflight, generated Python compilation, idempotence, non-Git
  installation, backup and rollback, refusal of incompatible source and missing
  Stage 1 imports: passed on reconstructed source fixtures.
- Focused regression run on reconstructed reviewed source blocks: **23 passed,
  1 skipped**. This executed real CPU PyTorch Gaussian-network optimization,
  complete/invalid-day gate checks, stable partition assignment across eviction,
  cutoff rejection, and positive and negative trainer handoffs with controlled
  fixtures. It did not execute a full repository checkout.
- The native SB3 replay serialization/eviction test was skipped here because
  SB3 and its physical dependencies are not installed in the execution container.
  The full verification on `pv-experiment` is required. No real NSRDB training,
  numerical convergence or full policy evaluation was run here.

Use a new experiment name and new checkpoints after Stage 2. Although no replay
schema is added, the partition semantics and training source fingerprints change.
Do not resume pre-Stage-2 runs. Continue to Stage 3 (regression modernization),
then physical convergence/preflight and managed CPU pilot only after the focused
Stage 2 tests pass. Never weaken the acceptance thresholds to force MBPO activity.
