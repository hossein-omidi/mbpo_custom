# Integrated diagnostics for experiment/v2

Base commit 4fd21750ae9dad1d39ed9b1288a85f16c1a94688, CPU SB3 2.7.1. Run from the repository root in the project environment. The working directory name is unrestricted.

## Before training

This patch replaces the timing and logging patches. Apply it once to their original base. Use the dev worktree for new runs with fresh output identifiers. Training source hashes change. Keep any existing run, checkpoint and its original worktree together. Do not disable the identity checks or use the patched worktree to resume an earlier unpatched run.

Run the offline checks from the workspace root.

```bash
bash PV_experiments/diagnostics/check.sh
```

The script uses the active Python environment. It runs the selected SAC, MBPO, GRU, action, scheduling, recovery and rendering fixtures, then checks 12 real SB3 updates on a numerical fixture. It verifies Bellman targets at both losses, terminal masks, replay window shifts and identical final policy and temperature tensors with logging on and off. It does not access a trained policy or certify learned Q accuracy.

To also check previously exported data, set RUN to the extracted parent experiment root and run the following command. Supply an absolute path if invoking from another directory.

```bash
bash PV_experiments/diagnostics/check.sh "$RUN/evaluations/validation/seed0"
```

The paired check reads summary.json, daily_by_draw.csv and trajectories_draw0.csv. It checks internal agreement. Keep using the official experiment manager for independent checkpoint, split and provenance verification. Paired date SD and conditional Monte Carlo SE describe different uncertainties. The optional reward subtraction output is an offline diagnostic only.

Geometry analysis assumes the supplied default tracker, initial 30°/180°, 5°/10° increments, 30 W motor and configured five-minute clock. It verifies endpoint reconstruction. The first solar boundary cannot be inferred from prior output. The analysis freezes the decision sun and estimates beam projection, excluding thermal, future and diffuse effects. The CSV contains unnormalized DNI-weighted sums. Divide by sum_DNI when positive. Energy columns ending in Wh come from recorded energy or the explicitly hypothetical reset calculation. Results go to a new temporary directory outside the archived run.

## Additional tests requiring local data

Use the original NSRDB catalog, matching dependencies and the experiment uncertainty specification. The first command trains a short standalone run inside a temporary directory, restores a checkpoint, extends it and checks both seals. The second recomputes an optimistic physical ceiling and an independent irradiance comparator on validation weather. Use a new output filename.

```bash
python -m PV_experiments.diagnostics.extension_probe "$RUN/uncertainty_spec.json"
python -m PV_experiments.diagnostics.headroom "$RUN" "$PWD/headroom_validation.csv"
```

## Behavior and limits

- SAC and MBPO record measured sessions across pause and resume. Missing, interrupted or inconsistent records cannot establish a complete measured duration. Recovery distinguishes a logged lower bound from measured time and excludes newly reconstructed evaluation time. A failed final seal persists failed status and timing, then raises. Keep the off-schedule backups and metadata for audit.
- For standalone SAC extensions started with this version, former completed endpoints outside the new grid must match the parent metadata, marker, snapshot hash, paired rows and committed update count. Original tables are backed up under periodic_evaluation/former_finals_* before replacing the active CSVs. Snapshots and markers stay in place. Strict final-grid checks still run. Back up the run before any extension. Two file replacements are not a single crash-atomic filesystem operation.
- The SB3 observer now follows the 2.7.1 current/next log-probability order. Existing entropy, actor spread and target-mean histories are not retroactively corrected. MBPO records the same diagnostics during mixed replay.
- Standalone evaluation checks nested statistics for all controllers and paired differences. Mean learning curves use kWh per episode. An MLP-only observation mode needs PV_POLICY_ENCODER=mlp.
- No reward, policy inputs, GRU shape, actuator mapping, tracker baseline, optimizer or training budget changes. No retraining or dataset downloads occur during patch application.

To undo an uncommitted application, use git apply --reverse --check followed by git apply --reverse with the original patch path. Preserve any later edits first.
