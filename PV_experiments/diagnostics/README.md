# Integrated diagnostics for experiment/v2

Base commit 36b33953adedac83cd036abfbdca76073bdc63e0, CPU SB3 2.7.1. Run from the repository root in the project environment. The working directory name is unrestricted.

## Before training

The base already includes timing and logging changes. Apply the motion critic update only once. Use the dev worktree for new runs with fresh output identifiers. Training source hashes change. Keep any existing run, checkpoint and its original worktree together. Do not disable the identity checks or use the patched worktree to resume an earlier unpatched run.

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

## Weather GRU motion critic experiment

This revision changes the online and target SAC critics for the standalone weather GRU. Start a new experiment name and a fresh replay buffer. Earlier GRU critics are incompatible with this loader. Keep earlier experiment sources with their archives.

At a given boundary, let p be the current mechanical pose, L and U the physical stops, s the positive maximum change per decision and a the normalized command. Each critic sees clip(a, (L-p)/s, (U-p)/s), computed from the latest frame and the plant scales. Replay stores the requested command. SAC entropy, alpha adaptation and tanh log probabilities remain in command space. This is valid while equal executed motion gives identical dynamics and rewards. Revisit the mapping if you introduce commanded-effort penalties, backlash or command memory. Normalized observations have float32 precision.

Compare with the previous integrated source on matched training seeds, dates, weather draws and episode budgets. Track net Wh, morning losses, stop occupancy, ineffective outward commands and within-state critic differences. Interior actions retain identity gradients. Fully clipped directions have zero Q gradient, so measure recovery from stops. The change removes representational differences for equivalent motions. Energy improvements are an experiment.


## Evidence archive

Run `python pv20160.py "$RUN" --seed 0 --out ../motion_evidence.zip` from the training worktree after full validation. RUN is the managed experiment root. The historical script name is retained for compatibility. It now reads the completed epoch, schedule, horizon and training block length from the selected run. The last cycle may be partial. The summary is based on checkpoint scores on draw zero. Its standard deviation describes fluctuations across checkpoints.

Add `--probe` only for a trusted local checkpoint with the matching source, NSRDB catalog and the original validation dates. The five diagnostic choices remain fixed to reproduce the earlier investigation. They are offline comparisons and never enter learning. Q-values are in scaled soft-return units. The observed deterministic returns are in Wh. Use a different output filename for every run.
