# Geometry10 root-cause diagnostics (read-only)

Extract into the repository root, activate the original `simple-worm` environment, and run from the root. This is not a training patch. No production source, run metadata, checkpoint, replay, or existing report is changed. The tool requires the exact source/data/dependency identity of the completed pilot and trusts only locally generated sealed checkpoints. Use a fresh `--out` directory for every invocation.

Quick scan (all four final checkpoints, two validation days selected by calendar month, one weather realization):

```bash
python geometry10_root_cause_diagnostics/diagnose.py \
  --name geometry10_pilot_100ep_2seed_v1 \
  --out outputs/geometry10_diagnostics/quick_v1 \
  --days 2 --draws 1 --grid 31 --mc 0 --model-samples 64
```

Then, conditional soft-return audit (same starting states and common continuation noise across candidate actions):

```bash
python geometry10_root_cause_diagnostics/diagnose.py \
  --name geometry10_pilot_100ep_2seed_v1 \
  --out outputs/geometry10_diagnostics/continuation_v1 \
  --days 2 --draws 1 --grid 31 --mc 8 --model-samples 128
```

The second command is more expensive: the physical prefix is replayed for each candidate and replicate, then the policy is followed to termination. It never uses the test partition. Increase `--days` (0 means all validation days), `--draws`, or `--mc` only after a successful quick run. `--algorithms sac` and `--seeds 0` can be used to reduce work. The quick scan still evaluates one stochastic full episode per selected day/draw.

Outputs: `replay_features.csv`, `replay_td.csv`, `actor_stats.csv`, `policy_returns.csv`, `q_grid.csv`, `action_points.csv`, `model_distribution.csv`, `model_action_points.csv`, `mc_continuations.csv` (when mc>0), `manifest.json`. The critic grid is evaluated at initial, peak-current-irradiance, and terminal states. Physical probes use actor, hold, astronomical, Q-min grid maximum, and saved epoch-50 actor when available. Model distribution compares clipped diagnostic predictions to the exact patched training acceptance mechanism with common random numbers, on validation-policy states and selected alternative actions. Missing accepted moments mean no samples accepted; quantiles require at least ten. Do not silently drop such states when reporting acceptance or calibration.

For forced action a_t, the stochastic continuation target is `100*sum(r_k, k=t..H-1) - alpha*sum(log pi(a_k|s_k), k=t+1..H-1)` for this finite-horizon gamma=1 experiment (actual reward scale read from checkpoint). No entropy term for the forced first action. This is conditional on the realized held-out weather path, not an unconditional true Q(s,a), since the observation is partially observed. Compare paired action differences and uncertainty, not a single trajectory to the entire Q expectation. Terminal comparison is exact up to numeric precision. A dense grid maximum is not a global continuous-action optimum. The epoch-50 snapshot is actor-only; no historical critic is inferred. Replay TD is residual against the current bootstrapped target, not ground-truth value error.

The script is syntax checked; full integration requires your repository, NSRDB data and local checkpoints. It uses the public interfaces inspected in the source and prior installed patch (`project_to_bounds=False`). If it errors, return the traceback, not a modified or bypassed validation. The manifest is emitted only upon completion. Do not upload `.pt` files unless specifically needed; the CSVs are enough for the next diagnosis.
