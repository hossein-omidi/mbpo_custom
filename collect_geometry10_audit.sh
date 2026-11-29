#!/usr/bin/env bash
# Collect the exact training/evaluation history and current checkpoints for
# geometry10_pilot_100ep_2seed_v1. Run from the repository root.
set -euo pipefail

NAME="geometry10_pilot_100ep_2seed_v1"
BASE="outputs/paper_experiments/${NAME}"
OUTDIR="${PWD}"
STAMP="$(date +%Y%m%d_%H%M%S)"
HISTORY_ZIP="${OUTDIR}/${NAME}_history_${STAMP}.zip"
CHECKPOINT_ZIP="${OUTDIR}/${NAME}_checkpoints_${STAMP}.zip"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

if [[ ! -d "$BASE/runs" ]]; then
  echo "ERROR: Cannot find $BASE/runs" >&2
  echo "Run this script from the mbpo_custom repository root." >&2
  exit 2
fi

mkdir -p "$WORK/history/${NAME}/runs" "$WORK/checkpoints/${NAME}/runs" "$WORK/source"

# Experiment-level frozen configuration and provenance.
for f in experiment.json uncertainty_spec.json; do
  [[ -f "$BASE/$f" ]] && cp -p "$BASE/$f" "$WORK/history/${NAME}/"
done

for alg in sac mbpo; do
  for seed in 0 1; do
    RUN="$BASE/runs/${alg}_seed${seed}"
    DEST="$WORK/history/${NAME}/runs/${alg}_seed${seed}"
    CKDEST="$WORK/checkpoints/${NAME}/runs/${alg}_seed${seed}"
    if [[ ! -d "$RUN" ]]; then
      echo "ERROR: Missing run directory: $RUN" >&2
      exit 3
    fi
    mkdir -p "$DEST" "$CKDEST"

    # Episode-level actor/critic/model-loss and synthetic-sample history.
    for f in episodes.csv config.json resolved_mdp.json run_metadata.json \
             training_identity.json scenario_split.json; do
      [[ -f "$RUN/$f" ]] && cp -p "$RUN/$f" "$DEST/"
    done

    # Periodic validation trajectory and exact fixed-day references.
    if [[ -d "$RUN/periodic_evaluation" ]]; then
      mkdir -p "$DEST/periodic_evaluation"
      for f in evaluations.csv evaluation_days.csv evaluation_references.csv protocol.json; do
        [[ -f "$RUN/periodic_evaluation/$f" ]] && \
          cp -p "$RUN/periodic_evaluation/$f" "$DEST/periodic_evaluation/"
      done
      # Completion seals help verify that the periodic records are complete.
      find "$RUN/periodic_evaluation" -maxdepth 1 -type f -name 'complete_*.json' \
        -exec cp -p {} "$DEST/periodic_evaluation/" \;
    fi

    # Actor-only snapshots at periodic checkpoints (usually epochs 50 and 100).
    if [[ -d "$RUN/policy_snapshots" ]]; then
      cp -a "$RUN/policy_snapshots" "$DEST/"
    fi

    # Full latest checkpoint: actor, twin critics, target critics, optimizers,
    # alpha state, replay state; MBPO also contains dynamics/model state.
    if [[ -f "$RUN/latest.pt" ]]; then
      cp -p "$RUN/latest.pt" "$CKDEST/"
    else
      echo "WARNING: Missing checkpoint $RUN/latest.pt" >&2
    fi
  done
done

# Record exact local code identity and uncommitted changes, if any.
{
  echo "experiment=$NAME"
  echo "date=$STAMP"
  echo "branch=$(git branch --show-current 2>/dev/null || echo unknown)"
  echo "commit=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo
  echo "--- git status --short ---"
  git status --short 2>&1 || true
  echo
  echo "--- git diff --stat ---"
  git diff --stat 2>&1 || true
} > "$WORK/history/${NAME}/repository_identity.txt"
(git diff --binary 2>/dev/null || true) > "$WORK/history/${NAME}/working_tree.diff"
(git diff --cached --binary 2>/dev/null || true) > "$WORK/history/${NAME}/staged_changes.diff"

# Include the exact training/model implementation files used by this checkout.
for f in \
  SAC_workspace/src/agents/sac_agent.py \
  SAC_workspace/src/training/trainer.py \
  SAC_workspace/src/training/replay_buffer.py \
  SAC_workspace/src/training/experiment_protocol.py \
  MBPO_workspace/src/trainer.py \
  MBPO_workspace/src/dynamics.py \
  MBPO_workspace/src/config.py \
  mbpo/geometry10.py \
  mbpo/env/pv_tracking.py \
  mbpo/env/pvlib_physics.py \
  PV_experiments/core.py \
  PV_experiments/train.py \
  PV_experiments/evaluate.py; do
  if [[ -f "$f" ]]; then
    mkdir -p "$WORK/source/$(dirname "$f")"
    cp -p "$f" "$WORK/source/$f"
  fi
done

# If DIAG_SCRIPT is supplied, include the exact script that generated the
# previous diagnostic CSV archives. Otherwise record candidate scripts.
if [[ -n "${DIAG_SCRIPT:-}" ]]; then
  if [[ ! -f "$DIAG_SCRIPT" ]]; then
    echo "ERROR: DIAG_SCRIPT does not exist: $DIAG_SCRIPT" >&2
    exit 4
  fi
  mkdir -p "$WORK/history/${NAME}/diagnostic_source"
  cp -p "$DIAG_SCRIPT" "$WORK/history/${NAME}/diagnostic_source/"
else
  find . -path './.git' -prune -o -path './.venv' -prune -o -path './venv' -prune \
    -type f \( -iname '*diagnos*.py' -o -iname '*audit*.py' \) -print 2>/dev/null \
    > "$WORK/history/${NAME}/diagnostic_script_candidates.txt" || true
fi

# Use Python's standard library so the collection does not depend on the zip CLI.
python - "$WORK/history" "$HISTORY_ZIP" <<'PY'
import os, sys, zipfile
src, out = sys.argv[1:]
with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
    for root, _, files in os.walk(src):
        for name in files:
            path = os.path.join(root, name)
            z.write(path, os.path.relpath(path, src))
print(out)
PY
python - "$WORK/checkpoints" "$CHECKPOINT_ZIP" <<'PY'
import os, sys, zipfile
src, out = sys.argv[1:]
with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_STORED) as z:
    for root, _, files in os.walk(src):
        for name in files:
            path = os.path.join(root, name)
            z.write(path, os.path.relpath(path, src))
print(out)
PY

echo
echo "Collection complete:"
echo "  History/provenance: $HISTORY_ZIP"
echo "  Full checkpoints:  $CHECKPOINT_ZIP"
echo
echo "If diagnostic_script_candidates.txt lists your diagnosis script, rerun with:"
echo "  DIAG_SCRIPT=path/to/your_diagnose.py bash collect_geometry10_audit.sh"
