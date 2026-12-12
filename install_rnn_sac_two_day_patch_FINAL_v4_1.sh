#!/usr/bin/env bash
set -Eeuo pipefail

# Safe installer for rnn_sac_two_day_smoothing_diagnostics_FINAL_v4_1.patch
# Run from any directory; the script locates the Git repository from the current
# directory and the patch beside this installer (or from the first argument).

EXPECTED_BRANCH='RNN'
EXPECTED_HEAD='78e7b184cff502cefe961878012fd57ee42a5b8b'
EXPECTED_PATCH_SHA='fb5fe96c88f8de2801136ae677f4a6800da3801740d14b02ba11f6307c8b1e22'
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PATCH_FILE="${1:-${SCRIPT_DIR}/rnn_sac_two_day_smoothing_diagnostics_FINAL_v4_1.patch}"
MODE="${2:-}"

if [[ ! -d .git ]] && ! git rev-parse --show-toplevel >/dev/null 2>&1; then
  echo '[ERROR] Run this installer from inside your mbpo_custom Git repository.' >&2
  exit 2
fi
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"

if [[ ! -f "$PATCH_FILE" ]]; then
  echo "[ERROR] Patch file not found: $PATCH_FILE" >&2
  echo 'Put the FINAL_v4_1.patch beside this installer or pass its path as argument 1.' >&2
  exit 2
fi
PATCH_FILE="$(realpath "$PATCH_FILE")"

BRANCH="$(git branch --show-current)"
HEAD="$(git rev-parse HEAD)"
if [[ "$BRANCH" != "$EXPECTED_BRANCH" ]]; then
  echo "[ERROR] Expected branch $EXPECTED_BRANCH; found $BRANCH." >&2
  exit 2
fi
if [[ "$HEAD" != "$EXPECTED_HEAD" ]]; then
  echo "[ERROR] Wrong base commit. Expected $EXPECTED_HEAD; found $HEAD." >&2
  exit 2
fi

ACTUAL_SHA="$(sha256sum "$PATCH_FILE" | awk '{print $1}')"
if [[ "$ACTUAL_SHA" != "$EXPECTED_PATCH_SHA" ]]; then
  echo '[ERROR] Patch SHA-256 does not match the reviewed FINAL_v4_1 file.' >&2
  echo "Expected: $EXPECTED_PATCH_SHA" >&2
  echo "Found:    $ACTUAL_SHA" >&2
  exit 2
fi

# Refuse to overwrite any local edits in files this patch changes.
TARGETS=(
  mbpo/geometry10.py
  mbpo/env/pv_tracking.py
  examples/config/pv_tracking/conf_geometry10.py
  SAC_workspace/src/environment/environment.py
  MBPO_workspace/src/dynamics.py
  SAC_workspace/src/config/config.py
  two_day_sac_test/two_day_sac_train.py
  two_day_sac_test/run_two_day_sac_test.py
  SB3_workspace/policy.py
  SB3_workspace/workflow.py
  SAC_workspace/src/training/experiment_protocol.py
  SB3_workspace/tests/test_weather_gru.py
  SB3_workspace/tests/test_day_block_schedule_v2.py
  SB3_workspace/tests/test_native_runtime.py
)
if ! git diff --quiet HEAD -- "${TARGETS[@]}"; then
  echo '[ERROR] One or more patch target files already have tracked modifications.' >&2
  echo 'Commit/stash those changes or restore the target files before installing.' >&2
  git status --short -- "${TARGETS[@]}" >&2
  exit 2
fi
for new_file in mbpo/env/tracking_diagnostics.py SB3_workspace/tests/test_geometry10_action_slew.py; do
  if [[ -e "$new_file" ]]; then
    echo "[ERROR] Refusing to overwrite existing file: $new_file" >&2
    exit 2
  fi
done

# Check all hunks before changing anything.
echo '[1/4] Checking patch contexts...'
git apply --check "$PATCH_FILE"
if [[ "$MODE" == '--check-only' ]]; then
  echo '[OK] Patch applies cleanly. No files were changed.'
  exit 0
fi

APPLIED=0
rollback() {
  if [[ "$APPLIED" == '1' ]]; then
    echo '[ROLLBACK] Reverting the patch because validation failed...' >&2
    if git apply -R "$PATCH_FILE"; then
      APPLIED=0
      echo '[ROLLBACK] Original tracked files restored; added patch files removed.' >&2
    else
      echo '[CRITICAL] Automatic reverse-apply failed. Preserve the working tree and inspect git diff.' >&2
    fi
  fi
}

# Apply only after the complete patch has passed --check.
echo '[2/4] Applying patch...'
git apply "$PATCH_FILE"
APPLIED=1

if ! git diff --check; then
  rollback
  exit 1
fi

echo '[3/4] Compiling modified Python modules...'
if ! python -m py_compile \
  mbpo/geometry10.py \
  mbpo/env/pv_tracking.py \
  mbpo/env/tracking_diagnostics.py \
  SAC_workspace/src/environment/environment.py \
  MBPO_workspace/src/dynamics.py \
  SAC_workspace/src/config/config.py \
  two_day_sac_test/two_day_sac_train.py \
  two_day_sac_test/run_two_day_sac_test.py \
  SB3_workspace/policy.py \
  SB3_workspace/workflow.py \
  SAC_workspace/src/training/experiment_protocol.py; then
  rollback
  exit 1
fi

if [[ "$MODE" != '--no-tests' ]]; then
  echo '[4/4] Running focused SAC/GRU/scheduler/action tests...'
  echo '[INFO] SAC-only validation: excluding the MBPO mixed-replay ensemble test.'
  if ! python -m pytest -q \
    SB3_workspace/tests/test_geometry10_action_slew.py \
    SB3_workspace/tests/test_day_block_schedule_v2.py \
    SB3_workspace/tests/test_weather_gru.py \
    SB3_workspace/tests/test_native_runtime.py \
    -k 'not test_ensemble_fits_only_native_real_rows_and_supplies_mixed_updates'; then
    rollback
    exit 1
  fi
else
  echo '[4/4] Tests skipped by --no-tests; syntax checks passed.'
fi

APPLIED=0
echo
echo '[SUCCESS] Patch installed and requested validation passed.'
git status --short
git diff --stat
