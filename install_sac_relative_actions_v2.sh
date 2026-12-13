#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PATCH_FILE="${1:-${SCRIPT_DIR}/sac_relative_actions_v1.patch}"
EXPECTED_HEAD="06bfaf109cbbc620e2abc79ad5f4a192752f0626"

fail() {
  echo "ERROR: $*" >&2
  exit 2
}

git rev-parse --show-toplevel >/dev/null 2>&1 \
  || fail "Run this script from inside the mbpo_custom Git repository."

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"

[[ -f "$PATCH_FILE" ]] || fail "Patch file not found: $PATCH_FILE"

HEAD="$(git rev-parse HEAD)"
echo "Repository: $REPO_ROOT"
echo "Full HEAD:  $HEAD"

if [[ "$HEAD" != "$EXPECTED_HEAD" ]]; then
  echo "This patch was prepared for a different base revision." >&2
  echo "Expected: $EXPECTED_HEAD" >&2
  echo "Actual:   $HEAD" >&2
  echo "No files were changed." >&2
  exit 3
fi

if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "Tracked local changes exist. Nothing was changed." >&2
  git status --short >&2
  exit 4
fi

echo "Checking patch applicability (strict)..."
APPLY_MODE="strict"
if ! git apply --check "$PATCH_FILE"; then
  echo "Strict context check failed. Testing whitespace-tolerant context..." >&2
  if git apply --ignore-space-change --check "$PATCH_FILE"; then
    APPLY_MODE="ignore-space-change"
    echo "Patch matches when whitespace-only context differences are ignored."
  elif git apply --ignore-whitespace --check "$PATCH_FILE"; then
    APPLY_MODE="ignore-whitespace"
    echo "Patch matches when context whitespace differences are ignored."
  else
    echo >&2
    echo "Patch does not match this checkout. Nothing was changed." >&2
    echo "Line-ending information for the three reported files:" >&2
    git ls-files --eol -- \
      mbpo/geometry10.py \
      SB3_workspace/tests/test_geometry10_action_slew.py \
      tests/test_instantaneous_action_contract.py >&2
    echo >&2
    echo "Please send the output of these commands:" >&2
    echo "  git rev-parse HEAD" >&2
    echo "  git ls-files --eol -- mbpo/geometry10.py SB3_workspace/tests/test_geometry10_action_slew.py tests/test_instantaneous_action_contract.py" >&2
    echo "  git show HEAD:mbpo/geometry10.py | sha256sum" >&2
    echo "  sha256sum mbpo/geometry10.py" >&2
    exit 5
  fi
fi

echo "Applying patch ($APPLY_MODE)..."
case "$APPLY_MODE" in
  strict)
    git apply "$PATCH_FILE"
    ;;
  ignore-space-change)
    git apply --ignore-space-change "$PATCH_FILE"
    ;;
  ignore-whitespace)
    git apply --ignore-whitespace "$PATCH_FILE"
    ;;
esac

git diff --check

echo "Compiling changed Python modules..."
python -m compileall -q \
  mbpo/geometry10.py \
  mbpo/env/pv_tracking.py \
  mbpo/env/baseline_contract.py \
  SAC_workspace/src/environment/environment.py \
  MBPO_workspace/src/dynamics.py \
  PV_experiments/single_day.py \
  PV_experiments/representation/trajectories.py \
  two_day_sac_test/two_day_sac_plot.py

echo "Running focused action-contract tests..."
python -m pytest -q \
  SB3_workspace/tests/test_geometry10_action_slew.py \
  geometry10_tests/test_target_action_integration.py \
  geometry10_tests/test_managed.py \
  MBPO_workspace/tests/test_stage4_actuator_audit.py \
  tests/test_instantaneous_action_contract.py

echo
echo "PATCH APPLIED; FOCUSED TESTS PASSED."
echo "Review with: git diff --stat && git diff"
echo "Do not resume old SAC/MBPO replay buffers or checkpoints under the new action semantics."
echo "No training run was started."
