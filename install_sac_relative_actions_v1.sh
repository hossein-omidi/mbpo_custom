#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PATCH_FILE="${1:-${SCRIPT_DIR}/sac_relative_actions_v1.patch}"

if ! git rev-parse --show-toplevel >/dev/null 2>&1; then
  echo "ERROR: Run this script from inside the mbpo_custom Git repository." >&2
  exit 2
fi
REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"

if [[ ! -f "$PATCH_FILE" ]]; then
  echo "ERROR: Patch file not found: $PATCH_FILE" >&2
  exit 2
fi

CURRENT_HEAD="$(git rev-parse --short HEAD)"
echo "Current repository revision: $CURRENT_HEAD"
# No commit-id dependency: git apply --check validates the actual source context.

if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "ERROR: Tracked local changes exist. Commit or back them up before applying." >&2
  git status --short >&2
  exit 4
fi

echo "Checking patch applicability..."
git apply --check "$PATCH_FILE"

echo "Applying normalized relative-action patch..."
git apply "$PATCH_FILE"

echo "Checking whitespace..."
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
echo "PATCH APPLIED AND FOCUSED TESTS PASSED."
echo "Review the changes with: git diff --stat && git diff"
echo "No training run was started; old SAC/MBPO checkpoints must not be resumed under the new action semantics."
