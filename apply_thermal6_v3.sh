#!/usr/bin/env bash
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel)"
PATCH_FILE="${1:-$ROOT/thermal6_v3_two_pass_unbiased.patch}"

if [[ ! -f "$PATCH_FILE" ]]; then
    echo "Patch file not found: $PATCH_FILE" >&2
    echo "Copy thermal6_v3_two_pass_unbiased.patch into the repository root or pass its path." >&2
    exit 2
fi

PATCH_FILE="$(realpath "$PATCH_FILE")"

# Context-based check only: no branch checkout, commit ID, or source-file hash.
git -C "$ROOT" apply --check "$PATCH_FILE"
git -C "$ROOT" apply "$PATCH_FILE"

echo "Thermal6 V3 patch applied."
echo "Next: run the focused pytest command from the patch instructions."
