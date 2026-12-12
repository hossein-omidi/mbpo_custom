#!/usr/bin/env bash
set -euo pipefail

NAME="${1:-two_day_gru_800_$(date +%Y%m%d_%H%M%S)}"
UNCERTAINTY_SPEC="${2:-PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json}"
SEED="${3:-0}"

python -m two_day_sac.train \
  --name "${NAME}" \
  --seed "${SEED}" \
  --episodes 800 \
  --uncertainty-spec "${UNCERTAINTY_SPEC}"

python -m two_day_sac.evaluate \
  --name "${NAME}" \
  --extra-draws 0

python -m two_day_sac.plot \
  --name "${NAME}"
