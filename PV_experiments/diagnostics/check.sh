#!/usr/bin/env bash
# Offline tests. An optional argument supplies the directory of paired evaluation tables.
set -euo pipefail
cd "$(dirname "$0")/../.."
if (( $# > 1 )); then
    echo 'Usage: bash PV_experiments/diagnostics/check.sh [evaluation_directory]' >&2
    exit 2
fi
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export PV_POLICY_OBSERVATION_MODE=thermal6_solar_relative PV_POLICY_ENCODER=weather_gru
unset PYTHONOPTIMIZE
python -m pytest -q --tb=short \
    SB3_workspace/tests/test_{day_block_schedule_v2,geometry10_action_slew,logging_regression,motion_critic,dueling_critic,paired_actions,sac_device,native_runtime,thermal6_diffuse_mode,thermal6_ghi_mode,thermal6_mode,thermal6_solar_relative_mode,weather_gru}.py \
    MBPO_workspace/tests/test_{stage5_training_recovery,stage6_readiness}.py \
    SAC_workspace/tests/test_{session_integrity,standalone_sac_reporting}.py
python -m PV_experiments.diagnostics.bellman_probe
if (( $# )); then
    python -m PV_experiments.diagnostics.paired "$1"
    output="$(mktemp -d "${TMPDIR:-/tmp}/pv-geometry.XXXXXXXX")"
    python -m PV_experiments.diagnostics.geometry_check "$1/trajectories_draw0.csv" "$output"
    printf 'Per-date geometry results in %s/geometry_by_day.csv\n' "$output"
fi
