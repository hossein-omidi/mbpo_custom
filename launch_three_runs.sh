
#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# 1. Environment
# ============================================================

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate pv-experiment

cd "$HOME/projects/PVLIB_Paper/mbpo_custom-v3"

BRANCH="$(git branch --show-current)"

if [[ "$BRANCH" != "experiment/v3" ]]; then
    echo "ERROR: Expected experiment/v3, found $BRANCH"
    exit 1
fi

echo "Branch: $BRANCH"
echo "Commit: $(git rev-parse HEAD)"

export PYTHONPATH="$PWD"
export PV_POLICY_OBSERVATION_MODE=thermal6_solar_relative
export PV_POLICY_ENCODER=weather_gru

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg

# ============================================================
# 2. Shared experiment configuration
# ============================================================

EPOCHS=5040
SEED=0

BASE="$PWD/outputs/paper_experiments"
LOG_DIR="$PWD/outputs/training_logs"

mkdir -p "$LOG_DIR"

NAME_PAIRED="sac_paired_motion_${EPOCHS}_seed${SEED}"
NAME_TEMPORAL="sac_temporal_motion_${EPOCHS}_seed${SEED}"
NAME_BOTH="sac_both_motion_${EPOCHS}_seed${SEED}"

# Default hypothetical uncertainty.
# Alternatively, replace this array with:
# UNCERTAINTY_ARGS=(--uncertainty-spec "/absolute/path/to/uncertainty_spec.json")

UNCERTAINTY_ARGS=(--use-default-hypothetical-uncertainty)

# ============================================================
# 3. Detect GPU resources
# ============================================================

GPU_COUNT=$(python -c 'import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)')

if (( GPU_COUNT == 0 )); then
    echo "ERROR: No CUDA GPU available."
    exit 1
fi

echo "Available GPUs: $GPU_COUNT"

if (( GPU_COUNT >= 3 )); then
    GPU_PAIRED=0
    GPU_TEMPORAL=1
    GPU_BOTH=2
elif (( GPU_COUNT == 2 )); then
    GPU_PAIRED=0
    GPU_TEMPORAL=1
    GPU_BOTH=1
else
    GPU_PAIRED=0
    GPU_TEMPORAL=0
    GPU_BOTH=0
    echo "WARNING: All three jobs will share one GPU."
fi

# ============================================================
# 4. Safety checks before launching any job
# ============================================================

for NAME in "$NAME_PAIRED" "$NAME_TEMPORAL" "$NAME_BOTH"; do

    if [[ -e "$BASE/$NAME" ]]; then
        echo "ERROR: Experiment already exists: $NAME"
        echo "Use a new name or the explicit resume procedure."
        exit 1
    fi

    if [[ -e "$LOG_DIR/${NAME}.log" ]]; then
        echo "ERROR: Log already exists: $NAME"
        echo "Preserve the existing log or choose a new name."
        exit 1
    fi

done

# ============================================================
# 5. Shared training arguments
# ============================================================

COMMON_ARGS=(
    --algorithm sac
    --seeds "$SEED"
    --epochs "$EPOCHS"
    --device cuda
    --critic-architecture dueling
)

# ============================================================
# 6. Launch function
# ============================================================

launch_job() {

    local name="$1"
    local variant="$2"
    local gpu="$3"

    local logfile="$LOG_DIR/${name}.log"
    local pidfile="$LOG_DIR/${name}.pid"

    CUDA_VISIBLE_DEVICES="$gpu" \
    nohup python -u -m PV_experiments.train \
        --name "$name" \
        "${COMMON_ARGS[@]}" \
        --sac-variant "$variant" \
        "${UNCERTAINTY_ARGS[@]}" \
        > "$logfile" 2>&1 < /dev/null &

    local pid=$!

    echo "$pid" > "$pidfile"

    printf '%-10s GPU=%s PID=%s\n' "$variant" "$gpu" "$pid"
    echo "Log: $logfile"

    # Stagger initialization to reduce simultaneous resource spikes.
    sleep 15

    if ! kill -0 "$pid" 2>/dev/null; then
        echo "ERROR: $variant exited during startup."
        tail -n 30 "$logfile"
        return 1
    fi
}

# ============================================================
# 7. Launch independent experiments
# ============================================================

echo "Launching independent SAC experiments..."

launch_job "$NAME_PAIRED" paired "$GPU_PAIRED"
launch_job "$NAME_TEMPORAL" temporal "$GPU_TEMPORAL"
launch_job "$NAME_BOTH" both "$GPU_BOTH"

echo
echo "All three processes survived their initial startup checks."
echo "Inspect their logs to confirm successful preflight and training."
echo "Logs: $LOG_DIR"

nvidia-smi
