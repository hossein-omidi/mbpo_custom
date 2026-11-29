#!/usr/bin/env bash
# Run from the repository root, after installation and acceptance tests.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
NAME=${NAME:-geom10_multirate_v5_100ep_2seed}
DRAWS=${DRAWS:-3}
python -m PV_experiments.train --name "$NAME" --seeds 0:1 --epochs 100 --device cpu --model-epochs 5 --model-max-train-samples 5000 --dry-run
python -m PV_experiments.train --name "$NAME" --seeds 0:1 --epochs 100 --device cpu --model-epochs 5 --model-max-train-samples 5000
python -m PV_experiments.status --name "$NAME"
python -m PV_experiments.evaluate --name "$NAME" --mode smoke --draws 3
python -m PV_experiments.evaluate --name "$NAME" --mode model --realization-id 0
python -m PV_experiments.evaluate --name "$NAME" --mode validation --draws "$DRAWS"
python -m PV_experiments.represent --name "$NAME" --kind collect --stage validation --scope representative --trajectory-tag v5
python -m PV_experiments.represent --name "$NAME" --kind all --stage validation --with-trajectories --scope representative --trajectory-tag v5 --tag v5
python -m PV_experiments.report --name "$NAME" --kind all --stage validation
python -m PV_experiments.advanced_report --name "$NAME" --kind all --stage validation --tag v5
python -m PV_experiments.status --name "$NAME"
