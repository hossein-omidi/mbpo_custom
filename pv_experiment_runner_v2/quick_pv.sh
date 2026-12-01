#!/usr/bin/env bash
# One-command presets for the existing verified manager. No new learning code.
set -Eeuo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
runner="$here/run_pv_experiment.sh"
usage() { cat <<'HELP'
Usage (from repository root):
  bash quick_pv.sh smoke NAME [--dry-run]
  bash quick_pv.sh pilot NAME [--dry-run]
  bash quick_pv.sh long  NAME [--dry-run]
  bash quick_pv.sh post  NAME [--dry-run]

smoke: 5 episodes, seed 0, full validation with 3 draws and representative
       trajectories; no fabricated multi-seed or fitted-ensemble statistics.
pilot: 200 episodes, seeds 0:1, pause at 150, resume, full validation with
       10 draws, all eligible figures, readiness audit at the end.
long:  2000 episodes, seeds 0:4, readiness-gated training, full validation
       with 100 draws and all eligible figures. Accepted pilot is $PV_PILOT
       (default pilot_g10). No automatic final test access.
post:  Existing completed experiment only; native verified cached draw counts
       are reused, or default to 10 for previously unevaluated validation.

New smoke/pilot presets explicitly select the repository's hypothetical 5%
uncertainty specification. Set PV_SPEC to a different explicit spec path.
For interruption/recovery or custom flags use run_pv_experiment.sh directly.
Set PV_TAG and PV_TRAJECTORY_TAG for fresh figure/collection tags (default v1).
HELP
}
[[ $# -gt 0 ]] || { usage; exit 2; }
case $1 in -h|--help) usage; exit 0;; esac
[[ $# == 2 || ( $# == 3 && $3 == --dry-run ) ]] || { usage >&2; exit 2; }
profile=$1; name=$2; dry=(); [[ $# == 2 ]] || dry=(--dry-run)
[[ $name =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ ]] || { echo 'Invalid experiment name' >&2; exit 2; }
[[ -f PV_experiments/train.py ]] || { echo 'Run from repository root' >&2; exit 2; }
base="outputs/paper_experiments/$name/experiment.json"
common=(--name "$name" --tag "${PV_TAG:-v1}" --trajectory-tag "${PV_TRAJECTORY_TAG:-v1}" --scope representative)
spec=(--hypothetical); [[ -z ${PV_SPEC:-} ]] || spec=(--uncertainty-spec "$PV_SPEC")
run() { bash "$runner" "$@" "${dry[@]}"; }
# New-run presets cannot silently overwrite or restart an existing experiment.
if [[ $profile != post && -e $base ]]; then
  echo "Experiment already exists: $name. Use the main runner with --resume or --phase post." >&2; exit 2
fi
case $profile in
 smoke)
   echo 'Smoke preset: 5 episodes, no meaningful optimization or ensemble training.'
   run "${common[@]}" --profile smoke --evaluation full --draws 3 "${spec[@]}";;
 pilot)
   run "${common[@]}" --profile pilot --phase train --pause-after 150 "${spec[@]}"
   if ((${#dry[@]})); then
     printf '\nAfter successful pause, execute: '; printf '%q ' bash "$runner" "${common[@]}" --profile pilot --resume --phase all --draws 10; printf '\nThen run readiness: '; printf '%q ' bash "$runner" --name "$name" --phase readiness; printf '\n'
   else
     run "${common[@]}" --profile pilot --resume --phase all --draws 10
     run --name "$name" --phase readiness
   fi;;
 long)
   pilot=${PV_PILOT:-pilot_g10}
   echo "Production uses accepted pilot: $pilot"
   run "${common[@]}" --profile long --pilot "$pilot";;
 post)
   run "${common[@]}" --phase post;;
 *) usage >&2; exit 2;;
esac
