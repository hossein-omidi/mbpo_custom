#!/usr/bin/env bash
# Geometry10 managed CPU experiment orchestration. No independent physics/statistics.
set -Eeuo pipefail

usage() {
  cat <<'HELP'
Usage: bash run_pv_experiment.sh --name NAME [options]

  --root DIR                 Repository root (default: current directory)
  --python PATH              Python executable (default: $PYTHON or python)
  --phase all|train|eval|post|figures|status|dataset|readiness|check
                             all = training then post; post = eval + reports/figures
                             figures = reports/figures from existing sealed evaluations
                             default: all; dataset/check do not require a name
  --profile smoke|pilot|long|custom
                             New training defaults: smoke 5 epochs/seed 0,
                             pilot 200 epochs/seeds 0:1, long 2000/seeds 0:4.
                             custom requires explicit epochs and seeds for new runs.
  --name NAME                Immutable managed experiment name
  --seeds 0:4|0,2,4          Inclusive range or explicit list; existing: frozen set
  --epochs N                 Absolute final episode count, not additional episodes
  --uncertainty-spec PATH    Explicit spec, relative to repository or absolute
  --hypothetical             Explicitly select repository hypothetical 5% spec
  --model-epochs N           MBPO fit override (exploratory runs only)
  --model-max-train-samples N MBPO fit row cap (exploratory runs only)
  --pause-after N            Scheduled checkpoint before final epoch (train only)
  --resume                   Resume matching, incomplete checkpoints (train only)
  --pilot NAME               Accepted pilot for production training; inherits its spec
                             Required for --profile long training and resume.
  --stage validation|test    Default validation; test only in eval/post/figures
  --confirm-test             Required for every test-scoped operation
  --evaluation smoke|full    Smoke = two validation days; full = complete chosen split
                             Default smoke for smoke profile; full otherwise
  --draws N                  Full evaluation draws (>=2); default smoke 3,
                             pilot/custom 10, long 100. Reuse existing count if omitted.
  --smoke-draws N            Smoke draws (>=2; default 3 or existing count)
  --realization-id N         Model validation weather draw (default 0)
  --no-model                 Skip model validation/model figures (test default)
  --model                    Include validation-only model diagnostics, also with test
  --figures all|none|LIST    Comma-separated dataset,training,learning,evaluation,model,
                             trajectories. Default all eligible kinds; test default
                             only evaluation/trajectories (other kinds are validation).
  --reports auto|none|all|learning|monte-carlo
                             Default auto: valid multi-seed reports, full seed set only
  --advanced auto|none|all|learning|calendar
                             Default auto: eligible advanced learning/calendar plots
  --scope representative|full|none
                             Trajectory scope (default representative; none disables)
  --tag NAME                 Figure publication tag (default v1; use fresh tag to replot)
  --trajectory-tag NAME      Raw collection tag (default v1; reuse to avoid replay)
  --scientific-tests         With --phase check, also run focused scientific tests
  --dry-run                  Print shell command plan only; no experiment writes.
                             Actual native managers validate runtime/data and seals.
  -h, --help                 Show this help

Run in the existing pv-experiment CPU environment. This script never installs
packages, bypasses preflight, deletes experiment outputs, changes training
settings silently, or opens test evaluation by default. See README for examples.
HELP
}
die() { printf 'ERROR: %s\n' "$*" >&2; exit 2; }
note() { printf '\n[PV] %s\n' "$*"; }
need() { [[ $# -ge 2 && -n ${2:-} && $2 != --* ]] || die "Missing value for $1"; }
positive() { [[ $2 =~ ^[1-9][0-9]*$ ]] || die "$1 must be a positive integer"; }
nonnegative() { [[ $2 =~ ^(0|[1-9][0-9]*)$ ]] || die "$1 must be a nonnegative integer"; }
identifier() { [[ $2 =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ ]] || die "Invalid $1: $2"; }
choice() { local label=$1 value=$2; shift 2; local item; for item in "$@"; do [[ $value == "$item" ]] && return 0; done; die "Invalid $label: $value (expected $*)"; }
run() {
  printf '\n+ '; printf '%q ' "$@"; printf '\n'
  if (( ! dry )); then "$@"; fi
}
mod() { local module=$1; shift; run "$py" -m "$module" "$@"; }
root=$PWD; py=${PYTHON:-python}; name=; phase=all; profile=custom
seeds=; epochs=; spec=; hypo=0; resume=0; pause=; model_epochs=; model_samples=; pilot=
stage=validation; confirm=0; eval_mode=; draws=; smoke_draws=; realization=0; model_mode=auto
figures=all; reports=auto; advanced=auto; scope=representative; tag=v1; traj_tag=v1; dry=0; scientific_tests=0
while (($#)); do
  case $1 in
    -h|--help) usage; exit 0;;
    --root) need "$@"; root=$2; shift 2;;
    --python) need "$@"; py=$2; shift 2;;
    --name) need "$@"; name=$2; shift 2;;
    --phase) need "$@"; phase=$2; shift 2;;
    --profile) need "$@"; profile=$2; shift 2;;
    --seeds) need "$@"; seeds=$2; shift 2;;
    --epochs) need "$@"; epochs=$2; shift 2;;
    --uncertainty-spec) need "$@"; spec=$2; shift 2;;
    --hypothetical) hypo=1; shift;;
    --resume) resume=1; shift;;
    --pause-after) need "$@"; pause=$2; shift 2;;
    --model-epochs) need "$@"; model_epochs=$2; shift 2;;
    --model-max-train-samples) need "$@"; model_samples=$2; shift 2;;
    --pilot) need "$@"; pilot=$2; shift 2;;
    --stage) need "$@"; stage=$2; shift 2;;
    --confirm-test) confirm=1; shift;;
    --evaluation) need "$@"; eval_mode=$2; shift 2;;
    --draws) need "$@"; draws=$2; shift 2;;
    --smoke-draws) need "$@"; smoke_draws=$2; shift 2;;
    --realization-id) need "$@"; realization=$2; shift 2;;
    --no-model) model_mode=no; shift;;
    --model) model_mode=yes; shift;;
    --figures) need "$@"; figures=$2; shift 2;;
    --reports) need "$@"; reports=$2; shift 2;;
    --advanced) need "$@"; advanced=$2; shift 2;;
    --scope) need "$@"; scope=$2; shift 2;;
    --tag) need "$@"; tag=$2; shift 2;;
    --trajectory-tag) need "$@"; traj_tag=$2; shift 2;;
    --scientific-tests) scientific_tests=1; shift;;
    --dry-run) dry=1; shift;;
    *) die "Unknown option: $1 (see --help)";;
  esac
done
choice phase "$phase" all train eval post figures status dataset readiness check
choice profile "$profile" smoke pilot long custom
choice stage "$stage" validation test
choice reports "$reports" auto none all learning monte-carlo
choice advanced "$advanced" auto none all learning calendar
choice scope "$scope" representative full none
identifier tag "$tag"; identifier trajectory-tag "$traj_tag"
nonnegative realization-id "$realization"
for pair in "epochs:$epochs" "pause-after:$pause" "model-epochs:$model_epochs" "model-max-train-samples:$model_samples"; do
  [[ -z ${pair#*:} ]] || positive "${pair%%:*}" "${pair#*:}"
done
for pair in "draws:$draws" "smoke-draws:$smoke_draws"; do
  if [[ -n ${pair#*:} ]]; then positive "${pair%%:*}" "${pair#*:}"; (( ${pair#*:} >= 2 )) || die "${pair%%:*} must be >=2"; fi
done
[[ -z $spec || $hypo == 0 ]] || die 'Choose either --uncertainty-spec or --hypothetical.'
cd -- "$root" || die "Cannot enter repository: $root"
root=$PWD
[[ -f PV_experiments/train.py && -f PV_experiments/represent.py && -f MBPO_workspace/src/sample_complexity.py ]] || die 'Run from the Geometry10 repository root, or set --root.'
command -v "$py" >/dev/null 2>&1 || die "Python executable not found: $py"
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
trap 'rc=$?; printf "\n[PV] Failed (exit %s, line %s). Existing files were not deleted. Inspect native diagnostics before retrying.\n" "$rc" "$LINENO" >&2; exit "$rc"' ERR

if [[ $phase == check ]]; then
  mod pip check
  tests=(SAC_workspace/tests SB3_workspace/tests MBPO_workspace/tests)
  if (( scientific_tests )); then
    [[ -f geometry10_tests/test_scientific_representation.py ]] || die 'Focused scientific test module not found.'
    tests+=(geometry10_tests/test_scientific_representation.py)
  fi
  mod pytest -q -ra "${tests[@]}"
  exit 0
fi
if [[ $phase == dataset ]]; then
  [[ $stage == validation ]] || die 'Dataset catalogue is not a test-performance report.'
  mod PV_experiments.represent --kind dataset --tag "$tag"
  exit 0
fi
[[ -n $name ]] || die '--name is required for this phase.'
identifier name "$name"
three_day=$("$py" -c 'from SAC_workspace.src.config.config import read_three_day_diagnostic; print(int(read_three_day_diagnostic() is not None))')
if [[ $three_day == 1 ]]; then
  [[ $name == three_day_* ]] || die 'Three-day mode active: use three_day_* or disable the config.'
  [[ $stage == validation ]] || die 'Reserved final test partition is unavailable in diagnostic mode.'
  [[ $phase != readiness ]] || die 'SAC-only diagnostics cannot certify paired production readiness.'
  [[ $model_mode != yes ]] || die 'MBPO model diagnostics unavailable for the three-day cohort.'
  if [[ $phase == status ]]; then mod PV_experiments.three_day_eval --name "$name" --status; exit 0; fi
fi
if [[ $phase == status ]]; then mod PV_experiments.status --name "$name"; exit 0; fi
if [[ $phase == readiness ]]; then mod PV_experiments.readiness --pilot "$name"; exit 0; fi
if [[ $stage == test ]]; then
  (( confirm )) || die 'Test partition requires --confirm-test.'
  [[ $phase == eval || $phase == post || $phase == figures ]] || die 'Use a separate eval/post/figures invocation for the final test partition, after validation review.'
fi
train=0; post=0; evaluate=0; render=0
case $phase in
  all) train=1; post=1; evaluate=1; render=1;;
  train) train=1;;
  eval) post=1; evaluate=1;;
  post) post=1; evaluate=1; render=1;;
  figures) post=1; render=1;;
esac
if (( ! train )); then
  [[ -z $epochs && -z $spec && -z $pause && -z $model_epochs && -z $model_samples && -z $pilot && $resume == 0 && $hypo == 0 ]] || die 'Training settings are not accepted in postprocessing-only phases; the manifest is authoritative.'
fi
if [[ -n $pause ]]; then (( train )) || die '--pause-after requires training.'; fi
if [[ -n $pilot ]]; then identifier pilot "$pilot"; [[ $pilot != "$name" ]] || die 'Pilot and production names must differ.'; fi
base="outputs/paper_experiments/$name"; manifest="$base/experiment.json"
existing=0; [[ ! -f $manifest ]] || existing=1
if (( ! existing && ! train )); then die "Experiment not initialized: $manifest"; fi
if (( resume && ! existing )); then die 'Cannot resume an experiment that has no frozen manifest.'; fi
if [[ -z $eval_mode ]]; then
  if [[ $profile == smoke ]]; then eval_mode=smoke; else eval_mode=full; fi
fi
choice evaluation "$eval_mode" smoke full
[[ $stage != test || $eval_mode == full ]] || die 'Test reporting requires a full test evaluation.'
if [[ $model_mode == auto ]]; then if [[ $stage == test ]]; then model_mode=no; else model_mode=yes; fi; fi
case $profile in
  smoke) default_epochs=5; default_seeds=0; default_draws=3;;
  pilot) default_epochs=200; default_seeds=0:1; default_draws=10;;
  long) default_epochs=2000; default_seeds=0:4; default_draws=100;;
  custom) default_epochs=; default_seeds=; default_draws=10;;
esac
if (( train )) && [[ $profile == long && -z $pilot ]]; then die 'Production profile requires --pilot NAME with a passing readiness audit.'; fi
if (( ! existing )); then
  epochs=${epochs:-$default_epochs}; seeds=${seeds:-$default_seeds}
  [[ -n $epochs && -n $seeds ]] || die 'New custom training requires --epochs and --seeds (or choose a profile).'
  if [[ -z $pilot && -z $spec && $hypo == 0 ]]; then die 'New training requires --uncertainty-spec or explicit --hypothetical.'; fi
fi
if [[ -n $pilot ]]; then
  [[ -z $spec && $hypo == 0 && -z $model_epochs && -z $model_samples && -z $pause ]] || die 'The readiness launcher inherits pilot settings and does not support overrides or a pause.'
fi
# Routing only: the native managers independently validate all scientific input,
# actual checkpoint completion, split, source hashes and report seals.
# For a not-yet-created dry-run, the reviewed 50-episode default is a planning
# estimate only; actual postprocessing eligibility comes from saved metadata.
read_plan() {
  "$py" - "$manifest" "$seeds" "$epochs" "$existing" <<'PY'
import json, pathlib, re, sys
p, requested, epochs, exists = sys.argv[1:]
def parse(s):
    if ':' in s:
        a,b=map(int,s.split(':'))
        if a<0 or b<a or b-a>99: raise ValueError('Invalid inclusive seed range')
        return list(range(a,b+1))
    z=[int(x.strip()) for x in s.split(',')]
    if not z or min(z)<0 or len(set(z))!=len(z): raise ValueError('Seeds must be distinct and nonnegative')
    return sorted(z)
if exists=='1':
    path=pathlib.Path(p); cfg=json.loads(path.read_text()); frozen=cfg['seeds']; n=int(cfg['epochs'])
    sel=parse(requested) if requested else frozen
    if not set(sel)<=set(frozen): raise ValueError('Requested seeds are outside the frozen seed set')
    if epochs and int(epochs)!=n: raise ValueError('Epoch count differs from the frozen experiment; use a new name')
    interval=50; sustain=2
    for s in sel:
        q=path.parent/'runs'/f'sac_seed{s}'/'run_metadata.json'
        if q.is_file():
            md=json.loads(q.read_text()); interval=int(md['evaluation_interval_episodes']); sustain=int(md['sustain_checkpoints']); break
else:
    n=int(epochs); sel=frozen=parse(requested); interval=50; sustain=2
if n<1 or interval<1 or sustain<1: raise ValueError('Invalid schedule')
checks=n//interval+int(n%interval!=0)
print(','.join(map(str,sel)))
print(n)
print(len(sel))
print(int(sel==frozen))
print(checks)
print(sustain)
PY
}
plan=$(read_plan)
mapfile -t plan_fields <<< "$plan"
[[ ${#plan_fields[@]} == 6 ]] || die 'Could not resolve experiment plan.'
sel=${plan_fields[0]}; budget=${plan_fields[1]}; nseed=${plan_fields[2]}; all_seeds=${plan_fields[3]}; checkpoints=${plan_fields[4]}; sustain=${plan_fields[5]}
if [[ -n $pause ]]; then (( pause < budget )) || die 'Pause must precede the frozen final epoch.'; fi
note "Experiment=$name profile=$profile phase=$phase seeds=$sel epochs=$budget stage=$stage"
if (( dry )); then note 'DRY RUN: command plan only; no native modules execute and no files are published.'; fi
# Optional SAC-only diagnostic: ordinary training remains on the original path.
if [[ $three_day == 1 ]]; then
  [[ $profile == custom && $stage == validation && $eval_mode == full ]] || die 'Three-day mode requires custom profile and full validation.'
  [[ -z $pilot && -z $model_epochs && -z $model_samples ]] || die 'No MBPO/pilot options in the three-day SAC diagnostic.'
  [[ $reports == auto || $reports == none ]] || die 'Paired reports are unavailable for SAC-only diagnostics.'
  [[ $advanced == auto || $advanced == none ]] || die 'Paired advanced reports are unavailable for SAC-only diagnostics.'
  [[ $figures == all || $figures == none ]] || die 'Three-day figures must be all or none.'
  if (( train )); then
    cmd=(--name "$name" --device cpu)
    [[ -z $seeds ]] || cmd+=(--seeds "$seeds")
    [[ -z $epochs ]] || cmd+=(--epochs "$epochs")
    [[ -z $spec ]] || cmd+=(--uncertainty-spec "$spec")
    (( ! hypo )) || cmd+=(--use-default-hypothetical-uncertainty)
    [[ -z $pause ]] || cmd+=(--pause-after "$pause")
    (( ! resume )) || cmd+=(--resume)
    mod PV_experiments.train "${cmd[@]}"
    if [[ -n $pause ]]; then note 'Diagnostic paused at native checkpoint boundary.'; exit 0; fi
  fi
  if (( post )); then
    cmd=(--name "$name" --seeds "$sel")
    [[ -z $draws ]] || cmd+=(--draws "$draws")
    [[ $figures != none ]] || cmd+=(--no-figures)
    mod PV_experiments.three_day_eval "${cmd[@]}"
  fi
  note 'Three-day SAC diagnostic complete (paired SAC/MBPO reports intentionally not run).'
  exit 0
fi

# Detect the inspected schema defect before a long combined train/post run.
# Pause-only or training-only runs do not depend on the reporting module.
if (( render )) && [[ -z $pause ]] && [[ $stage == validation ]] && (( nseed>=2 && checkpoints>=2 && checkpoints>=sustain )); then
  if [[ $figures == all || ,$figures, == *,learning,* || $reports == learning || $reports == all || $advanced == learning || $advanced == all || $advanced == auto || ( $reports == auto && $all_seeds == 1 ) ]]; then
    if grep -Fq 'if metadata.get("run_schema") != 2:' MBPO_workspace/src/sample_complexity.py; then
      die 'Legacy run-schema-2 gate detected in sample_complexity.py. Apply supplied postprocessing_schema3.patch before combined training/reporting.'
    fi
  fi
fi

if (( train )); then
  if [[ -n $pilot ]]; then
    cmd=(--pilot "$pilot" --production-name "$name" --seeds "$sel" --epochs "$budget")
    (( ! resume )) || cmd+=(--resume)
    mod PV_experiments.readiness "${cmd[@]}"
  else
    # Passing only the explicit settings avoids accidental overrides on resume.
    cmd=(--name "$name" --device cpu)
    [[ -z $seeds ]] || cmd+=(--seeds "$seeds")
    [[ -z $epochs ]] || cmd+=(--epochs "$epochs")
    [[ -z $spec ]] || cmd+=(--uncertainty-spec "$spec")
    (( ! hypo )) || cmd+=(--use-default-hypothetical-uncertainty)
    [[ -z $model_epochs ]] || cmd+=(--model-epochs "$model_epochs")
    [[ -z $model_samples ]] || cmd+=(--model-max-train-samples "$model_samples")
    [[ -z $pause ]] || cmd+=(--pause-after "$pause")
    (( ! resume )) || cmd+=(--resume)
    mod PV_experiments.train "${cmd[@]}"
  fi
  if [[ -n $pause ]]; then note 'Pause requested. No evaluation of incomplete runs. Resume with the same name, --resume, and no --pause-after.'; exit 0; fi
  if (( ! post )); then exit 0; fi
  if (( ! dry )); then
    existing=1; plan=$(read_plan); mapfile -t plan_fields <<< "$plan"
    sel=${plan_fields[0]}; budget=${plan_fields[1]}; nseed=${plan_fields[2]}; all_seeds=${plan_fields[3]}; checkpoints=${plan_fields[4]}; sustain=${plan_fields[5]}
  fi
fi

# Resolve existing draw counts without trusting them as scientific evidence.
# Native evaluate/report/represent subsequently verify each cached result and seal.
# An existing evaluation is immutable in this manager: never silently change M.
resolve_draws() {
  "$py" - "$base" "$sel" "$1" "$2" "$3" <<'PY'
import json,pathlib,sys
base,seeds,mode,request,default=sys.argv[1:]; seen=set()
for seed in seeds.split(','):
    p=pathlib.Path(base)/'evaluations'/mode/f'seed{seed}'/'mc_summary.json'
    if p.is_file(): seen.add(int(json.loads(p.read_text())['draws_per_day']))
if len(seen)>1: raise ValueError(f'{mode}: existing evaluations have inconsistent draw counts')
if seen and request and int(request)!=next(iter(seen)):
    raise ValueError(f'{mode}: existing evaluation has {next(iter(seen))} draws; requested {request}. Existing results are immutable.')
m=int(request) if request else next(iter(seen),int(default))
if m<2: raise ValueError('At least two draws required')
print(m)
PY
}
common=(--name "$name" --seeds "$sel")
stage_args=(--stage "$stage"); test_args=(); [[ $stage != test ]] || test_args=(--confirm-test)
# Check the actual analysis compatibility defect before starting heavy postprocessing.
# This check is intentionally not an automatic mutation of the repository.
learning_ok=0; (( nseed>=2 && checkpoints>=2 && checkpoints>=sustain )) && learning_ok=1
want_learning=0
if [[ $reports == learning || $reports == all || $advanced == learning || $advanced == all || ,$figures, == *,learning,* ]]; then
  want_learning=1
elif [[ $stage == validation ]] && { [[ $figures == all || $advanced == auto ]] || [[ $reports == auto && $all_seeds == 1 ]]; }; then
  want_learning=$learning_ok
fi
if (( want_learning && render )); then
  if grep -Fq 'if metadata.get("run_schema") != 2:' MBPO_workspace/src/sample_complexity.py; then
    die 'Legacy run-schema-2 gate detected in sample_complexity.py. Apply supplied postprocessing_schema3.patch before learning analysis.'
  fi
fi
if (( render )); then
  if [[ $reports == learning || $reports == all || $advanced == learning || $advanced == all || ,$figures, == *,learning,* ]]; then
    (( learning_ok )) || die 'Requested learning analysis requires >=2 paired seeds and sufficient checkpoints.'
  fi
  if [[ $reports == monte-carlo || $reports == all ]]; then
    (( nseed>=2 )) || die 'Cross-seed legacy reports require at least two seeds.'
  fi
  if [[ $reports == monte-carlo || $reports == all || $advanced == calendar || $advanced == all || ,$figures, == *,evaluation,* || ,$figures, == *,trajectories,* ]]; then
    [[ $eval_mode == full ]] || die 'Requested physical performance figures require --evaluation full.'
  fi
fi
if (( evaluate )); then
  sm=$(resolve_draws smoke "$smoke_draws" 3)
  if [[ $eval_mode == full ]]; then full=$(resolve_draws "$stage" "$draws" "$default_draws"); fi
  mod PV_experiments.evaluate "${common[@]}" --mode smoke --draws "$sm"
  if [[ $model_mode == yes ]]; then mod PV_experiments.evaluate "${common[@]}" --mode model --realization-id "$realization"; fi
  if [[ $eval_mode == full ]]; then mod PV_experiments.evaluate "${common[@]}" --mode "$stage" --draws "$full" "${test_args[@]}"; fi
fi
if (( ! render )); then exit 0; fi

# All eligible outputs are separate transactions. No silent skipping of stale
# figure directories: native managers require a new tag or a narrower selection.
if [[ $reports == auto ]]; then
  reports=none
  if (( nseed>=2 && all_seeds )); then
    if [[ $stage == validation ]] && (( learning_ok )); then reports=learning; fi
    if [[ $eval_mode == full ]]; then if [[ $reports == learning ]]; then reports=all; else reports=monte-carlo; fi; fi
  elif (( nseed<2 )); then note 'Skipping cross-seed legacy reports: seed SD is undefined with one training seed.'
  else note 'Auto legacy reports skipped for seed subset (untagged report paths); use tagged representations instead.'; fi
fi
if [[ $reports == learning || $reports == all ]]; then (( learning_ok )) || die 'Learning reports require at least two paired seeds and enough scheduled validation checkpoints.'; fi
if [[ $reports == monte-carlo || $reports == all ]]; then [[ $eval_mode == full ]] || die 'Monte Carlo reports require full held-out evaluation.'; (( nseed>=2 )) || die 'Cross-seed legacy reports require at least two seeds.'; fi
if [[ $reports != none ]]; then mod PV_experiments.report "${common[@]}" --kind "$reports" "${stage_args[@]}" "${test_args[@]}"; fi

wanted=()
if [[ $figures == all ]]; then
  if [[ $stage == validation ]]; then
    if [[ $eval_mode == full ]]; then wanted+=(dataset); else note 'Smoke-only: skip full weather catalogue rendering (request --figures dataset explicitly if needed).'; fi
    wanted+=(training)
    if (( learning_ok )); then wanted+=(learning); else note 'Skipping learning figures: insufficient paired seeds or scheduled checkpoints (not a failed experiment).'; fi
    [[ $model_mode != yes ]] || wanted+=(model)
  fi
  if [[ $eval_mode == full ]]; then
    wanted+=(evaluation)
    [[ $scope == none ]] || wanted+=(trajectories)
  else note 'Smoke-only evaluation: no full-partition energy/calendar/trajectory figures.'; fi
elif [[ $figures != none ]]; then
  IFS=',' read -r -a wanted <<< "$figures"
fi
# Validate the complete figure selection before any collection or rendering.
declare -A seen_kind=()
for k in "${wanted[@]}"; do
  choice figure "$k" dataset training learning evaluation model trajectories
  [[ ! ${seen_kind[$k]+set} ]] || die "Duplicate figure kind: $k"; seen_kind[$k]=1
  case $k in
    learning) (( learning_ok )) || die 'Learning figures require >=2 paired seeds and sufficient checkpoints.';;
    evaluation|trajectories) [[ $eval_mode == full ]] || die "$k requires --evaluation full.";;
    model) [[ $model_mode == yes ]] || die 'Model figures require --model (and model validation).';;
  esac
  [[ $k != trajectories || $scope != none ]] || die 'Trajectory figures require a collection scope.'
done
# Use the canonical unified renderer when every component is eligible: load
# the verified Monte Carlo inputs once, publish one atomic figure directory.
if [[ $figures == all && $stage == validation && $eval_mode == full && $model_mode == yes ]] && (( learning_ok )); then
  combine=(--kind all --stage validation --tag "$tag" --realization-id "$realization")
  if [[ $scope != none ]]; then
    mod PV_experiments.represent "${common[@]}" --kind collect --stage validation --scope "$scope" --trajectory-tag "$traj_tag"
    combine+=(--with-trajectories --scope "$scope" --trajectory-tag "$traj_tag")
  fi
  mod PV_experiments.represent "${common[@]}" "${combine[@]}"
  wanted=()
fi
for k in "${wanted[@]}"; do
  fig_stage=validation; fa=()
  if [[ $k == evaluation || $k == trajectories ]]; then fig_stage=$stage; fa=("${test_args[@]}"); fi
  if [[ $k == trajectories ]]; then
    # The collector itself is resumable and checks its frozen plan, raw hashes,
    # physical pairing, clock, daily energies, per-step means and SDs.
    mod PV_experiments.represent "${common[@]}" --kind collect --stage "$stage" --scope "$scope" --trajectory-tag "$traj_tag" "${test_args[@]}"
    mod PV_experiments.represent "${common[@]}" --kind trajectories --stage "$stage" --scope "$scope" --trajectory-tag "$traj_tag" --tag "$tag" "${test_args[@]}"
  else
    mod PV_experiments.represent "${common[@]}" --kind "$k" --stage "$fig_stage" --tag "$tag" --realization-id "$realization" "${fa[@]}"
  fi
done
if [[ $advanced == auto ]]; then
  advanced=none
  if [[ $stage == validation ]] && (( learning_ok )); then advanced=learning; fi
  if [[ $eval_mode == full ]]; then if [[ $advanced == learning ]]; then advanced=all; else advanced=calendar; fi; fi
fi
if [[ $advanced == all || $advanced == learning ]]; then
  (( learning_ok )) || die 'Advanced learning requires >=2 paired seeds and sufficient checkpoints.'
  # Keep learning figures in the validation namespace, never label them test.
  mod PV_experiments.advanced_report "${common[@]}" --kind learning --stage validation --tag "$tag"
fi
if [[ $advanced == all || $advanced == calendar ]]; then
  [[ $eval_mode == full ]] || die 'Calendar figures require a full held-out evaluation.'
  mod PV_experiments.advanced_report "${common[@]}" --kind calendar "${stage_args[@]}" --tag "$tag" "${test_args[@]}"
fi
note "Workflow complete: $base (dry-run=${dry})."
