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

