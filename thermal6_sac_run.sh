#!/usr/bin/env bash
# Run from ~/mbpo_custom with pv-experiment activated.
# External convenience launcher only: no installation, source edits or MBPO training.
set -euo pipefail
ACTION=${1:-}
case "$ACTION" in prepare|train|resume) ;; *) echo 'Usage: bash thermal6_sac_run.sh prepare|train|resume' >&2; exit 2;; esac
[[ -f SAC_workspace/src/config/config.py && -f thermal6_mode_v2/evaluate_sac.py ]] || { echo 'Run from repository root' >&2; exit 2; }
EXP=${EXP:-thermal6_full_catalogue_v3}
[[ "$EXP" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || { echo 'Invalid EXP name' >&2; exit 2; }
BASE="$PWD/outputs/$EXP"
SPEC="$BASE/uncertainty.json"
CERT="$BASE/multirate_convergence.json"
AUDIT="$BASE/physical_audit.json"
SOURCE_SPEC=${SOURCE_SPEC:-PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json}
SEEDS=(0 1)
THREADS=${THREADS:-2}
[[ "$THREADS" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid THREADS' >&2; exit 2; }
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS" BLIS_NUM_THREADS="$THREADS" OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
cores=$(nproc)
mem_kib=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
# Conservative budget: 4 GiB per worker, 6 GiB reserve. No oversubscription.
[[ "$mem_kib" =~ ^[0-9]+$ ]] || { echo 'Cannot read available RAM' >&2; exit 2; }
JOBS=$(( (mem_kib - 6*1024*1024)/(4*1024*1024) ))
(( JOBS > cores/THREADS )) && JOBS=$((cores/THREADS))
(( JOBS > 2 )) && JOBS=2
(( JOBS >= 1 )) || { echo 'Insufficient available RAM/CPU for this conservative worker budget. Free resources first.' >&2; exit 2; }
printf 'CPU cores available=%s | RAM available=%.2f GiB | threads/job=%s | parallel jobs=%s\n' "$cores" "$(awk -v m="$mem_kib" 'BEGIN{print m/1048576}')" "$THREADS" "$JOBS"
if [[ "$ACTION" == prepare ]]; then
    mkdir -p "$PWD/outputs"
    mkdir "$BASE" || { echo 'Experiment already exists. Choose a new EXP; never overwrite a plan.' >&2; exit 2; }
    mkdir "$BASE/logs" "$BASE/runs" "$BASE/audits"
    cp "$SOURCE_SPEC" "$SPEC"
else
    [[ -d "$BASE" && -f "$BASE/preflight.sha256" ]] || { echo 'Prepare must complete first' >&2; exit 2; }
fi
exec 9>"$BASE/.launcher.lock"
flock -n 9 || { echo 'Another launcher owns this experiment' >&2; exit 2; }

# Verify ACTUAL SAC configuration, catalogue, exact seeded plans and provenance.
# The plan is external to the training run directory; native checkpoints stay untouched.
python - "$BASE" "$SPEC" "$ACTION" <<'PY'
import json,sys,os
from pathlib import Path
from collections import Counter
from SAC_workspace.src.config.config import load_config
from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol,DayBlockSchedule
from mbpo.env.simulation_clock import CLOCK
from mbpo.audit_support import ROOT,runtime_identity,dataset_identity,digest,sha_file
from mbpo.env.trajectory_uncertainty import normalized_spec
from SB3_workspace.policy import require_cpu_runtime
from SB3_workspace.env import policy_bounds
import torch

def need(ok,why):
    if not ok: raise RuntimeError(why)
base,spec_path,action=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
spec=normalized_spec(json.loads(spec_path.read_text()))
need(spec['enabled'] is True,'Uncertainty disabled')
require_cpu_runtime('cpu')
need(1 <= torch.get_num_threads() <= int(os.environ['OMP_NUM_THREADS']),'Torch thread count exceeds requested budget')
cfg=load_config(weather_uncertainty=spec);a=cfg.algo
need(a.get('policy_observation_mode')=='thermal6' and len(policy_bounds('thermal6')[0])==6,'Thermal6 not active')
for k,v in dict(hidden_sizes=(64,64),start_steps=8000,updates_per_step=2,batch_size=256,lr=.0003,gamma=1.,tau=.005,reward_scale=100.,alpha_init=1.,target_entropy=-2.,min_alpha=None,eval_interval=50,checkpoint_interval=50,training_backend='geometry10_sb3_native_multirate_v1').items():
    need(a.get(k)==v,f'Unexpected SAC setting: {k}={a.get(k)!r}; expected {v!r}')
for env in (cfg.train_env,cfg.eval_env):
    need(env['observation_mode']=='geometry10' and env['power_model']=='pvwatts_sapm','Physical contract changed')
    need(env['weather_uncertainty']==spec,'Weather configuration not propagated')
    need(env['randomize_initial_orientation'] is False,'Initial pose not fixed')
    need(env['movement_penalty']==1. and env['movement_cost_mode']=='geometry','Physical movement cost disabled')
split=build_scenario_protocol(cfg.manifest,cfg.protocol)
expected=dict(mode='uniform_day_cycles_v3',focus_episodes=1,rehearsal_episodes=0,fixed_draw=0,fixed_initial_orientation=True,focus_ids=None)
need(split.get('training_blocks')==expected,f'Unexpected frozen schedule: {split.get("training_blocks")}')
train=set(split['train_ids']);val=set(split['validation_ids']);test=set(split['test_ids']);n=len(train)
need(n==len(split['train_ids']) and n>0 and not(train&val or train&test or val&test),'Scenario partitions overlap or contain duplicates')
need(len(val)==len(split['validation_ids'])==12 and len(test)==len(split['test_ids'])==24,'Unexpected held-out partition size')
E=int(a['epochs']);H=CLOCK.horizon;R=int(a['replay_size'])
need(H==195 and E>=2*n and E%n==0 and R>=E*H,'Expected at least two complete passes and sufficient real replay')
for seed in (0,1):
    sched=DayBlockSchedule(split,seed)
    for start in range(0,E,n):
        c=Counter(sched.at(i)[0] for i in range(start,start+n))
        need(set(c)==train and set(c.values())=={1},f'Seed {seed}: incomplete permutation')
plan=dict(config=cfg.to_dict(),protocol_sha256=split['protocol_sha256'],runtime_sha256=digest(runtime_identity(ROOT,'training')),dataset=dataset_identity(ROOT),spec_file_sha256=sha_file(spec_path),epochs=E,horizon=H,train_days=n,passes=E//n,replay_size=R,seeds=[0,1])
plan=json.loads(json.dumps(plan)) # tuples round-trip exactly as saved configuration
path=base/'plan.json'
if action=='prepare':
    with path.open('x') as f:json.dump(plan,f,indent=2,sort_keys=True,allow_nan=False)
else: need(json.loads(path.read_text())==plan,'Frozen experiment plan changed; do not resume with modified sources/config/data/spec')
print(json.dumps({k:plan[k] for k in ('epochs','horizon','train_days','passes','replay_size','seeds','protocol_sha256')},indent=2))
print('SAC effective parameters:',json.dumps(a,sort_keys=True));print('Torch intra-op threads:',torch.get_num_threads())
PY
EPOCHS=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["epochs"])' "$BASE/plan.json")
export PV_AUDIT_EXPECTED_RUNTIME
PV_AUDIT_EXPECTED_RUNTIME=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["runtime_sha256"])' "$BASE/plan.json")
if [[ "$ACTION" == prepare ]]; then
    python -m pytest -q \
        SAC_workspace/tests/test_reference_config_resolution.py \
        SB3_workspace/tests/test_thermal6_mode.py \
        SB3_workspace/tests/test_native_runtime.py \
        SB3_workspace/tests/test_day_block_schedule_v2.py \
        SAC_workspace/tests/test_sac_math.py \
        SAC_workspace/tests/test_scenario_sampling.py
    for seed in "${SEEDS[@]}"; do
        python geometry10_block_schedule_v2/inspect_schedule.py --algorithm sac --epochs "$EPOCHS" --seed "$seed" --csv "$BASE/plan_seed${seed}.csv" > "$BASE/plan_seed${seed}.json"
    done
    python geometry10_multirate_v1/verify_convergence.py --uncertainty-spec "$SPEC" --draw-ids 0,1 --out "$CERT"
    python -m PostProcessing_MC_patch.tools.verify_mc_environment --uncertainty-spec "$SPEC" --convergence-report "$CERT" --out "$AUDIT"
    python - "$AUDIT" "$CERT" <<'PY'
import json,sys
from mbpo.audit_support import sha_file
r=json.load(open(sys.argv[1]));
if r.get('status')!='passed' or r.get('multirate_convergence_report_sha256')!=sha_file(sys.argv[2]):raise RuntimeError('Physical audit not passed or wrong certificate')
PY
    sha256sum "$SPEC" "$CERT" "$AUDIT" "$BASE/plan.json" > "$BASE/preflight.sha256"
    echo "PREPARE PASS: $BASE (epochs=$EPOCHS)"
    exit 0
fi
sha256sum -c "$BASE/preflight.sha256"
export PV_AUDIT_EXPECTED_CONVERGENCE
PV_AUDIT_EXPECTED_CONVERGENCE=$(sha256sum "$CERT" | cut -d' ' -f1)
# No cross-experiment resume, no automatic downgrade, no synthetic replay.
if [[ "$ACTION" == train ]]; then
    for seed in "${SEEDS[@]}"; do
        [[ ! -e "$BASE/runs/sac_seed$seed" ]] || { echo 'Run directory exists; use resume or new EXP' >&2; exit 2; }
    done
fi
if [[ -n ${PAUSE_AFTER:-} ]]; then
    [[ "$PAUSE_AFTER" =~ ^[1-9][0-9]*$ ]] && (( PAUSE_AFTER < EPOCHS && PAUSE_AFTER % 50 == 0 )) || { echo 'PAUSE_AFTER must be a positive multiple of 50 below final epoch' >&2; exit 2; }
fi
audit_seed() {
    python - "$BASE" "$1" "${2:-}" <<'PY_AUDIT'
import csv,json,pickle,sys
from pathlib import Path
import numpy as np
import torch
from stable_baselines3.common.buffers import ReplayBuffer
from mbpo.audit_support import atomic_json,sha_file,digest,episode_commit
from SAC_workspace.src.training.experiment_protocol import audit_block_history
from PV_experiments.scientific_checks import verify_completed_run
base=Path(sys.argv[1]);seed=int(sys.argv[2]);pause=sys.argv[3];run=base/'runs'/f'sac_seed{seed}'
plan=json.loads((base/'plan.json').read_text());m=json.loads((run/'run_metadata.json').read_text());cfg=json.loads((run/'config.json').read_text());split=json.loads((run/'scenario_split.json').read_text());identity=json.loads((run/'training_identity.json').read_text())
def need(ok,msg):
    if not ok: raise RuntimeError(msg)
E=int(pause) if pause else plan['epochs'];H=plan['horizon'];T=E*H;R=plan['replay_size'];status='paused' if pause else 'completed'
need(m['training_status']==status and m['final_epoch']==E and m['final_env_steps']==T and m['seed']==seed and m['algorithm']=='sac' and m['policy_state_dim']==6 and m['policy_observation_mode']=='thermal6','Unexpected committed run identity')
need(cfg==plan['config'] and split['protocol_sha256']==plan['protocol_sha256'],'Run did not use frozen plan')
need(digest(identity['runtime'])==plan['runtime_sha256'] and identity['convergence_report_sha256']==sha_file(base/'multirate_convergence.json'),'Run runtime/certificate differs from plan')
if not pause:verify_completed_run(run,m)
else:
    receipt=json.loads((run/'stage6_pause_receipt.json').read_text());need(receipt['epoch']==E and receipt['checkpoint_sha256']==sha_file(run/'latest.pt') and not receipt['resumed'],'Invalid pause receipt')
with (run/'episodes.csv').open(newline='') as f:rows=list(csv.DictReader(f))
audit_block_history(split,seed,rows,H,expected_epochs=E)
need(all(str(r['weather_uncertainty_enabled']).lower()=='true' for r in rows),'Weather uncertainty unexpectedly disabled')
# Only trusted local checkpoint produced by this invocation; never load foreign pickle files.
ck=torch.load(run/'latest.pt',map_location='cpu',weights_only=False)
updates=2*max(0,T-plan['config']['algo']['start_steps'])
need(ck['epoch']==E and ck['env_steps']==T and ck['agent']['state_dim']==6 and ck['agent']['spec']['policy_observation_mode']=='thermal6' and ck['agent']['updates']==updates,'Native checkpoint/step/update mismatch')
need(ck['episode_commit']==episode_commit(run/'episodes.csv',E,T,H,updates=updates),'Checkpoint history commitment differs')
rb=pickle.loads(ck['replay']['native_pickle'])
need(type(rb) is ReplayBuffer and rb.buffer_size==R and rb.size()==T and rb.pos==T%R and rb.n_envs==1 and not rb.optimize_memory_usage and rb.next_observations.shape==rb.observations.shape and rb.observations.shape[-1]==6 and rb.actions.shape[-1]==2,'Wrong native replay layout or capacity')
need(ck['replay']['count']==T and not rb.timeouts[:T,0].any(),'Replay count/timeout mismatch')
done=rb.dones[:T,0].astype(bool);np.testing.assert_array_equal(done,np.arange(T)%H==H-1)
need(np.isfinite(rb.observations[:T]).all() and np.isfinite(rb.next_observations[:T]).all() and np.isfinite(rb.actions[:T]).all() and np.isfinite(rb.rewards[:T]).all(),'Nonfinite replay values')
np.testing.assert_allclose(rb.next_observations[:T-1,0][~done[:-1]],rb.observations[1:T,0][~done[:-1]],rtol=0,atol=1e-6)
np.testing.assert_allclose(rb.rewards[:T,0].reshape(E,H).astype(float).sum(axis=1)/cfg['algo']['reward_scale'],[float(r['return_kwh']) for r in rows],atol=2e-6,rtol=1e-6)
result=dict(status='native_replay_integrity_pass',training_status=status,seed=seed,epochs=E,transitions=T,replay_capacity=R,retained=T,evicted=0,terminal_rows=int(done.sum()),updates=updates,policy_state_dim=6,unique_train_days=len({r['scenario_id'] for r in rows}),checkpoint_sha256=sha_file(run/'latest.pt'))
atomic_json(base/'audits'/f'sac_seed{seed}.json',result);print(json.dumps(result,indent=2))
PY_AUDIT
}
run_seed() {
    local seed=$1 run="$BASE/runs/sac_seed$1" log
    local args=(--algorithm sac --uncertainty-spec "$SPEC" --run-dir "$run" --seed "$seed" --epochs "$EPOCHS" --device cpu)
    if [[ "$ACTION" == resume && -d "$run" ]]; then
        [[ -f "$run/latest.pt" && -f "$run/run_metadata.json" ]] || { echo "Missing recovery files: $run" >&2; return 2; }
        if python - "$run" "$EPOCHS" <<'PY'
import json,sys
from pathlib import Path
from PV_experiments.scientific_checks import verify_completed_run
p=Path(sys.argv[1]);m=json.loads((p/'run_metadata.json').read_text())
if m.get('training_status')!='completed':sys.exit(1)
if int(m['final_epoch'])!=int(sys.argv[2]):raise RuntimeError('Completed run has another budget')
verify_completed_run(p,m)
PY
        then echo "Already completed and sealed: seed $seed"; audit_seed "$seed"; return 0
        else
            # A corrupt completed run must not be resumed as if incomplete.
            python - "$run" <<'PY'
import json,sys
from pathlib import Path
m=json.loads((Path(sys.argv[1])/'run_metadata.json').read_text())
if m.get('training_status')=='completed':raise RuntimeError('Completed run failed verification; refusing resume')
PY
        fi
        args+=(--resume "$run/latest.pt")
    elif [[ "$ACTION" == resume ]]; then
        echo "Seed $seed was not started; starting its planned fresh run"
    fi
    [[ -z ${PAUSE_AFTER:-} ]] || args+=(--pause-after "$PAUSE_AFTER")
    log=$(mktemp "$BASE/logs/sac_seed${seed}_${ACTION}_XXXXXX.log")
    echo "Seed $seed -> $log"
    python -m MBPO_workspace.workflows.08_monte_carlo_train "${args[@]}" > "$log" 2>&1
    audit_seed "$seed" "${PAUSE_AFTER:-}"
    echo "Seed $seed passed native replay and run audit; see $run/run_metadata.json"
}
failed=0
if (( JOBS >= 2 )); then
    run_seed 0 & p0=$!
    run_seed 1 & p1=$!
    if ! wait "$p0"; then failed=1; fi
    if ! wait "$p1"; then failed=1; fi
else
    # Separate subprocess keeps errexit enabled even when status is collected.
    run_seed 0 & p0=$!; if ! wait "$p0"; then failed=1; fi
    run_seed 1 & p1=$!; if ! wait "$p1"; then failed=1; fi
fi
(( failed == 0 )) || { echo 'At least one seed failed. Inspect logs; do not evaluate incomplete runs.' >&2; exit 1; }
echo 'All requested SAC processes exited successfully. Verify completed/paused status before evaluation.'
