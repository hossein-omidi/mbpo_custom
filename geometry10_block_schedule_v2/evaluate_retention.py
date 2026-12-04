#!/usr/bin/env python3
"""Optional offline TRAIN-day retention audit using sealed native actor snapshots.

No training, test days, checkpoint selection or modification of managed outputs.
Run from the repository root, against a completed paired experiment.
"""
import argparse
import csv
import importlib
import json
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name',required=True)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--days',nargs='+',help='Explicit encountered focus days; default first three')
    p.add_argument('--max-days',type=int,default=3,help='Limit default focus dates')
    p.add_argument('--stride',type=int,default=1,help='Evaluate every nth sealed periodic checkpoint, plus final')
    p.add_argument('--draw',type=int,help='Fixed evaluation realization; defaults to training fixed draw or 0')
    p.add_argument('--out',type=Path,required=True,help='Fresh output directory')
    a=p.parse_args()
    if a.stride<1 or a.max_days<1 or a.seed<0 or (a.draw is not None and a.draw<0):p.error('Invalid seed, draw, stride or day limit')
    if a.out.exists():p.error('Choose a fresh output directory')
    sys.path.insert(0,str(Path.cwd()))
    import torch
    import numpy as np
    from PV_experiments.core import load_experiment, verify_pair, run_path, read_json, uncertainty_path
    from SAC_workspace.src.training.experiment_protocol import DayBlockSchedule,build_scenario_protocol
    from MBPO_workspace.src.config import load_config
    from SAC_workspace.src.environment.environment import SACEnvironment
    from PV_experiments.single_day import evaluate,assert_pair,write_csv
    from PV_experiments.representation.common import new_output
    from mbpo.audit_support import expected_steps,sha_file
    from mbpo.audit_release import check_snapshot
    loader=importlib.import_module('MBPO_workspace.workflows.09_monte_carlo_evaluate').load_policy
    cfg=load_experiment(a.name);split=verify_pair(cfg,a.seed)
    if 'training_blocks' not in split:raise ValueError('Expected a block-scheduled experiment')
    schedule=DayBlockSchedule(split,a.seed)
    focus=list(dict.fromkeys(sid for i in range(cfg['epochs']) for sid,phase,_,_ in [schedule.at(i)] if phase=='focus'))
    days=list(a.days) if a.days else focus[:a.max_days]
    if not days or len(set(days))!=len(days) or not set(days)<=set(focus):raise ValueError('Select distinct, actually encountered TRAIN focus days')
    draw=a.draw if a.draw is not None else schedule.spec['fixed_draw']
    if draw is None:draw=0
    model_overrides={k:cfg[k] for k in ('model_epochs','model_max_train_samples') if cfg.get(k) is not None}
    resolved=load_config(weather_uncertainty=read_json(uncertainty_path(cfg)),model_overrides=model_overrides)
    if build_scenario_protocol(resolved.sac.manifest,resolved.sac.protocol)!=split:raise ValueError('Current protocol differs from frozen run')
    env=SACEnvironment(resolved.sac.eval_env)
    rows=[]; sources={}; epochs_used=[]
    try:
        refs={sid:evaluate(env,None,sid,draw,'astronomical')[0] for sid in days}
        for alg in ('sac','mbpo'):
            run=run_path(cfg,alg,a.seed);meta=read_json(run/'run_metadata.json')
            if env.resolved_mdp!=read_json(run/'resolved_mdp.json'):raise ValueError('Physical fingerprint changed')
            agent=loader(resolved,alg,run/'latest.pt','cpu',expected_protocol_sha256=split['protocol_sha256'],expected_seed=a.seed,expected_epoch=cfg['epochs'],expected_sha=meta['final_checkpoint_sha256'])
            with (run/'episodes.csv').open(newline='',encoding='utf-8') as f:history=list(csv.DictReader(f))
            all_epochs=[int(s)//int(meta['horizon']) for s in expected_steps(meta)]
            epochs=sorted(set(all_epochs[::a.stride]+[all_epochs[-1]]));epochs_used=epochs
            counts=dict.fromkeys(days,0);prev=0;peaks={}
            sources[alg]={}
            for epoch in epochs:
                for r in history[prev:epoch]:
                    if r['scenario_id'] in counts:counts[r['scenario_id']]+=1
                prev=epoch
                path=run/'policy_snapshots'/f'{alg}_seed{a.seed}_epoch{epoch:05d}.pt'
                digest=sha_file(path)
                if meta['training_output_sha256'][str(path.relative_to(run))]!=digest:raise ValueError('Snapshot seal mismatch')
                check_snapshot(path,alg,a.seed,epoch,epoch*int(meta['horizon']),int(history[epoch-1]['updates']),meta['config_sha256'],split['protocol_sha256'],meta['resolved_mdp_sha256'])
                snap=torch.load(path,map_location='cpu',weights_only=False)
                if sha_file(path)!=digest:raise ValueError('Snapshot changed during read')
                agent.actor.load_state_dict(snap['actor_state_dict'],strict=True);agent.actor.eval()
                sources[alg][str(epoch)]=digest
                for sid in days:
                    result=evaluate(env,agent,sid,draw,'sac')[0] # same deterministic actor interface for both algorithms
                    ref=refs[sid];assert_pair([result,ref])
                    gain=result['net_kwh']-ref['net_kwh']
                    if not np.isfinite(gain):raise ValueError('Nonfinite gain')
                    # No forgetting estimate before first observed training exposure.
                    drop=None
                    if counts[sid]>0:
                        prior=peaks.get(sid)
                        if prior is not None:drop=max(0.,prior-gain)
                        peaks[sid]=max(gain,prior) if prior is not None else gain
                    rows.append(dict(algorithm=alg,seed=a.seed,epoch=epoch,scenario_id=sid,draw=draw,
                         prior_training_visits=counts[sid],last_training_day=history[epoch-1]['scenario_id'],
                         net_kwh=result['net_kwh'],gross_kwh=result['gross_kwh'],movement_kwh=result['movement_kwh'],
                         astronomical_kwh=ref['net_kwh'],gain_kwh=gain,drop_from_previous_observed_peak_kwh=drop,
                         weather_sha256=result['weather_sha256'],initial_tilt_deg=result['initial_tilt_deg'],initial_azimuth_deg=result['initial_azimuth_deg']))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        with new_output(a.out) as out:
            write_csv(out/'training_cohort_learning.csv',rows)
            (out/'retention_metadata.json').write_text(json.dumps(dict(experiment=a.name,seed=a.seed,days=days,draw=draw,epochs=epochs_used,
                source_snapshot_sha256=sources,protocol_sha256=split['protocol_sha256'],
                interpretation='In-sample fixed-draw retention diagnostic. Not generalization, convergence or sample-efficiency evidence. Peak drop is descriptive and limited to evaluated checkpoints.'),indent=2))
            for j,sid in enumerate(days,1):
                fig,ax=plt.subplots(figsize=(8,4))
                for alg in ('sac','mbpo'):
                    data=[r for r in rows if r['algorithm']==alg and r['scenario_id']==sid]
                    ax.plot([r['epoch'] for r in data],[1000*r['gain_kwh'] for r in data],marker='.',label=alg.upper())
                ax.axhline(0,color='k',ls='--',lw=.8);ax.set(xlabel='Completed training episodes',ylabel='Net gain vs astronomical (Wh/day)',title=f'TRAIN retention: {sid}, fixed draw {draw}')
                ax.legend();ax.grid(alpha=.2);fig.tight_layout()
                fig.savefig(out/f'training_cohort_learning_{j:03d}.png',dpi=150);plt.close(fig)
    finally:env.close()
    print(a.out)


if __name__=='__main__':main()
