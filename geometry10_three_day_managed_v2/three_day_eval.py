"""SAC-only postprocessing of a completed *managed* variable-cohort diagnostic.
No alternate training loop. Native checkpoint loader + single_day physical evaluation.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import importlib
import json
from pathlib import Path
import shutil
import tempfile
import numpy as np


def weather_regime(diffuse_fraction):
    """Descriptive draw-0 diffuse-fraction bins, not a cloud classifier."""
    if diffuse_fraction < .35:
        return 'low_diffuse'
    if diffuse_fraction >= .70:
        return 'high_diffuse'
    return 'intermediate_diffuse'


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name',required=True); p.add_argument('--seeds')
    p.add_argument('--draws',type=int); p.add_argument('--no-figures',action='store_true')
    p.add_argument('--status',action='store_true')
    a=p.parse_args(argv)
    if a.draws is not None and a.draws<2:p.error('At least two draws required')
    from .core import (PROJECT_ROOT,load_experiment,selected_seeds,parse_seeds,
        run_path,inspect_training_run,experiment_dir,uncertainty_path,read_json,atomic_json)
    from mbpo.audit_support import runtime_identity,sha_file,exclusive_lock
    from SAC_workspace.src.config.config import read_three_day_diagnostic
    from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol
    from MBPO_workspace.src.config import load_config
    from SAC_workspace.src.environment.environment import SACEnvironment
    from .single_day import evaluate,assert_pair,write_csv,critic_grid
    from mbpo.env.trajectory_uncertainty import normalized_spec,realization_seed
    native=importlib.import_module('MBPO_workspace.workflows.09_monte_carlo_evaluate')
    root=PROJECT_ROOT
    diag=read_three_day_diagnostic()
    if diag is None or not a.name.startswith('three_day_'):
        raise ValueError('Enable the matching three-day configuration and use three_day_* name')
    cfg=load_experiment(a.name,root)
    if cfg['training_runtime']!=runtime_identity(root):
        raise ValueError('Current training source differs from the frozen experiment')
    seeds=selected_seeds(cfg,parse_seeds(a.seeds))
    spec=normalized_spec(read_json(uncertainty_path(cfg,root)))
    effective=load_config(weather_uncertainty=spec)
    split=build_scenario_protocol(effective.sac.manifest,effective.sac.protocol)
    if split.get('three_day_diagnostic')!=diag:raise ValueError('Diagnostic protocol mismatch')
    methods=('sac','astronomical','fixed','horizontal')
    for seed in seeds:
        state,meta=inspect_training_run(cfg,'sac',seed,root)
        print(f'SAC seed {seed}: {state}',flush=True)
        if a.status:continue
        if state!='completed':raise ValueError('Complete managed training first')
        run=run_path(cfg,'sac',seed,root)
        if read_json(run/'scenario_split.json')!=split:raise ValueError('Frozen scenario split mismatch')
        with (run/'episodes.csv').open(newline='') as f:history=list(csv.DictReader(f))
        counts=Counter(r['scenario_id'] for r in history)
        if len(history)!=cfg['epochs'] or not set(counts)<=set(diag['train_days']):
            raise ValueError('Unexpected completed training scenario or episode count')
        h=int(meta['horizon']); start=effective.sac.algo['start_steps']; repeat=effective.sac.algo['updates_per_step']
        rng=np.random.default_rng(seed+int(effective.sac.protocol['split_seed'])+17)
        for i,row in enumerate(history,1):
            expected=split['train_ids'][int(rng.choice(len(split['train_ids']),p=split['train_probabilities']))]
            if row['scenario_id']!=expected:raise ValueError('Observed history differs from native IID schedule')
            if diag['fixed_draw'] is not None and int(row['weather_realization_seed'])!=realization_seed(spec,expected,diag['fixed_draw']):
                raise ValueError('Training weather realization differs from fixed diagnostic draw')
            if int(float(row['epoch']))!=i or int(float(row['env_steps']))!=i*h or int(float(row['updates']))!=max(0,i*h-start)*repeat:
                raise ValueError('Native interaction/update accounting failed')
        dest=experiment_dir(cfg,root)/'evaluations'/'three_day'/f'seed{seed}'
        dest.parent.mkdir(parents=True,exist_ok=True)
        with exclusive_lock(dest.parent/f'.seed{seed}.lock'):
            existing=read_json(dest/'diagnostic_manifest.json') if (dest/'diagnostic_manifest.json').is_file() else None
            draws=a.draws if a.draws is not None else (existing['identity']['draws'] if existing else 10)
            ident=dict(seed=seed,experiment=a.name,epochs=cfg['epochs'],draws=draws,
                figures=not a.no_figures,protocol_sha256=split['protocol_sha256'],
                checkpoint_sha256=sha_file(run/'latest.pt'),uncertainty_sha256=cfg['uncertainty_sha256'],
                native_eval_sha256=sha_file(Path(native.__file__)),
                single_day_sha256=sha_file(root/'PV_experiments/single_day.py'),
                diagnostic_eval_sha256=sha_file(Path(__file__)),
                evaluation_runtime=runtime_identity(root,'evaluation'))
            if dest.exists():
                if existing and existing['identity']==ident and existing['files']=={x.name:sha_file(x) for x in sorted(dest.iterdir()) if x.name!='diagnostic_manifest.json' and x.is_file()}:
                    print(f'Reuse verified diagnostic evaluation: {dest}',flush=True);continue
                raise FileExistsError(f'Existing evaluation differs or is incomplete: {dest}; do not overwrite')
            agent=native.load_policy(effective,'sac',run/'latest.pt','cpu',split['protocol_sha256'],
                expected_seed=seed,expected_epoch=cfg['epochs'],expected_sha=meta['final_checkpoint_sha256'])
            temp=Path(tempfile.mkdtemp(prefix=f'.seed{seed}-',dir=dest.parent))
            env=None
            try:
                env=SACEnvironment(effective.sac.eval_env);env.seed(seed)
                rows=[];traces=[];grids=[];weather=[]
                for role,ids in [('train',diag['train_days']),('validation',diag['eval_days'])]:
                    for sid in ids:
                        env.reset(scenario_id=sid,realization_id=0)
                        w=env.unwrapped.weather_profile
                        g,d,n=[np.asarray(w[k],float) for k in ('ghi','dhi','dni')]
                        integrate=getattr(np,'trapezoid',None) or np.trapz
                        ghi=float(integrate(g,dx=1/12));mask=(g[:-1]>20)&(g[1:]>20)
                        if not np.isfinite(np.r_[g,d,n]).all() or ghi<=0:raise ValueError('Invalid day weather')
                        diffuse=float(integrate(d,dx=1/12)/ghi)
                        regime=weather_regime(diffuse)
                        weather.append(dict(role=role,regime=regime,scenario_id=sid,diffuse_fraction=diffuse,ghi_wh_m2=ghi,dni_ramp_w_m2=float(np.mean(np.abs(np.diff(n)[mask]))) if mask.any() else 0.))
                        for draw in range(draws):
                            pair=[]
                            for method in methods:
                                result,trace,states=evaluate(env,agent,sid,draw,method,trace=draw==0)
                                pair.append(result)
                                prefix=dict(role=role,regime=regime,scenario_id=sid)
                                rows.append({**prefix,**result})
                                traces.extend({**prefix,**r} for r in trace)
                                if method=='sac' and draw==0:
                                    grids.extend({**prefix,**r} for r in critic_grid(agent,states))
                            assert_pair(pair)
                        print(f'Evaluated {role} {sid} ({regime})',flush=True)
                write_csv(temp/'final_by_draw.csv',rows);write_csv(temp/'trajectories_draw0.csv',traces)
                write_csv(temp/'critic_grid.csv',grids);write_csv(temp/'selected_days_weather.csv',weather)
                write_csv(temp/'training_visits.csv',[dict(scenario_id=s,episodes=counts[s]) for s in diag['train_days']])
                summaries=[];nested={}
                for role in ('train','validation'):
                    rr=[r for r in rows if r['role']==role]
                    lookup={(r['scenario_id'],r['draw'],r['method']):r['net_kwh'] for r in rr}
                    nested[role]={m:native.nested_summary(rr,m) for m in methods}
                    nested[role]['sac_minus_astronomical']=native.nested_summary(rr,lookup,paired=('sac','astronomical'))
                    for sid in diag['train_days' if role=='train' else 'eval_days']:
                        regime=next(w['regime'] for w in weather if w['role']==role and w['scenario_id']==sid)
                        for m in methods:
                            mr=[r for r in rr if r['scenario_id']==sid and r['method']==m]
                            diffs=[r['net_kwh']-lookup[(sid,r['draw'],'astronomical')] for r in mr]
                            summaries.append(dict(role=role,regime=regime,scenario_id=sid,method=m,draws=draws,
                                mean_net_kwh=float(np.mean([r['net_kwh'] for r in mr])),
                                mean_gross_kwh=float(np.mean([r['gross_kwh'] for r in mr])),
                                mean_movement_kwh=float(np.mean([r['movement_kwh'] for r in mr])),
                                mean_gain_vs_astronomical_kwh=float(np.mean(diffs)),
                                mean_tilt_travel_deg=float(np.mean([r['tilt_travel_deg'] for r in mr])),
                                mean_azimuth_travel_deg=float(np.mean([r['azimuth_travel_deg'] for r in mr]))))
                write_csv(temp/'summary_by_day.csv',summaries)
                atomic_json(temp/'nested_summary.json',nested)
                if not a.no_figures:plot(temp,summaries,traces,history,methods,run,diag)
                atomic_json(temp/'diagnostic_manifest.json',dict(identity=ident,training_visits=dict(counts),
                    note='SAC-only diagnostic; validation dates previously reserved for development, not final test. MC uncertainty conditional on selected fixed dates; no independent-seed inference.',
                    files={x.name:sha_file(x) for x in sorted(temp.iterdir()) if x.is_file()}))
                temp.rename(dest)
            finally:
                if env is not None:env.close()
                if temp.exists():shutil.rmtree(temp)
            print(f'Published {dest}',flush=True)


def plot(out,summaries,traces,history,methods,run,diag):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def save(fig,name):fig.tight_layout();fig.savefig(out/name,dpi=150);plt.close(fig)
    # Paginate by date, not weather category (which need not be unique).
    days=[(role,sid) for role,ids in [('train',diag['train_days']),('validation',diag['eval_days'])] for sid in ids]
    def panels(items, stem, draw_panel):
        page_size=12
        for offset in range(0,len(items),page_size):
            page=items[offset:offset+page_size]
            cols=min(3,len(page)); nrows=(len(page)+cols-1)//cols
            fig,axes=plt.subplots(nrows,cols,figsize=(4*cols,3.8*nrows),squeeze=False)
            for ax,item in zip(axes.flat,page):draw_panel(ax,item)
            for ax in list(axes.flat)[len(page):]:ax.set_visible(False)
            name=stem+'.png' if offset==0 else f'{stem}_page{offset//page_size+1:03d}.png'
            save(fig,name)
    def energy_panel(ax,item):
        role,sid=item
        rr=[r for r in summaries if r['role']==role and r['scenario_id']==sid]
        if len(rr)!=len(methods):raise ValueError(f'Incomplete energy summary: {role}/{sid}')
        ax.bar([r['method'] for r in rr],[1000*r['mean_net_kwh'] for r in rr]);ax.tick_params(axis='x',rotation=35)
        ax.set(title=f"{role}: {sid} ({rr[0]['regime']})",ylabel='Mean net Wh/day');ax.grid(axis='y',alpha=.2)
    panels(days,'energy_comparison',energy_panel)
    with (run/'periodic_evaluation/evaluation_days.csv').open(newline='') as f:learning=list(csv.DictReader(f))
    with (run/'periodic_evaluation/evaluation_references.csv').open(newline='') as f:refs={r['scenario_id']:r for r in csv.DictReader(f)}
    def validation_panel(ax,sid):
        rr=sorted([r for r in learning if r['scenario_id']==sid],key=lambda r:int(r['epoch']))
        ax.plot([int(r['epoch']) for r in rr],[1000*float(r['net_energy_kwh']) for r in rr],label='SAC')
        for key,label in [('dual_axis_net_energy_kwh','Astronomical'),('fixed_net_energy_kwh','Fixed')]:ax.axhline(1000*float(refs[sid][key]),linestyle='--',label=label)
        ax.set(title=sid,xlabel='Episode',ylabel='Net Wh (draw 0)');ax.grid(alpha=.2);ax.legend(fontsize=8)
    panels(diag['eval_days'],'validation_learning',validation_panel)
    fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True)
    for ax,k in zip(axes,('return_kwh','critic_loss','alpha')):
        ax.plot([int(r['epoch']) for r in history],[float(r[k]) for r in history],lw=.7);ax.set_ylabel(k);ax.grid(alpha=.2)
    axes[-1].set_xlabel('Native training episode');save(fig,'training.png')
    for role,sid in days:
        fig,axes=plt.subplots(4,1,figsize=(9,9),sharex=True)
        for m in methods:
            rr=[r for r in traces if r['role']==role and r['scenario_id']==sid and r['method']==m]
            for ax,k in zip(axes,('interval_mean_power_w','tilt_deg','azimuth_deg','cumulative_net_kwh')):
                ax.plot([r['step'] for r in rr],[r[k] for r in rr],label=m);ax.set_ylabel(k);ax.grid(alpha=.2)
        axes[0].legend();axes[-1].set_xlabel('5-minute transition');save(fig,f'{role}_{sid}_draw0.png')

if __name__=='__main__':main()
