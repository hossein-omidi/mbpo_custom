#!/usr/bin/env python3
"""Read-only figures for completed standalone Thermal6 SAC runs.
Run from repository root; no training, replay modification or MBPO model.
Usage: python /path/thermal6_sac_figures.py --runs RUN0 RUN1 --stage validation --out FIGDIR
Optional --critic-days 3 evaluates final native soft-Q on three held-out days.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METHODS = ['sac', 'astronomical', 'fixed', 'horizontal']


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def readj(p):
    return json.loads(p.read_text())


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)


def plot_lines(x, values, ylabel, title, path, *, log=False):
    fig, ax = plt.subplots(figsize=(9,4.6))
    for label, y in values.items():
        y=np.asarray(y,dtype=float)
        if log:
            y=np.where(y>0,y,np.nan)
        ax.plot(x,y,label=label,lw=1.2)
    if log: ax.set_yscale('log')
    ax.set(xlabel='Completed episodes',ylabel=ylabel,title=title)
    ax.legend(loc='best');ax.grid(alpha=.22);save(fig,path)


def load_run(run, stage):
    from PV_experiments.scientific_checks import verify_completed_run
    from SAC_workspace.src.training.experiment_protocol import audit_block_history
    import csv
    meta=readj(run/'run_metadata.json'); cfg=readj(run/'config.json'); split=readj(run/'scenario_split.json')
    verify_completed_run(run,meta)
    require(meta['algorithm']=='sac' and meta['policy_observation_mode']=='thermal6' and meta['policy_state_dim']==6 and cfg['algo']['policy_observation_mode']=='thermal6','Not a completed Thermal6 SAC run')
    with (run/'episodes.csv').open(newline='') as f:
        audit_block_history(split,int(meta['seed']),csv.DictReader(f),int(meta['horizon']),expected_epochs=int(meta['final_epoch']))
    h=pd.read_csv(run/'episodes.csv'); e=pd.read_csv(run/'periodic_evaluation/evaluations.csv').sort_values('epoch'); d=pd.read_csv(run/'periodic_evaluation/evaluation_days.csv'); refs=pd.read_csv(run/'periodic_evaluation/evaluation_references.csv').set_index('scenario_id',verify_integrity=True)
    require(np.array_equal(h.epoch,np.arange(1,len(h)+1)) and len(h)==meta['final_epoch'],'Incomplete history')
    require(set(d.scenario_id)==set(split['validation_ids'])==set(refs.index),'Validation coverage mismatch')
    require(not d.duplicated(['epoch','scenario_id']).any() and not e.epoch.duplicated().any(),'Duplicate validation rows')
    require(d.groupby('epoch').size().eq(len(refs)).all() and set(d.epoch)==set(e.epoch),'Incomplete periodic grid')
    require(int(e.epoch.iloc[-1])==meta['final_epoch'],'Missing final validation')
    np.testing.assert_allclose(h.gross_energy_kwh-h.movement_cost_kwh,h.return_kwh,rtol=1e-8,atol=1e-9)
    np.testing.assert_allclose(d.groupby('epoch').net_energy_kwh.mean().reindex(e.epoch),e.mean_net_energy_kwh,atol=1e-9,rtol=1e-8)
    for k in ('actor_loss','critic_loss','alpha_loss'):
        require(np.isfinite(h.loc[h.updates.diff().fillna(h.updates)>0,k]).all(),f'Nonfinite optimized {k}')
    require(np.isfinite(h.alpha).all() and (h.alpha>0).all(),'Invalid alpha')
    mdir=Path(str(run)+'_'+stage+'_mc'); m=readj(mdir/'summary.json'); mc=pd.read_csv(mdir/'daily_by_draw.csv'); tr=pd.read_csv(mdir/'trajectories_draw0.csv')
    require(m['stage']==stage and m['policy_observation_mode']=='thermal6' and int(m['seed'])==meta['seed'] and m['checkpoint_sha256']==meta['final_checkpoint_sha256'] and m['protocol_sha256']==meta['scenario_protocol_sha256'],'Monte Carlo summary identity mismatch')
    days=sorted(split[stage+'_ids']); draws=sorted(mc.draw.unique()); horizon=int(meta['horizon'])
    require(draws==list(range(len(draws))) and len(draws)>=2,'Incomplete draw IDs')
    idx=pd.MultiIndex.from_product([days,draws,METHODS],names=['scenario_id','draw','method'])
    mc=mc.set_index(list(idx.names),verify_integrity=True)
    require(len(mc)==len(idx) and mc.index.isin(idx).all(),'Incomplete Monte Carlo grid');mc=mc.reindex(idx).reset_index()
    for k in ('net_kwh','gross_kwh','movement_kwh','tilt_travel_deg','azimuth_travel_deg'):
        require(np.isfinite(mc[k]).all(),f'Nonfinite {k}')
    np.testing.assert_allclose(mc.gross_kwh-mc.movement_kwh,mc.net_kwh,atol=1e-9,rtol=1e-8)
    require(mc.groupby(['scenario_id','draw'])[['weather_sha256','initial_tilt_deg','initial_azimuth_deg']].nunique().eq(1).all().all(),'Unpaired physical evaluation')
    require(set(tr.scenario_id)==set(days) and set(tr.method)==set(METHODS) and set(tr.draw)=={0} and not tr.duplicated(['scenario_id','method','step']).any(),'Invalid trajectory grid')
    require(tr.groupby(['scenario_id','method']).step.apply(lambda x:sorted(x)==list(range(1,horizon+1))).all() and len(tr)==len(days)*len(METHODS)*horizon,'Incomplete trajectories')
    # Sum integrated interval values, not endpoint power.
    a=tr.groupby(['scenario_id','method'])[['gross_kwh','movement_kwh','net_kwh']].sum().sort_index()
    b=mc[mc.draw==0].set_index(['scenario_id','method'])[list(a.columns)].sort_index()
    np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-8)
    if stage=='validation':
        actual=mc[mc.draw==0].pivot(index='scenario_id',columns='method',values='net_kwh')
        final=d[d.epoch==meta['final_epoch']].set_index('scenario_id').net_energy_kwh
        np.testing.assert_allclose(actual.sac,final.reindex(actual.index),atol=1e-8,rtol=1e-8)
        for method,k in [('astronomical','dual_axis_net_energy_kwh'),('fixed','fixed_net_energy_kwh')]:
            np.testing.assert_allclose(actual[method],refs[k].reindex(actual.index),atol=1e-8,rtol=1e-8)
    return dict(run=run,meta=meta,cfg=cfg,split=split,h=h,e=e,d=d,refs=refs,mc=mc,tr=tr,summary=m,stage=stage)


def plot_run(z, out):
    out.mkdir();h,e,d,refs,mc,tr=[z[k] for k in ('h','e','d','refs','mc','tr')]; x=h.epoch; seed=z['meta']['seed']; title=f'SAC Thermal6 — seed {seed}'
    for k,label in [('actor_loss','Actor loss'),('critic_loss','Critic loss'),('alpha_loss','Entropy coefficient loss'),('alpha','Entropy coefficient')]:
        vals=h[k]; curves={'Native episode metric':vals,'50-episode rolling median':vals.rolling(50,min_periods=1).median()}
        plot_lines(x,curves,label,title,out/(k+'.png'))
    fig,ax=plt.subplots(figsize=(9,4.5));ax.scatter(x,h.return_kwh,s=3,alpha=.25,label='Individual weather days');ax.plot(x,h.return_kwh.rolling(100,min_periods=1).mean(),label='100-episode rolling mean');ax.set(xlabel='Completed episodes',ylabel='Net energy (kWh/day)',title=title+' — training returns (weather-dependent)');ax.legend();ax.grid(alpha=.2);save(fig,out/'training_return.png')
    plot_lines(x,{k:h[k].rolling(100,min_periods=1).mean() for k in ('return_kwh','gross_energy_kwh','movement_cost_kwh')},'kWh/day',title+' — rolling training energy',out/'training_energy.png')
    plot_lines(e.epoch,{'SAC':e.mean_net_energy_kwh,'Astronomical':np.repeat(refs.dual_axis_net_energy_kwh.mean(),len(e)),'Fixed':np.repeat(refs.fixed_net_energy_kwh.mean(),len(e))},'Mean net energy (kWh/day)',title+' — same 12 validation days, draw 0',out/'validation_learning.png')
    g=d.pivot(index='scenario_id',columns='epoch',values='net_energy_kwh').sort_index().subtract(refs.dual_axis_net_energy_kwh,axis=0)*1000
    fig,ax=plt.subplots(figsize=(11,5));v=max(float(np.abs(g.values).max()),1e-9);im=ax.imshow(g,aspect='auto',cmap='RdBu_r',vmin=-v,vmax=v,interpolation='nearest'); ix=np.unique(np.linspace(0,len(g.columns)-1,min(9,len(g.columns)),dtype=int));ax.set_xticks(ix,labels=g.columns[ix]);ax.set_yticks(range(len(g)),labels=g.index);ax.set(xlabel='Completed episodes',ylabel='Validation date',title=title+' — net gain over astronomical (Wh/day)');fig.colorbar(im,ax=ax);save(fig,out/'validation_day_gain.png')
    seen=(~h.scenario_id.duplicated()).cumsum();n=len(z['split']['train_ids']);plot_lines(x,{'Distinct TRAIN days':seen,'Catalogue size':np.repeat(n,len(h))},'Historical dates',title+' — catalogue coverage',out/'catalogue_coverage.png')
    R=z['cfg']['algo']['replay_size'];plot_lines(x,{'Retained transitions':np.minimum(h.env_steps,R),'Capacity':np.repeat(R,len(h))},'Transitions',title+' — inferred FIFO occupancy',out/'replay_occupancy.png')
    plot_lines(x,{'Episode seconds':h.episode_seconds.rolling(50,min_periods=1).median()},'Seconds',title+' — training time',out/'episode_runtime.png')
    cols=['weather_clear_steps','weather_partly_cloudy_steps','weather_overcast_steps','weather_unknown_steps']
    if all(k in h for k in cols) and h[cols].notna().all().all():
        np.testing.assert_array_equal(h[cols].sum(axis=1),np.repeat(z['meta']['horizon'],len(h)))
        plot_lines(x,{k:h[k].rolling(100,min_periods=1).sum()/h[cols].sum(axis=1).rolling(100,min_periods=1).sum() for k in cols},'Fraction of response steps',title+' — descriptive weather labels',out/'weather_coverage.png')
    else: print(f'{title}: weather coverage unavailable or incomplete in native CSV',flush=True)
    diag_cols=cols+['episode_diffuse_fraction','episode_dni_fraction','episode_power_norm_mean','episode_power_norm_p95','episode_power_norm_max','episode_temperature_norm_min','episode_temperature_norm_max']
    (out/'diagnostic_availability.json').write_text(json.dumps({k:{'available':k in h,'nonmissing_rows':int(h[k].notna().sum()) if k in h else 0,'total_rows':len(h)} for k in diag_cols},indent=2))
    for keys,name,label in [(['episode_diffuse_fraction','episode_dni_fraction'],'irradiance_fractions','Descriptive fractions'),(['episode_power_norm_mean','episode_power_norm_p95','episode_power_norm_max'],'power_normalization','Power / 2000 W'),(['episode_temperature_norm_min','episode_temperature_norm_max'],'temperature_normalization','(Cell temperature − 25) / 100')]:
        present={k:h[k] for k in keys if k in h and h[k].notna().any()}
        if present:plot_lines(x,present,label,title,out/(name+'.png'))
        else: print(f'{title}: {name} unavailable in native CSV',flush=True)
    best=e.loc[e.mean_net_energy_kwh.idxmax()];pd.DataFrame([{'best_observed_validation_epoch':int(best.epoch),'best_validation_kwh':best.mean_net_energy_kwh,'final_epoch':int(e.epoch.iloc[-1]),'final_validation_kwh':e.mean_net_energy_kwh.iloc[-1]}]).to_csv(out/'validation_selection_diagnostic.csv',index=False)
    stage=z['stage']; by=mc.groupby(['scenario_id','method']).net_kwh.mean().unstack().reindex(columns=METHODS)
    fig,ax=plt.subplots(figsize=(max(10,len(by)*.45),5));by.plot.bar(ax=ax,width=.8);ax.set(ylabel='Net energy (kWh/day)',xlabel='Historical date',title=f'{title} — {stage}, means over common draws');ax.tick_params(axis='x',rotation=60);save(fig,out/'mc_daily_net_energy.png')
    paired=mc.pivot(index=['scenario_id','draw'],columns='method',values='net_kwh'); gains=pd.DataFrame({m:1000*(paired.sac-paired[m]) for m in METHODS[1:]}); gm=gains.groupby(level='scenario_id').mean();gs=gains.groupby(level='scenario_id').std()
    fig,ax=plt.subplots(figsize=(max(10,len(gm)*.45),5));ax.errorbar(range(len(gm)),gm.astronomical,yerr=gs.astronomical,fmt='o',capsize=3);ax.axhline(0,ls='--',c='k');ax.set_xticks(range(len(gm)),labels=gm.index,rotation=60);ax.set(ylabel='Paired gain (Wh/day)',title=f'{title} — {stage}: SAC minus astronomical, mean ± within-day SD');save(fig,out/'mc_paired_astronomical_gain.png')
    fig,ax=plt.subplots(figsize=(8,4.8));ax.boxplot([gm[m] for m in METHODS[1:]],labels=METHODS[1:]);ax.axhline(0,c='k',ls='--');ax.set(ylabel='Gain (Wh/day)',title=f'{title} — distribution of historical-day mean gains');save(fig,out/'mc_paired_gain_distribution.png')
    for columns,name in [(['gross_kwh','movement_kwh','net_kwh'],'mc_energy_components'),(['tilt_travel_deg','azimuth_travel_deg'],'mc_actuator_travel')]:
        fig,ax=plt.subplots(figsize=(8,4.8));mc.groupby('method')[columns].mean().reindex(METHODS).plot.bar(ax=ax);ax.set(ylabel='kWh/day' if 'energy' in name else 'Degrees/day',title=f'{title} — {stage}');ax.tick_params(axis='x',rotation=0);save(fig,out/(name+'.png'))
    # Fixed-day integration uncertainty, not a population or training-seed CI.
    vrows=[]
    for method in METHODS:
        a=mc[mc.method==method].pivot(index='scenario_id',columns='draw',values='net_kwh').to_numpy(float)
        K,M=a.shape;dm=a.mean(axis=1)
        vrows.append(dict(method=method,mean=float(dm.mean()),mc_se=float(np.sqrt(a.var(axis=1,ddof=1).sum()/(K*K*M))),between=float(dm.var()),within=float(np.mean(a.var(axis=1,ddof=0)))))
    v=pd.DataFrame(vrows).set_index('method');v.to_csv(out/'mc_uncertainty_components.csv')
    fig,ax=plt.subplots(figsize=(8,4.8));ax.bar(range(len(v)),v['mean'],yerr=v['mc_se'],capsize=4);ax.set_xticks(range(len(v)),labels=v.index);ax.set(ylabel='Net energy (kWh/day)',title=f'{title} — {stage}: fixed-day mean ± conditional MC SE');save(fig,out/'mc_mean_and_integration_se.png')
    fig,ax=plt.subplots(figsize=(8,4.8));v[['between','within']].plot.bar(ax=ax,stacked=True);ax.set(ylabel='Empirical variance (kWh²)',title=f'{title} — {stage}: between-day and within-day variance');ax.tick_params(axis='x',rotation=0);save(fig,out/'mc_variance_decomposition.png')
    trajectory=out/'trajectories_draw0';trajectory.mkdir()
    for sid,part in tr.groupby('scenario_id'):
        fig,axes=plt.subplots(4,1,figsize=(10,9),sharex=True)
        for method in METHODS:
            a=part[part.method==method].sort_values('step')
            for ax,k,label in zip(axes,['interval_mean_power_w','tilt_deg','azimuth_deg','cumulative_net_kwh'],['Interval power (W)','Tilt (deg)','Azimuth (deg)','Cumulative net (kWh)']):
                ax.plot(a.step,a[k],label=method);ax.set_ylabel(label);ax.grid(alpha=.18)
        axes[0].legend(ncol=2);axes[0].set_title(f'{title} — {stage} {sid}, draw 0');axes[-1].set_xlabel('Response step');save(fig,trajectory/(sid+'.png'))
    gm.to_csv(out/'mc_day_mean_gains_wh.csv');gs.to_csv(out/'mc_day_gain_sd_wh.csv')


def plot_critic(z, out, n):
    if n==0:return
    import importlib
    from types import SimpleNamespace
    from mbpo.audit_support import ROOT,runtime_identity
    from SAC_workspace.src.config.config import load_config
    from SAC_workspace.src.environment.environment import SACEnvironment
    from PV_experiments.single_day import evaluate,critic_grid
    from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol
    require(runtime_identity(ROOT,'training')==readj(z['run']/'training_identity.json')['runtime'],'Critic audit requires original runtime')
    cfg=load_config(weather_uncertainty=z['cfg']['train_env']['weather_uncertainty']);require(build_scenario_protocol(cfg.manifest,cfg.protocol)==z['split'],'Frozen protocol changed')
    meta=z['meta'];mc=importlib.import_module('MBPO_workspace.workflows.09_monte_carlo_evaluate')
    agent=mc.load_policy(SimpleNamespace(sac=cfg),'sac',z['run']/'latest.pt','cpu',expected_protocol_sha256=meta['scenario_protocol_sha256'],expected_seed=meta['seed'],expected_epoch=meta['final_epoch'],expected_sha=meta['final_checkpoint_sha256'])
    order=z['mc'][z['mc'].method=='astronomical'].groupby('scenario_id').net_kwh.mean().sort_values().index
    days=order[np.unique(np.linspace(0,len(order)-1,min(n,len(order)),dtype=int))]
    folder=out/'critic_soft_q';folder.mkdir();env=SACEnvironment(cfg.eval_env)
    try:
        for sid in days:
            _,_,states=evaluate(env,agent,sid,0,'sac',trace=True);q=pd.DataFrame(critic_grid(agent,states))
            if q.empty:print('No daylight critic grid:',sid);continue
            q.to_csv(folder/(sid+'.csv'),index=False);steps=sorted(q.decision_step.unique());fig,axes=plt.subplots(1,len(steps),figsize=(4.8*len(steps),4),squeeze=False)
            for ax,step in zip(axes[0],steps):
                a=q[q.decision_step==step];g=a[a.actor_command==0];actor=a[a.actor_command==1].iloc[0];best=g.loc[g.min_q.idxmax()]
                im=ax.contourf(g.azimuth_deg.to_numpy().reshape(25,25),g.tilt_deg.to_numpy().reshape(25,25),g.min_q.to_numpy().reshape(25,25),levels=20);ax.scatter(actor.azimuth_deg,actor.tilt_deg,marker='x',label='Actor');ax.scatter(best.azimuth_deg,best.tilt_deg,marker='+',label='Grid max');ax.set(xlabel='Azimuth (deg)',ylabel='Tilt (deg)',title=f'Soft Q, step {step}');ax.legend();fig.colorbar(im,ax=ax)
            fig.suptitle(f'{sid} — learned soft Q, not physical optimality');save(fig,folder/(sid+'.png'))
    finally:env.close()


def compare(zs,out):
    if len(zs)<2:return
    first=zs[0];cols=['scenario_id','draw','method'];physical=['weather_sha256','initial_tilt_deg','initial_azimuth_deg'];base=first['mc'].set_index(cols).sort_index();epochs=first['e'].epoch.to_numpy()
    for z in zs[1:]:
        require(z['split']==first['split'] and z['cfg']==first['cfg'],'Runs do not share configuration and partition')
        other=z['mc'].set_index(cols).sort_index();require(base.index.equals(other.index) and base[physical].equals(other[physical]),'Seeds do not share paired evaluation weather and pose')
        for m in METHODS[1:]:np.testing.assert_allclose(base.xs(m,level='method').net_kwh,other.xs(m,level='method').net_kwh,rtol=1e-8,atol=1e-9)
        require(np.array_equal(z['e'].epoch,epochs),'Checkpoint grids differ')
    plot_lines(epochs,{f"seed {z['meta']['seed']}":z['e'].mean_net_energy_kwh for z in zs}|{'Astronomical':np.repeat(first['refs'].dual_axis_net_energy_kwh.mean(),len(epochs))},'Mean net energy (kWh/day)','Common fixed validation grid — independent training seeds',out/'cross_seed_validation.png')
    table=pd.DataFrame([{'seed':z['meta']['seed'],**{m:float(z['mc'][z['mc'].method==m].net_kwh.mean()) for m in METHODS}} for z in zs]);table['sac_minus_astronomical']=table.sac-table.astronomical;table.to_csv(out/'cross_seed_final_mc.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4.6));table.set_index('seed')[METHODS].plot.bar(ax=ax);ax.set(ylabel='Mean net energy (kWh/day)',title='Final paired MC comparison — individual seeds, no seed CI');ax.tick_params(axis='x',rotation=0);save(fig,out/'cross_seed_final_mc.png')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs',nargs='+',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--stage',choices=['validation','test'],default='validation');p.add_argument('--critic-days',type=int,default=0);a=p.parse_args()
    require(a.critic_days>=0,'Negative critic day count');sys.path.insert(0,str(Path.cwd()))
    require((Path.cwd()/'SAC_workspace/src/config/config.py').is_file(),'Run from repository root');require(not a.out.exists(),'Choose a fresh figures directory')
    zs=[load_run(r.resolve(),a.stage) for r in a.runs];require(len({z['meta']['seed'] for z in zs})==len(zs),'Duplicate seeds')
    # Build figures only after source results have been validated.
    a.out.mkdir(parents=True)
    for z in zs:
        dest=a.out/f"seed{z['meta']['seed']}";plot_run(z,dest);plot_critic(z,dest,a.critic_days)
    compare(zs,a.out);print('Figures:',a.out,flush=True)


if __name__=='__main__':main()
