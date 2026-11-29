#!/usr/bin/env python3
"""Outcome-blind training-day quadrature convergence; no policy training or dataset mutation."""
from pathlib import Path
import sys, argparse, json, time
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
from mbpo.env.simulation_clock import CLOCK,SimulationClock
from mbpo.env.interval_physics import prepare_grid,evaluate_nodes,recorded_midpoint_poses
from mbpo.geometry10 import target_orientation_from_action,action_for_target_orientation,hold_action
from mbpo.env.pvlib_physics import actuator_movement_cost_kwh,dual_axis_tracking_targets
from SAC_workspace.src.environment.environment import SACEnvironment
from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol
from MBPO_workspace.src.config import load_config
from mbpo.env.trajectory_uncertainty import normalized_spec


def actions_and_poses(u,method,seed):
    rng=np.random.default_rng(seed);solar=u.location.get_solarposition(u.times)
    b,g=float(u.tilt),float(u.azimuth); rows=[]
    for k in range(CLOCK.horizon):
        if method=='random':a=rng.uniform(-1,1,2).astype(np.float32)
        elif method=='fixed' or solar.iloc[k].zenith>=90:a=hold_action(b)
        else:
            tb,tg=dual_axis_tracking_targets(float(solar.iloc[k].zenith),float(solar.iloc[k].azimuth));a=action_for_target_orientation(b,g,tb,tg)
        b0,g0=b,g;b,g,db,dg=target_orientation_from_action(b,g,a)
        rows.append((b,g,db,dg,b0,g0))
    return np.asarray(rows,float)


def gross(u,clock,nodes,poses):
    b,g=recorded_midpoint_poses(*poses[:,:4].T,u.slew_rate_tilt_deg_s,u.slew_rate_azimuth_deg_s,clock)
    power,_,_=evaluate_nodes(u,nodes.reshape(-1,nodes.shape[-1]),b.ravel(),g.ravel())
    return power.reshape(-1,clock.substeps).mean(axis=1)*clock.kwh_per_w


def costs(u,poses):
    return np.asarray([actuator_movement_cost_kwh(db,dg,actuator_power_w=u.actuator_power_w,
        slew_rate_tilt_deg_s=u.slew_rate_tilt_deg_s,slew_rate_azimuth_deg_s=u.slew_rate_azimuth_deg_s,scale=u.movement_penalty)
        for db,dg in poses[:,2:4]])


def probes(poses):
    indices=np.unique(np.linspace(0,CLOCK.horizon-1,12,dtype=int));rows=[]
    for k in indices:
        b,g=poses[k,4:6]; hold=hold_action(b)
        for a in (hold,[hold[0],1.],[hold[0],-1.],[1,0],[-1,0],[1,.5],[-1,-.5]):
            target=target_orientation_from_action(b,g,a);rows.append((*target,b,g))
    return indices,np.asarray(rows)


def selected_days(ids):
    groups={i:[] for i in range(4)}
    for sid in sorted(ids):groups[(pd.Timestamp(sid).month%12)//3].append(sid)
    return [v[len(v)//2] for v in groups.values() if v]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--uncertainty-spec',default='PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json');p.add_argument('--scenario-ids',nargs='+');p.add_argument('--draw',type=int,default=0);p.add_argument('--resolutions',default='60,30,15,10,5,1');p.add_argument('--daily-relative-tol',type=float,default=.001);p.add_argument('--min-action-gap-wh',type=float,default=.05);p.add_argument('--step-p95-tol-wh',type=float,default=.05);p.add_argument('--out',default='multirate_convergence.json');a=p.parse_args()
    steps=sorted(set(map(int,a.resolutions.split(',')))|{CLOCK.integration_dt_s},reverse=True);ref=min(steps)
    if len(steps)<2 or ref>=CLOCK.integration_dt_s:raise ValueError('Include a finer reference than the installed clock')
    if min(a.daily_relative_tol,a.min_action_gap_wh,a.step_p95_tol_wh)<=0:raise ValueError('Positive tolerances required')
    cfg=load_config(weather_uncertainty=normalized_spec(json.loads(Path(a.uncertainty_spec).read_text())))
    protocol=build_scenario_protocol(cfg.sac.manifest,cfg.sac.protocol);train=set(protocol['train_ids'])
    days=a.scenario_ids or selected_days(train)
    if not days or not set(days)<=train:raise ValueError('Convergence must use training partition only')
    e=SACEnvironment(cfg.sac.eval_env);report=[]
    try:
        for i,sid in enumerate(days):
            e.reset(scenario_id=sid,realization_id=a.draw);u=e.unwrapped
            poses={m:actions_and_poses(u,m,803+i) for m in ('fixed','astronomical','random')}
            idx,pr=probes(poses['random']);cp=costs(u,pr)
            result={}
            for h in steps:
                c=SimulationClock(integration_dt_s=h);start=time.perf_counter();grid=prepare_grid(u,c)
                gen={m:gross(u,c,grid,ps) for m,ps in poses.items()}
                cg=gross(u,c,np.repeat(grid[idx],7,axis=0),pr)-cp
                result[h]=(gen,cg.reshape(len(idx),7),time.perf_counter()-start)
            rg,rr,_=result[ref]
            for h,(gen,reward,seconds) in result.items():
                delta=[];daily=[];net=[]
                for m,ps in poses.items():
                    err=gen[m]-rg[m];delta.extend(np.abs(err)*1000.);daily.append(abs(err.sum())/max(rg[m].sum(),1e-12));net.append(abs(err.sum())*1000.)
                true_gap=rr[:,:,None]-rr[:,None,:];pred_gap=reward[:,:,None]-reward[:,None,:]
                meaningful=(np.abs(true_gap)*1000.>=a.min_action_gap_wh)&np.triu(np.ones((7,7),bool),k=1)[None]
                wrong=int((meaningful & (np.sign(true_gap)!=np.sign(pred_gap))).sum());n=int(meaningful.sum())
                row=dict(scenario_id=sid,step_seconds=h,reference_seconds=ref,cpu_seconds=seconds,max_daily_relative_gross_error=max(daily),max_daily_net_error_wh=max(net),step_p95_abs_error_wh=float(np.quantile(delta,.95)),step_max_abs_error_wh=max(delta),action_gap_rmse_wh=float(np.sqrt(np.mean((pred_gap-true_gap)**2))*1000),meaningful_pairs=n,wrong_order_pairs=wrong)
                row['pass']=bool(row['max_daily_relative_gross_error']<=a.daily_relative_tol and row['step_p95_abs_error_wh']<=a.step_p95_tol_wh and wrong==0)
                report.append(row)
            print('Convergence checked',sid,flush=True)
    finally:e.close()
    eligible=[h for h in steps if h!=ref and all(r['pass'] for r in report if r['step_seconds']==h)]
    status=dict(clock=CLOCK.contract(),scenario_ids=days,draw=a.draw,tolerances=dict(daily_relative=a.daily_relative_tol,step_p95_wh=a.step_p95_tol_wh,min_action_gap_wh=a.min_action_gap_wh),reference_seconds=ref,recommended_seconds=max(eligible) if eligible else None,installed_resolution_pass=bool(CLOCK.integration_dt_s in eligible),results=report,note='Proposed engineering tolerances; verify against the smallest scientific effect. No controller performance claim.')
    Path(a.out).write_text(json.dumps(status,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in status.items() if k!='results'},indent=2));return 0 if status['installed_resolution_pass'] else 2
if __name__=='__main__':raise SystemExit(main())
