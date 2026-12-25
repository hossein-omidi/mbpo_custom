# THERMAL6_MODE_V2
"""TRAIN-only controlled overfitting diagnostic; not a managed production run."""
from __future__ import annotations
import argparse, csv, json, random, sys, subprocess, time
from pathlib import Path
import numpy as np


def select_day(env, train_ids, regime, per_month):
    """Deterministic bounded scan of training days, not final test selection."""
    rng=np.random.default_rng(2026)
    rows=[]
    for month in range(1,13):
        ids=sorted(d for d in train_ids if int(d[5:7])==month)
        for sid in sorted(rng.choice(ids,size=min(len(ids),per_month),replace=False)):
            env.reset(scenario_id=str(sid),realization_id=0)
            w=env.unwrapped.weather_profile
            g,d,n=[np.asarray(w[k],float) for k in ('ghi','dhi','dni')]
            if not np.isfinite(np.r_[g,d,n]).all() or g.sum()<=0: continue
            mask=(g[:-1]>20)&(g[1:]>20)
            ramp=float(np.mean(np.abs(np.diff(n)[mask]))) if mask.any() else 0.
            integrated=float(np.trapz(g,dx=1/12))
            if integrated<=0:continue
            rows.append(dict(scenario_id=str(sid),diffuse_fraction=float(np.trapz(d,dx=1/12)/integrated),
                             ghi_wh_m2=integrated,dni_ramp_w_m2=ramp))
    if not rows: raise ValueError('No valid training candidate days')
    if regime=='clear': chosen=min(rows,key=lambda r:r['diffuse_fraction'])
    elif regime=='overcast': chosen=max(rows,key=lambda r:r['diffuse_fraction'])
    else:
        mixed=[r for r in rows if .2<=r['diffuse_fraction']<=.8]
        if not mixed: raise ValueError('No mixed-regime candidates; increase --candidates-per-month or specify --day')
        chosen=max(mixed,key=lambda r:r['dni_ramp_w_m2'])
    return chosen['scenario_id'],rows


def write_csv(path, rows):
    if not rows:return
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def evaluate(env, agent, sid, draw, method, *, trace=False):
    from mbpo.geometry10 import hold_action, action_for_target_orientation, IRRADIANCE_NORM
    from mbpo.env.baseline_contract import astronomical_action
    from SB3_workspace.features import evaluation_environment
    env = evaluation_environment(agent if method == 'sac' else None, env)
    obs=env.reset(scenario_id=sid,realization_id=draw);u=env.unwrapped
    sig=u._weather_profile_sha256; pose=(float(u.tilt),float(u.azimuth)); rows=[]; states=[]
    gross=cost=net=tilt_travel=az_travel=0.
    diffuse_steps=diffuse_tilt=diffuse_az=tilt_reversals=az_reversals=0
    previous=None
    for t in range(env.horizon):
        # Diagnostic only: label the weather at the decision boundary, not the
        # next boundary. This never changes the policy, reward or action.
        weather=u._current_weather()
        dni,dhi,ghi=(float(weather[k]) for k in ('dni','dhi','ghi'))
        diffuse=ghi>=20. and dhi>=.8*ghi
        if method=='sac':
            from SB3_workspace.env import observation_for_policy
            policy_obs=observation_for_policy(agent,env,obs)
            a=agent.act(policy_obs,deterministic=True)
        elif method=='fixed': a=hold_action(u.tilt,u.azimuth)
        elif method=='astronomical': a=astronomical_action(u)
        elif method=='horizontal':
            a=action_for_target_orientation(
                u.tilt, u.azimuth, 0., pose[1],
                max_delta_tilt_deg=u.max_delta_tilt,
                max_delta_azimuth_deg=u.max_delta_azimuth)
        else: raise ValueError(method)
        if trace:
            state_for_q = policy_obs if method == 'sac' else obs
            states.append((
                state_for_q.copy(), np.asarray(a).copy(), float(obs[6]),
                float(u.tilt), float(u.azimuth),
                float(u.max_delta_tilt), float(u.max_delta_azimuth),
            ))
        obs,r,done,i=env.step(a)
        if (str(i['scenario_id'])!=sid or i['weather_profile_sha256']!=sig or
                i['weather_realization_id']!=(draw if u.weather_uncertainty['enabled'] else None) or bool(done)!=(t==env.horizon-1)):
            raise RuntimeError('Diagnostic pairing/horizon mismatch')
        e,c=float(i['energy_kwh']),float(i['movement_cost'])
        if not np.isclose(r,e-c,atol=1e-10,rtol=0):raise RuntimeError('Reward accounting mismatch')
        dt,da=float(i['delta_tilt_deg']),float(i['delta_azimuth_deg'])
        gross+=e;cost+=c;net+=float(r);tilt_travel+=abs(dt);az_travel+=abs(da)
        if diffuse:
            diffuse_steps+=1;diffuse_tilt+=abs(dt);diffuse_az+=abs(da)
            if previous is not None:
                pt,pa=previous
                tilt_reversals+=int(abs(dt)>=1. and abs(pt)>=1. and dt*pt<0.)
                az_reversals+=int(abs(da)>=1. and abs(pa)>=1. and da*pa<0.)
            previous=(dt,da)
        else: previous=None
        if trace: rows.append(dict(method=method,step=t+1,timestamp_utc=i['timestamp_utc_iso'],
              tilt_deg=float(i['tilt']),azimuth_deg=float(i['azimuth']),
              action_tilt=float(a[0]),action_azimuth=float(a[1]),interval_mean_power_w=float(i['interval_mean_power_w']),
              gross_kwh=e,movement_kwh=c,net_kwh=float(r),cumulative_net_kwh=net,
              solar_zenith_deg=float(i['solar_zenith_deg']),solar_azimuth_deg=float(i['solar_azimuth_deg']),
              ghi_wm2=float(i['ghi_wm2']),ghi_norm=float(i['ghi_wm2'])/IRRADIANCE_NORM,
              decision_dni_wm2=dni,decision_dhi_wm2=dhi,decision_ghi_wm2=ghi,
              delta_tilt_deg=dt,delta_azimuth_deg=da))
    summary=dict(method=method,draw=draw,weather_sha256=sig,initial_tilt_deg=pose[0],initial_azimuth_deg=pose[1],
                 gross_kwh=gross,movement_kwh=cost,net_kwh=net,tilt_travel_deg=tilt_travel,azimuth_travel_deg=az_travel,
                 diffuse_steps=diffuse_steps,diffuse_tilt_travel_deg=diffuse_tilt,diffuse_azimuth_travel_deg=diffuse_az,
                 diffuse_tilt_reversals=tilt_reversals,diffuse_azimuth_reversals=az_reversals)
    return summary,rows,states


def assert_pair(rows):
    if len({(r['draw'],r['weather_sha256'],r['initial_tilt_deg'],r['initial_azimuth_deg']) for r in rows})!=1:
        raise ValueError('Methods not evaluated on identical weather and initial pose')


def critic_grid(agent, states):
    """Evaluate online twin-critic Q estimates on normalized actions and executed poses.

    This is min(Q1,Q2), not the entropy-adjusted SAC actor objective and not
    a physical optimality certificate.
    """
    import torch
    from mbpo.geometry10 import target_orientation_from_action

    daylight = [i for i, row in enumerate(states) if row[2] < 0.5]
    if not daylight:
        return []
    indices = sorted(set(daylight[j] for j in np.linspace(0, len(daylight)-1, 3, dtype=int)))
    vals = np.linspace(-1, 1, 25, dtype=np.float32)
    grid = np.stack(np.meshgrid(vals, vals, indexing='ij'), axis=-1).reshape(-1, 2)
    rows = []
    for i in indices:
        (state, actor_action, _solar_zenith_norm, current_tilt, current_azimuth,
         max_delta_tilt, max_delta_azimuth) = states[i]
        actions = np.vstack([grid, actor_action])
        observations = np.repeat(state[None, :], len(actions), axis=0)
        next_tilt, next_azimuth, delta_tilt, delta_azimuth = target_orientation_from_action(
            current_tilt, current_azimuth, actions,
            max_delta_tilt_deg=max_delta_tilt,
            max_delta_azimuth_deg=max_delta_azimuth)
        with torch.no_grad():
            q1, q2 = agent.model.critic(
                torch.as_tensor(observations, device=agent.device),
                torch.as_tensor(actions, device=agent.device))
            q1 = q1.cpu().numpy().ravel()
            q2 = q2.cpu().numpy().ravel()
        if not np.isfinite(np.r_[q1, q2]).all():
            raise FloatingPointError('Nonfinite critic surface')

        min_q = np.minimum(q1, q2)
        equivalence_groups = {}
        for k in range(len(actions)):
            key = (round(float(next_tilt[k]), 8), round(float(next_azimuth[k]), 8))
            equivalence_groups.setdefault(key, []).append(k)

        equivalence_metrics = {}
        for members in equivalence_groups.values():
            group_q = min_q[members]
            group_q1 = q1[members]
            group_q2 = q2[members]
            metrics = (
                len(members),
                float(group_q.max() - group_q.min()),
                float(group_q1.max() - group_q1.min()),
                float(group_q2.max() - group_q2.min()),
            )
            for k in members:
                equivalence_metrics[k] = metrics

        for k, (u_tilt, u_azimuth) in enumerate(actions):
            count, min_q_spread, q1_spread, q2_spread = equivalence_metrics[k]
            rows.append(dict(
                decision_step=i,
                actor_command=int(k == len(grid)),
                action_tilt=float(u_tilt),
                action_azimuth=float(u_azimuth),
                current_tilt_deg=float(current_tilt),
                current_azimuth_deg=float(current_azimuth),
                tilt_deg=float(next_tilt[k]),
                azimuth_deg=float(next_azimuth[k]),
                delta_tilt_deg=float(delta_tilt[k]),
                delta_azimuth_deg=float(delta_azimuth[k]),
                same_pose_command_count=int(count),
                same_pose_min_q_spread=min_q_spread,
                same_pose_q1_spread=q1_spread,
                same_pose_q2_spread=q2_spread,
                q1=float(q1[k]), q2=float(q2[k]), min_q=float(min_q[k]),
            ))
    return rows


def figures(out, history, evaluations, trajectories, qrows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def save(fig,name):fig.tight_layout();fig.savefig(out/name,dpi=150);plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(10,7));x=[r['env_steps'] for r in history]
    for a,key in zip(ax.flat,('training_net_kwh','actor_loss','critic_loss','alpha')):
        a.plot(x,[r[key] for r in history]);a.set(xlabel='Real simulator transitions',ylabel=key);a.grid(alpha=.2)
    save(fig,'training.png')
    fig,ax=plt.subplots(figsize=(8,4))
    for method in ('sac','astronomical','fixed','horizontal'):
        rr=[r for r in evaluations if r['method']==method];ax.plot([r['env_steps'] for r in rr],[1000*r['net_kwh'] for r in rr],label=method)
    ax.set(xlabel='Real training transitions',ylabel='Same-day net energy (Wh)');ax.legend();ax.grid(alpha=.2);save(fig,'learning.png')
    fig,ax=plt.subplots(4,1,figsize=(10,9),sharex=True)
    for method in ('sac','astronomical','fixed','horizontal'):
        rr=[r for r in trajectories if r['method']==method];x=[r['step'] for r in rr]
        for a,k in zip(ax,('interval_mean_power_w','tilt_deg','azimuth_deg','cumulative_net_kwh')):a.plot(x,[r[k] for r in rr],label=method);a.set_ylabel(k);a.grid(alpha=.2)
    ax[0].legend();ax[-1].set_xlabel('Response step');save(fig,'trajectories.png')
    if qrows:
        steps=sorted({r['decision_step'] for r in qrows});fig,axes=plt.subplots(1,len(steps),figsize=(5*len(steps),4),squeeze=False)
        for a,step in zip(axes[0],steps):
            rr=[r for r in qrows if r['decision_step']==step and not r['actor_command']];actor=next(r for r in qrows if r['decision_step']==step and r['actor_command']);best=max(rr,key=lambda r:r['min_q'])
            im=a.contourf(np.array([r['azimuth_deg'] for r in rr]).reshape(25,25),np.array([r['tilt_deg'] for r in rr]).reshape(25,25),np.array([r['min_q'] for r in rr]).reshape(25,25),levels=20)
            a.scatter(actor['azimuth_deg'],actor['tilt_deg'],marker='x',label='actor');a.scatter(best['azimuth_deg'],best['tilt_deg'],marker='+',label='grid max');a.set(title=f'Soft Q, step {step}',xlabel='Azimuth (deg)',ylabel='Tilt (deg)');a.legend();fig.colorbar(im,ax=a)
        save(fig,'critic_surfaces.png')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--name',required=True)
    day=p.add_mutually_exclusive_group(required=True);day.add_argument('--day');day.add_argument('--regime',choices=('clear','overcast','variable'))
    p.add_argument('--epochs',type=int,default=300);p.add_argument('--seed',type=int,default=0);p.add_argument('--eval-every',type=int,default=25)
    p.add_argument('--candidates-per-month',type=int,default=4);p.add_argument('--extra-draws',type=int,default=3)
    p.add_argument('--sac-variant', choices=('paired', 'temporal', 'both'))
    p.add_argument('--critic-architecture',choices=('dueling',))
    p.add_argument('--reward-scale',type=float);p.add_argument('--target-entropy',type=float);p.add_argument('--alpha-init',type=float)
    p.add_argument('--threads',type=int,default=1);p.add_argument('--uncertainty-spec',required=True)
    p.add_argument('--preflight',help='Reuse only an exact matching successful physical audit; otherwise execute new audit')
    a=p.parse_args(argv)
    if min(a.epochs,a.eval_every,a.candidates_per_month,a.threads)<1 or min(a.seed,a.extra_draws)<0:p.error('Invalid diagnostic settings')
    from PV_experiments.core import validate_name, canonical, sha256
    from mbpo.audit_support import ROOT, runtime_identity, physical_preflight_identity, atomic_json, sha_file
    from mbpo.env.trajectory_uncertainty import normalized_spec
    from SAC_workspace.src.config.config import load_config
    from SAC_workspace.src.environment.environment import SACEnvironment
    from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol
    from SB3_workspace.env import PVEnv, validate_reference_grid
    from SB3_workspace.policy import NativePolicy
    from mbpo.geometry10 import ACTION_SEMANTICS
    from mbpo.env.simulation_clock import CLOCK
    import torch
    if Path.cwd().resolve()!=ROOT.resolve():raise ValueError('Run from repository root')
    validate_name(a.name);raw_spec=json.loads(Path(a.uncertainty_spec).read_text());spec=normalized_spec(raw_spec)
    if not spec['enabled']:raise ValueError('Use the certified enabled uncertainty specification; draw 0 is frozen throughout training')
    cfg=load_config(weather_uncertainty=spec);split=build_scenario_protocol(cfg.manifest,cfg.protocol)
    if a.day and a.day not in split['train_ids']:raise ValueError('Diagnostic day must be in frozen TRAIN partition')
    opts=dict(cfg.algo)
    if a.sac_variant:
        if not a.critic_architecture: p.error('Variant requires dueling')
        opts['sac_variant'] = a.sac_variant
    if a.critic_architecture is not None:
        from SB3_workspace.policy import validate_critic_architecture
        validate_critic_architecture(a.critic_architecture,
            opts.get('policy_observation_mode','geometry10'),opts.get('policy_encoder'))
        opts['critic_architecture']=a.critic_architecture
    for k in ('reward_scale','target_entropy','alpha_init'):
        v=getattr(a,k)
        if v is not None:opts[k]=v
    if not np.isfinite([opts['reward_scale'],opts['target_entropy'],opts['alpha_init']]).all() or min(opts['reward_scale'],opts['alpha_init'])<=0:raise ValueError('Invalid SAC overrides')
    if a.epochs*CLOCK.horizon<=opts['start_steps']:p.error('Budget must exceed reference warm-up')
    out=ROOT/'outputs'/'single_day_diagnostics'/a.name;out.mkdir(parents=True,exist_ok=False)
    specfile=out/'uncertainty_spec.json';atomic_json(specfile,raw_spec)
    identity=physical_preflight_identity(ROOT,sha256(canonical(raw_spec)),ROOT/'multirate_convergence.json')
    audit=Path(a.preflight) if a.preflight else out/'physical_audit.json'
    if not a.preflight:
        subprocess.run([sys.executable,'-m','PostProcessing_MC_patch.tools.verify_mc_environment','--uncertainty-spec',str(specfile),'--out',str(audit)],check=True)
    report=json.loads(audit.read_text())
    if report.get('status')!='passed' or report.get('fixed_draw_replay') is not True or report.get('audit_identity')!=identity:
        raise ValueError('Physical preflight does not certify the current sources/data/spec')
    kwargs=dict(cfg.eval_env);kwargs.update(randomize_initial_orientation=False,randomize_scenario=False)
    ev=SACEnvironment(kwargs);physical=None;agent=None
    try:
        sid,candidates=(a.day,[]) if a.day else select_day(ev,split['train_ids'],a.regime,a.candidates_per_month)
        write_csv(out/'day_candidates.csv',candidates)
        ev.reset(scenario_id=sid,realization_id=0);expected=ev.unwrapped._weather_profile_sha256
        class FrozenDay(SACEnvironment):
            def reset(self,scenario_id=None,realization_id=None):
                if scenario_id not in (None,sid) or realization_id not in (None,0):raise ValueError('Diagnostic training day/draw changed')
                obs=super().reset(scenario_id=sid,realization_id=0)
                if self.unwrapped._weather_profile_sha256!=expected:raise RuntimeError('Frozen training weather changed')
                return obs
        physical=FrozenDay(kwargs);validate_reference_grid(physical);physical.seed(a.seed)
        torch.set_num_threads(a.threads);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
        mode=opts.get("policy_observation_mode","geometry10")
        native=PVEnv(physical,observation_mode=mode)
        agent=NativePolicy(env=native,device='cpu',observation_mode=mode,policy_encoder=opts.get('policy_encoder'),critic_architecture=opts.get('critic_architecture'), sac_variant=opts.get('sac_variant'),**{k:opts[k] for k in ('hidden_sizes','lr','gamma','tau','reward_scale','alpha_init','target_entropy','min_alpha','replay_size','start_steps','batch_size','updates_per_step')})
        agent.model.action_space.seed(a.seed+cfg.protocol['split_seed']+29)
        atomic_json(out/'diagnostic_metadata.json',dict(status='running',scope='TRAIN same-day overfitting only',scenario_id=sid,training_draw=0,weather_sha256=expected,seed=a.seed,epochs=a.epochs,algo=opts,action_semantics=ACTION_SEMANTICS,protocol_sha256=split['protocol_sha256'],runtime=runtime_identity(ROOT,'training'),diagnostic_sha256=sha_file(Path(__file__)),resolved_mdp=physical.resolved_mdp,preflight_sha256=sha_file(audit)))
        methods=('fixed','astronomical','horizontal');refs=[evaluate(ev,agent,sid,0,m)[0] for m in methods];assert_pair(refs)
        history=[];evaluations=[]
        def checkpoint(epoch):
            r=evaluate(ev,agent,sid,0,'sac')[0];assert_pair([r,*refs]);evaluations.extend(dict(epoch=epoch,env_steps=epoch*ev.horizon,**z) for z in [r,*refs]);write_csv(out/'learning.csv',evaluations)
        checkpoint(0)
        for epoch in range(1,a.epochs+1):
            agent.logger.reset_episode();start=time.perf_counter();agent.model.learn(total_timesteps=ev.horizon,reset_num_timesteps=False,progress_bar=False)
            n=epoch*ev.horizon;updates=max(0,n-opts['start_steps'])*opts['updates_per_step']
            if agent.model.num_timesteps!=n or agent.updates!=updates or not native.steps==0:raise RuntimeError('Native optimizer/episode accounting mismatch')
            ep=agent.model.ep_info_buffer[-1]
            if int(ep['l'])!=ev.horizon:raise RuntimeError('Incomplete training episode')
            history.append(dict(epoch=epoch,env_steps=n,updates=agent.updates,training_net_kwh=float(ep['r']),alpha=agent.alpha,episode_seconds=time.perf_counter()-start,**agent.logger.means()))
            if epoch%a.eval_every==0 or epoch==a.epochs:
                checkpoint(epoch);write_csv(out/'episodes.csv',history);print(f'{sid} epoch {epoch}: net={evaluations[-4]["net_kwh"]:.6f} kWh',flush=True)
        final=[];trajectories=[];qrows=[]
        for draw in range(a.extra_draws+1):
            paired=[]
            for method in ('sac',*methods):
                summary,rows,states=evaluate(ev,agent,sid,draw,method,trace=draw==0);paired.append(summary);trajectories.extend(rows)
                if draw==0 and method=='sac':qrows=critic_grid(agent,states)
            assert_pair(paired);final.extend(paired)
        write_csv(out/'final_by_draw.csv',final);write_csv(out/'trajectories_draw0.csv',trajectories);write_csv(out/'critic_grid.csv',qrows)
        agent.model.save(str(out/'native_sac_diagnostic.zip'));figures(out,history,evaluations,trajectories,qrows)
        meta=json.loads((out/'diagnostic_metadata.json').read_text());meta.update(status='completed',final_updates=agent.updates,final_real_transitions=agent.model.num_timesteps);atomic_json(out/'diagnostic_metadata.json',meta)
        print(out)
    finally:
        ev.close()
        if physical is not None:physical.close()


if __name__=='__main__':main()
