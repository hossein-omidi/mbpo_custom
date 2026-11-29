#!/usr/bin/env python3
"""Read-only Geometry10 checkpoint diagnostics. Run from repository root.
Writes only a new output directory; no training, source edits or test split access.
"""
from __future__ import annotations
import argparse, copy, csv, hashlib, json, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path.cwd().resolve()
sys.path.insert(0, str(ROOT))


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rng_seed(*args):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,args)).encode()).digest()[:4], 'little')


def quant(x):
    x=np.asarray(x, dtype=float)
    return dict(mean=float(x.mean()), sd=float(x.std()), p01=float(np.quantile(x,.01)),
                p50=float(np.quantile(x,.5)), p99=float(np.quantile(x,.99)),
                min=float(x.min()), max=float(x.max()))


def critic(agent, states, actions):
    with torch.no_grad():
        q1,q2=agent.critic(torch.as_tensor(states,dtype=torch.float32),torch.as_tensor(actions,dtype=torch.float32))
    return q1.numpy().ravel(),q2.numpy().ravel()


def trajectory(env, actor, sid, draw, *, stochastic=False, seed=0):
    torch.manual_seed(seed)
    s=env.reset(scenario_id=sid, realization_id=draw)
    states=[]; actions=[]; nexts=[]; rewards=[]; costs=[]; gross=[]; logps=[]; infos=[]
    for t in range(env.horizon):
        with torch.no_grad():
            a,lp=actor(torch.as_tensor(s,dtype=torch.float32)[None],deterministic=not stochastic,with_logprob=stochastic)
        a=a.numpy()[0]; ns,r,d,info=env.step(a)
        states.append(s.copy()); actions.append(a.copy()); nexts.append(ns.copy()); rewards.append(r)
        costs.append(float(info['movement_cost'])); gross.append(float(info['energy_kwh'])); infos.append(info)
        logps.append(float(lp.item()) if lp is not None else np.nan)
        s=ns
        if bool(d)!=(t==env.horizon-1): raise RuntimeError('Unexpected physical terminal flag')
    return tuple(np.asarray(z) for z in (states,actions,nexts,rewards,costs,gross,logps)), infos


def reconstruct(env, sid, draw, actions, t, state):
    s=env.reset(scenario_id=sid,realization_id=draw)
    for a in actions[:t]: s,_,d,_=env.step(a)
    if not np.allclose(s,state,rtol=0,atol=1e-6): raise RuntimeError('Counterfactual prefix replay mismatch')
    return s


def continuation(env, agent, sid, draw, prefix, t, state, first, seed, stochastic):
    reconstruct(env,sid,draw,prefix,t,state)
    s,r,done,_=env.step(first)
    immediate=float(r); physical=float(r); soft=agent.reward_scale*float(r)
    torch.manual_seed(seed)
    while not done:
        with torch.no_grad():
            a,lp=agent.actor(torch.as_tensor(s,dtype=torch.float32)[None],deterministic=not stochastic,with_logprob=stochastic)
        s,r,done,_=env.step(a.numpy()[0]); physical+=float(r)
        soft+=agent.reward_scale*float(r)-(agent.alpha*float(lp.item()) if stochastic else 0.)
    return immediate,physical,soft


def inspect_actor(actor, states, labels, output):
    with torch.no_grad():
        x=torch.as_tensor(states,dtype=torch.float32)
        mu,raw=actor.net(x).chunk(2,dim=-1)
        std=raw.clamp(-20,2).exp(); det=mu.tanh()
        g=torch.Generator().manual_seed(rng_seed('actor',labels['algorithm'],labels['seed']))
        z=mu+std*torch.randn((16,*mu.shape),generator=g)
        sample=z.tanh()
    for i,name in enumerate(('tilt','azimuth')):
        row=dict(**labels,axis=name,n_states=len(states),raw_logstd_below_minus20=float((raw[:,i]<-20).float().mean()),
                 raw_logstd_above_2=float((raw[:,i]>2).float().mean()),
                 det_abs_gt_095=float((det[:,i].abs()>.95).float().mean()),
                 sample_abs_gt_095=float((sample[:,:,i].abs()>.95).float().mean()))
        for k,v in [('mean',mu[:,i]),('std',std[:,i]),('det',det[:,i]),('raw_logstd',raw[:,i])]:
            row.update({f'{k}_{j}':p for j,p in quant(v.numpy()).items()})
        output.append(row)


def model_samples(fake, ensemble, states, actions, actual, rewards, labels, samples, cutoff, output, start_step=0):
    # Use the exact training acceptance mechanism and compare to the clipped
    # diagnostic distribution with matched ensemble/noise RNG streams.
    for offset in range(0,len(states),32):
        s=states[offset:offset+32]; a=actions[offset:offset+32]; n=len(s)
        x=np.tile(s,(samples,1)); u=np.tile(a,(samples,1)); sid=labels['scenario_id']
        initial=copy.deepcopy(ensemble.rng.bit_generator.state)
        ensemble.rng=np.random.default_rng(rng_seed('model',labels['seed'],sid,labels['draw'],start_step+offset))
        start=copy.deepcopy(ensemble.rng.bit_generator.state)
        ns,r,d,unc,mask=fake.step(x,u,max_std=cutoff,stochastic=True,scenario_ids=[sid]*len(x),project_to_bounds=False)
        ensemble.rng.bit_generator.state=copy.deepcopy(start)
        cs,cr,cd,cu,cm=fake.step(x,u,max_std=None,stochastic=True,scenario_ids=[sid]*len(x),project_to_bounds=True)
        ensemble.rng.bit_generator.state=initial
        mask=mask.reshape(samples,n); cm=cm.reshape(samples,n)
        ns=ns.reshape(samples,n,10); cs=cs.reshape(samples,n,10); r=r.reshape(samples,n); cr=cr.reshape(samples,n)
        if not np.array_equal(d.reshape(samples,n),np.broadcast_to(actual[offset:offset+n,9]<=1e-7,(samples,n))):
            raise RuntimeError('Synthetic terminal mismatch')
        for j in range(n):
            truth=actual[offset+j]; good=mask[:,j]; cg=cm[:,j]
            row=dict(**labels,step=start_step+offset+j,current_dni_norm=float(s[j,0]),current_dhi_norm=float(s[j,1]),
                     actual_next_dni_norm=float(truth[0]),actual_next_dhi_norm=float(truth[1]),actual_next_power_norm=float(truth[2]),
                     actual_reward_kwh=float(rewards[offset+j]),attempted=samples,accepted=int(good.sum()),clipped_valid=int(cg.sum()),
                     action_tilt=float(a[j,0]),action_azimuth=float(a[j,1]))
            for name,arr,rs,valid in [('accepted',ns,r,good),('clipped',cs,cr,cg)]:
                if valid.any():
                    for k,channel in enumerate(('dni','dhi','power')):
                        v=arr[valid,j,k]; row[f'{name}_{channel}_mean_norm']=float(v.mean())
                        if len(v)>=10:
                            lo,hi=np.quantile(v,[.05,.95]); row[f'{name}_{channel}_p05_norm']=float(lo);row[f'{name}_{channel}_p95_norm']=float(hi)
                    row[f'{name}_reward_mean_kwh']=float(rs[valid,j].mean())
            output.append(row)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name',required=True);p.add_argument('--out',required=True)
    p.add_argument('--days',type=int,default=2,help='Number of evenly spaced validation days; 0=all')
    p.add_argument('--draws',type=int,default=1);p.add_argument('--grid',type=int,default=31)
    p.add_argument('--mc',type=int,default=0,help='Stochastic continuations per action; 0=skip; >=2 for paired SE')
    p.add_argument('--model-samples',type=int,default=64);p.add_argument('--threads',type=int,default=1)
    p.add_argument('--algorithms',default='sac,mbpo');p.add_argument('--seeds',default='0,1')
    args=p.parse_args()
    if args.days<0 or args.draws<1 or args.grid<5 or args.mc<0 or args.model_samples<16 or args.threads<1: p.error('Invalid diagnostic budget')
    torch.set_num_threads(args.threads)
    from PV_experiments.core import load_experiment, verify_pair, run_path
    from PV_experiments.representation.trajectories import load_physics_config
    from mbpo.audit_support import runtime_identity
    from mbpo.audit_release import load_verified_checkpoint
    from SAC_workspace.src.agents.sac_agent import SACAgent
    from SAC_workspace.src.environment.environment import SACEnvironment
    from mbpo.geometry10 import FEATURE_NAMES, POWER_NORM, hold_action
    from mbpo.env.baseline_contract import astronomical_action
    from MBPO_workspace.src.dynamics import DynamicsEnsemble, StructuredFakeEnv
    cfg=load_experiment(args.name,ROOT)
    if cfg['training_runtime']!=runtime_identity(ROOT): raise RuntimeError('Current training source/dependencies differ from frozen experiment. Restore exact pilot environment before diagnosis.')
    phys=load_physics_config(cfg,ROOT); algo=phys.sac.algo
    if algo['gamma']!=1.: raise ValueError('This diagnostic expects the audited undiscounted finite horizon')
    seeds=[int(s) for s in args.seeds.split(',')]; algorithms=args.algorithms.split(',')
    if not set(seeds)<=set(cfg['seeds']) or not set(algorithms)<={'sac','mbpo'}:p.error('Invalid seed/algorithm selection')
    split=verify_pair(cfg,seeds[0],ROOT)
    for seed in seeds[1:]:
        if verify_pair(cfg,seed,ROOT)!=split: raise RuntimeError('Different scenario protocols across seeds')
    days=sorted(split['validation_ids'],key=lambda x:(int(x[5:7]),x)); count=len(days) if args.days==0 else min(args.days,len(days))
    days=[days[i] for i in np.floor(np.arange(count)*len(days)/count).astype(int)] if count>1 else [days[len(days)//2]]
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=False)
    records={k:[] for k in ('replay_features','actor_stats','action_points','q_grid','policy_returns','model_distribution','model_action_points','mc_continuations','replay_td')}
    mesh=np.linspace(-1,1,args.grid,dtype=np.float32)
    grid=np.stack(np.meshgrid(mesh,mesh,indexing='ij'),axis=-1).reshape(-1,2)
    provenance=dict(experiment=args.name,days=days,draws=args.draws,mc=args.mc,model_samples=args.model_samples,grid=args.grid,feature_names=list(FEATURE_NAMES),power_norm=float(POWER_NORM),checkpoint_sha256={},note='Conditional on selected weather trajectories, not a population-wide estimate of Q; model diagnostics on final deterministic policy states; no test data.')
    for seed in seeds:
      for algorithm in algorithms:
        rd=run_path(cfg,algorithm,seed,ROOT); ck,sha=load_verified_checkpoint(rd/'latest.pt',algorithm,run_dir=rd,expected_seed=seed,expected_epoch=cfg['epochs'])
        provenance['checkpoint_sha256'][f'{algorithm}_seed{seed}']=sha
        agent=SACAgent(hidden_sizes=algo['hidden_sizes'],lr=algo['lr'],gamma=algo['gamma'],tau=algo['tau'],reward_scale=algo['reward_scale'],alpha_init=algo['alpha_init'],target_entropy=algo['target_entropy'],min_alpha=algo['min_alpha'],device='cpu')
        agent.load_state_dict(ck['agent']);agent.actor.eval();agent.critic.eval()
        labels=dict(algorithm=algorithm,seed=seed,epoch=cfg['epochs'])
        real=ck['replay'] if algorithm=='sac' else ck['real_pool']
        pools={'real':real};
        if algorithm=='mbpo': pools['synthetic']=ck['model_pool']
        for poolname,pool in pools.items():
            x=np.asarray(pool['states'],np.float32); ac=np.asarray(pool['actions'],np.float32)
            if not len(x):continue
            for i,f in enumerate(FEATURE_NAMES):
                records['replay_features'].append(dict(**labels,pool=poolname,feature=f,n=len(x),**quant(x[:,i])))
            for i,f in enumerate(('action_tilt','action_azimuth')):
                records['replay_features'].append(dict(**labels,pool=poolname,feature=f,n=len(x),**quant(ac[:,i])))
            # Current critic against its own current soft target; not ground truth.
            idx=np.random.default_rng(rng_seed(seed,algorithm,poolname)).choice(len(x),min(len(x),4096),replace=False)
            b={k:torch.as_tensor(np.asarray(pool[k])[idx],dtype=torch.float32) for k in ('states','actions','rewards','next_states','dones')}
            torch.manual_seed(rng_seed('td',seed,algorithm,poolname))
            with torch.no_grad():
                y=agent.compute_target(b);q1,q2=agent.critic(b['states'],b['actions']);
                terminal=b['dones'].bool().ravel(); res1=(q1-y).ravel().numpy();res2=(q2-y).ravel().numpy(); diff=(q1-q2).ravel().numpy()
            for subset,sel in [('all',np.ones(len(idx),bool)),('terminal',terminal.numpy()),('nonterminal',~terminal.numpy())]:
                if sel.any():records['replay_td'].append(dict(**labels,pool=poolname,subset=subset,n=int(sel.sum()),q1_rmse_scaled=float(np.sqrt(np.mean(res1[sel]**2))),q2_rmse_scaled=float(np.sqrt(np.mean(res2[sel]**2))),q_disagreement_rmse_scaled=float(np.sqrt(np.mean(diff[sel]**2)))))
        inspect_actor(agent.actor,real['states'],dict(**labels,scope='real_replay'),records['actor_stats'])
        early=None
        snap=rd/'policy_snapshots'/f'{algorithm}_seed{seed}_epoch00050.pt'
        if snap.is_file() and cfg['epochs']>=50:
            early=copy.deepcopy(agent.actor)
            from mbpo.audit_support import sha_file
            meta=read_json(rd/'run_metadata.json')
            expected=meta.get('training_output_sha256',{}).get(snap.relative_to(rd).as_posix())
            if expected is None or sha_file(snap)!=expected: raise ValueError('Actor snapshot differs from sealed training output')
            saved=torch.load(snap,map_location='cpu',weights_only=False)
            if saved['metadata']['epoch']!=50 or saved['metadata']['seed']!=seed or saved['metadata']['algorithm']!=algorithm:raise ValueError('Actor snapshot identity mismatch')
            early.load_state_dict(saved['actor_state_dict']);early.eval()
        env=SACEnvironment(phys.sac.eval_env)
        if env.resolved_mdp!=ck['resolved_mdp']:raise RuntimeError('Physics identity mismatch')
        ensemble=fake=None
        if algorithm=='mbpo':
            m=phys.model;ensemble=DynamicsEnsemble(num_models=m.num_models,num_elites=m.num_elites,hidden_dim=m.hidden_dim,lr=m.model_lr,device='cpu',seed=seed+100)
            ensemble.load_state_dict(ck['dynamics']);fake=StructuredFakeEnv(ensemble,env)
        try:
          for sid in days:
            for draw in range(args.draws):
                print(algorithm,seed,sid,draw,flush=True)
                lab=dict(**labels,scenario_id=sid,draw=draw)
                (s,a,ns,r,c,g,lp),info=trajectory(env,agent.actor,sid,draw)
                inspect_actor(agent.actor,s,dict(**lab,scope='validation_policy_states'),records['actor_stats'])
                if early is not None:inspect_actor(early,s,dict(**lab,epoch_actor=50,scope='same_final_policy_states'),records['actor_stats'])
                records['policy_returns'].append(dict(**lab,policy='final_deterministic',net_kwh=float(r.sum()),gross_kwh=float(g.sum()),cost_kwh=float(c.sum())))
                if early is not None:
                    (_,_,_,er,ec,eg,_),_=trajectory(env,early,sid,draw)
                    records['policy_returns'].append(dict(**lab,policy='epoch50_deterministic',net_kwh=float(er.sum()),gross_kwh=float(eg.sum()),cost_kwh=float(ec.sum())))
                for rep in range(max(1,args.mc)):
                    (_,_,_,sr,sc,sg,sl),_=trajectory(env,agent.actor,sid,draw,stochastic=True,seed=rng_seed(seed,sid,draw,rep,'policy'))
                    records['policy_returns'].append(dict(**lab,policy='final_stochastic',rep=rep,net_kwh=float(sr.sum()),gross_kwh=float(sg.sum()),cost_kwh=float(sc.sum()),soft_full_scaled=float(agent.reward_scale*sr.sum()-agent.alpha*sl.sum())))
                if ensemble is not None and ensemble.fitted:
                    model_samples(fake,ensemble,s,a,ns,r,lab,args.model_samples,phys.model.uncertainty_max_std,records['model_distribution'])
                # Dawn/initial, brightest observed current irradiance, terminal.
                selected=sorted(set([0,int(np.argmax(s[:,0]+s[:,1])),len(s)-1]))
                for t in selected:
                    state=s[t]; q1,q2=critic(agent,np.repeat(state[None],len(grid),axis=0),grid);qm=np.minimum(q1,q2)
                    for act,v1,v2 in zip(grid,q1,q2):records['q_grid'].append(dict(**lab,step=t,action_tilt=float(act[0]),action_azimuth=float(act[1]),q1_scaled=float(v1),q2_scaled=float(v2)))
                    reconstruct(env,sid,draw,a,t,state)
                    candidates={'actor':a[t],'hold':hold_action(float(state[3])*90.),'astronomical':astronomical_action(env.unwrapped),'grid_qmin_max':grid[int(qm.argmax())]}
                    if early is not None:
                        with torch.no_grad():ea,_=early(torch.as_tensor(state,dtype=torch.float32)[None],deterministic=True,with_logprob=False)
                        candidates['epoch50_actor_same_state']=ea.numpy()[0]
                    for name,act in candidates.items():
                        act=np.asarray(act);v1,v2=critic(agent,state[None],act[None]);
                        reconstruct(env,sid,draw,a,t,state);actual_next,immediate,done,inf=env.step(act)
                        row=dict(**lab,step=t,candidate=name,action_tilt=float(act[0]),action_azimuth=float(act[1]),q1_scaled=float(v1[0]),q2_scaled=float(v2[0]),qmin_scaled=float(min(v1[0],v2[0])),immediate_reward_kwh=float(immediate),immediate_gross_kwh=float(inf['energy_kwh']),immediate_cost_kwh=float(inf['movement_cost']),current_dni_norm=float(state[0]),current_dhi_norm=float(state[1]),current_power_norm=float(state[2]),terminal=bool(done),alpha=agent.alpha)
                        records['action_points'].append(row)
                        if ensemble is not None and ensemble.fitted:
                            model_samples(fake,ensemble,state[None],act[None],actual_next[None],np.array([immediate]),dict(**lab,candidate=name),args.model_samples,phys.model.uncertainty_max_std,records['model_action_points'],start_step=t)
                        for rep in range(args.mc):
                            _,pr,soft=continuation(env,agent,sid,draw,a,t,state,act,rng_seed(seed,sid,draw,t,rep,'continuation'),True)
                            records['mc_continuations'].append(dict(**row,rep=rep,physical_return_kwh=pr,soft_return_scaled=soft))
                # Persist incremental outputs, but no existing experiment files are written.
                for k,v in records.items():write_csv(out/f'{k}.csv',v)
        finally:env.close()
        del ck,agent,ensemble,fake
    (out/'manifest.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    print('DIAGNOSTICS COMPLETE:',out,flush=True)

if __name__=='__main__':main()
