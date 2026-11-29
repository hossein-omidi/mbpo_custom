#!/usr/bin/env python3
"""Validate managed-run accounting and actual MBPO exposure; trusted local checkpoints only."""
from pathlib import Path
import sys,argparse,json
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
import torch
from mbpo.env.simulation_clock import CLOCK
from mbpo.geometry10 import POWER_NORM,pose_transition,check_batch
from mbpo.env.pvlib_physics import actuator_movement_cost_kwh
from MBPO_workspace.src.replay import ScenarioReplayBuffer


def require(ok,message):
    if not ok:raise ValueError(message)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--name',required=True);p.add_argument('--seeds',default='0');p.add_argument('--epochs',type=int,required=True);a=p.parse_args()
    root=Path('outputs/paper_experiments')/a.name;success=True
    for seed in map(int,a.seeds.split(',')):
        identities=[]
        for alg in ('sac','mbpo'):
            run=root/'runs'/f'{alg}_seed{seed}';ck=torch.load(run/'latest.pt',map_location='cpu',weights_only=False)
            df=pd.read_csv(run/'episodes.csv');cfg=json.loads((run/'config.json').read_text());algo=(cfg['sac'] if alg=='mbpo' else cfg)['algo'];mdp=json.loads((run/'resolved_mdp.json').read_text());identities.append(mdp)
            require(mdp['interval_physics']==CLOCK.contract(),'Different physical clock')
            steps=a.epochs*CLOCK.horizon;updates=np.maximum(0,np.arange(1,a.epochs+1)*CLOCK.horizon-int(algo['start_steps']))*int(algo['updates_per_step'])
            require(len(df)==a.epochs and ck['epoch']==a.epochs and ck['env_steps']==steps,'Incomplete managed run')
            require(np.array_equal(df.env_steps.to_numpy(),np.arange(1,a.epochs+1)*CLOCK.horizon) and np.array_equal(df.updates.to_numpy(),updates),'Wrong real-step or gradient budget')
            require(np.allclose(df.gross_energy_kwh-df.movement_cost_kwh,df.return_kwh,rtol=0,atol=1e-9),'Net energy identity')
            require(np.isfinite(df.alpha).all() and (df.alpha>0).all(),'Invalid alpha')
            if alg=='mbpo':
                x=df[['synthetic_attempted','synthetic_accepted','synthetic_rejected','synthetic_samples_used','real_samples_used']].to_numpy(float)
                require(np.isfinite(x).all() and (x>=0).all() and np.array_equal(x,np.floor(x)),'Invalid replay counters')
                require(np.array_equal(x[:,0],x[:,1]+x[:,2]),'Synthetic acceptance accounting')
                require(np.array_equal(x[:,3]+x[:,4],np.diff(np.r_[0,updates])*algo['batch_size']),'Native SAC batch accounting')
                rp=ck['real_pool'];n=int(rp['count']);labels=np.asarray(rp['interval_mean_power_norm'],float)
                require(labels.shape==(n,) and np.isfinite(labels).all() and ((labels>=0)&(labels<=1)).all(),'Invalid saved real interval labels')
                states=np.asarray(rp['states']);actions=np.asarray(rp['actions']);nexts=np.asarray(rp['next_states']);check_batch(states);check_batch(nexts)
                _,_,_,dt,da,done=pose_transition(states,actions,CLOCK.horizon)
                require(np.array_equal(done,np.asarray(rp['dones']).reshape(-1).astype(bool)),'Saved terminal mismatch')
                costs=np.asarray([actuator_movement_cost_kwh(float(b),float(g),actuator_power_w=mdp['actuator_power_w'],slew_rate_tilt_deg_s=mdp['slew_rate_tilt_deg_s'],slew_rate_azimuth_deg_s=mdp['slew_rate_azimuth_deg_s'],scale=mdp['movement_penalty']) for b,g in zip(dt,da)])
                require(np.allclose(labels*POWER_NORM*CLOCK.kwh_per_w-costs,np.asarray(rp['rewards']).ravel(),rtol=2e-6,atol=1e-8),'Saved replay reward/label mismatch')
                require(ck['dynamics']['schema']==7 and np.asarray(ck['dynamics']['power_ymean']).shape==(2,),'Wrong model output schema')
                pool=ScenarioReplayBuffer(capacity=rp['capacity'],seed=seed+1,validation_fraction=cfg['model']['model_holdout_fraction']);pool.load_state_dict(rp)
                if ck['dynamics']['fitted']:
                    tr,ho=pool.scenario_split(cfg['model']['model_holdout_fraction'],seed=seed);require(not set(pool.scenario_ids[tr])&set(pool.scenario_ids[ho]),'Model scenario leakage')
                exposure=float(x[:,3].sum()/max(1,x[:,3:].sum()))
                print(f'MBPO seed {seed}: real steps={steps}, updates={updates[-1]}, model fits={ck["dynamics"]["fit_count"]}, generated={int(x[:,1].sum())}, synthetic optimizer samples={int(x[:,3].sum())}, actual fraction={exposure:.4f}')
                print('Latest model metrics:',{k:v for k,v in ck['latest_model_metrics'].items() if 'skill' in k or 'interval' in k or 'acceptance' in k})
                if not x[:,3].sum():print('NOT EXERCISED: no accepted synthetic optimizer samples; investigate gate/coverage before claiming MBPO integration.');success=False
            else:print(f'SAC seed {seed}: {steps} real steps, {updates[-1]} native gradient steps')
        require(identities[0]==identities[1],'Paired resolved physics differ')
    return 0 if success else 2
if __name__=='__main__':raise SystemExit(main())
