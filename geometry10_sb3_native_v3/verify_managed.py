#!/usr/bin/env python3
"""Check trusted locally generated native SAC/MBPO managed pilot artifacts."""
import argparse
import csv
from io import BytesIO
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from SB3_workspace import BACKEND, SB3_VERSION
from SB3_workspace.replay import MixedReplay
from mbpo.audit_release import load_verified_checkpoint


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name',required=True);p.add_argument('--seeds',default='0');p.add_argument('--epochs',type=int,required=True)
    args=p.parse_args();root=Path('outputs/paper_experiments')/args.name
    for alg in ('sac','mbpo'):
        for seed in map(int,args.seeds.split(',')):
            run=root/'runs'/f'{alg}_seed{seed}'
            ck,_=load_verified_checkpoint(run/'latest.pt',alg,run_dir=run,expected_seed=seed,expected_epoch=args.epochs)
            cfg=json.loads((run/'config.json').read_text());a=(cfg['sac'] if alg=='mbpo' else cfg)['algo']
            assert a['training_backend']==BACKEND and a['min_alpha'] is None
            state=ck['agent']; assert state['backend']==BACKEND and state['sb3_version']==SB3_VERSION
            model=SAC.load(BytesIO(state['native_zip']),device='cpu')
            replay=ck['sb3_replay'] if alg=='mbpo' else ck['replay']
            model.load_replay_buffer(BytesIO(replay['native_pickle']),truncate_last_traj=False)
            rb=model.replay_buffer; steps=args.epochs*195; expected=max(0,steps-a['start_steps'])*a['updates_per_step']
            assert model.num_timesteps==ck['env_steps']==steps and model._n_updates==state['updates']==expected
            assert rb.size()==min(steps,a['replay_size'])
            assert all(torch.equal(v.cpu(),state['actor'][k]) for k,v in model.actor.state_dict().items())
            assert not model.critic_target.training and all(p.grad is None for p in model.critic_target.parameters())
            n=rb.size(); assert np.array_equal(rb.dones[:n,0].astype(bool),np.isclose(rb.next_observations[:n,0,-1],0.,atol=1e-7)) and not rb.timeouts[:n].any()
            rows=list(csv.DictReader((run/'episodes.csv').open()))
            assert len(rows)==args.epochs and int(rows[-1]['updates'])==expected
            for row in rows:
                assert np.isclose(float(row['return_kwh']),float(row['gross_energy_kwh'])-float(row['movement_cost_kwh']),atol=1e-8)
            if alg=='sac':
                assert type(rb) is ReplayBuffer
            else:
                assert isinstance(rb,MixedReplay)
                rv=rb.real_view();tr,ho=rv.scenario_split(rb.validation_fraction,0)
                assert not set(rv.scenario_ids[tr]) & set(rv.scenario_ids[ho])
                assert int(rows[-1]['model_fits'])>0, 'Pilot did not exercise model fitting; use more episodes or inspect model gate'
                attempts=sum(int(float(x['synthetic_attempted'])) for x in rows)
                accepted=sum(int(float(x['synthetic_accepted'])) for x in rows)
                used=sum(int(float(x['synthetic_samples_used'])) for x in rows)
                assert attempts>0 and accepted>0 and used>0, 'Pilot did not exercise accepted model data; inspect skill/support gate'
                assert all(int(float(x['synthetic_samples_used']))+int(float(x['real_samples_used']))==a['batch_size']*(int(x['updates'])-(int(rows[i-1]['updates']) if i else 0)) for i,x in enumerate(rows))
                print(f'MBPO seed {seed}: {attempts} attempted, {accepted} accepted, {used} synthetic optimizer draws')
            print(f'PASS {alg} seed {seed}: {steps} real steps, {expected} updates, native replay/archive, physical accounting')
    print('MANAGED NATIVE TRAINING ARTIFACT CHECKS PASSED')

if __name__=='__main__': main()
