#!/usr/bin/env python3
"""Standalone completed SAC evaluation; reuse the repository evaluator and nested MC summaries."""
import argparse
import importlib
import json
from pathlib import Path
import sys


def _require_test_validation(run, seed, root):
    """The direct CLI must enforce the same sealed validation as the manager."""
    from PV_experiments.core import load_experiment, run_path
    from PV_experiments.standalone_sac import verify_seed, require_full_validation

    cfg = load_experiment(run.parent.parent.name, root)
    if run_path(cfg, "sac", seed, root).resolve() != run:
        raise ValueError("Held-out testing requires the canonical managed SAC run")
    verified = verify_seed(cfg, seed, root)
    require_full_validation(cfg, seed, root, verified)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--stage',choices=('smoke','validation','test'),default='validation')
    p.add_argument('--draws',type=int,default=3)
    p.add_argument('--confirm-test',action='store_true')
    p.add_argument('--trusted-local-checkpoint',action='store_true',required=True)
    a=p.parse_args()
    if a.stage=='test' and not a.confirm_test:p.error('Freeze the design before final test; use --confirm-test')
    if a.out.exists():p.error('Choose a new output directory')
    sys.path.insert(0,str(Path.cwd()))
    from mbpo.audit_support import ROOT, runtime_identity, sha_file, atomic_json
    from PV_experiments.compatibility import runtime_identity_matches
    from PV_experiments.scientific_checks import verify_completed_run
    from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol, canonical_json_sha256
    from SAC_workspace.src.environment.environment import SACEnvironment
    from MBPO_workspace.src.config import load_config
    from PV_experiments.single_day import evaluate, assert_pair, write_csv
    from PV_experiments.representation.common import new_output
    mc=importlib.import_module('MBPO_workspace.workflows.09_monte_carlo_evaluate')
    if Path.cwd().resolve()!=ROOT.resolve():raise ValueError('Run from repository root')
    run=a.run.resolve();meta=json.loads((run/'run_metadata.json').read_text())
    if meta['algorithm']!='sac':raise ValueError('Expected standalone SAC run')
    if a.stage == 'test':
        _require_test_validation(run, meta['seed'], ROOT)
    else:
        verify_completed_run(run,meta)
    identity=json.loads((run/'training_identity.json').read_text())
    status=runtime_identity_matches(identity['runtime'],ROOT,'training')
    if status not in ('current','legacy'):raise ValueError('Use the exact original training sources/configuration')
    frozen=json.loads((run/'config.json').read_text());split=json.loads((run/'scenario_split.json').read_text())
    body=dict(split);digest=body.pop('protocol_sha256')
    if digest!=canonical_json_sha256(body) or digest!=meta['scenario_protocol_sha256']:raise ValueError('Invalid frozen partition')
    enabled=frozen['train_env']['weather_uncertainty']['enabled']
    if (enabled and a.draws<2) or (not enabled and a.draws!=1):
        p.error('Stochastic weather requires >=2 draws; historical weather requires exactly one')
    cfg=load_config(weather_uncertainty=frozen['train_env']['weather_uncertainty'])
    if frozen['algo'].get('critic_architecture') is not None:
        cfg.sac.algo['critic_architecture'] = frozen['algo']['critic_architecture']
    if frozen['algo'].get('sac_variant') is not None:
        cfg.sac.algo['sac_variant'] = frozen['algo']['sac_variant']
    if build_scenario_protocol(cfg.sac.manifest,cfg.sac.protocol)!=split:raise ValueError('Current scenario protocol differs from frozen run')
    mode=cfg.sac.algo.get('policy_observation_mode','geometry10')
    if mode!=frozen['algo'].get('policy_observation_mode','geometry10'):raise ValueError('Policy observation mode mismatch')
    if cfg.sac.algo.get('policy_encoder') != frozen['algo'].get('policy_encoder'):
        raise ValueError('Policy encoder mismatch; use the original PV_POLICY_ENCODER')
    days=list(split['validation_ids' if a.stage=='smoke' else a.stage+'_ids'])
    if a.stage=='smoke': days=days[:2]
    if not days or len(set(days))!=len(days) or set(days)&set(split['train_ids']):raise ValueError('Invalid independent evaluation partition')
    agent=mc.load_policy(cfg,'sac',run/'latest.pt',a.device,expected_protocol_sha256=digest,expected_seed=meta['seed'],expected_epoch=meta['final_epoch'],expected_sha=meta['final_checkpoint_sha256'])
    env=SACEnvironment(cfg.sac.eval_env)
    methods=('sac','astronomical','fixed','horizontal'); records=[];trajectories=[]
    try:
        if env.resolved_mdp!=identity['physics']:raise ValueError('Physical contract changed')
        for sid in days:
            for draw in range(a.draws):
                paired=[]
                for method in methods:
                    r,t,_=evaluate(env,agent if method=='sac' else None,sid,draw,method,trace=draw==0)
                    paired.append(dict(scenario_id=sid,**r));trajectories.extend(dict(scenario_id=sid,draw=draw,**x) for x in t)
                assert_pair(paired);records.extend(paired)
            print('Evaluated',sid,flush=True)
        lookup={(r['scenario_id'],r['draw'],r['method']):r['net_kwh'] for r in records}
        if enabled:
            summary=dict(policy_observation_mode=mode,stage=a.stage,seed=meta['seed'],checkpoint_sha256=meta['final_checkpoint_sha256'],protocol_sha256=digest,methods={m:mc.nested_summary(records,m) for m in methods},paired_net_energy_differences={f'sac_minus_{m}':mc.nested_summary(records,lookup,paired=('sac',m)) for m in methods[1:]},scope='Fixed historical days, paired weather draws; one training seed; no population or training-seed confidence interval')
        else:
            from PV_experiments.representation.historical import historical_summary
            summary=dict(policy_observation_mode=mode,stage=a.stage,seed=meta['seed'],checkpoint_sha256=meta['final_checkpoint_sha256'],protocol_sha256=digest,
                methods={m:historical_summary({sid:lookup[sid,0,m] for sid in days}) for m in methods},
                paired_net_energy_differences={f'sac_minus_{m}':historical_summary({sid:lookup[sid,0,'sac']-lookup[sid,0,m] for sid in days}) for m in methods[1:]},
                scope='Original historical weather; fixed days; one training seed; no MC inference')
        if agent.critic_architecture is not None:
            summary['critic_architecture'] = agent.critic_architecture
        if agent.sac_variant is not None:
            summary['sac_variant'] = agent.sac_variant
        if agent.policy_encoder is not None:
            summary.update(policy_encoder=agent.policy_encoder, policy_observation_shape=list(agent.observation_shape))
        with new_output(a.out) as out:
            write_csv(out/'daily_by_draw.csv',records);write_csv(out/'trajectories_draw0.csv',trajectories)
            atomic_json(out/'summary.json',summary)
        print(json.dumps({k:v['mean_net_kwh'] for k,v in summary['paired_net_energy_differences'].items()},indent=2))
    finally:env.close()

if __name__=='__main__':main()
