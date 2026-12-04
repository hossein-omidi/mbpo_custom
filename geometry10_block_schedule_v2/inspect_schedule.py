#!/usr/bin/env python3
"""Read-only block-plan preview or audit of a completed/paused run."""
import argparse, csv, json, sys
from collections import Counter
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--epochs',type=int,help='Preview the active config before training')
    group.add_argument('--run',type=Path,help='Audit an existing managed runs/{algorithm}_seed{seed} directory')
    p.add_argument('--seed',type=int,help='Required for preview; inferred from run_metadata.json for audit')
    p.add_argument('--csv',type=Path,help='Optional new file with the exact episode schedule')
    a=p.parse_args()
    sys.path.insert(0,str(Path.cwd()))
    from SAC_workspace.src.training.experiment_protocol import (DayBlockSchedule, build_scenario_protocol, canonical_json_sha256, audit_block_history, strict_block_max_days, required_model_days)
    from mbpo.env.simulation_clock import CLOCK
    if a.run:
        protocol=json.loads((a.run/'scenario_split.json').read_text())
        meta=json.loads((a.run/'run_metadata.json').read_text())
        frozen=dict(protocol);digest=frozen.pop('protocol_sha256')
        if digest!=canonical_json_sha256(frozen) or meta['scenario_protocol_sha256']!=digest:
            raise ValueError('Frozen scenario protocol fingerprint mismatch')
        seed=int(meta['seed'])
        if a.seed is not None and a.seed!=seed:p.error('Seed differs from run metadata')
        with (a.run/'episodes.csv').open(newline='',encoding='utf-8') as f:actual=list(csv.DictReader(f))
        n=len(actual)
        saved=json.loads((a.run/'config.json').read_text()); sac=saved.get('sac',saved)
        replay_size=int(sac['algo']['replay_size'])
    else:
        from MBPO_workspace.src.config import load_config
        if a.seed is None or a.seed<0 or a.epochs<1:p.error('Preview needs --seed >= 0 and --epochs >= 1')
        cfg=load_config(); protocol=build_scenario_protocol(cfg.sac.manifest,cfg.sac.protocol)
        replay_size=int(cfg.sac.algo['replay_size'])
        n,seed,actual=a.epochs,a.seed,None
    if 'training_blocks' not in protocol:p.error('Block schedule is not enabled for this protocol')
    if n<1:p.error('No completed training episodes')
    schedule=DayBlockSchedule(protocol,seed); out=[]; phases=Counter()
    if actual is not None: audit_block_history(protocol,seed,actual,CLOCK.horizon,expected_epochs=n)
    for i in range(n):
        sid,phase,block,anchor=schedule.at(i)
        row=dict(epoch=i+1,phase=phase,block=block+1,anchor=anchor,scenario_id=sid)
        if actual is not None:
            r=actual[i]
            v=r['weather_realization_seed']
            row.update(return_kwh=r['return_kwh'],weather_realization_seed=v)
            if 'model_skill_pass' in r:row['model_skill_pass']=r['model_skill_pass']
        phases[phase]+=1;out.append(row)
    if a.csv:
        with a.csv.open('x',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    nfit=None
    if actual and 'model_fit_completed' in actual[0]:
        nfit=sum(int(float(r['model_fit_completed'])) for r in actual)
    result=dict(status='history_matches' if actual is not None else 'preview_only',seed=seed,episodes=n,
                real_transitions=n*CLOCK.horizon,unique_days=len({r['scenario_id'] for r in out}),
                phase_counts=dict(phases),focus_days=list(dict.fromkeys(r['anchor'] for r in out if r['phase']=='focus')),
                focus_month_counts=dict(Counter(r[5:7] for r in dict.fromkeys(x['anchor'] for x in out if x['phase']=='focus'))),
                model_fits=nfit,protocol_sha256=protocol['protocol_sha256'],training_blocks=protocol['training_blocks'])
    if actual and 'synthetic_samples_used' in actual[0]:
        real=sum(int(float(r['real_samples_used'])) for r in actual);fake=sum(int(float(r['synthetic_samples_used'])) for r in actual)
        result.update(accepted_fits=sum(int(float(r['model_skill_pass'])) for r in actual),synthetic_draw_fraction=fake/max(1,real+fake))
    # At committed episode boundaries the last ceil(capacity/horizon) days
    # intersect replay; even the oldest partially retained day still counts.
    from collections import deque
    from math import ceil
    window=deque(); counts=Counter(); end_counts=[]; max_active=0
    for row in out:
        sid=row['scenario_id'];window.append(sid);counts[sid]+=1
        if len(window)>ceil(replay_size/CLOCK.horizon):
            old=window.popleft();counts[old]-=1
            if counts[old]==0:del counts[old]
        max_active=max(max_active,len(counts))
        if row['epoch']%schedule.width==0:end_counts.append(len(counts))
    result.update(replay_capacity=replay_size,max_active_days_at_episode_boundaries=max_active,
                  active_days_at_final_episode=len(counts),complete_block_end_active_days=end_counts)
    if schedule.rehearsal==0:
        result['strict_block_upper_bound']=strict_block_max_days(schedule,replay_size,CLOCK.horizon,n)
        if actual is None:
            required=required_model_days(cfg.model)
            result.update(required_model_days=required,mbpo_day_count_structurally_possible=max_active>=required)
    if actual is None and schedule.rehearsal:
        result['required_model_days']=required_model_days(cfg.model)
        result['mbpo_day_count_structurally_possible']=max_active>=result['required_model_days']
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':main()
