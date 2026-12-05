#!/usr/bin/env python3
"""Read-only schedule preview, history audit, or physical A-B-A reset check."""
import argparse, csv, json, sys
from collections import Counter
from pathlib import Path


def reset_check(days, spec_path, seed):
    """Use the production training environment and existing physical evaluator."""
    import importlib
    import numpy as np
    from SAC_workspace.src.config.config import load_config
    from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol
    from SAC_workspace.src.environment.environment import SACEnvironment
    spec = json.loads(spec_path.read_text(encoding='utf-8'))
    if spec.get('enabled') is not True:
        raise ValueError('Reset check requires enabled uncertainty')
    cfg = load_config(weather_uncertainty=spec)
    protocol = build_scenario_protocol(cfg.manifest, cfg.protocol)
    a, b = days
    if a == b or not set(days) <= set(protocol['train_ids']):
        raise ValueError('Choose two distinct TRAIN days; held-out days are forbidden')
    run_one = importlib.import_module('MBPO_workspace.workflows.09_monte_carlo_evaluate').run_one
    # Control the reset pose and draw even when diagnosing an IID configuration.
    kwargs = dict(cfg.train_env, randomize_initial_orientation=False)
    env = SACEnvironment(kwargs)
    try:
        env.seed(seed)
        first = run_one(env, 'sun_tracking', a, 0)
        middle = run_one(env, 'sun_tracking', b, 0)
        last = run_one(env, 'sun_tracking', a, 0)
        for key in ('profile_sha256', 'timestamps_utc', 'realization_seed', 'pose'):
            if first[key] != last[key]:
                raise ValueError(f'A-B-A reset mismatch: {key}')
        if first['timestamps_utc'] == middle['timestamps_utc']:
            raise ValueError('Different historical days have identical absolute timestamps')
        for key in ('weather', 'power_w', 'boundary_power_w', 'step_reward_kwh',
                    'gross_kwh', 'movement_kwh', 'net_kwh'):
            x, y = np.asarray(first[key]), np.asarray(last[key])
            if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError(f'A-B-A invalid numerical data: {key}')
            np.testing.assert_allclose(x, y, rtol=0, atol=1e-9, err_msg=key)
        return dict(status='cross_day_reset_pass', days=[a,b,a], draw=0, seed=seed,
                    initial_pose=first['pose'], net_kwh=[first['net_kwh'],middle['net_kwh'],last['net_kwh']],
                    scope='Deterministic physical astronomical trajectory; not a replay or optimizer test')
    finally:
        env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--epochs',type=int,help='Preview the active config before training')
    group.add_argument('--preview-config', action='store_true', help='Preview configured default budget')
    p.add_argument('--algorithm', choices=('sac','mbpo'), default='mbpo')
    group.add_argument('--run',type=Path,help='Audit an existing managed runs/{algorithm}_seed{seed} directory')
    group.add_argument('--reset-check',nargs=2,metavar=('DAY_A','DAY_B'),help='Physical A-B-A test on two TRAIN dates')
    p.add_argument('--uncertainty-spec',type=Path,help='Required for --reset-check')
    p.add_argument('--seed',type=int,help='Required for preview; inferred from run_metadata.json for audit')
    p.add_argument('--csv',type=Path,help='Optional new file with the exact episode schedule')
    a=p.parse_args()
    sys.path.insert(0,str(Path.cwd()))
    if a.reset_check:
        if a.uncertainty_spec is None or a.csv is not None or (a.seed is not None and a.seed < 0):
            p.error('Reset check requires --uncertainty-spec and nonnegative seed; no CSV')
        print(json.dumps(reset_check(a.reset_check,a.uncertainty_spec,a.seed or 0),indent=2,allow_nan=False))
        return
    if a.uncertainty_spec is not None:p.error('--uncertainty-spec is only used for --reset-check')
    if a.run:
        missing=[name for name in ('scenario_split.json','run_metadata.json','config.json','episodes.csv')
                 if not (a.run/name).is_file()]
        if missing:
            p.error(f'Run not available for audit: {a.run}; missing {", ".join(missing)}. Check the experiment name and whether this algorithm has started/completed episodes.')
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
        history=(a.run/'episodes.csv').read_bytes()
        if not history.endswith(b'\n'):p.error('History is empty or ends in a partial row; audit at a stable checkpoint')
        actual=list(csv.DictReader(history.decode('utf-8').splitlines()))
        n=len(actual)
        if any(None in r or any(v is None for v in r.values()) for r in actual):
            p.error('Malformed history row; audit at a stable checkpoint')
        if meta.get('training_status') in ('paused','completed') and meta.get('final_epoch')!=n:
            p.error('History length differs from committed run metadata')
        saved=json.loads((a.run/'config.json').read_text()); sac=saved.get('sac',saved)
        replay_size=int(sac['algo']['replay_size'])
    else:
        if a.seed is None or a.seed < 0:
            p.error('Preview needs --seed >= 0')
        if a.algorithm == 'sac':
            from SAC_workspace.src.config.config import load_config
            cfg = load_config()
            sac = cfg
        else:
            from MBPO_workspace.src.config import load_config
            cfg = load_config()
            sac = cfg.sac
        protocol = build_scenario_protocol(sac.manifest, sac.protocol)
        replay_size = int(sac.algo['replay_size'])
        n = int(sac.algo['epochs']) if a.preview_config else a.epochs
        if n is None or n < 1:
            p.error('Preview needs positive epochs')
        seed, actual = a.seed, None
    blocks=protocol.get('training_blocks')
    if blocks is None and actual is None:
        p.error('Active configuration is IID (TRAINING_BLOCKS=None). Enable blocks in config.py before previewing a new block run.')
    if n<1:p.error('No completed training episodes')
    schedule=DayBlockSchedule(protocol,seed) if blocks is not None else None
    out=[]; phases=Counter()
    if actual is not None:
        if schedule is not None:
            audit_block_history(protocol,seed,actual,CLOCK.horizon,expected_epochs=n)
        else:
            eligible=set(protocol['train_ids'])
            if eligible & (set(protocol['validation_ids']) | set(protocol['test_ids'])):
                raise ValueError('Invalid overlapping scenario partitions')
            for i,r in enumerate(actual,1):
                if int(r['epoch'])!=i or int(r['env_steps'])!=i*CLOCK.horizon or r['scenario_id'] not in eligible:
                    raise ValueError(f'Invalid IID history at episode {i}')
    for i in range(n):
        if schedule is not None:
            sid,phase,block,anchor=schedule.at(i); block+=1
        else:
            sid,phase,block,anchor=actual[i]['scenario_id'],'iid',None,None
        row=dict(epoch=i+1,phase=phase,block=block,anchor=anchor,scenario_id=sid)
        if actual is not None:
            r=actual[i]
            v=r['weather_realization_seed']
            row.update(return_kwh=r['return_kwh'],weather_realization_seed=v)
            for key in ('gross_energy_kwh','movement_cost_kwh','alpha','env_steps','updates'):
                if key in r:row[key]=r[key]
            if 'model_skill_pass' in r:row['model_skill_pass']=r['model_skill_pass']
        phases[phase]+=1;out.append(row)
    if a.csv:
        with a.csv.open('x',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    nfit=None
    if actual and 'model_fit_completed' in actual[0]:
        nfit=sum(int(float(r['model_fit_completed'])) for r in actual)
    result=dict(status=('iid_history_observed' if schedule is None else 'history_matches') if actual is not None else 'preview_only',seed=seed,episodes=n,
                real_transitions=n*CLOCK.horizon,unique_days=len({r['scenario_id'] for r in out}),
                phase_counts=dict(phases),focus_days=list(dict.fromkeys(r['anchor'] for r in out if r['phase']=='focus')),
                focus_month_counts=dict(Counter(r[5:7] for r in dict.fromkeys(x['anchor'] for x in out if x['phase']=='focus'))),
                model_fits=nfit,protocol_sha256=protocol['protocol_sha256'],training_blocks=blocks, schedule_mode='iid' if schedule is None else 'blocks',
                history_scope='observed CSV rows; not a checkpoint seal' if actual is not None else 'planned episodes')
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
        if schedule is not None and row['epoch']%schedule.width==0:end_counts.append(len(counts))
    result.update(replay_capacity=replay_size,max_active_days_at_episode_boundaries=max_active,
                  active_days_at_final_episode=len(counts),complete_block_end_active_days=end_counts)
    if schedule is not None and schedule.rehearsal==0:
        result['strict_block_upper_bound']=strict_block_max_days(schedule,replay_size,CLOCK.horizon,n)
        if actual is None and a.algorithm == "mbpo":
            required=required_model_days(cfg.model)
            result.update(required_model_days=required,mbpo_day_count_structurally_possible=max_active>=required)
    if actual is None and schedule is not None and schedule.rehearsal and a.algorithm == "mbpo":
        result['required_model_days']=required_model_days(cfg.model)
        result['mbpo_day_count_structurally_possible']=max_active>=result['required_model_days']
    eligible = set(protocol['train_ids'])
    seen = {r['scenario_id'] for r in out}
    result['catalogue_coverage'] = dict(train_days=len(eligible), visited=len(seen & eligible), missing=len(eligible-seen))
    result['replay_retains_entire_plan'] = replay_size >= n * CLOCK.horizon
    if schedule is not None:
        result['cycle_episodes'] = len(schedule.anchor_ids)*schedule.width
        result['complete_cycles'] = n // result['cycle_episodes']
    if actual is not None:
        weather_keys = ('weather_clear_steps','weather_partly_cloudy_steps','weather_overcast_steps','weather_unknown_steps')
        if all(k in actual[0] for k in weather_keys):
            result['weather_step_counts'] = {k:sum(int(r[k]) for r in actual if r.get(k) not in (None,'')) for k in weather_keys}
            ranges = {}
            for k in ('episode_diffuse_fraction','episode_dni_fraction','episode_power_norm_mean','episode_power_norm_p95','episode_power_norm_max','episode_temperature_norm_min','episode_temperature_norm_max'):
                import math
                vals = [float(r[k]) for r in actual if r.get(k) not in (None,'')]
                vals = [v for v in vals if math.isfinite(v)]
                if vals:
                    ranges[k] = dict(min=min(vals),mean=sum(vals)/len(vals),max=max(vals))
            result['recorded_episode_feature_ranges'] = ranges
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':main()
