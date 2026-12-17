"""SAC-only management adapter. All rollouts use the existing audited evaluator."""
from __future__ import annotations

import sys
from pathlib import Path

from .core import (experiment_dir, run_path, inspect_training_run, execute,
                   read_json, atomic_json, selected_seeds, parse_seeds, validate_name)

METHODS = ('sac', 'astronomical', 'fixed', 'horizontal')
FILES = ('summary.json', 'daily_by_draw.csv', 'trajectories_draw0.csv')


def verify_seed(cfg, seed, root):
    from mbpo.audit_support import runtime_identity
    from PV_experiments.scientific_checks import verify_completed_run
    from SAC_workspace.src.training.experiment_protocol import canonical_json_sha256
    if cfg.get('algorithms') != ['sac']:
        raise ValueError('Expected managed standalone SAC experiment')
    if runtime_identity(root) != cfg['training_runtime']:
        raise ValueError('Use the exact original training sources and dependencies')
    state, meta = inspect_training_run(cfg, 'sac', seed, root)
    if state != 'completed':
        raise ValueError(f'Seed {seed} is not a completed SAC run: {state}')
    run = run_path(cfg, 'sac', seed, root)
    verify_completed_run(run, meta)
    split = read_json(run/'scenario_split.json')
    body = dict(split); digest = body.pop('protocol_sha256')
    if canonical_json_sha256(body) != digest or digest != meta['scenario_protocol_sha256']:
        raise ValueError('Frozen partition identity mismatch')
    partitions = [set(split[k+'_ids']) for k in ('train', 'validation', 'test')]
    for i, ids in enumerate(partitions):
        if not ids or len(ids) != len(split[('train','validation','test')[i]+'_ids']):
            raise ValueError('Empty or duplicated scenario partition')
        if any(ids & other for other in partitions[i+1:]):
            raise ValueError('Overlapping scenario partitions')
    for stage in ('validation','test'):
        if set(meta[stage+'_scenario_ids']) != set(split[stage+'_ids']):
            raise ValueError('Frozen holdout metadata mismatch')
    if split.get('training_blocks') is not None:
        import csv
        from SAC_workspace.src.training.experiment_protocol import audit_block_history
        with (run/'episodes.csv').open(newline='', encoding='utf-8') as stream:
            audit_block_history(split, seed, csv.DictReader(stream), int(meta['horizon']), expected_epochs=cfg['epochs'])
    return run, meta, split


def identity(cfg, seed, stage, draws, root, meta):
    from mbpo.audit_support import sha_file, runtime_identity
    return dict(schema=1, mode=stage, algorithms=['sac'], experiment=cfg['name'], seed=seed,
                draws_per_day=draws, final_epoch=meta['final_epoch'],
                policy_observation_mode=cfg['policy_observation_mode'],
                policy_encoder=cfg.get('policy_encoder'),
                policy_observation_shape=cfg.get('policy_observation_shape'),
                checkpoint_sha256=meta['final_checkpoint_sha256'],
                training_identity_sha256=meta['training_identity_sha256'],
                protocol_sha256=meta['scenario_protocol_sha256'],
                uncertainty_sha256=cfg['uncertainty_sha256'],
                evaluation_runtime=runtime_identity(root, 'evaluation'),
                evaluator_sha256=sha_file(root/'thermal6_mode_v2/evaluate_sac.py'),
                rollout_sha256=sha_file(root/'PV_experiments/single_day.py'),
                adapter_sha256=sha_file(root/'PV_experiments/standalone_sac.py'))


def evaluation_dir(cfg, stage, seed, root):
    return experiment_dir(cfg, root)/'evaluations'/stage/f'seed{seed}'


def validate_tables(out, meta, split, stage, draws):
    """Validate complete paired grids, energy identities and trace/summary agreement."""
    import numpy as np
    import pandas as pd
    from mbpo.env.simulation_clock import CLOCK
    days = list(split['test_ids' if stage == 'test' else 'validation_ids'])
    if stage == 'smoke':
        days = days[:2]
    daily = pd.read_csv(out/FILES[1], dtype={'scenario_id':str, 'method':str, 'weather_sha256':str})
    trace = pd.read_csv(out/FILES[2], dtype={'scenario_id':str, 'method':str})
    summary = read_json(out/FILES[0])
    if (summary['stage'] != stage or summary['seed'] != meta['seed'] or
            summary['checkpoint_sha256'] != meta['final_checkpoint_sha256'] or
            summary['protocol_sha256'] != meta['scenario_protocol_sha256'] or
            summary['policy_observation_mode'] != meta.get('policy_observation_mode','geometry10') or
            summary.get('policy_encoder') != meta.get('policy_encoder') or
            summary.get('policy_observation_shape') != meta.get('policy_observation_shape')):
        raise ValueError('Evaluation identity mismatch')
    idx = pd.MultiIndex.from_product([days, range(draws), METHODS], names=['scenario_id','draw','method'])
    indexed = daily.set_index(list(idx.names), verify_integrity=True)
    if len(indexed) != len(idx) or not indexed.index.isin(idx).all():
        raise ValueError('Incomplete day/draw/controller grid')
    energy = daily[['gross_kwh','movement_kwh','net_kwh']].to_numpy(float)
    if not np.isfinite(energy).all() or np.any(energy[:,:2] < -1e-10) or not np.allclose(energy[:,0]-energy[:,1],energy[:,2],rtol=0,atol=1e-9):
        raise ValueError('Daily net-energy accounting mismatch')
    motion_fields=['tilt_travel_deg','azimuth_travel_deg','diffuse_steps','diffuse_tilt_travel_deg','diffuse_azimuth_travel_deg','diffuse_tilt_reversals','diffuse_azimuth_reversals']
    motion=daily[motion_fields].to_numpy(float)
    if not np.isfinite(motion).all() or np.any(motion<0) or (daily.diffuse_steps>CLOCK.horizon).any():
        raise ValueError('Invalid diffuse-motion accounting')
    for _, block in daily.groupby(['scenario_id','draw']):
        if len(block[['weather_sha256','initial_tilt_deg','initial_azimuth_deg','diffuse_steps']].drop_duplicates()) != 1:
            raise ValueError('Controllers do not share the same weather realization and initial pose')
    if set(summary['methods']) != set(METHODS):
        raise ValueError('Unexpected controller registry')
    means = daily.groupby('method').net_kwh.mean()
    for method in METHODS:
        if not np.isclose(means[method],summary['methods'][method]['mean_net_kwh'],rtol=1e-9,atol=1e-10):
            raise ValueError('Summary disagrees with raw day/draw results')
    paired = daily.pivot(index=['scenario_id','draw'],columns='method',values='net_kwh')
    for method in METHODS[1:]:
        if not np.isclose((paired.sac-paired[method]).mean(),summary['paired_net_energy_differences']['sac_minus_'+method]['mean_net_kwh'],rtol=1e-9,atol=1e-10):
            raise ValueError('Paired summary mismatch')
    if set(trace.draw) != {0} or len(trace) != len(days)*len(METHODS)*CLOCK.horizon:
        raise ValueError('Draw-zero trace grid is incomplete')
    keys = ['scenario_id','method','step']
    if trace.duplicated(keys).any() or set(trace.scenario_id)!=set(days) or set(trace.method)!=set(METHODS):
        raise ValueError('Invalid trace keys')
    for sid, block in trace.groupby('scenario_id'):
        shared = None
        for method, t in block.groupby('method'):
            t = t.sort_values('step'); stamp = pd.to_datetime(t.timestamp_utc,utc=True)
            expected_first=pd.Timestamp(sid+'T'+CLOCK.episode_start_utc+':00Z')+pd.Timedelta(seconds=CLOCK.control_dt_s)
            if stamp.iloc[0]!=expected_first or not np.array_equal(t.step.to_numpy(),np.arange(1,CLOCK.horizon+1)) or not np.all(np.diff(np.asarray(stamp,dtype='datetime64[ns]').astype(np.int64)) == CLOCK.control_dt_s*10**9):
                raise ValueError('Trace time grid mismatch')
            weather = t[['decision_dni_wm2','decision_dhi_wm2','decision_ghi_wm2','ghi_wm2']].to_numpy(float)
            if not np.isfinite(weather).all() or np.any(weather < 0):
                raise ValueError('Invalid trace irradiance')
            if not np.allclose(weather[1:,2],weather[:-1,3],rtol=0,atol=1e-8):
                raise ValueError('Decision/next-boundary GHI mismatch')
            if shared is None: shared = (stamp.to_numpy(), weather)
            elif not np.array_equal(stamp.to_numpy(),shared[0]) or not np.allclose(weather,shared[1],rtol=0,atol=1e-8):
                raise ValueError('Paired trajectory weather/time mismatch')
            if not np.allclose(t.interval_mean_power_w*CLOCK.kwh_per_w,t.gross_kwh,rtol=1e-8,atol=1e-10) or not np.allclose(t.gross_kwh-t.movement_kwh,t.net_kwh,rtol=0,atol=1e-10) or not np.allclose(t.net_kwh.cumsum(),t.cumulative_net_kwh,rtol=1e-8,atol=1e-10):
                raise ValueError('Trace power/reward identity mismatch')
            row = indexed.loc[(sid,0,method)]
            dt=t.delta_tilt_deg.to_numpy(float);da=t.delta_azimuth_deg.to_numpy(float)
            if not np.isfinite(np.r_[dt,da]).all():raise ValueError('Nonfinite executed travel')
            mask=(weather[:,2]>=20.)&(weather[:,1]>=.8*weather[:,2]);adj=mask[:-1]&mask[1:]
            def reversals(x):return int(np.count_nonzero(adj&(np.abs(x[:-1])>=1.)&(np.abs(x[1:])>=1.)&(x[:-1]*x[1:]<0.)))
            observed=[np.abs(dt).sum(),np.abs(da).sum(),mask.sum(),np.abs(dt[mask]).sum(),np.abs(da[mask]).sum(),reversals(dt),reversals(da)]
            if not np.allclose(observed,row[motion_fields].to_numpy(float),rtol=1e-9,atol=1e-8):raise ValueError('Trace and daily diffuse-motion accounting differ')
            if not np.allclose(t[['gross_kwh','movement_kwh','net_kwh']].sum().to_numpy(float),row[['gross_kwh','movement_kwh','net_kwh']].to_numpy(float),rtol=1e-8,atol=1e-10):
                raise ValueError('Trace and daily returns differ')
    return daily, trace


def sealed_data(cfg, seed, stage, root, verified, *, draws=None):
    from mbpo.audit_release import require_evaluation_seal
    run, meta, split = verified
    out = evaluation_dir(cfg, stage, seed, root)
    seal = read_json(out/'manager_provenance.json')
    count = int(seal['identity']['draws_per_day'])
    if count < 2 or (draws is not None and count != draws):
        raise ValueError('Requested Monte Carlo budget differs from sealed output')
    expected = identity(cfg,seed,stage,count,root,meta)
    require_evaluation_seal(out,expected)
    return validate_tables(out,meta,split,stage,count)


def evaluate_managed(args, cfg, seeds, root):
    from mbpo.audit_support import sha_file
    from SAC_workspace.src.config.config import POLICY_OBSERVATION_MODE, configured_policy_encoder
    if args.mode not in ('smoke','validation','test'):
        raise ValueError('Standalone SAC supports smoke, validation and test; MBPO model evaluation is not applicable')
    if POLICY_OBSERVATION_MODE != cfg['policy_observation_mode']:
        raise ValueError('Set PV_POLICY_OBSERVATION_MODE to the frozen experiment mode')
    if configured_policy_encoder(POLICY_OBSERVATION_MODE) != cfg.get('policy_encoder'):
        raise ValueError('Set PV_POLICY_ENCODER to the frozen experiment encoder')
    if args.mode == 'test' and not args.confirm_test:
        raise ValueError('Use --confirm-test only after freezing the design')
    draws = int(args.draws if args.draws is not None else (3 if args.mode=='smoke' else 100))
    if draws < 2: raise ValueError('At least two common weather draws are required')
    for seed in seeds:
        verified = verify_seed(cfg,seed,root); run,meta,split = verified
        if args.mode=='test' and not args.dry_run:
            sealed_data(cfg,seed,'smoke',root,verified)
        out = evaluation_dir(cfg,args.mode,seed,root)
        expected = identity(cfg,seed,args.mode,draws,root,meta)
        if out.exists() and not args.dry_run:
            sealed_data(cfg,seed,args.mode,root,verified,draws=draws)
            print('SKIP verified evaluation:',out); continue
        cmd = [sys.executable,'-m','thermal6_mode_v2.evaluate_sac','--run',str(run),
               '--out',str(out),'--stage',args.mode,'--draws',str(draws),'--trusted-local-checkpoint']
        if args.mode=='test': cmd.append('--confirm-test')
        execute(cfg,'evaluate_sac_'+args.mode,cmd,root=root,seed=seed,dry_run=args.dry_run)
        if not args.dry_run:
            validate_tables(out,meta,split,args.mode,draws)
            verify_seed(cfg,seed,root)
            if identity(cfg,seed,args.mode,draws,root,meta)!=expected:
                raise ValueError('Evaluation inputs changed during execution')
            atomic_json(out/'manager_provenance.json',{'identity':expected,'files':{f:sha_file(out/f) for f in FILES}})
            sealed_data(cfg,seed,args.mode,root,verified,draws=draws)


def render_evaluation(daily, trace, out):
    """Adapt sealed MC records to the existing SAC plotting API; no simulation."""
    from SAC_workspace.src.evaluation.plots import plot_results
    from SAC_workspace.src.evaluation.stratified_statistics import SEASONS
    from .representation.common import save_csv
    mapping = {'sac':'sac','astronomical':'dual_axis_slew_limited','fixed':'fixed_no_motion','horizontal':'horizontal'}
    # Choose the diffuse-dominant representative trajectory by WEATHER ONLY.
    weather = trace[trace.method=='sac']
    ratios = {}
    for sid, b in weather.groupby('scenario_id'):
        g=b.decision_ghi_wm2.to_numpy(float); d=b.decision_dhi_wm2.to_numpy(float); daylight=g>=20.
        ratios[sid]=float(d[daylight].sum()/g[daylight].sum()) if daylight.any() else -1.
    day = sorted(ratios, key=lambda x:(-ratios[x],x))[0]
    lookup = {(sid,method):t.sort_values('step') for (sid,method),t in trace.groupby(['scenario_id','method'])}
    paths=[]
    for r in daily.to_dict('records'):
        sid, draw, method=r['scenario_id'],int(r['draw']),r['method']; season=SEASONS[int(sid[5:7])]
        p=dict(scenario_id=sid,seed=draw,method=mapping[method],gross_energy_kwh=r['gross_kwh'],net_energy_kwh=r['net_kwh'],infos=[{'season':season,'date':sid}])
        if draw==0:
            t=lookup[sid,method]
            p.update(power=t.interval_mean_power_w.to_numpy(float),energy=t.gross_kwh.to_numpy(float),tilt=t.tilt_deg.to_numpy(float),azimuth=t.azimuth_deg.to_numpy(float),infos=[dict(season=season,date=sid,timestamp_utc_iso=x) for x in t.timestamp_utc])
        paths.append(p)
    paths.sort(key=lambda p:(p['scenario_id']!=day,p['seed'],p['scenario_id'],p['method']))
    plot_results(paths,out,methods=tuple(mapping.values()),power_label='Interval-mean power (W)',sample_label='weather draw')
    save_csv(out,'diffuse_motion_by_day_draw.csv',daily[['scenario_id','draw','method','net_kwh','movement_kwh','tilt_travel_deg','azimuth_travel_deg','diffuse_steps','diffuse_tilt_travel_deg','diffuse_azimuth_travel_deg','diffuse_tilt_reversals','diffuse_azimuth_reversals']])
    atomic_json(out/'trajectory_selection.json',dict(scenario_id=day,draw=0,selection='Maximum daylight sum(DHI)/sum(GHI), based on weather only; not selected by policy performance',diffuse_fraction=ratios[day],motion_definition='Decision GHI >= 20 W/m2 and DHI >= 0.8*GHI; consecutive diffuse decisions with opposite executed travel >= 1 degree in each interval; descriptive thresholds, not a control rule'))
    # Cloud-response diagnostics from the sealed draw-zero trajectories only.
    # Classify using decision-boundary measurements, not future irradiance.
    import numpy as np
    t = trace.copy()
    g = t.decision_ghi_wm2.to_numpy(float); d = t.decision_dhi_wm2.to_numpy(float)
    t['regime'] = np.select([g < 20., d >= .8*g, d <= .2*g],
        ['low_light', 'diffuse_dominant', 'low_diffuse_fraction'], default='mixed')
    t['decision_tilt_deg'] = t.tilt_deg - t.delta_tilt_deg
    t['tilt_travel_deg'] = t.delta_tilt_deg.abs()
    t['azimuth_travel_deg'] = t.delta_azimuth_deg.abs()
    grouped = t.groupby(['scenario_id','method','regime'],sort=True).agg(
        n_steps=('step','size'),mean_decision_tilt_deg=('decision_tilt_deg','mean'),
        mean_end_tilt_deg=('tilt_deg','mean'),tilt_travel_deg=('tilt_travel_deg','sum'),
        azimuth_travel_deg=('azimuth_travel_deg','sum'),gross_kwh=('gross_kwh','sum'),
        movement_kwh=('movement_kwh','sum'),net_kwh=('net_kwh','sum')).reset_index()
    grouped.insert(1,'draw',0)
    save_csv(out,'cloud_response_draw0.csv',grouped)
    atomic_json(out/'cloud_response_definition.json',dict(draw=0,
        regime='GHI < 20: low light; otherwise DHI/GHI >= 0.8: diffuse dominant; <= 0.2: low diffuse fraction; else mixed',
        note='Descriptive decision-boundary regimes, not calibrated cloud labels or controller rules. End tilt and interval reward belong to the ensuing action. Other draws are represented in diffuse_motion_by_day_draw.csv.'))


def represent_managed(args,cfg,seeds,root):
    from .representation.common import new_output,sha,write_json
    from .representation.training import render_training,render_learning
    from .scientific_checks import report_inventory
    if args.kind == 'trajectories' or args.with_trajectories:
        raise ValueError('Standalone SAC has no separate rich-trajectories mode; draw-zero trajectories are included in evaluation. Use --kind evaluation or --kind all without --with-trajectories.')
    if args.kind not in ('all','dataset','training','learning','evaluation'):
        raise ValueError('Standalone SAC supports all, dataset, training, learning and evaluation; model, collect and rich trajectories are not supported')
    if args.scope=='full':raise ValueError('Standalone representation uses sealed draw-zero trajectories; full rich paired collection is not supported')
    if args.stage=='test' and args.kind in ('all','evaluation') and not args.confirm_test:
        raise ValueError('Use --confirm-test for held-out representation')
    verified = {s:verify_seed(cfg,s,root) for s in seeds}
    shared = {(v[1]['scenario_protocol_sha256'],v[1]['resolved_mdp_sha256'],v[1]['shared_sac_config_sha256']) for v in verified.values()}
    if len(shared)!=1:raise ValueError('SAC seeds differ in protocol, physics or configuration')
    target=experiment_dir(cfg,root)/'representation'/args.stage/f'{args.kind}_{args.tag}'
    validate_name(args.tag)
    if args.dry_run: print('Standalone SAC representation:',target); return
    kinds=('dataset','training','learning','evaluation') if args.kind=='all' else (args.kind,)
    with new_output(target) as out:
        sources={}
        if 'dataset' in kinds:
            from .representation.dataset import read_dataset,render_dataset
            from .representation.trajectories import load_physics_config
            frame,profiles,fingerprint=read_dataset(load_physics_config(cfg,root),verified[seeds[0]][2])
            for run,_,_ in verified.values():
                resolved=read_json(run/'resolved_mdp.json')
                if any(resolved.get(k)!=v for k,v in fingerprint.items()):raise ValueError('Dataset identity differs from sealed training run')
            d=out/'dataset';d.mkdir();render_dataset(frame,profiles,d,fingerprint);sources['dataset']=fingerprint
        if 'training' in kinds:
            d=out/'training';d.mkdir();sources['training']=render_training(cfg,seeds,root,d)
        if 'learning' in kinds:
            d=out/'learning';d.mkdir();sources['learning']=render_learning(cfg,seeds,root,d)
        if 'evaluation' in kinds:
            for seed in seeds:
                daily,trace=sealed_data(cfg,seed,args.stage,root,verified[seed]);d=out/'evaluation'/f'seed{seed}';d.mkdir(parents=True)
                render_evaluation(daily,trace,d)
                p=evaluation_dir(cfg,args.stage,seed,root);sources[f'seed{seed}_evaluation']={f:sha(p/f) for f in (*FILES,'manager_provenance.json')}
        code=[
            'PV_experiments/represent.py',
            'PV_experiments/standalone_sac.py',
            'PV_experiments/core.py',
            'PV_experiments/scientific_checks.py',
            'PV_experiments/representation/common.py',
            'PV_experiments/representation/statistics.py',
            'PV_experiments/representation/motion_diagnostics.py',
            'PV_experiments/representation/training.py',
            'PV_experiments/representation/dataset.py',
            'PV_experiments/representation/trajectories.py',
            'SAC_workspace/src/evaluation/plots.py',
            'SAC_workspace/src/evaluation/time_axis.py',
            'SAC_workspace/src/evaluation/stratified_statistics.py',
        ]
        write_json(out/'representation_manifest.json',dict(schema=1,experiment=cfg['name'],stage=args.stage,seeds=seeds,kinds=list(kinds),sources=sources,policy_observation_mode=cfg['policy_observation_mode'],policy_encoder=cfg.get('policy_encoder'),policy_observation_shape=cfg.get('policy_observation_shape'),representation_code_sha256={f:sha(root/f) for f in code},output_sha256=report_inventory(out),note='No MBPO data, no synthetic rollouts; learning curves always use frozen validation draw zero. Final evaluation plots are per training seed and average paired historical-day/weather draws.'))
    print('Published:',target)
