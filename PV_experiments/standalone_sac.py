"""SAC-only management adapter. All rollouts use the existing audited evaluator."""
from __future__ import annotations

import sys
from pathlib import Path

from .core import (experiment_dir, run_path, inspect_training_run, execute,
                   read_json, atomic_json, selected_seeds, parse_seeds, validate_name, uncertainty_path)

METHODS = ('sac', 'astronomical', 'fixed', 'horizontal')
FILES = ('summary.json', 'daily_by_draw.csv', 'trajectories_draw0.csv')


def verify_seed(cfg, seed, root):
    from PV_experiments.compatibility import runtime_identity_matches
    from PV_experiments.scientific_checks import verify_completed_run
    from SAC_workspace.src.training.experiment_protocol import canonical_json_sha256
    if cfg.get('algorithms') != ['sac']:
        raise ValueError('Expected managed standalone SAC experiment')
    from SAC_workspace.src.config.config import POLICY_OBSERVATION_MODE, configured_policy_encoder
    if POLICY_OBSERVATION_MODE != cfg.get('policy_observation_mode'):
        raise ValueError('Set PV_POLICY_OBSERVATION_MODE to the frozen experiment mode before reporting')
    if configured_policy_encoder(POLICY_OBSERVATION_MODE) != cfg.get('policy_encoder'):
        raise ValueError('Set PV_POLICY_ENCODER to the frozen experiment encoder before reporting')
    runtime_identity_matches(cfg['training_runtime'],root,'training')
    state, meta = inspect_training_run(cfg, 'sac', seed, root)
    if state != 'completed':
        raise ValueError(f'Seed {seed} is not a completed SAC run: {state}')
    run = run_path(cfg, 'sac', seed, root)
    verify_completed_run(run, meta)
    split = read_json(run/'scenario_split.json')
    body = dict(split); digest = body.pop('protocol_sha256')
    if canonical_json_sha256(body) != digest or digest != meta['scenario_protocol_sha256']:
        raise ValueError('Frozen partition identity mismatch')
    partitions = [set(split[k+'_ids']) for k in ('train','validation','test')]
    if cfg.get('year_heldout_year') is not None and (split.get('split_strategy') != 'year_heldout' or int(split.get('heldout_year',-1)) != int(cfg['year_heldout_year'])):
        raise ValueError('Frozen experiment and scenario split disagree on held-out year')
    if cfg.get('year_heldout_year') is None and split.get('split_strategy') == 'year_heldout':
        raise ValueError('Year-held-out scenario split requires a frozen held-out year in experiment config')
    if split.get('split_strategy') == 'year_heldout':
        heldout_year = int(split['heldout_year'])
        for ids_key, years_key in (('train_ids','train_source_years'), ('validation_ids','validation_source_years'), ('test_ids','test_source_years')):
            ids, years = split.get(ids_key), split.get(years_key)
            if not isinstance(ids, list) or not isinstance(years, list) or len(years) != len(ids):
                raise ValueError(f'Missing source-year provenance for {ids_key}')
        if any(int(y) == heldout_year for y in split['train_source_years'] + split['validation_source_years']):
            raise ValueError('Held-out source year leaked into training or validation')
        if not split['test_ids'] or any(int(y) != heldout_year for y in split['test_source_years']):
            raise ValueError('Final test partition is not exactly the held-out source year')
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
            audit_block_history(split, seed, csv.DictReader(stream), int(meta['horizon']), expected_epochs=cfg['epochs'], weather_enabled=read_json(uncertainty_path(cfg,root))['enabled'])
    return run, meta, split


def identity(cfg, seed, stage, draws, root, meta):
    from mbpo.audit_support import sha_file
    from PV_experiments.compatibility import selected_runtime_identity
    return dict(schema=1, mode=stage, algorithms=['sac'], experiment=cfg['name'], seed=seed,
                draws_per_day=draws, final_epoch=meta['final_epoch'],
                policy_observation_mode=cfg['policy_observation_mode'],
                policy_encoder=cfg.get('policy_encoder'),
                policy_observation_shape=cfg.get('policy_observation_shape'),
                checkpoint_sha256=meta['final_checkpoint_sha256'],
                training_identity_sha256=meta['training_identity_sha256'],
                protocol_sha256=meta['scenario_protocol_sha256'],
                uncertainty_sha256=cfg['uncertainty_sha256'],
                evaluation_runtime=selected_runtime_identity(cfg['training_runtime'],root,'evaluation'),
                evaluator_sha256=sha_file(root/'thermal6_mode_v2/evaluate_sac.py'),
                rollout_sha256=sha_file(root/'PV_experiments/single_day.py'),
                adapter_sha256=sha_file(root/'PV_experiments/standalone_sac.py'),
                **({"historical_statistics_sha256":sha_file(root/'PV_experiments/representation/historical.py')} if draws==1 else {}))


def evaluation_dir(cfg, stage, seed, root):
    return experiment_dir(cfg, root)/'evaluations'/stage/f'seed{seed}'



def _validate_periodic_consistency(run_dir, meta, split, daily, stage, days):
    if stage not in ("smoke", "validation") or run_dir is None:
        return
    import csv
    import numpy as np
    import pandas as pd
    from mbpo.audit_support import digest, sha_file
    from mbpo.audit_release import check_snapshot
    run_dir = Path(run_dir)
    directory = run_dir / "periodic_evaluation"
    required = ("evaluation_days.csv", "evaluations.csv", "evaluation_references.csv")
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        raise ValueError("Periodic validation artifacts are missing: " + ", ".join(missing))
    periodic = pd.read_csv(directory / "evaluation_days.csv", dtype={"scenario_id": str})
    aggregate = pd.read_csv(directory / "evaluations.csv")
    references = pd.read_csv(directory / "evaluation_references.csv", dtype={"scenario_id": str})
    def raw_rows(filename):
        with (directory / filename).open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))
    all_day_rows = raw_rows("evaluation_days.csv")
    all_aggregate_rows = raw_rows("evaluations.csv")
    final_epoch = int(meta["final_epoch"])
    final_day_rows = [row for row in all_day_rows if int(row["epoch"]) == final_epoch]
    final_aggregate_rows = [row for row in all_aggregate_rows if int(row["epoch"]) == final_epoch]
    final = periodic[periodic.epoch.astype(int) == final_epoch]
    if (len(final) != len(meta["validation_scenario_ids"]) or
            set(final.scenario_id.astype(str)) != set(meta["validation_scenario_ids"]) or
            final.scenario_id.duplicated().any()):
        raise ValueError("Final periodic evaluation does not cover the frozen validation days")
    if (not (final.env_steps.astype(int) == int(meta["final_env_steps"])).all() or
            not (final.seed.astype(int) == int(meta["seed"])).all() or
            set(final.algorithm.astype(str)) != {"sac"}):
        raise ValueError("Final periodic validation identity differs from the completed SAC run")
    final = final.set_index("scenario_id", verify_integrity=True)
    references = references.set_index("scenario_id", verify_integrity=True)
    if set(references.index.astype(str)) != set(meta["validation_scenario_ids"]):
        raise ValueError("Periodic baseline references do not cover the frozen validation days")
    indexed = daily.set_index(["scenario_id", "draw", "method"], verify_integrity=True)
    for sid in days:
        mc = indexed.loc[(sid, 0, "sac")]
        pe = final.loc[sid]
        for mc_key, pe_key in (("gross_kwh", "gross_energy_kwh"),
                               ("movement_kwh", "movement_cost_kwh"),
                               ("net_kwh", "net_energy_kwh")):
            if not np.isclose(float(mc[mc_key]), float(pe[pe_key]), rtol=1e-8, atol=1e-10):
                raise ValueError(f"{sid}: final periodic SAC and MC draw-zero {mc_key} differ")
        ref = references.loc[sid]
        for method, prefix in (("fixed", "fixed"), ("astronomical", "dual_axis")):
            mc_base = indexed.loc[(sid, 0, method)]
            for mc_key, ref_key in (("gross_kwh", f"{prefix}_gross_energy_kwh"),
                                    ("movement_kwh", f"{prefix}_movement_cost_kwh"),
                                    ("net_kwh", f"{prefix}_net_energy_kwh")):
                if not np.isclose(float(mc_base[mc_key]), float(ref[ref_key]),
                                  rtol=1e-8, atol=1e-10):
                    raise ValueError(f"{sid}: periodic {method} reference and MC draw-zero {mc_key} differ")
    if len(final_aggregate_rows) != 1:
        raise ValueError("Final periodic aggregate row is missing or duplicated")
    marker_path = directory / f"complete_{final_epoch:05d}.json"
    snapshot_path = run_dir / "policy_snapshots" / (
        f"sac_seed{int(meta['seed'])}_epoch{final_epoch:05d}.pt")
    if not marker_path.is_file() or not snapshot_path.is_file():
        raise ValueError("Final periodic completion marker or policy snapshot is missing")
    expected_marker = dict(
        epoch=final_epoch,
        env_steps=int(meta["final_env_steps"]),
        days=digest(final_day_rows),
        aggregate=digest(final_aggregate_rows),
        snapshot_sha256=sha_file(snapshot_path),
    )
    if read_json(marker_path) != expected_marker:
        raise ValueError("Final periodic completion marker does not authenticate the raw rows/snapshot")
    check_snapshot(
        snapshot_path, "sac", int(meta["seed"]), final_epoch,
        int(meta["final_env_steps"]), int(final_aggregate_rows[0]["updates"]),
        meta["config_sha256"], meta["scenario_protocol_sha256"],
        meta["resolved_mdp_sha256"])
    if stage == "validation":
        final_aggregate = aggregate[aggregate.epoch.astype(int) == final_epoch]
        if len(final_aggregate) != 1:
            raise ValueError("Final periodic aggregate row is missing or duplicated")
        periodic_mean = float(final.net_energy_kwh.mean())
        mc_sac = daily[(daily.method == "sac") & (daily.draw.astype(int) == 0)]
        mc_mean = float(mc_sac.net_kwh.mean())
        if (not np.isclose(periodic_mean, float(final_aggregate.iloc[0].mean_net_energy_kwh),
                           rtol=1e-8, atol=1e-10) or
                not np.isclose(periodic_mean, mc_mean, rtol=1e-8, atol=1e-10)):
            raise ValueError("Final periodic aggregate and MC draw-zero aggregate differ")


def _validate_nested_statistics(paired, summary):
    """Cross-check the uncertainty measures used in the report against raw pairs."""
    import numpy as np
    series = {m: paired[m] for m in METHODS}
    series.update({'sac_minus_'+m: paired.sac-paired[m] for m in METHODS[1:]})
    for name, values in series.items():
        block = 'methods' if name in METHODS else 'paired_net_energy_differences'
        saved = summary[block][name]
        x = values.unstack('draw')
        k, m = x.shape
        if m < 2 or not np.isfinite(x.to_numpy()).all():
            raise ValueError('Need complete paired draws for SD')
        u = x.mean(axis=1)
        v = x.var(axis=1, ddof=1)
        within = float(v.mean())
        between = float(u.var(ddof=0))
        expected = dict(n_historical_days=k, draws_per_day=m,
                        mean_net_kwh=float(u.mean()),
                        within_day_unbiased_variance_kwh2=within,
                        between_day_variance_kwh2=between,
                        between_day_untruncated_correction_kwh2=between-(1-1/k)*within/m,
                        within_day_uncertainty_variance_kwh2=within*(m-1)/m,
                        total_descriptive_sd_kwh=float(values.std(ddof=0)),
                        mc_se_mean_fixed_days_kwh=np.sqrt(within/(k*m)))
        for key, value in expected.items():
            if not np.isclose(saved[key], value, rtol=1e-8, atol=1e-12):
                raise ValueError(f'Nested statistic mismatch for {name} / {key}')
        for sid in x.index:
            day = saved['each_day'][sid]
            if not np.allclose([day['mean'], day['sd_descriptive'], day['mc_se_mean']],
                               [u[sid], np.sqrt(v[sid]), np.sqrt(v[sid]/m)],
                               rtol=1e-8, atol=1e-10):
                raise ValueError(f'Daily statistics mismatch for {name} / {sid}')


def validate_tables(out, meta, split, stage, draws, run_dir=None):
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
    if run_dir is not None:
        algo = read_json(Path(run_dir)/'config.json')['algo']
        if summary.get('critic_architecture') != algo.get('critic_architecture'):
            raise ValueError('Evaluation critic architecture differs from training')
        if summary.get('sac_variant') != algo.get('sac_variant'):
            raise ValueError('Evaluation SAC variant differs from training')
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
    if (daily.weather_sha256.isna().any() or
            not daily.weather_sha256.str.fullmatch('[0-9a-f]{64}').all() or
            not np.isfinite(daily[['initial_tilt_deg','initial_azimuth_deg']].to_numpy(float)).all()):
        raise ValueError('Invalid paired weather fingerprint or initial pose')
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
    if draws == 1:
        from .representation.historical import historical_summary
        series = {m: paired[m] for m in METHODS}
        series.update({"sac_minus_"+m: paired.sac-paired[m] for m in METHODS[1:]})
        for name, values in series.items():
            expected = historical_summary(values.droplevel("draw").to_dict())
            saved = summary["methods" if name in METHODS else "paired_net_energy_differences"][name]
            for key, value in expected.items():
                if key == "each_day":
                    if set(saved[key]) != set(value): raise ValueError("Historical day coverage mismatch")
                    for sid, day in value.items():
                        if not np.isclose(saved[key][sid]["mean"], day["mean"], atol=1e-10) or saved[key][sid]["sd_descriptive"] is not None or saved[key][sid]["mc_se_mean"] is not None: raise ValueError("Historical daily statistic mismatch")
                elif value is None:
                    if saved[key] is not None: raise ValueError("Undefined historical statistic")
                elif not np.isclose(saved[key],value,rtol=1e-8,atol=1e-12): raise ValueError("Historical statistic mismatch")
    else:
        _validate_nested_statistics(paired, summary)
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
    _validate_periodic_consistency(run_dir, meta, split, daily, stage, days)
    return daily, trace


def sealed_data(cfg, seed, stage, root, verified, *, draws=None):
    from mbpo.audit_release import require_evaluation_seal
    run, meta, split = verified
    out = evaluation_dir(cfg, stage, seed, root)
    seal = read_json(out/'manager_provenance.json')
    count = int(seal['identity']['draws_per_day'])
    enabled = read_json(uncertainty_path(cfg,root))["enabled"]
    if (enabled and count < 2) or (not enabled and count != 1) or (draws is not None and count != draws):
        raise ValueError('Requested Monte Carlo budget differs from sealed output')
    expected = identity(cfg,seed,stage,count,root,meta)
    saved_identity = seal.get('identity',{})
    if saved_identity.get('adapter_sha256') != expected.get('adapter_sha256'):
        from PV_experiments.compatibility import legacy_file_sha
        legacy_adapter = legacy_file_sha(root,'PV_experiments/standalone_sac.py')
        if legacy_adapter is None or saved_identity.get('adapter_sha256') != legacy_adapter:
            raise ValueError('Evaluation adapter provenance is neither current nor the backed-up pre-patch version')
        expected['adapter_sha256'] = legacy_adapter
    require_evaluation_seal(out,expected)
    return validate_tables(out,meta,split,stage,count,run_dir=run)


def require_full_validation(cfg, seed, root, verified):
    """Require the complete sealed validation grid before exposing held-out test."""
    daily, trace = sealed_data(cfg, seed, "validation", root, verified)
    expected_ids = set(map(str, verified[2]["validation_ids"]))
    actual_ids = set(daily["scenario_id"].astype(str))
    if actual_ids != expected_ids:
        raise ValueError(
            "Held-out test is blocked: sealed validation does not cover the "
            "frozen validation partition."
        )
    draws = sorted(int(value) for value in daily["draw"].unique())
    enabled = read_json(uncertainty_path(cfg,root))["enabled"]
    if (enabled and len(draws)<2) or (not enabled and draws != [0]) or draws != list(range(len(draws))):
        raise ValueError(
            "Held-out test is blocked: validation requires a complete grid "
            "with the rollout count required by the frozen weather specification."
        )
    return daily, trace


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
    enabled = read_json(uncertainty_path(cfg,root))["enabled"]
    draws = int(args.draws if args.draws is not None else ((3 if args.mode=='smoke' else 100) if enabled else 1))
    if (enabled and draws<2) or (not enabled and draws!=1): raise ValueError("Historical protocol requires one rollout; stochastic protocol requires >=2 draws")
    for seed in seeds:
        verified = verify_seed(cfg,seed,root); run,meta,split = verified
        if args.mode=='test' and not args.dry_run:
            # A full frozen validation evaluation is mandatory before opening test.
            require_full_validation(cfg,seed,root,verified)
        out = evaluation_dir(cfg,args.mode,seed,root)
        expected = identity(cfg,seed,args.mode,draws,root,meta)
        if out.exists() and not args.dry_run:
            sealed_data(cfg,seed,args.mode,root,verified,draws=draws)
            print('SKIP verified evaluation:',out); continue
        cmd = [sys.executable,'-m','thermal6_mode_v2.evaluate_sac','--run',str(run),
               '--out',str(out),'--device',cfg['device'],'--stage',args.mode,'--draws',str(draws),'--trusted-local-checkpoint']
        if args.mode=='test': cmd.append('--confirm-test')
        execute(cfg,'evaluate_sac_'+args.mode,cmd,root=root,seed=seed,dry_run=args.dry_run)
        if not args.dry_run:
            validate_tables(out,meta,split,args.mode,draws,run_dir=run)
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
    plot_results(paths,out,methods=tuple(mapping.values()),power_label='Interval-mean power (W)',sample_label='historical rollout' if daily.draw.nunique()==1 else 'weather draw')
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
    from .representation.common import new_output,collection_session,sha,write_json
    from .representation.training import render_training,render_learning
    from .representation.standalone_statistics import render_multiseed_evaluation
    from .scientific_checks import report_inventory
    from .representation.trajectories import collect_standalone,render_standalone_rich
    validate_name(args.tag)
    validate_name(args.trajectory_tag)
    verified={seed:verify_seed(cfg,seed,root) for seed in seeds}
    if args.stage=="test":
        if not args.confirm_test:
            raise ValueError("Use --confirm-test for held-out reporting")
        for seed in seeds:
            require_full_validation(cfg,seed,root,verified[seed])

    rich=experiment_dir(cfg,root)/"representation_trajectories"/args.stage/f"{args.scope}_{args.trajectory_tag}"
    if args.kind=="collect":
        target=rich
        if args.dry_run:
            print("Standalone Weather-GRU trajectory collection:",target)
            return
        with collection_session(target) as out:
            collect_standalone(cfg,seeds,args.stage,args.scope,root,out)
            atomic_json(out/"representation_manifest.json",dict(
                schema=1,algorithm="standalone_sac",seeds=seeds,stage=args.stage,
                scope=args.scope,kind="collect",
                trajectory_manifest_sha256=sha(out/"trajectory_manifest.json")))
        print("Collection ready:",target)
        return

    allowed=("all","dataset","training","learning","evaluation","trajectories")
    if args.kind not in allowed:
        raise ValueError("Unsupported standalone SAC representation kind")
    kinds=("dataset","training","learning","evaluation") if args.kind=="all" else (args.kind,)
    if args.kind=="all" and args.with_trajectories:
        kinds=tuple(kinds)+("trajectories",)
    elif args.with_trajectories:
        raise ValueError("--with-trajectories is only used with --kind all")
    if "trajectories" in kinds and not (rich/"trajectory_manifest.json").is_file():
        raise FileNotFoundError(f"Rich trajectory collection is missing: {rich}. Run --kind collect first.")

    shared={(v[1]["scenario_protocol_sha256"],v[1]["resolved_mdp_sha256"],
             v[1]["shared_sac_config_sha256"]) for v in verified.values()}
    if len(shared)!=1:
        raise ValueError("SAC seeds differ in protocol, physics or configuration")
    target=experiment_dir(cfg,root)/"representation"/args.stage/f"{args.kind}_{args.tag}"
    if args.dry_run:
        print("Standalone SAC representation:",target,"kinds:",kinds)
        if "trajectories" in kinds:
            print("Rich trajectory source:",rich,"scope:",args.scope)
        return

    with new_output(target) as out:
        sources={}
        all_daily,all_trace=[],[]
        if "dataset" in kinds:
            from .representation.dataset import read_dataset,render_dataset
            from .representation.trajectories import load_physics_config
            frame,profiles,fingerprint=read_dataset(
                load_physics_config(cfg,root),verified[seeds[0]][2])
            for run,_,_ in verified.values():
                resolved=read_json(run/"resolved_mdp.json")
                if any(resolved.get(k)!=v for k,v in fingerprint.items()):
                    raise ValueError("Dataset identity differs from sealed training run")
            d=out/"dataset";d.mkdir()
            render_dataset(frame,profiles,d,fingerprint)
            sources["dataset"]=fingerprint
        if "training" in kinds:
            d=out/"training";d.mkdir()
            sources["training"]=render_training(cfg,seeds,root,d)
        if "learning" in kinds:
            d=out/"learning";d.mkdir()
            sources["learning"]=render_learning(cfg,seeds,root,d)
        if "evaluation" in kinds:
            for seed in seeds:
                daily,trace=sealed_data(cfg,seed,args.stage,root,verified[seed])
                d=out/"evaluation"/f"seed{seed}";d.mkdir(parents=True)
                render_evaluation(daily,trace,d)
                all_daily.append(daily);all_trace.append(trace)
                p=evaluation_dir(cfg,args.stage,seed,root)
                sources[f"seed{seed}_evaluation"]={
                    f:sha(p/f) for f in (*FILES,"manager_provenance.json")}
            d=out/"evaluation"/"multi_seed";d.mkdir(parents=True)
            if len(seeds) >= 2:
                sources["multi_seed_evaluation"]=render_multiseed_evaluation(
                    all_daily,all_trace,seeds,args.stage,d)
            else:
                status=dict(
                    status="not_estimable",
                    n_training_seeds=len(seeds),
                    reason="Between-training-seed SD requires at least two independently trained policies.",
                    available_outputs="Per-seed evaluation figures and paired day/draw comparisons remain available.",
                )
                write_json(d/"multi_seed_status.json",status)
                sources["multi_seed_evaluation"]=status
        if "trajectories" in kinds:
            # Revalidate the sealed MC inputs even when the report only renders a cached rich collection.
            expected_rich_sources={}
            for seed in seeds:
                sealed_data(cfg,seed,args.stage,root,verified[seed])
                folder=evaluation_dir(cfg,args.stage,seed,root)
                for filename in (*FILES,"manager_provenance.json"):
                    expected_rich_sources[f"seed{seed}/{filename}"]=sha(folder/filename)
            d=out/"trajectories";d.mkdir(parents=True)
            render_standalone_rich(rich,seeds,args.stage,args.scope,d,
                                   expected_sources=expected_rich_sources)
            sources["rich_trajectory_manifest_sha256"]=sha(rich/"trajectory_manifest.json")

        code=[
            "PV_experiments/represent.py","PV_experiments/standalone_sac.py",
            "PV_experiments/core.py","PV_experiments/compatibility.py","PV_experiments/scientific_checks.py",
            "PV_experiments/representation/common.py",
            "PV_experiments/representation/statistics.py",
            "PV_experiments/representation/motion_diagnostics.py",
            "PV_experiments/representation/training.py",
            "PV_experiments/representation/standalone_statistics.py",
            "PV_experiments/representation/dataset.py",
            "PV_experiments/representation/trajectories.py",
            "SB3_workspace/policy.py",
            "SAC_workspace/src/training/experiment_protocol.py",
            "SAC_workspace/src/evaluation/plots.py",
            "SAC_workspace/src/evaluation/time_axis.py",
            "SAC_workspace/src/evaluation/stratified_statistics.py",
        ]
        write_json(out/"representation_manifest.json",dict(
            schema=2,experiment=cfg["name"],stage=args.stage,seeds=seeds,
            kinds=list(kinds),scope=args.scope if "trajectories" in kinds else None,
            sources=sources,
            policy_observation_mode=cfg["policy_observation_mode"],
            policy_encoder=cfg.get("policy_encoder"),
            policy_observation_shape=cfg.get("policy_observation_shape"),
            representation_code_sha256={f:sha(root/f) for f in code},
            output_sha256=report_inventory(out),
            note=("No observation/state/observability changes. Per-seed MC results are retained; "
                  "multi-seed SD is computed over independently trained policies. "
                  "Within-day weather uncertainty is separate from between-day SD.")))
    print("Published:",target)


