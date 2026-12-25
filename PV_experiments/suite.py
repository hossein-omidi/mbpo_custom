"""One managed, read-only-learning scientific suite for standalone SAC."""
import argparse
from pathlib import Path
from .core import PROJECT_ROOT, load_experiment, experiment_dir, validate_name, uncertainty_path
from .representation.common import new_output, collection_session, sha, write_json, Figures
from .standalone_sac import verify_seed, sealed_data, evaluation_dir, FILES, evaluate_managed
from .representation.trajectories import collect_standalone
from .representation.scientific_suite import learning, final_energy, weather_report, optimizer


def run(args, root=PROJECT_ROOT):
    import numpy as np
    from .representation.standalone_statistics import BASELINES, _compare_trace
    from .scientific_checks import report_inventory
    root=Path(root);cfg=load_experiment(args.name,root);validate_name(args.tag)
    if cfg.get('algorithms')!=['sac']:raise ValueError('Suite is standalone SAC only')
    seeds=list(cfg['seeds'])
    from .representation.common import read_json
    enabled=read_json(uncertainty_path(cfg,root))['enabled']
    args.draws=resolve_draws(enabled,args.draws)
    if not seeds or len(set(seeds))!=len(seeds):raise ValueError('Invalid frozen seed plan')
    if enabled and len(seeds)!=3:raise ValueError('MC final suite requires all three frozen training seeds')
    if args.stage=='test' and not args.confirm_test:raise ValueError('Explicit --confirm-test required')
    verified={s:verify_seed(cfg,s,root) for s in seeds}
    shared={(v[1]['scenario_protocol_sha256'],v[1]['resolved_mdp_sha256'],v[1]['shared_sac_config_sha256']) for v in verified.values()}
    if len(shared)!=1:raise ValueError('Seeds differ in physics, protocol or configuration')
    base=experiment_dir(cfg,root);target=base/'representation'/args.stage/f'suite_{args.tag}'
    rich=base/'representation_trajectories'/args.stage/f'full_{args.tag}'
    paths=[target,rich]
    if not enabled:
        paths += [base/"representation"/args.stage/f"all_{args.tag}",base/"standalone_calendar"/args.stage/args.tag]
    for path in paths:
        if path.exists():raise FileExistsError(path)
    if args.dry_run:print('Suite:',target,'Full trajectories:',rich,'Seeds:',seeds);return
    # The existing managed evaluator owns checkpoint verification, test gating and seals.
    from .representation.common import read_json
    for seed in seeds:
        smoke=evaluation_dir(cfg,'smoke',seed,root)/'manager_provenance.json'
        count=int(read_json(smoke)['identity']['draws_per_day']) if smoke.exists() else (2 if enabled else 1)
        evaluate_managed(argparse.Namespace(mode='smoke',draws=count,dry_run=False,confirm_test=False),cfg,[seed],root)
    evaluate_managed(argparse.Namespace(mode='validation',draws=args.draws,dry_run=False,confirm_test=False),cfg,seeds,root)
    if args.stage=='test':evaluate_managed(argparse.Namespace(mode='test',draws=args.draws,dry_run=False,confirm_test=True),cfg,seeds,root)
    daily=[]; traces=[]; sources={}
    for seed in seeds:
        d,t=sealed_data(cfg,seed,args.stage,root,verified[seed],draws=args.draws)
        daily.append(d);traces.append(t);p=evaluation_dir(cfg,args.stage,seed,root)
        for f in (*FILES,'manager_provenance.json'):sources[f'seed{seed}/{f}']=sha(p/f)
    keys=['scenario_id','draw','method'];cols=['weather_sha256','initial_tilt_deg','initial_azimuth_deg']
    ref=daily[0].set_index(keys).sort_index()
    for seed,d,t in zip(seeds,daily,traces):
        b=d.set_index(keys).sort_index()
        if not b.index.equals(ref.index) or not b[cols].equals(ref[cols]):raise ValueError('Cross-seed weather or initial pose mismatch')
        for m in BASELINES:
            fields=['gross_kwh','movement_kwh','net_kwh']
            if not np.allclose(b.xs(m,level='method')[fields],ref.xs(m,level='method')[fields],rtol=0,atol=1e-10):raise ValueError('Cross-seed baseline mismatch')
            _compare_trace(traces[0],t,m,seed)
    if not enabled:
        return historical_reports(args,cfg,seeds,root,target,rich,daily,sources)
    with collection_session(rich) as out:collect_standalone(cfg,seeds,args.stage,'full',root,out)
    from .representation.common import read_json
    manifest=read_json(rich/'trajectory_manifest.json')
    if manifest['sources']!=sources:raise ValueError('Trajectory sources differ from sealed evaluation')
    with new_output(target) as out:
        figs=Figures(out)
        sources['learning']=learning(verified,seeds,out,figs)
        final_energy(daily,seeds,out,figs)
        weather_report(rich,verified,seeds,daily,out,figs)
        sources['optimizer']=optimizer(verified,seeds,cfg,out,figs)
        figs.finish()
        sources['trajectory_manifest']=sha(rich/'trajectory_manifest.json')
        code=['PV_experiments/suite.py','PV_experiments/representation/scientific_suite.py','PV_experiments/representation/statistics.py','PV_experiments/representation/standalone_statistics.py','PV_experiments/representation/trajectories.py','PV_experiments/representation/common.py','PV_experiments/standalone_sac.py']
        write_json(out/'representation_manifest.json',dict(schema=1,experiment=args.name,seeds=seeds,stage=args.stage,draws=args.draws,sources=sources,code_sha256={f:sha(root/f) for f in code},output_sha256=report_inventory(out),note='Fixed historical days; common weather draws; seed SD is descriptive. Weather regimes use response-boundary irradiance. No annual extrapolation.'))
    print('Published:',target)


def resolve_draws(enabled, requested):
    if type(enabled) is not bool:
        raise ValueError('Frozen weather enabled flag must be boolean')
    count = (100 if enabled else 1) if requested is None else requested
    if (enabled and count < 2) or (not enabled and count != 1):
        raise ValueError('Historical weather requires one rollout; stochastic weather requires >=2 draws')
    return count


def historical_reports(args,cfg,seeds,root,target,rich,daily,sources):
    """Compose existing public reports without changing checkpoint/evaluation adapters."""
    from .represent import run as represent
    from .standalone_calendar_report import main as calendar
    from .representation.common import read_json
    from .scientific_checks import report_inventory
    from .representation.historical_suite import stratified_report
    import pandas as pd
    base=experiment_dir(cfg,root)
    conventional=base/'representation'/args.stage/f'all_{args.tag}'
    calendar_dir=base/'standalone_calendar'/args.stage/args.tag
    for path in (conventional,calendar_dir):
        if path.exists():raise FileExistsError(path)
    options=dict(name=args.name,stage=args.stage,seeds=None,tag=args.tag,
                 trajectory_tag=args.tag,scope='full',confirm_test=args.confirm_test,
                 dry_run=False,realization_id=0)
    represent(argparse.Namespace(**options,kind='collect',with_trajectories=False),root)
    if read_json(rich/'trajectory_manifest.json')['sources']!=sources:
        raise ValueError('Trajectory sources differ from sealed evaluation')
    represent(argparse.Namespace(**options,kind='all',with_trajectories=True),root)
    argv=['--name',args.name,'--stage',args.stage,'--tag',args.tag]
    if args.confirm_test:argv.append('--confirm-test')
    calendar(argv,root=root)
    with new_output(target) as out:
        weather=pd.read_csv(conventional/'dataset'/'historical_day_weather.csv')
        stratified_report(daily,seeds,weather,out)
        reports={}
        for name,path in [('conventional',conventional),('calendar',calendar_dir),('trajectories',rich)]:
            reports[name]=dict(path=str(path.relative_to(base)),files=report_inventory(path))
            # Inventory helper excludes top-level representation manifests.
            for filename in ('representation_manifest.json','calendar_report_manifest.json','trajectory_manifest.json'):
                if (path/filename).is_file():reports[name]['files'][filename]=sha(path/filename)
        write_json(out/'representation_manifest.json',dict(schema=2,experiment=args.name,
            stage=args.stage,seeds=seeds,draws=1,protocol='original_historical_weather',
            sources=sources,reports=reports,output_sha256=report_inventory(out),
            code_sha256={str(p.relative_to(root)):sha(p) for p in [root/'PV_experiments/suite.py',root/'PV_experiments/representation/historical_suite.py',root/'PV_experiments/represent.py',root/'PV_experiments/standalone_calendar_report.py']},
            note='Equal historical days; no weather MC inference; no annual extrapolation.'))
    print('Published:',target)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--name',required=True);p.add_argument('--stage',choices=['validation','test'],default='validation');p.add_argument('--draws',type=int,default=None);p.add_argument('--tag',required=True);p.add_argument('--confirm-test',action='store_true');p.add_argument('--dry-run',action='store_true');run(p.parse_args(argv))

if __name__=='__main__':main()
