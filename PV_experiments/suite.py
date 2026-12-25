"""One managed, read-only-learning scientific suite for experiment/v3 SAC."""
import argparse
from pathlib import Path
from .core import PROJECT_ROOT, load_experiment, experiment_dir, validate_name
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
    if len(seeds)!=3 or len(set(seeds))!=3:raise ValueError('Final suite requires all three frozen training seeds')
    if args.draws<2:raise ValueError('At least two draws required')
    if args.stage=='test' and not args.confirm_test:raise ValueError('Explicit --confirm-test required')
    verified={s:verify_seed(cfg,s,root) for s in seeds}
    shared={(v[1]['scenario_protocol_sha256'],v[1]['resolved_mdp_sha256'],v[1]['shared_sac_config_sha256']) for v in verified.values()}
    if len(shared)!=1:raise ValueError('Seeds differ in physics, protocol or configuration')
    base=experiment_dir(cfg,root);target=base/'representation'/args.stage/f'suite_{args.tag}'
    rich=base/'representation_trajectories'/args.stage/f'full_{args.tag}'
    if target.exists():raise FileExistsError(target)
    if args.dry_run:print('Suite:',target,'Full trajectories:',rich,'Seeds:',seeds);return
    # The existing managed evaluator owns checkpoint verification, test gating and seals.
    from .representation.common import read_json
    for seed in seeds:
        smoke=evaluation_dir(cfg,'smoke',seed,root)/'manager_provenance.json'
        count=int(read_json(smoke)['identity']['draws_per_day']) if smoke.exists() else 2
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


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--name',required=True);p.add_argument('--stage',choices=['validation','test'],default='validation');p.add_argument('--draws',type=int,default=100);p.add_argument('--tag',required=True);p.add_argument('--confirm-test',action='store_true');p.add_argument('--dry-run',action='store_true');run(p.parse_args(argv))

if __name__=='__main__':main()
