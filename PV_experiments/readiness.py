"""CPU pilot audit and explicit production launch using the existing PV_experiments pipeline."""
from __future__ import annotations

import argparse
import csv
import json
import hashlib
import math
from pathlib import Path

from .core import (PROJECT_ROOT, load_experiment, verify_pair, run_path,
                   experiment_dir, uncertainty_path, read_json, parse_seeds)
from mbpo.audit_support import runtime_identity, sha_file, exclusive_lock
from mbpo.env.simulation_clock import CLOCK


def audit_history(rows, algorithm, sac, model, protocol, epochs, horizon, *, seed=None):
    """Strictly audit observed execution; never certify model skill from a mock."""
    if len(rows) != epochs:
        raise ValueError('Incomplete pilot history')
    start = int(sac['start_steps']); repeat = int(sac['updates_per_step'])
    batch = int(sac['batch_size']); capacity = int(sac['replay_size'])
    train_ids = set(protocol['train_ids'])
    if protocol.get('training_blocks') is not None:
        from SAC_workspace.src.training.experiment_protocol import audit_block_history
        if seed is None:
            raise ValueError('Block audit requires the actual training seed')
        audit_block_history(protocol, seed, rows, horizon, expected_epochs=epochs)
    prior_updates = 0
    totals = dict(updates=0, model_fit_attempted=0, model_fit_completed=0,
                  model_skill_pass=0, synthetic_attempted=0, synthetic_accepted=0,
                  synthetic_rejected=0, synthetic_samples_used=0, real_samples_used=0)
    observed = set(); max_alpha = 0.; min_alpha = math.inf; elapsed = 0.
    for i, row in enumerate(rows, 1):
        def number(key):
            value = float(row[key])
            if not math.isfinite(value):
                raise ValueError(f'{algorithm} epoch {i}: nonfinite {key}')
            return value
        def count(key):
            value = number(key)
            if value < 0 or int(value) != value:
                raise ValueError(f'{algorithm} epoch {i}: invalid count {key}')
            return int(value)
        steps = i*horizon
        expected = max(0, steps-start)*repeat
        if count('epoch') != i or count('env_steps') != steps or count('updates') != expected:
            raise ValueError(f'{algorithm} epoch {i}: interaction/optimizer schedule mismatch')
        delta = expected-prior_updates; prior_updates = expected
        if row['scenario_id'] not in train_ids:
            raise ValueError('Nontraining scenario in real collection')
        observed.add(row['scenario_id'])
        gross, cost, net = (number(k) for k in ('gross_energy_kwh','movement_cost_kwh','return_kwh'))
        if gross < 0 or cost < 0 or not math.isclose(net, gross-cost, rel_tol=0, abs_tol=1e-8):
            raise ValueError('Net-energy identity violated')
        alpha = number('alpha')
        if alpha <= 0:
            raise ValueError('Nonpositive SAC entropy coefficient')
        min_alpha = min(min_alpha,alpha); max_alpha = max(max_alpha,alpha)
        seconds = number('episode_seconds')
        if seconds < 0: raise ValueError('Negative episode duration')
        elapsed += seconds
        if delta:
            for k in ('actor_loss','critic_loss','alpha_loss'): number(k)
        if algorithm == 'mbpo':
            n = {k:count(k) for k in totals if k!='updates'}
            if n['model_fit_attempted'] != int(steps>start and steps % int(model['model_train_freq'])==0):
                raise ValueError('MBPO model-fit schedule mismatch')
            if not 0 <= n['model_skill_pass'] <= n['model_fit_completed'] <= n['model_fit_attempted']:
                raise ValueError('Invalid model-fit/acceptance counts')
            if n['synthetic_attempted'] != n['synthetic_accepted']+n['synthetic_rejected']:
                raise ValueError('Invalid synthetic transition accounting')
            if n['synthetic_accepted'] and not n['model_skill_pass']:
                raise ValueError('Synthetic data generated without an accepted model')
            if n['synthetic_samples_used']+n['real_samples_used'] != delta*batch:
                raise ValueError('Incorrect mixed replay sampling budget')
            if count('real_replay_size') != min(steps,capacity):
                raise ValueError('Real replay count differs from interaction budget')
            if n['synthetic_samples_used'] > delta*(batch-max(1,int(batch*float(model['real_ratio'])))):
                raise ValueError('Synthetic sampling exceeds configured ratio')
            if n['model_fit_attempted'] and not n['model_skill_pass'] and count('model_replay_size') != 0:
                raise ValueError('Skipped or rejected model retained synthetic replay')
            if count('model_fits') != totals['model_fit_completed'] + n['model_fit_completed']:
                raise ValueError('Cumulative fitted-ensemble count mismatch')
            if count('synthetic_generated') != n['synthetic_accepted']:
                raise ValueError('Generated synthetic count differs from accepted count')
            if n['synthetic_attempted'] not in (0, int(model['rollout_batch_size'])) or (n['synthetic_attempted'] and not n['model_skill_pass']):
                raise ValueError('Synthetic rollout count or acceptance gate mismatch')
            peak = count('model_peak_sampling_pool_size')
            generated_to_date = totals['synthetic_accepted'] + n['synthetic_accepted']
            if max(peak, count('model_replay_size')) > generated_to_date:
                raise ValueError('Synthetic pool contains more rows than have been generated')
            if n['synthetic_samples_used'] and not generated_to_date:
                raise ValueError('Synthetic samples used before any accepted generation')
            effective_capacity = min(int(model['model_pool_capacity']),
                int(model['model_retain_epochs'])*int(model['rollout_batch_size'])*int(model['rollout_length']))
            if peak > effective_capacity or count('model_replay_size') > effective_capacity:
                raise ValueError('Synthetic replay capacity exceeded')
            if not delta and peak:
                raise ValueError('Synthetic sampling pool recorded without optimizer updates')
            cap = number('model_reuse_cap_per_episode')
            if cap <= 0 or not math.isclose(cap, float(model['model_max_reuse_per_episode']), rel_tol=0, abs_tol=1e-12):
                raise ValueError('Synthetic replay cap differs from frozen configuration')
            if n['synthetic_samples_used'] > math.floor(cap*peak + 1e-9):
                raise ValueError('Synthetic replay aggregate budget exceeded')
            if not math.isclose(number('model_sample_draws_per_pool_item'), n['synthetic_samples_used']/max(peak,1), rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError('Synthetic reuse diagnostic differs from actual sample counts')
            if n['model_skill_pass'] and model['require_model_skill']:
                from MBPO_workspace.src.ensemble_tools import model_acceptance_passes
                metrics = {k:float(v) for k,v in row.items() if k.startswith('model_') and v and k not in ('model_holdout_bootstrap_role',)}
                if not model_acceptance_passes(metrics,int(model['min_holdout_scenarios']),float(model['model_min_acceptance_fraction'])):
                    raise ValueError('Reported model pass fails the independent-day gate')
            for k,v in n.items(): totals[k]+=v
    totals['updates']=prior_updates
    # Report realized utilization, not merely configured real_ratio or model fitting.
    if algorithm == 'mbpo':
        draws = totals['real_samples_used'] + totals['synthetic_samples_used']
        totals['synthetic_draw_fraction'] = totals['synthetic_samples_used']/max(draws, 1)
        totals['accepted_fit_fraction'] = totals['model_skill_pass']/max(totals['model_fit_completed'], 1)
    totals.update(unique_train_days=len(observed), min_alpha=min_alpha, max_alpha=max_alpha, episode_seconds=elapsed)
    return totals


def audit_pilot(name, root=PROJECT_ROOT):
    cfg=load_experiment(name,root)
    if cfg['training_runtime']!=runtime_identity(root):
        raise ValueError('Pilot runtime no longer matches current runtime')
    if len(cfg['seeds'])<2:
        raise ValueError('Pilot requires at least two paired independent seeds')
    if cfg.get('model_epochs') is not None or cfg.get('model_max_train_samples') is not None:
        raise ValueError('Production-readiness pilot must use the unchanged reference ensemble configuration')
    from SB3_workspace.policy import require_cpu_runtime
    require_cpu_runtime('cpu')
    runs=[]; blockers=[]
    for seed in cfg['seeds']:
        split=verify_pair(cfg,seed,root)
        for algorithm in ('sac','mbpo'):
            directory=run_path(cfg,algorithm,seed,root)
            saved=read_json(directory/'config.json')
            sac=saved if algorithm=='sac' else saved['sac']
            model=None if algorithm=='sac' else saved['model']
            meta=read_json(directory/'run_metadata.json')
            with (directory/'episodes.csv').open(newline='',encoding='utf-8') as stream:
                rows=list(csv.DictReader(stream))
            stats=audit_history(rows,algorithm,sac['algo'],model,split,cfg['epochs'],CLOCK.horizon,seed=seed)
            receipt_path=directory/'stage6_pause_receipt.json'
            receipt=read_json(receipt_path) if receipt_path.is_file() else {}
            pause=receipt.get('epoch')
            history=receipt.get('history',{})
            raw=(directory/'episodes.csv').read_bytes()
            size=history.get('size',-1)
            valid_prefix=(isinstance(size,int) and 0<size<=len(raw) and
                          hashlib.sha256(raw[:size]).hexdigest()==history.get('sha256') and
                          raw[:size].endswith(b'\n') and raw[:size].count(b'\n')==pause+1) if isinstance(pause,int) else False
            if (receipt.get('resumed') is not True or not isinstance(pause,int) or
                    not 0<pause<cfg['epochs'] or pause*CLOCK.horizon<=sac['algo']['start_steps'] or
                    not isinstance(receipt.get('checkpoint_sha256'),str) or len(receipt['checkpoint_sha256'])!=64 or
                    not valid_prefix or meta.get('stage6_pause_receipt_sha256')!=sha_file(receipt_path)):
                blockers.append(f'{algorithm} seed {seed}: no recorded native recovery after warm-up')
            if not stats['updates']:
                blockers.append(f'{algorithm} seed {seed}: no optimization updates')
            if algorithm=='mbpo' and (not model['require_model_skill'] or not all(stats[k]>0 for k in ('model_fit_completed','model_skill_pass','synthetic_accepted','synthetic_samples_used'))):
                blockers.append(f'MBPO seed {seed}: accepted ensemble and actual mixed replay not demonstrated')
            runs.append(dict(algorithm=algorithm, seed=seed, **stats,
                             pause_epoch=pause, recovered=receipt.get('resumed') is True,
                             final_checkpoint_sha256=meta['final_checkpoint_sha256']))
        from .evaluate import (evaluation_output, existing_report_is_valid, _provenance,
                               _require_matching_provenance, _verify_model_validation_summary)
        smoke=evaluation_output(cfg,'smoke',seed,root)
        if not (smoke/'mc_summary.json').is_file():
            blockers.append(f'Seed {seed}: physical smoke evaluation missing')
        else:
            draws=int(read_json(smoke/'mc_summary.json')['draws_per_day'])
            if draws<2 or not existing_report_is_valid(cfg,'smoke',seed,draws,smoke,root):
                raise ValueError(f'Seed {seed}: invalid smoke evaluation')
            _require_matching_provenance(smoke,_provenance(cfg,'smoke',seed,root,draws=draws))
        diagnostic=evaluation_output(cfg,'model',seed,root)/'realization0'
        summary=diagnostic/'model_validation_summary.json'
        if not summary.is_file():
            blockers.append(f'Seed {seed}: external model diagnostics missing')
        else:
            identity=_provenance(cfg,'model',seed,root,realization_id=0)
            _require_matching_provenance(diagnostic,identity)
            _verify_model_validation_summary(summary,cfg,seed,0,identity['scenario_protocol_sha256'],root)
            if read_json(summary).get('model_status')!='fitted':
                blockers.append(f'Seed {seed}: final ensemble not fitted')
    return dict(pilot=name, status='blocked' if blockers else 'passed',
                blockers=blockers, runs=runs, uncertainty_sha256=cfg['uncertainty_sha256'],
                training_runtime=cfg['training_runtime'], dataset_identity=cfg['dataset_identity'],
                audit_source_sha256=sha_file(Path(__file__)))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',required=True)
    p.add_argument('--production-name',help='Explicitly launch a new immutable experiment only after pilot passes')
    p.add_argument('--seeds',default='0:4')
    p.add_argument('--epochs',type=int,default=2000)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--dry-run',action='store_true',help='Show the production training plan instead of running it')
    args=p.parse_args(argv)
    if args.production_name==args.pilot: p.error('Production and pilot names must differ')
    # Hold the same manager lock while reading the completed pilot. Release before production starts.
    pilot_dir=experiment_dir({'name':args.pilot})
    with exclusive_lock(pilot_dir.parent/('.'+args.pilot+'.training.lock')):
        report=audit_pilot(args.pilot)
        print(json.dumps(report,indent=2,allow_nan=False),flush=True)
        if report['status']!='passed': return 2
        cfg=load_experiment(args.pilot)
    if args.production_name:
        if len(parse_seeds(args.seeds))<2 or args.epochs<cfg['epochs']:
            p.error('Production requires multiple seeds and at least the pilot episode budget')
        from .train import build_parser, run as train
        cmd=['--name',args.production_name,'--seeds',args.seeds,'--epochs',str(args.epochs),
             '--device','cpu','--uncertainty-spec',str(uncertainty_path(cfg))]
        if args.resume: cmd+=['--resume']
        if args.dry_run: cmd+=['--dry-run']
        planned=build_parser().parse_args(cmd)
        planned.readiness_reference=cfg
        train(planned)
    return 0

if __name__=='__main__': raise SystemExit(main())
