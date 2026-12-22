# THERMAL6_MODE_V2
"""Train all planned SAC/MBPO seeds with frozen uncertainty settings.

Example: python -m PV_experiments.train --name mc_5pct --seeds 0:4 --epochs 2000
Subsequently: python -m PV_experiments.train --name mc_5pct
"""
from __future__ import annotations
from mbpo.audit_support import exclusive_lock, physical_preflight_identity
from mbpo.env.simulation_clock import CLOCK
from mbpo.geometry10 import MODE, STATE_DIM
import argparse,sys
from pathlib import Path
from .core import (PROJECT_ROOT,base_path,initialize_experiment,load_experiment,
                   parse_seeds,selected_seeds,run_path,inspect_training_run,
                   uncertainty_path,experiment_dir,execute,read_json,
                   command_override,require_files,atomic_json,
                   resolve_uncertainty_input)
from SB3_workspace.policy import require_cpu_runtime, sac_device
from .core import convergence_path, config_path


def train_plan(args,root=PROJECT_ROOT,dry_run=False):
    specified=parse_seeds(args.seeds)
    uncertainty_file=resolve_uncertainty_input(
        args.name, args.uncertainty_spec,
        getattr(args, 'use_default_hypothetical_uncertainty', False), root)
    from SAC_workspace.src.config.config import POLICY_OBSERVATION_MODE
    selection={'algorithms':['sac'],'policy_observation_mode':POLICY_OBSERVATION_MODE} if getattr(args,'algorithm','paired')=='sac' else {}
    cfg=initialize_experiment(args.name,seeds=specified,epochs=args.epochs,
        uncertainty_file=uncertainty_file,device=args.device or 'cpu',
        model_epochs=args.model_epochs,model_max_train_samples=args.model_max_train_samples,
        critic_architecture=getattr(args,'critic_architecture',None),
        sac_variant=getattr(args,'sac_variant',None),
        root=root,dry_run=dry_run,**selection)
    reference=getattr(args,'readiness_reference',None)
    if reference is not None:
        from mbpo.audit_support import runtime_identity,dataset_identity
        if runtime_identity(root)!=reference['training_runtime'] or dataset_identity(root)!=reference['dataset_identity']:
            raise ValueError('Production source/dependencies/data differ from the accepted pilot')
        if cfg['uncertainty_sha256']!=reference['uncertainty_sha256'] or cfg.get('model_epochs')!=reference.get('model_epochs') or cfg.get('model_max_train_samples')!=reference.get('model_max_train_samples'):
            raise ValueError('Production uncertainty/model settings differ from the accepted pilot')
        if not dry_run and (cfg['training_runtime']!=reference['training_runtime'] or cfg['dataset_identity']!=reference['dataset_identity']):
            raise ValueError('Production frozen provenance differs from the accepted pilot')
    selected=selected_seeds(cfg,specified)
    return cfg,selected


def run(args,root=PROJECT_ROOT):
    if getattr(args,'algorithm','paired') == 'sac':
        sac_device(args.device or 'cpu')
    else:
        require_cpu_runtime(args.device or 'cpu')
    from SAC_workspace.src.config.config import POLICY_OBSERVATION_MODE, POLICY_ENCODER
    if getattr(args,'algorithm','paired')!='sac' and (POLICY_OBSERVATION_MODE != 'geometry10' or POLICY_ENCODER != 'mlp'):
        raise ValueError('Thermal6-family modes are SAC-only. Use the native standalone SAC trainer; paired MBPO requires Geometry10.')
    if args.dry_run: return _run_locked(args,root)
    with exclusive_lock(base_path(args.name,root).parent/('.'+args.name+'.training.lock')):
        return _run_locked(args,root)


def _run_locked(args,root=PROJECT_ROOT):
    strict = getattr(args, 'resume_only', False)
    if strict and not config_path(args.name,root).is_file():
        raise FileNotFoundError('Resume-only requires an existing experiment.json')
    cfg,seeds=train_plan(args,root,dry_run=args.dry_run)
    if strict:
        for seed in seeds:
            for algorithm in cfg.get('algorithms',['sac','mbpo']):
                folder = run_path(cfg,algorithm,seed,root)
                if not (folder/'latest.pt').is_file() or not (folder/'run_metadata.json').is_file():
                    raise FileNotFoundError(f'Resume-only requires an existing checkpoint and metadata: {folder}')
    print(f"Experiment: {cfg['name']} | seeds={seeds} | epochs={cfg['epochs']} | "
          f"uncertainty SHA256={cfg['uncertainty_sha256'][:16]}…",flush=True)
    print('Uncertainty interpretation:', cfg['uncertainty_interpretation'], flush=True)
    pause_after=getattr(args,'pause_after',None)
    if pause_after is not None:
        from SAC_workspace.src.config.config import load_config
        reference=load_config(require_data=False)
        if not 0 < pause_after < cfg['epochs'] or pause_after % reference.algo['checkpoint_interval'] or pause_after % reference.protocol['evaluation_interval_episodes']:
            raise ValueError('Pause must be a scheduled checkpoint/evaluation boundary before the frozen final epoch')
    frozen=uncertainty_path(cfg,root)
    if not args.dry_run:
        audit=experiment_dir(cfg,root)/'preflight'/'environment_audit.json'
        verified=False
        report = convergence_path(cfg,root)
        if cfg['device'] == 'cuda' and not report.exists():
            if strict or (experiment_dir(cfg,root)/'runs').exists():
                raise FileNotFoundError('Restore the original CUDA convergence report before resuming')
            execute(cfg,'cuda_convergence',[sys.executable,'-m','geometry10_multirate_v1.verify_convergence',
                    '--uncertainty-spec',str(frozen),'--out',str(report)],root=root)
        identity=physical_preflight_identity(root,cfg['uncertainty_sha256'],report)
        if audit.exists():
            try:
                data=read_json(audit)
                verified=(data.get('status')=='passed' and data.get('fixed_draw_replay') is True and data.get('observation_mode')==MODE and data.get('state_dim')==STATE_DIM and data.get('clock_contract')==CLOCK.contract() and data.get('multirate_active') is True and data.get('multirate_convergence_report_sha256')==identity['multirate_convergence_report_sha256'] and data.get('audit_identity')==identity)
            except (ValueError,TypeError):verified=False
        if args.skip_verification and not verified:
            raise RuntimeError('--skip-verification requires a successful verification file generated for this exact managed experiment')
        if not verified and not args.skip_verification:
            command=[sys.executable,'-m','PostProcessing_MC_patch.tools.verify_mc_environment',
                     '--uncertainty-spec',str(frozen),'--out',str(audit)]
            if cfg['device'] == 'cuda':
                command += ['--convergence-report',str(report)]
            execute(cfg,'physical_preflight',command,root=root)
            data=read_json(audit)
            if data.get('status')!='passed': raise RuntimeError('Physical preflight did not pass')
            if data.get('audit_identity')!=identity: raise RuntimeError('Preflight source/dataset identity changed')
        else:print('Preflight already passed; reusing verified environment audit.',flush=True)
    for seed in seeds:
        for algorithm in cfg.get('algorithms',['sac','mbpo']):
            state,meta=inspect_training_run(cfg,algorithm,seed,root)
            if pause_after is not None and state=='incomplete' and meta and meta.get('training_status')=='paused' and meta.get('final_epoch')==pause_after:
                print(f'SKIP already paused: {algorithm} seed {seed}',flush=True)
                continue
            if state=='completed':
                print(f'SKIP completed: {algorithm} seed {seed}',flush=True)
                continue
            directory=run_path(cfg,algorithm,seed,root)
            cmd=[sys.executable,'-m','MBPO_workspace.workflows.08_monte_carlo_train',
                 '--algorithm',algorithm,'--uncertainty-spec',str(frozen),
                 '--run-dir',str(directory),'--seed',str(seed),'--epochs',str(cfg['epochs']),
                 '--device',cfg['device']]
            if cfg.get('critic_architecture') is not None:
                cmd+=['--critic-architecture',cfg['critic_architecture']]
            if cfg.get('sac_variant'):
                cmd+=['--sac-variant', cfg['sac_variant']]
            if pause_after is not None:cmd+=['--pause-after',str(pause_after)]
            if algorithm=='mbpo':cmd+=command_override(cfg)
            if strict and state != 'incomplete':
                raise RuntimeError('Resume-only refuses fresh training')
            if state=='incomplete':
                if not (args.resume or strict):
                    raise RuntimeError(f'{algorithm} seed {seed} has incomplete files at {directory}. '
                                       'Use --resume with matching latest.pt or inspect the failed run; no files were deleted.')
                required=[directory/name for name in (
                    'latest.pt','run_metadata.json','training_identity.json',
                    'scenario_split.json','config.json','resolved_mdp.json')]
                missing=[str(path) for path in required if not path.is_file()]
                if missing:
                    raise RuntimeError('Cannot safely resume an incomplete run; missing committed provenance/checkpoint files: '+', '.join(missing))
                ck=directory/'latest.pt';require_files([ck]);cmd+=['--resume',str(ck)]
            execute(cfg,f'train_{algorithm}',cmd,seed=seed,root=root,dry_run=args.dry_run)
            if not args.dry_run:
                after,meta=inspect_training_run(cfg,algorithm,seed,root)
                if pause_after is not None:
                    if after!='incomplete' or not meta or meta.get('training_status')!='paused' or meta.get('final_epoch')!=pause_after:
                        raise RuntimeError(f'{algorithm} seed {seed}: no committed pause boundary')
                elif after!='completed':raise RuntimeError(f'{algorithm} seed {seed}: workflow returned success without completed run metadata')
    if pause_after is not None:
        print('Pause plan complete. Resume using the same experiment name and --resume (omit --pause-after).',flush=True)
        return
    print('Training plan complete. Next: python -m PV_experiments.evaluate --name '
          +cfg['name']+' --mode smoke',flush=True)


def build_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name',required=True,help='Immutable experiment ID')
    p.add_argument('--sac-variant', choices=('paired', 'temporal', 'both'))
    p.add_argument('--critic-architecture', choices=('dueling',),
                   help='Opt-in continuous-action dueling critic (standalone solar-relative Weather-GRU SAC).')
    p.add_argument('--algorithm',choices=('paired','sac'),default='paired',help='Use sac for a standalone native SAC experiment; paired preserves the original manager')
    p.add_argument('--seeds',default=None,help='0:4 inclusive, or 0,2,4; default on first run 0:4')
    p.add_argument('--epochs',type=int,default=None,help='Default on first run: 2000; frozen thereafter')
    p.add_argument('--uncertainty-spec',default=None,help='Explicit uncertainty specification for a new experiment')
    p.add_argument('--use-default-hypothetical-uncertainty',action='store_true',
                   help='Explicitly opt into the repository 5%% hypothetical sensitivity specification')
    p.add_argument('--device',choices=('cpu','cuda'),default=None,help='CUDA for standalone SAC only')
    p.add_argument('--model-epochs',type=int,default=None)
    p.add_argument('--model-max-train-samples',type=int,default=None)
    p.add_argument('--resume-only',action='store_true',help='Never initialize missing experiments or runs')
    p.add_argument('--resume',action='store_true',help='Resume incomplete runs from matching latest.pt')
    p.add_argument('--pause-after',type=int,default=None,help='Pause at a scheduled checkpoint before frozen final epoch')
    p.add_argument('--dry-run',action='store_true',help='Show training commands only; do not create files')
    p.add_argument('--skip-verification',action='store_true',help='Only use if the separate physical verifier was already run')
    return p


def main(argv=None):
    args=build_parser().parse_args(argv)
    run(args)

if __name__=='__main__':main()
