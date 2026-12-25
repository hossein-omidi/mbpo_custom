# THERMAL6_MODE_V2
"""Train SAC or MBPO on complete correlated-uncertainty NSRDB trajectories.

Nothing is sampled per action: each episode is one sampled historical day and
one independently drawn physically constrained *whole-day* weather realization.
SAC/MBPO actors, critics, neural ensemble, buffers and optimizer unchanged.
Use distinct run directories. A validation realization is frozen (ID 0) for
comparison against deterministic baselines at every periodic checkpoint.

    python -m MBPO_workspace.workflows.08_monte_carlo_train --algorithm sac \
        --uncertainty-spec path/to/assumptions.json --run-dir ... --seed 0
"""
import argparse
import json
from pathlib import Path
from mbpo.env.trajectory_uncertainty import normalized_spec,spec_fingerprint


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm',required=True,choices=('sac','mbpo'))
    parser.add_argument('--uncertainty-spec',required=True)
    parser.add_argument('--run-dir',required=True)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--epochs',type=int,default=None,help='Absolute final epoch (not extra episodes)')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--resume',default=None,help='Trusted checkpoint created by this exact configuration')
    parser.add_argument('--model-epochs',type=int,default=None)
    parser.add_argument('--model-max-train-samples',type=int,default=None)
    parser.add_argument('--pause-after',type=int,default=None)
    parser.add_argument('--sac-variant', choices=('paired', 'temporal', 'both'))
    parser.add_argument('--critic-architecture',choices=('dueling',))
    args=parser.parse_args(argv)
    if args.sac_variant and not args.critic_architecture:
        parser.error('SAC variants require --critic-architecture dueling')
    if args.device == 'cuda' and args.algorithm != 'sac':
        parser.error('CUDA is for standalone SAC only')
    if args.critic_architecture and args.algorithm != 'sac':
        parser.error('Dueling critic is standalone SAC only')
    spec=normalized_spec(json.loads(Path(args.uncertainty_spec).read_text(encoding='utf-8')))
    if not spec['enabled'] and args.algorithm != 'sac':
        parser.error('Uncertainty-augmented training requires enabled=true in assumptions')
    selected_spec=Path(args.uncertainty_spec).resolve()
    default_spec=(Path(__file__).resolve().parents[2] / 'PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json').resolve()
    if not spec['enabled']:
        print('Original historical weather; no added perturbations')
    elif default_spec.is_file() and json.loads(selected_spec.read_text()) == json.loads(default_spec.read_text()):
        print('Uncertainty interpretation: HYPOTHETICAL sensitivity assumption; NOT calibrated NSRDB measurement accuracy')
    else:
        print('Uncertainty interpretation: user-supplied assumptions; calibration status is not inferred by this runner')
    print('Uncertainty specification:', selected_spec)
    print('Parameter SHA256:',spec_fingerprint(spec))
    receipt_path=Path(args.run_dir).resolve()/'stage6_pause_receipt.json'
    receipt=None
    if args.resume is not None and receipt_path.is_file():
        from mbpo.audit_support import sha_file
        receipt=json.loads(receipt_path.read_text())
        if not receipt.get('resumed') and sha_file(Path(args.resume))!=receipt['checkpoint_sha256']:
            raise ValueError('Pause checkpoint changed before recovery')
    if args.algorithm=='sac':
        if args.model_epochs is not None or args.model_max_train_samples is not None:
            parser.error('MBPO-specific model options cannot be used for SAC')
        from SAC_workspace.src.config.config import load_config
        from SAC_workspace.src.training.trainer import SACTrainer
        cfg=load_config(weather_uncertainty=spec)
        if args.critic_architecture:
            from SB3_workspace.policy import validate_critic_architecture
            validate_critic_architecture(args.critic_architecture,
                cfg.algo.get('policy_observation_mode','geometry10'), cfg.algo.get('policy_encoder'))
            cfg.algo['critic_architecture'] = args.critic_architecture
        if args.sac_variant:
            cfg.algo['sac_variant'] = args.sac_variant
        trainer=SACTrainer(cfg,args.run_dir,seed=args.seed,device=args.device,resume=args.resume)
    else:
        from MBPO_workspace.src.config import load_config
        from MBPO_workspace.src.trainer import MBPOTrainer
        overrides={}
        if args.model_epochs is not None:overrides['model_epochs']=args.model_epochs
        if args.model_max_train_samples is not None:overrides['model_max_train_samples']=args.model_max_train_samples
        cfg=load_config(weather_uncertainty=spec,model_overrides=overrides)
        if cfg.sac.algo.get("policy_observation_mode", "geometry10") != "geometry10":
            parser.error("Thermal6-family modes are SAC-only; MBPO requires Geometry10")
        trainer=MBPOTrainer(cfg,args.run_dir,seed=args.seed,device=args.device,resume=args.resume)
    if receipt is not None and not receipt.get('resumed'):
        from mbpo.audit_support import atomic_json
        if trainer.epoch != receipt['epoch']:
            raise ValueError('Restored epoch differs from pause receipt')
        receipt['resumed']=True
        atomic_json(receipt_path,receipt)
    print('Frozen training schedule:', trainer.scenario_protocol.get('training_blocks') or 'IID (blocks disabled)', flush=True)
    trainer.train(epochs=args.epochs,pause_after=args.pause_after)
    if args.pause_after is not None:
        from mbpo.audit_support import atomic_json, sha_file
        run=Path(args.run_dir).resolve()
        meta=json.loads((run/'run_metadata.json').read_text())
        if meta.get('training_status')!='paused' or meta.get('final_epoch')!=args.pause_after:
            raise RuntimeError('Training did not commit the requested pause')
        from mbpo.audit_support import episode_commit
        history=episode_commit(run/'episodes.csv',trainer.epoch,trainer.env_steps,meta['horizon'],updates=trainer.agent.updates)
        atomic_json(run/'stage6_pause_receipt.json',{'epoch':args.pause_after,'checkpoint_sha256':sha_file(run/'latest.pt'),'history':history,'resumed':False})
    elif receipt is not None and receipt.get('resumed'):
        from mbpo.audit_support import atomic_json, sha_file
        run=Path(args.run_dir).resolve()
        meta=json.loads((run/'run_metadata.json').read_text())
        if meta.get('training_status')=='completed':
            meta['stage6_pause_receipt_sha256']=sha_file(receipt_path)
            atomic_json(run/'run_metadata.json',meta)

if __name__=='__main__':main()
