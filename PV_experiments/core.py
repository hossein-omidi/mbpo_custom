"""Frozen experiment settings, automatic discovery and safe execution.

No model algorithms or PV simulation equations are modified. External work is
performed exclusively through the existing project workflows. No backups,
network access, Git commands, or implicit replacement of existing artifacts.
"""
from __future__ import annotations
from mbpo.audit_support import runtime_identity, dataset_identity, exclusive_lock, digest
from mbpo.geometry10 import MODE, STATE_DIM

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA=1
DEFAULT_UNCERTAINTY='PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json'
DEFAULT_ROOT='outputs/paper_experiments'
PROJECT_ROOT=Path(__file__).resolve().parents[1]
IDENTIFIER=re.compile(r'^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$')


DEPENDENCY_MANIFESTS = (
    "environment/pv-experiment.yml",
    "SAC_workspace/requirements-sac.txt",
    "MBPO_workspace/requirements-mbpo.txt",
)


def dependency_manifest_identity(root=PROJECT_ROOT):
    """Hash the exact modern CPU environment and direct dependency manifests."""
    root = Path(root)
    result = {}
    for relative in DEPENDENCY_MANIFESTS:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Required CPU dependency manifest is missing: {path}")
        result[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def resolve_uncertainty_input(name, supplied=None, use_default_hypothetical=False,
                              root=PROJECT_ROOT):
    """Require an explicit uncertainty choice for new experiments.

    Existing immutable experiments reuse their frozen copy when no new choice
    is supplied. The hypothetical default requires an explicit opt-in.
    """
    if supplied and use_default_hypothetical:
        raise ValueError("Choose either --uncertainty-spec or --use-default-hypothetical-uncertainty, not both")
    if supplied:
        return supplied
    if use_default_hypothetical:
        return DEFAULT_UNCERTAINTY
    if config_path(name, root).is_file():
        return None
    raise ValueError(
        "A new experiment requires --uncertainty-spec PATH, or the explicit "
        "--use-default-hypothetical-uncertainty opt-in. The default 5% file is "
        "a hypothetical sensitivity assumption, not calibrated measurement uncertainty."
    )

def require_repo(root: Path=PROJECT_ROOT):
    for relative in ('MBPO_workspace/workflows/08_monte_carlo_train.py',
                     'MBPO_workspace/workflows/09_monte_carlo_evaluate.py',
                     'MBPO_workspace/workflows/05_sample_complexity.py',
                     'MBPO_workspace/workflows/06_model_validation.py',
                     'SAC_workspace/src/training/trainer.py',
                     'MBPO_workspace/src/trainer.py'):
        if not (root/relative).is_file():
            raise RuntimeError(f'Missing required existing workflow: {root/relative}. Install in the PostProcessing repository root.')


def parse_seeds(value: str | None) -> list[int] | None:
    if value is None:return None
    if ':' in value:
        if value.count(':')!=1:raise ValueError('Seed range must be START:END (inclusive)')
        a,b=map(int,value.split(':'))
        if a<0 or b<a or b-a>99:raise ValueError('Use a nonnegative seed range of at most 100 seeds')
        return list(range(a,b+1))
    items=[int(x.strip()) for x in value.split(',')]
    if not items or any(x<0 for x in items) or len(set(items))!=len(items):
        raise ValueError('Seeds must be distinct nonnegative integers')
    return sorted(items)


def validate_name(name):
    if not isinstance(name,str) or not IDENTIFIER.fullmatch(name):
        raise ValueError('Experiment name must have 1–64 characters: letters, digits, underscore, hyphen; first character alphanumeric')
    return name


def utcnow():return datetime.now(timezone.utc).isoformat(timespec='seconds')


def canonical(data):return json.dumps(data,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


def sha256(data):
    if isinstance(data,str):data=data.encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path):return json.loads(path.read_text(encoding='utf-8'))


def atomic_json(path: Path, data: dict):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.pv_experiment_',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            json.dump(data,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
            f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def base_path(name:str, root:Path=PROJECT_ROOT)->Path:
    validate_name(name)
    return root/DEFAULT_ROOT/name


def config_path(name:str,root:Path=PROJECT_ROOT)->Path:
    return base_path(name,root)/'experiment.json'


def load_experiment(name:str,root:Path=PROJECT_ROOT):
    require_repo(root)
    path=config_path(name,root)
    if not path.is_file():raise FileNotFoundError(f'Experiment not initialized: {path}. Run PV_experiments.train first.')
    cfg=read_json(path)
    if cfg.get('schema')!=SCHEMA or cfg.get('name')!=name or cfg.get('observation_mode')!=MODE or cfg.get('state_dim')!=STATE_DIM:
        raise ValueError('Invalid experiment configuration schema or name')
    from SB3_workspace.variants import variant_settings
    if cfg.get('variant_settings') != variant_settings(cfg.get('sac_variant'), cfg.get('critic_architecture')):
        raise ValueError('Frozen SAC variant settings differ')
    algorithms=cfg.get('algorithms',['sac','mbpo'])
    if algorithms not in (['sac'],['sac','mbpo']):raise ValueError('Invalid algorithm registry')
    if algorithms==['sac']:
        from SB3_workspace.env import policy_features
        mode=cfg.get('policy_observation_mode')
        if cfg.get('policy_observation_features')!=list(policy_features(mode)):
            raise ValueError('Invalid frozen SAC policy feature contract')
        from SB3_workspace.features import normalize_encoder, policy_input_bounds
        encoder = normalize_encoder(mode, cfg.get('policy_encoder'))
        if encoder is not None and cfg.get('policy_observation_shape') != list(policy_input_bounds(mode, encoder)[0].shape):
            raise ValueError('Invalid frozen SAC temporal observation shape')
        if encoder is None and 'policy_observation_shape' in cfg:
            raise ValueError('Unexpected temporal observation shape for instantaneous policy')
        from SB3_workspace.policy import validate_critic_architecture
        validate_critic_architecture(cfg.get('critic_architecture'), mode, encoder)
    elif cfg.get('policy_encoder') is not None or 'policy_observation_shape' in cfg or cfg.get('critic_architecture') is not None:
        raise ValueError('Paired experiments cannot use a temporal policy encoder')
    if sorted(cfg.get('seeds',[]))!=cfg.get('seeds') or not cfg['seeds']:
        raise ValueError('Invalid experiment seed plan')
    frozen=base_path(name,root)/'uncertainty_spec.json'
    if not frozen.is_file() or sha256(canonical(read_json(frozen)))!=cfg.get('uncertainty_sha256'):
        raise ValueError('Frozen uncertainty specification changed or was removed. Never silently mix experimental assumptions.')
    if cfg.get('dataset_identity') is not None and cfg['dataset_identity']!=dataset_identity(root):
        raise ValueError('Current data differ from frozen experiment')
    if cfg.get('device') != 'cpu' and not (algorithms == ['sac'] and cfg.get('device') == 'cuda'):
        raise ValueError('Invalid experiment device')
    if cfg.get('dependency_manifest_sha256') != dependency_manifest_identity(root):
        raise ValueError('Modern dependency manifests changed; use a new immutable experiment name')
    return cfg


def initialize_experiment(name:str, *, seeds:list[int] | None=None, epochs:int | None=None,
    uncertainty_file:str | None=None, device:str='cpu',model_epochs:int | None=None,
    model_max_train_samples:int | None=None,root:Path=PROJECT_ROOT,dry_run:bool=False,
    algorithms=None,policy_observation_mode=None,critic_architecture=None,sac_variant=None):
    require_repo(root)
    algorithms=['sac','mbpo'] if algorithms is None else list(algorithms)
    if algorithms not in (['sac'],['sac','mbpo']):raise ValueError('Invalid algorithm selection')
    if device not in (None, 'cpu') and not (device == 'cuda' and algorithms == ['sac']):
        raise ValueError('Only standalone SAC can use CUDA')
    if policy_observation_mode is None:
        if algorithms == ['sac']:
            # Keep the config module as the single source of truth for standalone SAC.
            from SAC_workspace.src.config.config import POLICY_OBSERVATION_MODE
            policy_observation_mode = POLICY_OBSERVATION_MODE
        else:
            # Paired MBPO remains locked to the physical Geometry10 contract.
            policy_observation_mode = 'geometry10'
    if algorithms==['sac','mbpo'] and policy_observation_mode!='geometry10':raise ValueError('Paired MBPO requires Geometry10')
    if algorithms==['sac'] and (model_epochs is not None or model_max_train_samples is not None):raise ValueError('MBPO model overrides are not applicable to standalone SAC')
    encoder = None
    if algorithms == ['sac']:
        from SAC_workspace.src.config.config import configured_policy_encoder
        encoder = configured_policy_encoder(policy_observation_mode)
    from SB3_workspace.policy import validate_critic_architecture
    from SB3_workspace.variants import variant_settings
    settings = variant_settings(sac_variant, critic_architecture)
    validate_critic_architecture(critic_architecture, policy_observation_mode, encoder,
                                 mbpo=algorithms != ['sac'])
    path=config_path(name,root)
    requested=sorted(seeds) if seeds is not None else None
    if path.exists():
        cfg=load_experiment(name,root)
        if cfg.get('algorithms',['sac','mbpo'])!=algorithms or cfg.get('policy_observation_mode','geometry10')!=policy_observation_mode:
            raise ValueError('Frozen algorithm or policy observation mode differs; use the original mode or a new experiment name')
        if cfg.get('sac_variant') != sac_variant:
            raise ValueError('Frozen SAC variant differs. Repeat original flags or use a new experiment.')
        if cfg.get('critic_architecture') != critic_architecture:
            raise ValueError('Frozen critic architecture differs; repeat original flags or use a fresh name')
        if cfg.get('policy_encoder') != encoder:
            raise ValueError('Frozen policy encoder differs; use the original encoder or a new experiment name')
        if cfg.get('training_runtime') is None or cfg.get('dataset_identity') is None:
            raise ValueError('Existing experiment predates source/data provenance; use a new experiment name')
        if cfg.get('training_runtime')!=runtime_identity(root) or cfg.get('dataset_identity')!=dataset_identity(root):
            raise ValueError('Experiment source/dataset changed; use a new experiment name')
        if cfg.get('device') != (device or 'cpu'):
            raise ValueError('Device differs from the frozen experiment')
        for field,value in [('epochs',epochs),('model_epochs',model_epochs),
                            ('model_max_train_samples',model_max_train_samples)]:
            if value is not None and cfg.get(field)!=value:
                raise ValueError(f'Frozen experiment {field}={cfg.get(field)!r}; requested {value!r}. Use a new experiment name.')
        if requested is not None and not set(requested).issubset(cfg['seeds']):
            raise ValueError('Requested seeds must belong to the frozen experiment seed set')
        if uncertainty_file is not None:
            supplied=read_json((root/uncertainty_file).resolve())
            if sha256(canonical(supplied))!=cfg['uncertainty_sha256']:
                raise ValueError('Uncertainty settings differ from frozen experiment. Use a new experiment name.')
        return cfg
    seeds=requested if requested is not None else list(range(5))
    if not seeds or len(set(seeds))!=len(seeds) or any(x<0 for x in seeds):
        raise ValueError('A nonempty set of distinct nonnegative training seeds is required')
    epochs=2000 if epochs is None else int(epochs)
    if epochs<=0:raise ValueError('epochs must be positive')
    for label,val in [('model_epochs',model_epochs),('model_max_train_samples',model_max_train_samples)]:
        if val is not None and val<=0:raise ValueError(f'{label} must be positive')
    if uncertainty_file is None:
        raise ValueError('New experiments require an explicit uncertainty specification')
    inp=uncertainty_file
    p=(root/inp).resolve()
    if not p.is_file():raise FileNotFoundError(f'Missing uncertainty specification: {p}')
    spec=read_json(p)
    if type(spec.get('enabled')) is not bool:raise ValueError('Specify weather perturbations explicitly')
    if not spec['enabled'] and algorithms != ['sac']:raise ValueError('Historical protocol is supported for standalone SAC only')
    # Underlying original training workflow performs the complete mathematical
    # schema check. Freeze the exact JSON data, never silently copy a newer file.
    data={
        'schema':SCHEMA,'name':name,'created_utc':utcnow(),
        'observation_mode':MODE,'state_dim':STATE_DIM,
        'seeds':seeds,'epochs':epochs,'device':device or 'cpu',
        'model_epochs':model_epochs,'model_max_train_samples':model_max_train_samples,
        'uncertainty_sha256':sha256(canonical(spec)),
        'uncertainty_original_input':inp,
        'uncertainty_interpretation': (
            'original historical weather; no added perturbations' if not spec['enabled'] else
            'hypothetical sensitivity assumption; not calibrated to NSRDB measurement accuracy'
            if (root/DEFAULT_UNCERTAINTY).is_file() and spec == read_json(root/DEFAULT_UNCERTAINTY)
            else 'user-supplied uncertainty assumptions; calibration status is not inferred'),
        'dependency_manifest_sha256':dependency_manifest_identity(root),
        'run_layout':'runs/{algorithm}_seed{seed}',
        'repository_workflows':{'training':'MBPO_workspace.workflows.08_monte_carlo_train',
             'evaluation':'MBPO_workspace.workflows.09_monte_carlo_evaluate',
             'sample_complexity':'MBPO_workspace.workflows.05_sample_complexity',
             'model_validation':'MBPO_workspace.workflows.06_model_validation'},
    }
    if algorithms==['sac']:
        from SB3_workspace.env import policy_features
        if critic_architecture is not None:
            data['critic_architecture'] = critic_architecture
        if sac_variant:
            data.update(sac_variant=sac_variant, variant_settings=settings)
        data.update(algorithms=algorithms,policy_observation_mode=policy_observation_mode,
                    policy_observation_features=list(policy_features(policy_observation_mode)))
        if encoder is not None:
            from SB3_workspace.features import policy_input_bounds
            data.update(policy_encoder=encoder, policy_observation_shape=list(policy_input_bounds(policy_observation_mode, encoder)[0].shape))
        data['repository_workflows']={'training':'MBPO_workspace.workflows.08_monte_carlo_train',
            'evaluation':'thermal6_mode_v2.evaluate_sac','representation':'PV_experiments.represent'}
    dest=base_path(name,root)
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f'Experiment destination is nonempty and has no immutable experiment.json: {dest}')
    if not dry_run:
        data['training_runtime']=runtime_identity(root)
        data['dataset_identity']=dataset_identity(root)
        dest.mkdir(parents=True,exist_ok=True)
        specpath=dest/'uncertainty_spec.json'
        if specpath.exists():raise FileExistsError(f'Unowned experiment settings file exists: {specpath}')
        atomic_json(specpath,spec)
        atomic_json(path,data)
    return data


def convergence_path(cfg, root=PROJECT_ROOT):
    # CUDA has a different torch runtime. Keep the CPU certificate intact.
    if cfg.get('device') == 'cuda':
        return base_path(cfg['name'], root) / 'multirate_convergence.json'
    return root / 'multirate_convergence.json'


def experiment_dir(cfg,root=PROJECT_ROOT):return base_path(cfg['name'],root)


def uncertainty_path(cfg,root=PROJECT_ROOT):return experiment_dir(cfg,root)/'uncertainty_spec.json'


def run_path(cfg,algorithm,seed,root=PROJECT_ROOT):
    if algorithm not in ('sac','mbpo'):raise ValueError('Unknown algorithm')
    if seed not in cfg['seeds']:raise ValueError('Unknown seed for frozen experiment')
    return experiment_dir(cfg,root)/'runs'/f'{algorithm}_seed{seed}'


def selected_seeds(cfg,seeds):
    if seeds is None:return list(cfg['seeds'])
    if not seeds or not set(seeds).issubset(cfg['seeds']):raise ValueError('Selected seeds are not a nonempty subset of experiment seed plan')
    return sorted(seeds)


def inspect_training_run(cfg,algorithm,seed,root=PROJECT_ROOT):
    d=run_path(cfg,algorithm,seed,root)
    if not d.exists():return 'missing',None
    p=d/'run_metadata.json'
    if not p.is_file():return 'incomplete',None
    meta=read_json(p)
    if meta.get('seed')!=seed or meta.get('algorithm')!=algorithm or meta.get('run_schema')!=3:
        raise ValueError(f'Run metadata identity mismatch: {p}')
    from mbpo.geometry10 import ACTION_SEMANTICS
    if cfg.get('training_runtime') is not None and meta.get('action_semantics') != ACTION_SEMANTICS:
        raise ValueError(f'Run uses an incompatible action contract: {d}. Use a fresh experiment name.')
    if meta.get('observation_mode')!=MODE or meta.get('state_dim')!=STATE_DIM:
        raise ValueError(f'Run uses an incompatible observation contract: {d}. Use a fresh experiment name.')
    if cfg.get('algorithms')==['sac']:
        mode=cfg['policy_observation_mode']; features=cfg['policy_observation_features']
        if algorithm!='sac' or meta.get('policy_observation_mode','geometry10')!=mode or meta.get('policy_state_dim',STATE_DIM)!=len(features) or meta.get('policy_observation_features',features if mode=='geometry10' else None)!=features:
            raise ValueError('Run policy observation contract differs from frozen experiment')
        saved=read_json(d/'config.json')
        if saved['algo'].get('sac_variant') != cfg.get('sac_variant'):
            raise ValueError('Saved SAC variant differs from frozen experiment')
        if saved['algo'].get('critic_architecture') != cfg.get('critic_architecture'):
            raise ValueError('Saved SAC critic architecture differs from frozen experiment')
        if saved['algo'].get('policy_observation_mode','geometry10')!=mode:
            raise ValueError('Saved SAC configuration differs from frozen policy mode')
        if (meta.get('policy_encoder') != cfg.get('policy_encoder') or
                saved['algo'].get('policy_encoder') != cfg.get('policy_encoder') or
                meta.get('policy_observation_shape') != cfg.get('policy_observation_shape')):
            raise ValueError('Run encoder contract differs from frozen experiment')
    identity_path=d/'training_identity.json'
    if cfg.get('training_runtime') is not None:
        identity=read_json(identity_path) if identity_path.is_file() else None
        if (identity is None or identity.get('runtime')!=cfg['training_runtime']
                or any(identity.get('physics',{}).get(k)!=v for k,v in cfg['dataset_identity'].items())
                or identity.get('convergence_report_sha256')!=meta.get('convergence_report_sha256')):
            raise ValueError(f'Run source/dataset/convergence identity differs from frozen experiment: {d}')
        if meta.get('convergence_report_sha256') is not None:
            from mbpo.audit_support import sha_file
            if meta.get('convergence_report_sha256') != sha_file(convergence_path(cfg,root)):
                raise ValueError(f'Run was trained under a different multirate convergence certificate: {d}')
        resolved_path=d/'resolved_mdp.json'
        if resolved_path.is_file() and meta.get('clock_contract') != read_json(resolved_path).get('interval_physics'):
            raise ValueError(f'Run clock contract differs from its resolved MDP: {d}')
    if meta.get('training_status')=='completed':
        if cfg.get('training_runtime') is not None:
            from mbpo.audit_support import sha_file
            if meta.get('final_checkpoint_sha256')!=sha_file(d/'latest.pt') or meta.get('training_identity_sha256')!=sha_file(identity_path):
                raise ValueError(f'Completed checkpoint or training identity changed: {d}')
            from mbpo.audit_release import completed_training_files
            if meta.get('training_output_sha256')!=completed_training_files(d,meta):
                raise ValueError(f'Completed training artifacts changed: {d}')
            if meta.get('final_env_steps')!=meta.get('horizon')*cfg['epochs']:
                raise ValueError(f'Completed run interaction budget differs: {d}')
        if meta.get('final_epoch')!=cfg['epochs']:
            raise ValueError(f'Completed run has unexpected training budget: {d}')
        for file in ('latest.pt','scenario_split.json','episodes.csv','config.json'):
            if not (d/file).is_file():raise ValueError(f'Completed run lacks {file}: {d}')
        return 'completed',meta
    return 'incomplete',meta


def verify_pair(cfg,seed,root=PROJECT_ROOT):
    if cfg.get('algorithms',['sac','mbpo'])!=['sac','mbpo']:
        raise ValueError('This report requires paired SAC/MBPO; use the standalone SAC representation workflow')
    sac_status,sac=inspect_training_run(cfg,'sac',seed,root)
    mbpo_status,mbpo=inspect_training_run(cfg,'mbpo',seed,root)
    if sac_status!='completed' or mbpo_status!='completed':
        raise ValueError(f'Seed {seed}: complete SAC and MBPO runs required (SAC={sac_status}; MBPO={mbpo_status})')
    shared=('scenario_protocol_sha256','resolved_mdp_sha256','shared_sac_config_sha256','clock_contract','convergence_report_sha256',
            'validation_scenario_ids','test_scenario_ids','horizon','state_dim','action_dim','observation_mode',
            'power_model','movement_penalty','movement_cost_mode','energy_objective')
    for k in shared:
        if sac.get(k)!=mbpo.get(k):raise ValueError(f'Seed {seed}: SAC and MBPO differ in {k}')
    if sac.get('horizon')!=195 or sac.get('state_dim')!=STATE_DIM or sac.get('observation_mode')!=MODE or sac.get('action_dim')!=2:
        raise ValueError('Training metadata incompatible with inspected 195-step geometry10, 2-action simulator')
    sp=read_json(run_path(cfg,'sac',seed,root)/'scenario_split.json')
    mp=read_json(run_path(cfg,'mbpo',seed,root)/'scenario_split.json')
    if sp!=mp or sp.get('protocol_sha256')!=sac.get('scenario_protocol_sha256'):
        raise ValueError(f'Seed {seed}: frozen scenario partitions are inconsistent')
    partitions=[set(sp.get(k,[])) for k in ('train_ids','validation_ids','test_ids')]
    if any(not group for group in partitions):
        raise ValueError('An empty train/validation/test scenario partition is invalid')
    if any(partitions[i]&partitions[j] for i,j in ((0,1),(0,2),(1,2))):
        raise ValueError('Train/validation/test scenario leakage detected')
    if set(sac.get('validation_scenario_ids',[]))!=partitions[1] or set(sac.get('test_scenario_ids',[]))!=partitions[2]:
        raise ValueError('Saved metadata scenario IDs disagree with frozen scenario protocol')
    if sp.get('training_blocks') is not None:
        import csv
        from SAC_workspace.src.training.experiment_protocol import audit_block_history
        fixed = []
        for algorithm in ('sac','mbpo'):
            with (run_path(cfg,algorithm,seed,root)/'episodes.csv').open(newline='',encoding='utf-8') as stream:
                fixed.append(audit_block_history(sp, seed, csv.DictReader(stream), int(sac['horizon']), expected_epochs=cfg['epochs']))
        if fixed[0] != fixed[1]:
            raise ValueError('Paired fixed weather seeds differ')
    return sp


def job_output(cfg,kind,seed=None,root=PROJECT_ROOT):
    name=kind if seed is None else f'{kind}_seed{seed}'
    return experiment_dir(cfg,root)/'logs'/f'{name}.log'


def execute(cfg,kind,command,*,root=PROJECT_ROOT,seed=None,dry_run=False):
    """Invoke a verified existing CLI, streaming output and recording a job manifest."""
    if not all(isinstance(x,str) and x for x in command):raise TypeError('Invalid argument vector')
    if command[0]!=sys.executable or command[1:2]!=['-m']:
        raise ValueError('Only local, module-based existing workflow execution is supported')
    print('COMMAND:', ' '.join(repr(x) if ' ' in x else x for x in command),flush=True)
    if dry_run:return
    directory=experiment_dir(cfg,root)
    log=job_output(cfg,kind,seed,root)
    log.parent.mkdir(parents=True,exist_ok=True)
    key=log.stem
    job_path=directory/'jobs'/f'{key}.json'
    with exclusive_lock(job_path.with_suffix('.lock')) as lock_fd:
        return _execute_locked(cfg,kind,command,root,seed,directory,log,job_path,lock_fd)


def _execute_locked(cfg,kind,command,root,seed,directory,log,job_path,lock_fd):
    status={'schema':SCHEMA,'kind':kind,'seed':seed,'experiment':cfg['name'],
            'command':command,'status':'running','started_utc':utcnow(),
            'log_relative_path':log.relative_to(directory).as_posix()}
    atomic_json(job_path,status)
    proc=None
    try:
        with log.open('a',encoding='utf-8') as f:
            f.write('\n--- managed invocation ---\n'); f.flush()
            child_env=os.environ.copy()
            if kind.startswith('train_') and cfg.get('training_runtime') is not None:
                child_env['PV_AUDIT_EXPECTED_RUNTIME']=digest(cfg['training_runtime'])
                child_env['PV_AUDIT_EXPECTED_DATASET']=canonical(cfg['dataset_identity'])
                from mbpo.audit_support import sha_file
                child_env['PV_AUDIT_EXPECTED_CONVERGENCE']=sha_file(convergence_path(cfg,root))
            proc=subprocess.Popen(command,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                  text=True,bufsize=1,pass_fds=(lock_fd,),env=child_env)
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line,end='',flush=True)
                f.write(line);f.flush()
            rc=proc.wait()
        status.update(status='completed' if rc==0 else 'failed',returncode=rc,finished_utc=utcnow())
        atomic_json(job_path,status)
        if rc:raise RuntimeError(f'{kind} failed (exit code {rc}); see {log}')
    except BaseException:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill();proc.wait()
        if status['status']=='running':
            status.update(status='failed',finished_utc=utcnow())
            atomic_json(job_path,status)
        raise


def command_override(cfg):
    ret=[]
    if cfg.get('model_epochs') is not None:ret+=['--model-epochs',str(cfg['model_epochs'])]
    if cfg.get('model_max_train_samples') is not None:ret+=['--model-max-train-samples',str(cfg['model_max_train_samples'])]
    return ret


def relative_run(cfg,alg,seed,root=PROJECT_ROOT):return str(run_path(cfg,alg,seed,root))


def require_files(paths):
    for p in paths:
        if not Path(p).is_file():raise FileNotFoundError(f'Missing expected artifact: {p}')
