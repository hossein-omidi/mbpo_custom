"""Train all planned SAC/MBPO seeds with frozen uncertainty settings.

Example: python -m PV_experiments.train --name mc_5pct --seeds 0:4 --epochs 2000
Subsequently: python -m PV_experiments.train --name mc_5pct
"""
from __future__ import annotations
from mbpo.audit_support import exclusive_lock, physical_preflight_identity
from mbpo.env.simulation_clock import CLOCK
from mbpo.geometry10 import MODE, STATE_DIM
import argparse,sys,os
from pathlib import Path
from .core import (PROJECT_ROOT,base_path,initialize_experiment,load_experiment,
                   parse_seeds,selected_seeds,run_path,inspect_training_run,
                   uncertainty_path,experiment_dir,execute,read_json,
                   command_override,require_files,atomic_json,
                   resolve_uncertainty_input)
from SB3_workspace.policy import require_cpu_runtime


def train_plan(args,root=PROJECT_ROOT,dry_run=False):
    from SAC_workspace.src.config.config import read_three_day_diagnostic
    diagnostic=read_three_day_diagnostic()
    if diagnostic is not None:
        if not args.name.startswith('three_day_'):
            raise ValueError('Three-day mode is active; use a three_day_* experiment name or disable it')
        if args.model_epochs is not None or args.model_max_train_samples is not None or getattr(args,'readiness_reference',None) is not None:
            raise ValueError('Three-day diagnostic is SAC-only; no MBPO overrides or readiness promotion')
    specified=parse_seeds(args.seeds)
    uncertainty_file=resolve_uncertainty_input(
        args.name, args.uncertainty_spec,
        getattr(args, 'use_default_hypothetical_uncertainty', False), root)
    cfg=initialize_experiment(args.name,seeds=specified,epochs=args.epochs,
        uncertainty_file=uncertainty_file,device=args.device or 'cpu',
        model_epochs=args.model_epochs,model_max_train_samples=args.model_max_train_samples,
        root=root,dry_run=dry_run)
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



# PV_PARALLEL_V1: execution-only controls, never change the scientific settings.
def _parallel_options():
    def positive(name, default):
        value = int(os.environ.get(name, str(default)))
        if value < 1:
            raise ValueError(f'{name} must be a positive integer')
        return value
    jobs = positive('PV_PARALLEL_JOBS', 1)
    if jobs == 1:
        return 1, None, None, None
    if jobs > 64:
        raise ValueError('PV_PARALLEL_JOBS must be <= 64')
    threads = positive('PV_THREADS_PER_JOB', 2)
    ram = positive('PV_JOB_RAM_GIB', 3)
    reserve = positive('PV_RAM_RESERVE_GIB', 4)
    # Set once in the manager before any child or worker thread starts.
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
        os.environ[key] = str(threads)
    os.environ['OMP_DYNAMIC'] = 'FALSE'
    os.environ['MKL_DYNAMIC'] = 'FALSE'
    return jobs, threads, ram, reserve


def _resource_limits():
    # Linux affinity plus the visible cgroup-v2 ancestors (Ubuntu/WSL).
    # This is a conservative admission estimate, not a hard memory limit.
    cpus = float(len(os.sched_getaffinity(0)))
    meminfo = Path('/proc/meminfo').read_text()
    available = int(next(line.split()[1] for line in meminfo.splitlines()
                         if line.startswith('MemAvailable:'))) * 1024
    mount = Path('/sys/fs/cgroup')
    rel = next((line.split(':', 2)[2] for line in
                Path('/proc/self/cgroup').read_text().splitlines()
                if line.startswith('0::')), '/')
    group = mount / rel.lstrip('/')
    if not group.is_dir():
        group = mount
    for directory in (group, *group.parents):
        if directory != mount and mount not in directory.parents:
            break
        cpu_file = directory / 'cpu.max'
        if cpu_file.is_file():
            quota, period = cpu_file.read_text().split()
            if quota != 'max':
                cpus = min(cpus, int(quota) / int(period))
        limit, current = directory / 'memory.max', directory / 'memory.current'
        if limit.is_file() and current.is_file():
            value = limit.read_text().strip()
            if value != 'max':
                available = min(available, max(0, int(value) - int(current.read_text())))
    return cpus, available / (1024 ** 3)


def _admit_parallel(jobs, threads, ram, reserve):
    cpus, available = _resource_limits()
    if jobs * threads > cpus:
        raise RuntimeError(f'Parallel plan needs {jobs * threads} nominal threads; '
                           f'visible CPU budget is {cpus:g}. Reduce jobs or threads.')
    if jobs * ram + reserve > available:
        raise RuntimeError(f'Parallel plan estimates {jobs * ram + reserve} GiB including reserve; '
                           f'only {available:.2f} GiB available. Reduce jobs; '
                           'measure actual peak memory before changing the estimate.')
    print(f'[parallel] {jobs} workers x {threads} threads; '
          f'visible CPU budget={cpus:g}; available RAM={available:.2f} GiB; '
          f'estimated {ram} GiB/job + {reserve} GiB reserve', flush=True)


def _dispatch_parallel(tasks, worker, jobs):
    """Only the manager uses threads; each worker invokes the native subprocess.

    At most jobs tasks are submitted. On failure, stop launching new jobs,
    allow already-running jobs to finish, then propagate a nonzero failure.
    """
    from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
    queue = iter(tasks)
    failures = []
    with ThreadPoolExecutor(max_workers=jobs, thread_name_prefix='pv-job') as pool:
        active = {}
        def submit_one():
            try:
                task = next(queue)
            except StopIteration:
                return False
            active[pool.submit(worker, task)] = task
            return True
        for _ in range(jobs):
            if not submit_one():
                break
        while active:
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                task = active.pop(future)
                try:
                    future.result()
                except Exception as exc:
                    failures.append((task[:2], exc))
                    print(f'[parallel] FAILED {task[:2]}: {exc}; '
                          'no new tasks will start; draining active jobs.', flush=True)
            if not failures:
                while len(active) < jobs and submit_one():
                    pass
    if failures:
        details = '; '.join(f'{label}: {error}' for label, error in failures)
        raise RuntimeError(f'Parallel training failed: {details}. '
                           'Completed runs are retained. Inspect logs; resume only compatible checkpoints.') from failures[0][1]


def run(args,root=PROJECT_ROOT):
    require_cpu_runtime(args.device or 'cpu')
    if args.dry_run: return _run_locked(args,root)
    with exclusive_lock(base_path(args.name,root).parent/('.'+args.name+'.training.lock')) as manager_lock_fd:
        return _run_locked(args,root,manager_lock_fd=manager_lock_fd)


def _run_locked(args,root=PROJECT_ROOT,manager_lock_fd=None):
    requested_jobs,threads,ram,reserve=_parallel_options()
    lock_kw={} if manager_lock_fd is None else {"manager_lock_fd":manager_lock_fd}
    cfg,seeds=train_plan(args,root,dry_run=args.dry_run)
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
        identity=physical_preflight_identity(root,cfg['uncertainty_sha256'],root/'multirate_convergence.json')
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
            execute(cfg,'physical_preflight',command,root=root,**lock_kw)
            data=read_json(audit)
            if data.get('status')!='passed': raise RuntimeError('Physical preflight did not pass')
            if data.get('audit_identity')!=identity: raise RuntimeError('Preflight source/dataset identity changed')
        else:print('Preflight already passed; reusing verified environment audit.',flush=True)
    def plan_job(algorithm,seed):
        state,meta=inspect_training_run(cfg,algorithm,seed,root)
        if pause_after is not None and state=='incomplete' and meta and meta.get('training_status')=='paused' and meta.get('final_epoch')==pause_after:
            print(f'SKIP already paused: {algorithm} seed {seed}',flush=True)
            return None
        if state=='completed':
            print(f'SKIP completed: {algorithm} seed {seed}',flush=True)
            return None
        directory=run_path(cfg,algorithm,seed,root)
        cmd=[sys.executable,'-m','MBPO_workspace.workflows.08_monte_carlo_train',
             '--algorithm',algorithm,'--uncertainty-spec',str(frozen),
             '--run-dir',str(directory),'--seed',str(seed),'--epochs',str(cfg['epochs']),
             '--device',cfg['device']]
        if pause_after is not None:cmd+=['--pause-after',str(pause_after)]
        if algorithm=='mbpo':cmd+=command_override(cfg)
        if state=='incomplete':
            if not args.resume:
                raise RuntimeError(f'{algorithm} seed {seed} has incomplete files at {directory}. '
                                   'Use --resume with matching latest.pt or inspect the failed run; no files were deleted.')
            required=[directory/name for name in (
                'latest.pt','run_metadata.json','training_identity.json',
                'scenario_split.json','config.json','resolved_mdp.json')]
            missing=[str(path) for path in required if not path.is_file()]
            if missing:
                raise RuntimeError('Cannot safely resume an incomplete run; missing committed provenance/checkpoint files: '+', '.join(missing))
            ck=directory/'latest.pt';require_files([ck]);cmd+=['--resume',str(ck)]
        return algorithm,seed,cmd

    def run_job(task):
        algorithm,seed,cmd=task
        execute(cfg,f'train_{algorithm}',cmd,seed=seed,root=root,dry_run=args.dry_run,**lock_kw)
        if not args.dry_run:
            after,meta=inspect_training_run(cfg,algorithm,seed,root)
            if pause_after is not None:
                if after!='incomplete' or not meta or meta.get('training_status')!='paused' or meta.get('final_epoch')!=pause_after:
                    raise RuntimeError(f'{algorithm} seed {seed}: no committed pause boundary')
            elif after!='completed':raise RuntimeError(f'{algorithm} seed {seed}: workflow returned success without completed run metadata')

    from SAC_workspace.src.config.config import read_three_day_diagnostic
    diagnostic=read_three_day_diagnostic()
    algorithms=('sac',) if diagnostic is not None else ('sac','mbpo')
    pairs=[(algorithm,seed) for seed in seeds for algorithm in algorithms]
    if requested_jobs > 1 and not args.dry_run:
        # Longer MBPO jobs first to reduce the tail of the makespan.
        pairs.sort(key=lambda pair: pair[0] != 'mbpo')
    tasks=[task for algorithm,seed in pairs if (task:=plan_job(algorithm,seed)) is not None]
    jobs=min(requested_jobs,len(tasks))
    if requested_jobs > 1 and jobs and not args.dry_run:
        _admit_parallel(jobs,threads,ram,reserve)
    if jobs > 1 and not args.dry_run:
        _dispatch_parallel(tasks,run_job,jobs)
    else:
        for task in tasks:
            run_job(task)
    if pause_after is not None:
        print('Pause plan complete. Resume using the same experiment name and --resume (omit --pause-after).',flush=True)
        return
    if diagnostic is not None:
        print('Three-day SAC training complete. Next: python -m PV_experiments.three_day_eval --name '+cfg['name'],flush=True)
        return
    print('Training plan complete. Next: python -m PV_experiments.evaluate --name '
          +cfg['name']+' --mode smoke',flush=True)


def build_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name',required=True,help='Immutable experiment ID')
    p.add_argument('--seeds',default=None,help='0:4 inclusive, or 0,2,4; default on first run 0:4')
    p.add_argument('--epochs',type=int,default=None,help='Default on first run: 2000; frozen thereafter')
    p.add_argument('--uncertainty-spec',default=None,help='Explicit uncertainty specification for a new experiment')
    p.add_argument('--use-default-hypothetical-uncertainty',action='store_true',
                   help='Explicitly opt into the repository 5%% hypothetical sensitivity specification')
    p.add_argument('--device',choices=('cpu',),default=None,help='CPU-only modern training runtime')
    p.add_argument('--model-epochs',type=int,default=None)
    p.add_argument('--model-max-train-samples',type=int,default=None)
    p.add_argument('--resume',action='store_true',help='Resume incomplete runs from matching latest.pt')
    p.add_argument('--pause-after',type=int,default=None,help='Pause at a scheduled checkpoint before frozen final epoch')
    p.add_argument('--dry-run',action='store_true',help='Show training commands only; do not create files')
    p.add_argument('--skip-verification',action='store_true',help='Only use if the separate physical verifier was already run')
    return p


def main(argv=None):
    args=build_parser().parse_args(argv)
    run(args)

if __name__=='__main__':main()
