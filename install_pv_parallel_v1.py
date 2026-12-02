#!/usr/bin/env python3
"""Install the bounded Linux CPU orchestration patch; no packages or RL changes.
Reviewed source blobs from SB3-V1-Server, e59013311380fdab06c268805e2b7070e8037864.
Usage: python install_pv_parallel_v1.py --root . --check / --apply / --self-test.
Stop all repository jobs before applying. New experiment names are mandatory.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import os
import stat
import tempfile
from pathlib import Path
from textwrap import dedent, indent

BASE = {
    'PV_experiments/train.py': '5c29f5933c06cf456363c0f631f466367bee6fe7',
    'PV_experiments/core.py': '37a86f296fd9596d4db47a885228d8b9cae9f979',
}

HELPERS = '''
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

'''

# Exact source anchors from the inspected branch. No HEAD constraint.
CORE_EDITS = [
    ('def execute(cfg,kind,command,*,root=PROJECT_ROOT,seed=None,dry_run=False):',
     'def execute(cfg,kind,command,*,root=PROJECT_ROOT,seed=None,dry_run=False,manager_lock_fd=None):'),
    ('return _execute_locked(cfg,kind,command,root,seed,directory,log,job_path,lock_fd)',
     'return _execute_locked(cfg,kind,command,root,seed,directory,log,job_path,lock_fd,manager_lock_fd=manager_lock_fd)'),
    ('def _execute_locked(cfg,kind,command,root,seed,directory,log,job_path,lock_fd):',
     'def _execute_locked(cfg,kind,command,root,seed,directory,log,job_path,lock_fd,manager_lock_fd=None):'),
    ('            proc=subprocess.Popen(command,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,\n'
     '                                  text=True,bufsize=1,pass_fds=(lock_fd,),env=child_env)',
     '            # Keep BOTH lock descriptions alive in the native child.\n'
     '            inherited=(lock_fd,) if manager_lock_fd is None else (lock_fd,manager_lock_fd)\n'
     '            proc=subprocess.Popen(command,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,\n'
     '                                  text=True,bufsize=1,pass_fds=inherited,env=child_env)'),
]
TRAIN_EDITS = [
    ('import argparse,sys\n', 'import argparse,sys,os\n'),
    ('\ndef run(args,root=PROJECT_ROOT):\n', '\n'+HELPERS+'\ndef run(args,root=PROJECT_ROOT):\n'),
    ("    with exclusive_lock(base_path(args.name,root).parent/('.'+args.name+'.training.lock')):\n        return _run_locked(args,root)",
     "    with exclusive_lock(base_path(args.name,root).parent/('.'+args.name+'.training.lock')) as manager_lock_fd:\n        return _run_locked(args,root,manager_lock_fd=manager_lock_fd)"),
    ('def _run_locked(args,root=PROJECT_ROOT):\n    cfg,seeds=train_plan(args,root,dry_run=args.dry_run)',
     'def _run_locked(args,root=PROJECT_ROOT,manager_lock_fd=None):\n'
     '    requested_jobs,threads,ram,reserve=_parallel_options()\n'
     '    lock_kw={} if manager_lock_fd is None else {"manager_lock_fd":manager_lock_fd}\n'
     '    cfg,seeds=train_plan(args,root,dry_run=args.dry_run)'),
    ("execute(cfg,'physical_preflight',command,root=root)",
     "execute(cfg,'physical_preflight',command,root=root,**lock_kw)"),
]
LOOP_OLD = '''    for seed in seeds:
        for algorithm in ('sac','mbpo'):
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
            execute(cfg,f'train_{algorithm}',cmd,seed=seed,root=root,dry_run=args.dry_run)
            if not args.dry_run:
                after,meta=inspect_training_run(cfg,algorithm,seed,root)
                if pause_after is not None:
                    if after!='incomplete' or not meta or meta.get('training_status')!='paused' or meta.get('final_epoch')!=pause_after:
                        raise RuntimeError(f'{algorithm} seed {seed}: no committed pause boundary')
                elif after!='completed':raise RuntimeError(f'{algorithm} seed {seed}: workflow returned success without completed run metadata')
'''

# Preserve native command construction and completion checks exactly, just split
# planning from running. All plans are validated before dispatching any job.
prepare, finish = LOOP_OLD.split("            execute(cfg,f'train_{algorithm}',cmd,seed=seed,root=root,dry_run=args.dry_run)\n")
prepare = prepare.split("        for algorithm in ('sac','mbpo'):\n", 1)[1]
prepare = indent(dedent(prepare).replace('    continue\n', '    return None\n'), '        ')
finish = indent(dedent(finish), '        ')
LOOP_NEW = (
    '    def plan_job(algorithm,seed):\n'+prepare+
    '        return algorithm,seed,cmd\n\n'
    '    def run_job(task):\n'
    '        algorithm,seed,cmd=task\n'
    "        execute(cfg,f'train_{algorithm}',cmd,seed=seed,root=root,dry_run=args.dry_run,**lock_kw)\n"+
    finish+
    '\n    pairs=[(algorithm,seed) for seed in seeds for algorithm in (\'sac\',\'mbpo\')]\n'
    '    if requested_jobs > 1 and not args.dry_run:\n'
    '        # Longer MBPO jobs first to reduce the tail of the makespan.\n'
    "        pairs.sort(key=lambda pair: pair[0] != 'mbpo')\n"
    '    tasks=[task for algorithm,seed in pairs if (task:=plan_job(algorithm,seed)) is not None]\n'
    '    jobs=min(requested_jobs,len(tasks))\n'
    '    if requested_jobs > 1 and jobs and not args.dry_run:\n'
    '        _admit_parallel(jobs,threads,ram,reserve)\n'
    '    if jobs > 1 and not args.dry_run:\n'
    '        _dispatch_parallel(tasks,run_job,jobs)\n'
    '    else:\n'
    '        for task in tasks:\n'
    '            run_job(task)\n'
)
TRAIN_EDITS.append((LOOP_OLD, LOOP_NEW))
EDITS = {'PV_experiments/train.py': TRAIN_EDITS, 'PV_experiments/core.py': CORE_EDITS}


def blob_id(data):
    return hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()


def transform(source, edits, reverse=False):
    for old,new in (reversed(edits) if reverse else edits):
        if reverse:
            old,new=new,old
        if source.count(old)!=1:
            raise ValueError(f'Expected one source anchor, found {source.count(old)}: {old[:120]!r}')
        source=source.replace(old,new,1)
    return source


def verify_file(path, relative):
    raw=path.read_bytes()
    source=raw.decode('utf-8')
    if blob_id(raw)==BASE[relative]:
        patched=transform(source,EDITS[relative])
        if transform(patched,EDITS[relative],reverse=True)!=source:
            raise ValueError('Patch reverse check failed')
        status='ready'
    else:
        try:
            original=transform(source,EDITS[relative],reverse=True)
        except ValueError as exc:
            raise ValueError(f'{relative}: unreviewed content ({blob_id(raw)}); expected {BASE[relative]}') from exc
        if blob_id(original.encode())!=BASE[relative]:
            raise ValueError(f'{relative}: unreviewed source; refusing to patch')
        patched=source
        status='already patched'
    compile(patched,str(path),'exec')
    return status,raw,patched.encode()


def atomic_write(path, data, mode):
    fd,tmp=tempfile.mkstemp(prefix='.pv-parallel-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.chmod(tmp,mode)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def install(root, apply):
    root=root.resolve()
    if not (root/'.git').exists():
        raise SystemExit('Specify the repository root, not an experiment directory.')
    files={}
    for rel in BASE:
        path=root/rel
        if path.is_symlink() or not path.is_file():raise SystemExit(f'Expected regular source file: {path}')
        status,old,new=verify_file(path,rel)
        files[path]=(status,old,new,stat.S_IMODE(path.stat().st_mode))
        print(f'{status}: {rel}')
    statuses={v[0] for v in files.values()}
    if len(statuses)!=1:
        raise SystemExit('Mixed patched/original state; inspect before proceeding. No changes written.')
    if not apply or statuses=={'already patched'}:
        print('CHECK PASSED; no source files written.')
        return
    # User must stop all jobs; detect held manager locks as an extra guard.
    import fcntl
    held=[]
    try:
        for lock in (root/'outputs/paper_experiments').glob('.*.training.lock'):
            fd=os.open(lock,os.O_RDWR)
            held.append(fd)
            try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as exc:raise RuntimeError(f'Active manager lock: {lock}; do not patch running experiments') from exc
        backup=Path(tempfile.mkdtemp(prefix='pv-parallel-v1-backup-',dir=root.parent))
        for path,(_,old,_,_) in files.items():
            dst=backup/path.relative_to(root);dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(old)
        written=[]
        try:
            for path,(_,old,new,mode) in files.items():
                if path.read_bytes()!=old:raise RuntimeError(f'Source changed since check: {path}')
                atomic_write(path,new,mode);written.append(path)
            for path in files:verify_file(path,path.relative_to(root).as_posix())
        except BaseException:
            for path in reversed(written):
                _,old,_,mode=files[path];atomic_write(path,old,mode)
            raise
        print(f'APPLIED; original source backup: {backup}')
        print('Use a NEW experiment name; source fingerprints have changed.')
    finally:
        for fd in held:os.close(fd)


def self_test():
    import threading,time
    from concurrent.futures import ThreadPoolExecutor
    namespace={'os':os,'Path':Path}
    exec(compile(HELPERS,'<parallel helpers>','exec'),namespace)
    dispatch=namespace['_dispatch_parallel']
    lock=threading.Lock(); seen=[]; active=0; peak=0
    def worker(task):
        nonlocal active,peak
        with lock:active+=1;peak=max(peak,active);seen.append(task)
        time.sleep(0.025)
        with lock:active-=1
    tasks=[('mbpo',i,[]) for i in range(9)]
    dispatch(tasks,worker,3)
    assert peak==3 and len(seen)==len(tasks) and active==0
    seen.clear(); active=0; peak=0
    barrier=threading.Barrier(2); finished=[]
    def failing(task):
        with lock:seen.append(task)
        barrier.wait(timeout=3)
        if task[1]==0:raise ValueError('injected failure')
        time.sleep(.06)
        finished.append(task)
    try:dispatch(tasks,failing,2)
    except RuntimeError as exc:assert 'injected failure' in str(exc)
    else:raise AssertionError('Expected dispatch failure')
    assert len(seen)==2 and len(finished)==1
    namespace['_resource_limits']=lambda:(31,31.)
    namespace['_admit_parallel'](6,2,3,4)
    for settings in ((16,2,1,1),(10,2,3,4)):
        try:namespace['_admit_parallel'](*settings)
        except RuntimeError:pass
        else:raise AssertionError('Resource admission should reject plan')
    # Validate transformed loop syntax and absence of a stale continue.
    ast.parse('def f():\n'+LOOP_NEW)
    assert 'continue' not in LOOP_NEW
    assert transform(transform(LOOP_OLD,[(LOOP_OLD,LOOP_NEW)]),[(LOOP_OLD,LOOP_NEW)],True)==LOOP_OLD
    # Exercise the actual Linux lock inheritance mechanism used by core.execute.
    import fcntl, subprocess, sys
    with tempfile.TemporaryDirectory() as td:
        lockpath=Path(td)/'manager.lock'
        fd=os.open(lockpath,os.O_CREAT|os.O_RDWR,0o600)
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        child=subprocess.Popen([sys.executable,'-c','import sys; sys.stdin.read()'],
                               stdin=subprocess.PIPE,pass_fds=(fd,))
        os.close(fd)
        probe=os.open(lockpath,os.O_RDWR)
        try:
            try:fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:pass
            else:raise AssertionError('Child did not preserve manager lock')
            child.communicate(timeout=5)
            fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)
        finally:
            if child.poll() is None:child.kill();child.wait()
            os.close(probe)
    print('SELF-TEST PASSED: bounded scheduling, exactly-once dispatch, failure/drain, resource guards, loop syntax, inherited Linux lock.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd())
    modes=p.add_mutually_exclusive_group(required=True)
    modes.add_argument('--check',action='store_true')
    modes.add_argument('--apply',action='store_true')
    modes.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:self_test()
    else:install(a.root,a.apply)

if __name__=='__main__':main()
