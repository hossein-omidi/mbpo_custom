#!/usr/bin/env python3
"""Stage 3: update obsolete numerical and regression fixtures, never production code."""
from __future__ import annotations
import argparse, ast, difflib, hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path
from datetime import datetime, timezone

HERE=Path(__file__).resolve().parent

def replace(src, old, new, label):
    if src.count(new)==1 and (old in new or old not in src):
        return src
    if src.count(old)!=1 or (new in src and new not in old):
        raise ValueError(f'{label}: incompatible or ambiguous test source; no files changed')
    return src.replace(old,new,1)

def function(src, name, old_marker, new, label):
    tree=ast.parse(src)
    nodes=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name]
    if len(nodes)!=1: raise ValueError(f'{label}: expected exactly one {name}')
    node=nodes[0]; lines=src.splitlines(keepends=True)
    old=''.join(lines[node.lineno-1:node.end_lineno]).rstrip('\n')
    new=new.rstrip('\n')
    if old==new:return src
    if old_marker not in old:raise ValueError(f'{label}: incompatible test function {name}')
    return ''.join(lines[:node.lineno-1])+new+'\n'+''.join(lines[node.end_lineno:])

def plan(root):
    # Verify production stage 1/2 contracts without editing them.
    for p, terms in {
        'MBPO_workspace/src/dynamics.py':('POWER_NORM','CLOCK.kwh_per_w','acceptance_max_std'),
        'MBPO_workspace/src/ensemble_tools.py':('def model_acceptance_passes(', 'pv-model-inner-v3|'),
        'MBPO_workspace/src/trainer.py':('model_acceptance_passes',),
        'SB3_workspace/workflow.py':('model_holdout_bootstrap_role',),
        'mbpo/env/simulation_clock.py':('class SimulationClock:',),
    }.items():
        source=(root/p).read_text(encoding='utf-8');compile(source,p,'exec')
        if not all(t in source for t in terms):raise ValueError(f'Stage 1/2 source prerequisite not met: {p}')
    edits=json.loads((HERE/'edits.json').read_text()); result={}
    reviewed=json.loads((HERE/'reviewed_sources.json').read_text())
    for p,operations in edits.items():
        if not p.startswith(('SAC_workspace/tests/','MBPO_workspace/tests/','SB3_workspace/tests/')) or not p.endswith('.py'):
            raise ValueError(f'Unexpected non-test target: {p}')
        original=(root/p).read_text(encoding='utf-8');src=original
        for op in operations:
            if op[0]=='replace':src=replace(src,*op[1:],p)
            elif op[0]=='function':src=function(src,*op[1:],p)
            else:raise ValueError(f'Unknown operation: {op[0]}')
        compile(src,p,'exec')
        if src!=original:
            if any(op[0]=='function' for op in operations):
                # Replacing a complete test body must not discard local custom assertions.
                h=2166136261
                for c in original:h=((h^ord(c))*16777619)&0xffffffff
                if [len(original),h]!=reviewed[p]:
                    raise ValueError(f'{p}: complete-function source differs from reviewed version; inspect local changes first')
            result[p]=(original,src)
    return result

def atomic(path,data):
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.stage3-')
    try:
        with os.fdopen(fd,'wb') as f:f.write(data)
        os.chmod(tmp,path.stat().st_mode & 0o777 if path.exists() else 0o644)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def digest(data):return hashlib.sha256(data).hexdigest()

def apply(root,changes):
    backup=root/HERE.name/'backups'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    backup.mkdir(parents=True,exist_ok=False)
    manifest={}
    for p,(old,new) in changes.items():
        raw=(root/p).read_bytes()
        if raw.decode('utf-8').replace('\r\n','\n').replace('\r','\n')!=old:raise RuntimeError(f'Concurrent modification: {p}')
        target=backup/p;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)
        manifest[p]={'before':digest(raw),'after':digest(new.encode())}
    (backup/'manifest.json').write_text(json.dumps(manifest,indent=2))
    written=[]
    try:
        for p,(old,new) in changes.items():
            if digest((root/p).read_bytes())!=manifest[p]['before']:raise RuntimeError(f'Concurrent modification: {p}')
            atomic(root/p,new.encode());written.append(p)
    except BaseException:
        for p in reversed(written):atomic(root/p,(backup/p).read_bytes())
        raise
    print(f'Stage 3 applied: {len(changes)} test files changed. Backups: {backup}')

def rollback(root):
    backups=sorted((root/HERE.name/'backups').glob('*/manifest.json'))
    if not backups:raise ValueError('No Stage 3 backup available')
    manifest_path=backups[-1];backup=manifest_path.parent;manifest=json.loads(manifest_path.read_text())
    for p,m in manifest.items():
        if digest((root/p).read_bytes())!=m['after'] or digest((backup/p).read_bytes())!=m['before']:
            raise ValueError(f'Rollback refused: {p} changed since patch or backup corrupt')
    for p in manifest:atomic(root/p,(backup/p).read_bytes())
    print(f'Rolled back {len(manifest)} files from {backup}')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',default='.')
    mode=parser.add_mutually_exclusive_group(required=True)
    for flag in ('check','apply','rollback'):mode.add_argument('--'+flag,action='store_true')
    parser.add_argument('--diff',action='store_true');parser.add_argument('--verify',action='store_true');parser.add_argument('--full',action='store_true',help='Run all three workspace test suites, including pending legacy evaluation tests')
    a=parser.parse_args();root=Path(a.root).resolve()
    if a.rollback:rollback(root);return 0
    changes=plan(root);print(f'Source/syntax preflight: PASS; {len(changes)} test files require changes')
    if a.diff:
        for p,(old,new) in changes.items():sys.stdout.writelines(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='a/'+p,tofile='b/'+p))
    if a.check:return 0
    if changes:apply(root,changes)
    if plan(root):raise RuntimeError('Idempotence check failed')
    if a.verify or a.full:
        tests=['SAC_workspace/tests','SB3_workspace/tests','MBPO_workspace/tests'] if a.full else json.loads((HERE/'verify_targets.json').read_text())
        return subprocess.call([sys.executable,'-m','pytest','-q', '-ra',*tests],cwd=root)
    return 0
if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,OSError,RuntimeError,SyntaxError) as exc:raise SystemExit(str(exc))
