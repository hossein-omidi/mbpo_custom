#!/usr/bin/env python3
"""Fail-closed, branch-specific V5 installation. No network or dependency changes."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, tempfile, sys
from transforms import TRANSFORMS

BASE='e0392b65540d6e500bf4dace2239e8913e3c52a3'
HERE=Path(__file__).resolve().parent
RECEIPT='.geometry10_multirate_v5.json'
ACTIVE=('mbpo/','SB3_workspace/','SAC_workspace/src/','MBPO_workspace/src/','MBPO_workspace/workflows/',
        'PV_experiments/','examples/config/pv_tracking/','PostProcessing_MC_patch/tools/')


def git(root,*args):
    p=subprocess.run(['git','-C',str(root),*args],capture_output=True,check=False)
    if p.returncode:raise ValueError(f'Git {args[0]} failed: {p.stderr.decode(errors="replace").strip()}')
    return p.stdout


def sha(data):return hashlib.sha256(data).hexdigest()


def blob(data):return hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()


def safe(root,path):
    p=root/path
    if not p.resolve().is_relative_to(root) or p.is_symlink():raise ValueError(f'Unsafe source path: {path}')
    return p


def atomic(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.multirate-',dir=p.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        if p.exists():os.chmod(tmp,p.stat().st_mode & 0o777)
        else:os.chmod(tmp,0o644)
        os.replace(tmp,p)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def base_inventory(root,base=BASE):
    # Use Git's actual base tree, never copied SHA strings. Source files must
    # match their reviewed committed bytes; extra output files are irrelevant.
    raw=git(root,'ls-tree','-r','-z',base)
    result={}
    for item in raw.split(b'\0'):
        if not item:continue
        meta,path=item.decode().split('\t',1)
        mode,kind,oid=meta.split()
        if kind=='blob' and path.endswith('.py') and path.startswith(ACTIVE):
            if mode not in ('100644','100755'):raise ValueError(f'Unexpected source type: {path}')
            result[path]=oid
    if not set(TRANSFORMS)<=set(result):raise ValueError(f'Base source paths missing: {sorted(set(TRANSFORMS)-set(result))}')
    return result


def make_plan(root,base=BASE,integration_seconds=30):
    if not isinstance(integration_seconds,int) or not 1<=integration_seconds<=300:raise ValueError("Integration resolution must be an integer from 1 to 300 seconds")
    root=root.resolve();inventory=base_inventory(root,base);before={};after={};unchanged={}
    for path,oid in inventory.items():
        p=safe(root,path)
        if not p.is_file():raise ValueError(f'Missing reviewed source: {path}')
        b=p.read_bytes()
        if blob(b)!=oid:raise ValueError(f'Git source fingerprint mismatch: {path}; expected {base[:8]} ({oid})')
        if path in TRANSFORMS:
            try:a=TRANSFORMS[path](b.decode('utf-8')).encode('utf-8')
            except Exception as exc:raise ValueError(f'Source transformation failed for {path}: {exc}') from exc
            if a==b:raise ValueError(f'Empty transformation: {path}')
            before[path]=b;after[path]=a
        else:unchanged[path]=sha(b)
    for f in sorted((HERE/'payload').rglob('*.py')):
        path=f.relative_to(HERE/'payload').as_posix();p=safe(root,path)
        if p.exists():raise ValueError(f'Unowned new file already exists: {path}')
        before[path]=None;after[path]=f.read_bytes()
        if path=='mbpo/env/simulation_clock.py':
            after[path]=after[path].replace(b'INTEGRATION_SECONDS = 30\n',f'INTEGRATION_SECONDS = {integration_seconds}\n'.encode(),1)
    for path,data in after.items():compile(data,path,'exec')
    return before,after,unchanged


def verify(root,receipt):
    if receipt.get('base')!=BASE or receipt.get('version')!='multirate_v5':raise ValueError('Unrecognized patch receipt')
    expected={**receipt['unchanged'],**receipt['after']}
    for path,h in expected.items():
        p=safe(root,path)
        if not p.is_file() or sha(p.read_bytes())!=h:raise ValueError(f'Installed source fingerprint mismatch: {path}')
    print(f'Already installed: V5 receipt and {len(expected)} source fingerprints match.')


def apply(root,before,after,unchanged,integration_seconds=30):
    rp=root/RECEIPT
    if rp.exists():raise ValueError('Installation receipt already exists')
    # Recheck source bytes immediately before touching them; no partial apply
    # when an anchor or base source differs. Roll back only our own changes.
    for path,b in before.items():
        p=safe(root,path)
        if (p.read_bytes() if p.exists() else None)!=b:raise ValueError(f'Source changed during preflight: {path}')
    changed=[]
    try:
        for path,data in after.items():
            atomic(safe(root,path),data);changed.append(path)
        receipt=dict(version='multirate_v5',base=BASE,integration_seconds=integration_seconds,after={p:sha(b) for p,b in after.items()},unchanged=unchanged)
        atomic(rp,(json.dumps(receipt,sort_keys=True,indent=2)+'\n').encode())
        verify(root,receipt)
    except BaseException:
        rp.unlink(missing_ok=True)
        for path in reversed(changed):
            p=safe(root,path);old=before[path]
            if old is None:p.unlink(missing_ok=True)
            else:atomic(p,old)
        raise
    print('APPLIED: V5. Use a fresh experiment name; do not resume endpoint-only checkpoints.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='.')
    p.add_argument('--integration-seconds',type=int,default=None,help='Maximum physics quadrature step; default 30 s. First installation only.')
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--dry-run',action='store_true');g.add_argument('--apply',action='store_true')
    a=p.parse_args();root=Path(a.root).resolve()
    try:
        if Path(git(root,'rev-parse','--show-toplevel').decode().strip()).resolve()!=root:raise ValueError('Run from repository root or specify --root')
        rp=root/RECEIPT
        if rp.exists():
            receipt=json.loads(rp.read_text())
            if a.integration_seconds is not None and receipt.get('integration_seconds')!=a.integration_seconds:
                raise ValueError('Resolution already frozen. Use a fresh checkout of the reviewed base for another resolution.')
            verify(root,receipt);return
        resolution=30 if a.integration_seconds is None else a.integration_seconds
        before,after,unchanged=make_plan(root,integration_seconds=resolution)
        print(f'Numerical integration maximum step: {resolution} seconds; control interval unchanged (300 seconds).')
        print(f'Validated {len(unchanged)+sum(b is not None for b in before.values())} reviewed Git source fingerprints; {len(after)} postimages compile.')
        for path in sorted(after):print(('ADD ' if before[path] is None else 'EDIT ')+path)
        if a.apply:apply(root,before,after,unchanged,resolution)
        else:print('DRY-RUN PASS. No repository files changed.')
    except (ValueError,OSError,SyntaxError,KeyError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr);raise SystemExit(1)

if __name__=='__main__':main()
