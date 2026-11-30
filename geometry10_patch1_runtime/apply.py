#!/usr/bin/env python3
"""Small, source-contract-based Geometry10 runtime/clock repair (no Git SHA required)."""
from __future__ import annotations

import argparse
import ast
import difflib
import os
from pathlib import Path
import shutil
import subprocess
import symtable
import sys
import tempfile
from datetime import datetime, timezone

DYNAMICS = 'MBPO_workspace/src/dynamics.py'
VALIDATION = 'MBPO_workspace/workflows/06_model_validation.py'
TRAJECTORIES = 'PV_experiments/representation/trajectories.py'
OFFLINE = 'PV_experiments/representation/offline.py'
PREFLIGHT = 'PostProcessing_MC_patch/tools/verify_mc_environment.py'
REPORT = 'PV_experiments/report.py'
SCI_CHECKS = 'PV_experiments/scientific_checks.py'
SAC_REQ = 'SAC_workspace/requirements-sac.txt'
MBPO_REQ = 'MBPO_workspace/requirements-mbpo.txt'
TARGETS = (DYNAMICS, PREFLIGHT, VALIDATION, TRAJECTORIES, OFFLINE, REPORT, SCI_CHECKS, SAC_REQ, MBPO_REQ)


def replace(src, old, new, label):
    """One known old or one known new form; refuse ambiguous source."""
    if src.count(new) == 1 and (old in new or src.count(old) == 0):
        return src
    if src.count(old) != 1 or new in src:
        raise ValueError(f'{label}: expected exactly one known source anchor; review local source.')
    return src.replace(old, new, 1)


def ensure_import(src, module, name):
    tree = ast.parse(src)
    matches = [node for node in tree.body if isinstance(node, ast.ImportFrom)
               and node.level == 0 and node.module == module]
    if any(a.name == name and a.asname in (None, name) for node in matches for a in node.names):
        return src
    if not matches:
        # Insert after the last future import, or the module docstring if present.
        anchors = [n for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == '__future__']
        if not anchors and tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant) and isinstance(tree.body[0].value.value, str):
            anchors = [tree.body[0]]
        pos = anchors[-1].end_lineno if anchors else 0
    else:
        pos = matches[-1].end_lineno
    lines = src.splitlines(keepends=True)
    lines.insert(pos, f'from {module} import {name}\n')
    return ''.join(lines)


OLD_HORIZON = '''        if (self.horizon <= 0 or self.horizon != int(e.num_action_steps)
                or self.horizon != int(e.periods)-1):
            raise ValueError('Fake and real environment finite horizons differ')'''
NEW_HORIZON = '''        if (self.horizon <= 0 or self.horizon != CLOCK.horizon
                or self.horizon != int(e.num_action_steps)
                or self.horizon != int(e.periods)-1
                or not np.isclose(self.interval_hours, CLOCK.control_dt_h,
                                  rtol=0.0, atol=1e-12)):
            raise ValueError('Fake and real environment must share the canonical Geometry10 clock')'''
OLD_GROSS = '        gross = interval_mean * self.power_norm * self.interval_hours / 1000.0'
NEW_GROSS = '        gross = interval_mean * self.power_norm * CLOCK.kwh_per_w'


def dynamics(src):
    if 'power_norm=POWER_NORM,kwh_per_w=CLOCK.kwh_per_w' not in src:
        raise ValueError('dynamics: unrecognized stochastic reward-validation contract')
    src = ensure_import(src, 'mbpo.geometry10', 'POWER_NORM')
    src = ensure_import(src, 'mbpo.env.simulation_clock', 'CLOCK')
    src = replace(src, "self.power_norm = float(__import__('mbpo.env.pv_tracking',fromlist=['POWER_NORM']).POWER_NORM)",
                  'self.power_norm = float(POWER_NORM)', 'synthetic normalization')
    src = replace(src, OLD_HORIZON, NEW_HORIZON, 'synthetic clock guard')
    return replace(src, OLD_GROSS, NEW_GROSS, 'synthetic gross energy')


def preflight(src):
    # Preserve the script's sys.path setup before importing project modules.
    src = ensure_import_after_geometry(src)
    src = replace(src, '(actual-clock[-1]).total_seconds()!=300', '(actual-clock[-1]).total_seconds()!=CLOCK.control_dt_s', 'physical preflight timestamps')
    src = replace(src, "float(info['interval_mean_power_w'])*u.interval_hours/1000.", "float(info['interval_mean_power_w'])*CLOCK.kwh_per_w", 'physical preflight gross energy')
    return src


def ensure_import_after_geometry(src):
    tree = ast.parse(src)
    if any(isinstance(n,ast.ImportFrom) and n.module=='mbpo.env.simulation_clock' and any(a.name=='CLOCK' and a.asname in (None,'CLOCK') for a in n.names) for n in tree.body):
        return src
    return replace(src, 'from mbpo.geometry10 import MODE, STATE_DIM\n', 'from mbpo.geometry10 import MODE, STATE_DIM\nfrom mbpo.env.simulation_clock import CLOCK\n', 'physical preflight global CLOCK')


def validation(src):
    src = ensure_import(src, 'mbpo.geometry10', 'POWER_NORM')
    src = ensure_import(src, 'mbpo.env.simulation_clock', 'CLOCK')
    for a,b in [
        ('float(_info["interval_mean_power_w"])/2000.', 'float(_info["interval_mean_power_w"])/POWER_NORM'),
        ("float(_info['interval_mean_power_w'])/2000.", "float(_info['interval_mean_power_w'])/POWER_NORM"),
        ('mean_interval.astype(np.float64)*fake_env.power_norm*fake_env.interval_hours/1000.', 'mean_interval.astype(np.float64)*POWER_NORM*CLOCK.kwh_per_w'),
        ('cf_interval*fake_env.power_norm*fake_env.interval_hours/1000.', 'cf_interval*POWER_NORM*CLOCK.kwh_per_w'),
    ]:
        src = replace(src,a,b,'external/counterfactual model validation')
    return src


def trajectories(src):
    # Use existing helpers. Keep all independent telemetry consistency checks.
    src = ensure_import(src, 'mbpo.env.simulation_clock', 'CLOCK')
    src = ensure_import(src, 'mbpo.env.simulation_clock', 'JOULES_PER_KWH')
    for a,b in [
        ('seconds>u.interval_hours*3600+1e-7', 'seconds>CLOCK.control_dt_s+1e-7'),
        ('u.movement_penalty*u.actuator_power_w*seconds/3.6e6', 'u.movement_penalty*u.actuator_power_w*seconds/JOULES_PER_KWH'),
        ("info['interval_mean_power_w']*u.interval_hours/1000,", "info['interval_mean_power_w']*CLOCK.kwh_per_w,"),
        ('mean*u.interval_hours/1000,tilt', 'mean*CLOCK.kwh_per_w,tilt'),
        ('clock=8.75+np.arange(1,196)/12', "clock=trajectory_clock('power_w')[0]"),
        ('subclock=8.75+(np.arange(CLOCK.horizon*CLOCK.substeps)+.5)*CLOCK.integration_dt_s/3600.', "subclock=trajectory_clock('action_tilt')[0][0]+(np.arange(CLOCK.horizon*CLOCK.substeps)+.5)*CLOCK.integration_dt_s/3600."),
        ('extent=[clock[0]-1/24,clock[-1]+1/24,', 'extent=[clock[0]-CLOCK.control_dt_h/2,clock[-1]+CLOCK.control_dt_h/2,'),
    ]:
        src = replace(src,a,b,'rich trajectory clock/energy')
    return src


def offline(src):
    # Relative import, already used elsewhere in the representation package.
    tree=ast.parse(src)
    if not any(isinstance(n,ast.ImportFrom) and n.level==1 and n.module=='statistics' and any(a.name=='trajectory_clock' and a.asname in (None,'trajectory_clock') for a in n.names) for n in tree.body):
        src=replace(src,'from .statistics import METHODS,PAIRS,LABELS,COLORS,equal_mixture,from_day_moments,clock_grid,check_close,season,finite,daily_spread',
                    'from .statistics import METHODS,PAIRS,LABELS,COLORS,equal_mixture,from_day_moments,clock_grid,check_close,season,finite,daily_spread,trajectory_clock','offline shared time helper')
    return replace(src,'clock=8.75+np.arange(1,196)/12',"clock=trajectory_clock('power_w')[0]",'offline response time axis')


def report(src):
    src=replace(src,'from .evaluate import evaluation_output\n', 'from .evaluate import evaluation_output\nfrom .representation.statistics import trajectory_clock\n','report shared time helper')
    src=replace(src,'    power_rows=[]\n',"    power_rows=[]\n    response_clock=trajectory_clock('power_w')[0]\n",'report response time grid')
    return replace(src,"'post_action_utc_unwrapped_hour':8.75+step/12,", "'post_action_utc_unwrapped_hour':float(response_clock[step-1]),",'report response time column')


def scientific_checks(src):
    return replace(src,"pd.date_range(f'{sid} 08:45',periods=196,freq='5min',tz='UTC')[1:]", "pd.date_range(f'{sid} {CLOCK.episode_start_utc}',periods=CLOCK.periods,freq=CLOCK.freq,tz='UTC')[1:]",'scientific audit UTC grid')


def sac_requirements(src):
    for package, version in [('gymnasium','1.2.2'), ('stable-baselines3','2.7.1')]:
        # Do not silently override an existing, different requirement.
        lines = [line.split('#',1)[0].strip() for line in src.splitlines()]
        import re
        pattern = r'^' + re.escape(package) + r'(?=$|[\s<>=!~;\[])'
        found = [line for line in lines if re.match(pattern,line,re.I)]
        if found and found != [f'{package}=={version}']:
            raise ValueError(f'Unexpected requirement for {package}: {found}')
        if not found:
            src = src.rstrip('\n') + f'\n{package}=={version}\n'
    return src


def mbpo_requirements(src):
    if '-r ../SAC_workspace/requirements-sac.txt' not in src:
        raise ValueError('MBPO requirements no longer delegate to SAC requirements')
    return replace(src, '# standalone SAC dependencies (torch, numpy, pandas, scipy, matplotlib, pvlib, gym).',
                   '# standalone SAC dependencies (torch, numpy, pandas, scipy, matplotlib, pvlib,\n# gym, gymnasium, stable-baselines3).','MBPO dependency documentation')

TRANSFORMS = dict(zip(TARGETS, (dynamics, preflight, validation, trajectories, offline, report, scientific_checks, sac_requirements, mbpo_requirements)))


def build_plan(root):
    for rel in ('mbpo/geometry10.py','mbpo/env/simulation_clock.py','SB3_workspace/replay.py','PV_experiments/representation/statistics.py'):
        if not (root/rel).is_file():
            raise ValueError(f'Missing expected active module: {rel}')
    plan={}
    for rel, transform in TRANSFORMS.items():
        path=root/rel
        old=path.read_text(encoding='utf-8')
        if rel.endswith('.py'): compile(old,rel,'exec')
        new=transform(old)
        if rel.endswith('.py'): compile(new,rel,'exec')
        if old!=new: plan[rel]=(old,new)
    return plan


def audit_names(root,plan):
    """Read-only lexical check of two canonical names; not a full linter."""
    roots=('mbpo/env','SAC_workspace/src','SAC_workspace/workflows','SB3_workspace','MBPO_workspace/src','MBPO_workspace/workflows','PV_experiments','PostProcessing_MC_patch/tools','geometry10_multirate_v1')
    warnings=[]; scanned=0
    for folder in roots:
        for path in sorted((root/folder).rglob('*.py')):
            if any(p in ('tests','__pycache__','backups') for p in path.relative_to(root).parts): continue
            rel=path.relative_to(root).as_posix()
            src=plan[rel][1] if rel in plan else path.read_text(encoding='utf-8')
            try: table=symtable.symtable(src,rel,'exec')
            except SyntaxError as exc:
                warnings.append(f'{rel}: syntax error: {exc.msg} (line {exc.lineno})'); continue
            scanned+=1
            for name in ('CLOCK','POWER_NORM'):
                try:
                    sym=table.lookup(name); bound=sym.is_imported() or sym.is_assigned() or sym.is_namespace()
                except KeyError: bound=False
                if bound: continue
                def walk(t):
                    try:
                        sym=t.lookup(name)
                        if sym.is_referenced() and sym.is_global():
                            warnings.append(f'{rel}:{t.get_lineno()} {t.get_name()}: possible unbound {name}')
                    except KeyError: pass
                    for child in t.get_children(): walk(child)
                walk(table)
    print(f'Lexical CLOCK/POWER_NORM audit: {scanned} active Python files scanned.')
    for warning in warnings: print('  REVIEW:',warning)
    if not warnings: print('  No unresolved global uses detected (lexical check only).')
    return warnings


def atomic_write(path, text):
    mode=path.stat().st_mode & 0o777
    fd,tmp=tempfile.mkstemp(prefix='.patch1-',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8',newline='') as f:
            f.write(text); f.flush(); os.fsync(f.fileno())
        os.chmod(tmp,mode)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def apply(root, plan):
    if not plan: print('Already applied: no files need changing.'); return
    for rel,(old,_) in plan.items():
        if (root/rel).read_text(encoding='utf-8')!=old:
            raise RuntimeError(f'Source changed during preflight: {rel}')
    backup=root/'geometry10_patch1_runtime'/'backups'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    for rel in plan:
        p=backup/rel; p.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(root/rel,p)
    written=[]
    try:
        for rel,(_,new) in plan.items():
            atomic_write(root/rel,new); written.append(rel)
    except Exception:
        for rel in reversed(written): atomic_write(root/rel,plan[rel][0])
        raise
    print(f'Applied {len(plan)} files. Backups: {backup}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='.')
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--check',action='store_true')
    group.add_argument('--apply',action='store_true')
    parser.add_argument('--verify',action='store_true',help='run CPU contract and existing ensemble integration test after apply')
    parser.add_argument('--diff',action='store_true',help='show proposed source diff')
    args=parser.parse_args()
    if args.check and args.verify: parser.error('--verify requires --apply')
    root=Path(args.root).resolve()
    try:
        plan=build_plan(root)
        warnings=audit_names(root,plan)
        if warnings: print('Additional audit findings need review before production; no unrelated files will be edited.')
        print(f'Source preflight: PASS; {len(plan)} files require changes.')
        for rel,(old,new) in plan.items():
            print(' ',rel)
            if args.diff: print(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='a/'+rel,tofile='b/'+rel)),end='')
        if args.check: return 0
        apply(root,plan)
        if args.verify:
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
            script=Path(__file__).with_name('verify_contract.py').resolve()
            code=subprocess.call([sys.executable,str(script),'--root',str(root)],cwd=root,env=env)
            if code: print('Contract verification failed; patch remains applied. Review traceback.'); return code
            code=subprocess.call([sys.executable,'-m','pytest','-q','SB3_workspace/tests/test_native_runtime.py::test_ensemble_fits_only_native_real_rows_and_supplies_mixed_updates'],cwd=root,env=env)
            if code: print('Integration test failed; patch remains applied. Review traceback.')
            return code
        return 0
    except (OSError,ValueError,SyntaxError,RuntimeError) as exc:
        print(f'Patch stopped: {exc}',file=sys.stderr); return 1

if __name__=='__main__': raise SystemExit(main())
