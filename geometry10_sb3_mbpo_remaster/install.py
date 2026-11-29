#!/usr/bin/env python3
"""Fail-closed in-place migration of the exact 200-episode pilot source tree.
No network, source backup, Git command, remote mutation or training.
"""
from __future__ import annotations
import argparse, ast, hashlib, json, os, re, sys, tempfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
PINS=json.loads((HERE/'source_pins.json').read_text())
RECEIPT='.geometry10_sb3_remaster_v1.json'
AGENT='SAC_workspace/src/agents/sac_agent.py'
BACKEND='SAC_workspace/src/agents/sb3_backend.py'
REPLAY='SAC_workspace/src/training/replay_buffer.py'
DYN='MBPO_workspace/src/dynamics.py'
TOOLS='MBPO_workspace/src/ensemble_tools.py'
CONFIG='MBPO_workspace/src/config.py'
TRAIN='MBPO_workspace/src/trainer.py'
SAC_TRAIN='SAC_workspace/src/training/trainer.py'
AUDIT='mbpo/audit_support.py'


def digest(b): return hashlib.sha256(b).hexdigest()

def exactly(s,old,new):
    if s.count(old)!=1: raise ValueError(f'Expected exactly one source anchor: {old[:120]!r}; found {s.count(old)}')
    return s.replace(old,new,1)


def find_node(s,name,cls=None):
    tree=ast.parse(s); nodes=tree.body
    if cls is not None:
        classes=[n for n in nodes if isinstance(n,ast.ClassDef) and n.name==cls]
        if len(classes)!=1: raise ValueError(f'Expected unique class {cls}')
        nodes=classes[0].body
    found=[n for n in nodes if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name==name]
    if len(found)!=1: raise ValueError(f'Expected unique {cls or "module"}.{name}')
    return found[0]


def method_body(s,cls,name,params,body):
    n=find_node(s,name,cls)
    actual=[a.arg for a in n.args.posonlyargs+n.args.args+n.args.kwonlyargs]
    if actual!=params or n.args.vararg or n.args.kwarg:
        raise ValueError(f'{cls}.{name} signature changed: {actual}')
    lines=s.splitlines(keepends=True)
    # All targeted functions have an ordinary multiline body.
    if n.body[0].lineno<=n.lineno: raise ValueError('Unexpected one-line function')
    indent=' '*(n.col_offset+4)
    lines[n.body[0].lineno-1:n.end_lineno]=[indent+b+'\n' for b in body.splitlines()]
    return ''.join(lines)


def rename_method_and_wrap(s,cls,name,new_name,wrapper):
    n=find_node(s,name,cls); lines=s.splitlines(keepends=True)
    old=lines[n.lineno-1]
    marker='def '+name+'('
    if marker not in old: raise ValueError(f'Method declaration changed: {name}')
    lines[n.lineno-1]=old.replace(marker,'def '+new_name+'(',1)
    lines[n.end_lineno:n.end_lineno]=['\n'+wrapper.rstrip()+'\n']
    return ''.join(lines)


def adapt_agent_constructor(s):
    tree=ast.parse(s)
    candidates=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='SACAgent']
    if len(candidates)!=1: raise ValueError('Expected one training SACAgent constructor')
    n=candidates[0]
    if 'env' in [k.arg for k in n.keywords]: raise ValueError('Agent already has environment binding')
    lines=s.splitlines(keepends=True); i=n.end_lineno-1; j=n.end_col_offset-1
    if lines[i][j]!=')': raise ValueError('Constructor end changed')
    before=''.join(lines[:i])+lines[i][:j]
    # Constructor may end in trailing comma; otherwise insert one.
    sep='' if before.rstrip().endswith(',') else ', '
    lines[i]=lines[i][:j]+sep+'env=self.env'+lines[i][j:]
    return ''.join(lines)


def transform(src,profile):
    out={}
    s=src[AGENT]; find_node(s,'SACAgent'); s=exactly(s,'class SACAgent:', 'class LegacySACAgent:')
    out[AGENT]=s.rstrip()+'\n\n# PV_SB3_REMASTER_V1: all managed new learning uses native SB3.\nfrom SAC_workspace.src.agents.sb3_backend import SB3SACAgent as SACAgent\n'
    out[BACKEND]=(HERE/'payload/sb3_backend.py').read_text()
    out[REPLAY]=(HERE/'payload/replay_buffer.py').read_text()
    out[TOOLS]=(HERE/'payload/ensemble_tools.py').read_text()
    s=src[DYN]
    s=exactly(s,'from SAC_workspace.src.agents.sac_agent import mlp','from MBPO_workspace.src.ensemble_tools import mlp, gaussian_nll as standard_gaussian_nll, fit_group, fit_with_calibration, apply_gjs_gate\nfrom functools import wraps')
    s=method_body(s,None,'gaussian_nll',['mean','log_std','target'],'return standard_gaussian_nll(mean, log_std, target)')
    s=method_body(s,'DynamicsEnsemble','_fit_group',['self','nets','optimizers','xtrain','ytrain','xvalid','yvalid','xmean','xstd','ymean','ystd','epochs','patience','batch_size'], 'return fit_group(self, nets, optimizers, xtrain, ytrain, xvalid, yvalid, xmean, xstd, ymean, ystd, epochs, patience, batch_size)')
    fit=find_node(s,'fit','DynamicsEnsemble')
    params=[x.arg for x in fit.args.args+fit.args.kwonlyargs]
    if params!=['self','replay','holdout_fraction','max_samples','epochs','patience','batch_size']: raise ValueError(f'Unexpected model fit signature: {params}')
    s=rename_method_and_wrap(s,'DynamicsEnsemble','fit','_fit_base','''    @wraps(_fit_base)
    def fit(self, replay, **kwargs):
        return fit_with_calibration(self, replay, **kwargs)''')
    s=rename_method_and_wrap(s,'DynamicsEnsemble','state_dict','_state_dict_base','''    def state_dict(self):
        data = self._state_dict_base()
        data['model_backend'] = 'torch_gaussian_ensemble_v1'
        data['gjs_quantile'] = getattr(self, 'gjs_quantile', None)
        data['gjs_threshold'] = getattr(self, 'gjs_threshold', None)
        return data''')
    s=rename_method_and_wrap(s,'DynamicsEnsemble','load_state_dict','_load_state_dict_base','''    def load_state_dict(self, data):
        if data.get('model_backend') != 'torch_gaussian_ensemble_v1':
            raise ValueError('Incompatible dynamics backend; start a fresh run')
        if hasattr(self, 'gjs_quantile') and self.gjs_quantile != data.get('gjs_quantile'):
            raise ValueError('GJS calibration configuration changed')
        self._load_state_dict_base(data)
        self.gjs_quantile = data.get('gjs_quantile')
        self.gjs_threshold = data.get('gjs_threshold')
        if self.gjs_quantile is not None and not 0 < float(self.gjs_quantile) < 1:
            raise ValueError('Invalid GJS checkpoint quantile')
        if self.gjs_threshold is not None and (not math.isfinite(float(self.gjs_threshold)) or self.gjs_threshold < 0):
            raise ValueError('Invalid GJS checkpoint threshold')''')
    s=rename_method_and_wrap(s,'StructuredFakeEnv','step','_step_base','''    @wraps(_step_base)
    def step(self, states, actions, *args, **kwargs):
        return apply_gjs_gate(self, states, actions, self._step_base(states, actions, *args, **kwargs))''')
    out[DYN]=s
    s=src[CONFIG]; pattern=r'(?m)^    uncertainty_max_std\s*:\s*float\s*\|\s*None\s*=\s*None\s*$'
    matches=list(re.finditer(pattern,s))
    if len(matches)!=1: raise ValueError('ModelConfig uncertainty field changed')
    n=matches[0]; default='0.95' if profile=='gjs' else 'None'
    s=s[:n.end()]+f'\n    gjs_quantile:float|None={default}\n'+s[n.end():]
    n=find_node(s,'validate','ModelConfig'); lines=s.splitlines(keepends=True); i=n.body[0].lineno-1
    lines[i:i]=['        if self.gjs_quantile is not None and not 0 < self.gjs_quantile < 1:\n','            raise ValueError("Invalid GJS calibration quantile")\n']
    out[CONFIG]=''.join(lines)
    s=adapt_agent_constructor(src[TRAIN]); s=exactly(s,'from MBPO_workspace.src.replay import ScenarioReplayBuffer,mix_batches','from MBPO_workspace.src.replay import ScenarioReplayBuffer,mix_batches\nfrom MBPO_workspace.src.ensemble_tools import calibration_ready')
    s=exactly(s,'            self.fake_env = StructuredFakeEnv(self.dynamics, self.env)','            self.dynamics.gjs_quantile = m.gjs_quantile\n            self.fake_env = StructuredFakeEnv(self.dynamics, self.env)')
    s=exactly(s,'if holdout_scenarios < m.min_holdout_scenarios or train_scenarios < m.min_holdout_scenarios:','if (holdout_scenarios < m.min_holdout_scenarios or train_scenarios < m.min_holdout_scenarios\n                or (m.gjs_quantile is not None and not calibration_ready(self.real_pool, m.model_holdout_fraction))):')
    s=exactly(s,'        self.latest_model_metrics[\'model_skill_pass\'] = 1','        self.latest_model_metrics[\'model_skill_pass\'] = 1\n        self.latest_model_metrics[\'model_expired_transitions\'] = self.model_pool.prune_before_generation(\n            self.dynamics.fit_count - m.model_retain_epochs + 1)')
    s=exactly(s,'self.model_pool.add(states[j], actions[j], float(rew[j]), ns[j], bool(dones[j]))','self.model_pool.add(states[j], actions[j], float(rew[j]), ns[j], bool(dones[j]), generation=self.dynamics.fit_count)')
    # Add calibration diagnostics to the existing episode history, without changing old column names.
    anchor="        with self.history_path.open('a', newline='', encoding='utf-8') as f:"
    s=exactly(s,anchor,"        for name in ('gjs_threshold', 'gjs_calibration_days', 'gjs_calibration_rows',\n                     'gjs_calibration_acceptance', 'gjs_calibration_power_rmse',\n                     'gjs_calibration_accepted_power_rmse', 'gjs_rejected', 'model_expired_transitions'):\n            row[name] = float(self.latest_model_metrics.get(name, float('nan')))\n"+anchor)
    out[TRAIN]=s
    out[SAC_TRAIN]=adapt_agent_constructor(src[SAC_TRAIN])
    s=src[AUDIT]
    s=exactly(s,"policy = physics + ['SAC_workspace/src/agents/sac_agent.py']", "policy = physics + ['SAC_workspace/src/agents/sac_agent.py', 'SAC_workspace/src/agents/sb3_backend.py', 'MBPO_workspace/src/ensemble_tools.py']")
    s=exactly(s,"('numpy','pandas','torch','pvlib','gym','scipy')", "('numpy','pandas','torch','pvlib','gym','scipy','gymnasium','stable-baselines3')")
    out[AUDIT]=s
    for p,s in out.items(): compile(s,p,'exec')
    return {p:s.encode() for p,s in out.items()}


def atomic_write(path,data):
    fd,tmp=tempfile.mkstemp(prefix='.sb3-remaster-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f: f.write(data); f.flush(); os.fsync(f.fileno())
        if path.exists(): os.chmod(tmp,path.stat().st_mode & 0o777)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def check_path(root,relative):
    p=root/relative
    if p.is_symlink() or not p.resolve().is_relative_to(root): raise ValueError(f'Unsafe source path: {relative}')
    return p


def plan(root,profile):
    receipt=root/RECEIPT
    if receipt.exists():
        info=json.loads(receipt.read_text())
        if info.get('schema')!=1 or info.get('profile')!=profile: raise ValueError('Already installed with another profile; use a pristine matching checkout')
        expected=dict(PINS); expected.update(info['postimages'])
        if set(info['postimages'])!={AGENT,BACKEND,REPLAY,DYN,TOOLS,CONFIG,TRAIN,SAC_TRAIN,AUDIT}: raise ValueError('Invalid install receipt')
        for p,h in expected.items():
            f=check_path(root,p)
            if not f.is_file() or digest(f.read_bytes())!=h: raise ValueError(f'Installed tree changed: {p}')
        return {},True
    mismatches=[]; src={}
    for p,h in PINS.items():
        f=check_path(root,p)
        if not f.is_file(): mismatches.append(f'{p}: missing'); continue
        b=f.read_bytes(); got=digest(b)
        if got!=h: mismatches.append(f'{p}: expected {h}, got {got}')
        else: src[p]=b.decode('utf-8')
    if mismatches: raise ValueError('Source mismatch; no files changed. Target is exact standard_v2 pilot source:\n'+'\n'.join(mismatches))
    out=transform(src,profile)
    for p in out:
        f=check_path(root,p)
        if not f.parent.is_dir(): raise ValueError(f'Missing source parent: {f.parent}')
        if p not in PINS and f.exists(): raise ValueError(f'Unexpected existing new module: {p}')
    return out,False


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=HERE.parent)
    g=p.add_mutually_exclusive_group(required=True); g.add_argument('--dry-run',action='store_true'); g.add_argument('--apply',action='store_true')
    p.add_argument('--profile',choices=['gjs','canonical'],default='canonical',help='gjs: independent local gate; canonical: no GJS (same SB3 backend)')
    args=p.parse_args(argv); root=args.root.resolve()
    try:
        out,installed=plan(root,args.profile)
        if installed: print('Already installed; all postimages and unchanged source pins match.'); return 0
        print(f'Validated {len(PINS)} source fingerprints; {len(out)} proposed files compile. Profile: {args.profile}')
        for n,b in out.items(): print(f'  {"replace" if n in PINS else "create "} {n}  {digest(b)[:16]}')
        if args.dry_run: print('Dry-run only. No repository files changed.'); return 0
        # Recheck source immediately before writing, and rollback on caught write failures.
        original={n:(root/n).read_bytes() if (root/n).exists() else None for n in out}
        if any(original[n] is not None and digest(original[n])!=PINS[n] for n in out): raise ValueError('Concurrent source edit; no files changed')
        written=[]
        try:
            for n,b in out.items(): atomic_write(root/n,b); written.append(n)
            data={'schema':1,'profile':args.profile,'postimages':{n:digest(b) for n,b in out.items()}}
            atomic_write(root/RECEIPT,(json.dumps(data,indent=2)+'\n').encode()); written.append(RECEIPT)
        except BaseException:
            for n in reversed(written):
                b=original.get(n)
                if b is None: (root/n).unlink(missing_ok=True)
                else: atomic_write(root/n,b)
            raise
        print('Installed in place. Run dependency installation and local verification before training.')
        return 0
    except (ValueError,OSError,SyntaxError,KeyError) as e:
        print('ERROR:',e,file=sys.stderr); return 1

if __name__=='__main__': raise SystemExit(main())
