#!/usr/bin/env python3
"""Install or upgrade the opt-in variable-cohort SAC diagnostic.
Fails closed on unexpected production sources; keeps persistent exact backups.
"""
from __future__ import annotations
import argparse, ast, hashlib, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
from datetime import datetime, timezone

HERE=Path(__file__).resolve().parent
REFERENCE='examples/config/pv_tracking/conf_geometry10.py'
EVAL='PV_experiments/three_day_eval.py'
EXPECTED={
 'SAC_workspace/src/config/config.py':'c6b03fb54c7d5a88018317b57f68210eaeaf6ad3',
 'SAC_workspace/src/training/experiment_protocol.py':'cf86f1c44138cde6713f7d701e10247962005d0d',
 'SB3_workspace/env.py':'aa94f1262e737b72efea929d78916207eb2d8931',
 'PV_experiments/train.py':'9ba1df15f24c39712de5c6f82d6e58f75b98d145',
 'MBPO_workspace/workflows/08_monte_carlo_train.py':'223d44a0f34c300e4027a2f40b6dd360033bfb3a',
 'pv_experiment_runner_v2/run_pv_experiment.sh':'349d9b6b4d7eca49be8e1ca4671df9eead307201',
}
SINGLE_DAY='0eaffdc4ca2b88396f021df44526773ee723915e'

def git_blob(data):return hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
def sha(data):return hashlib.sha256(data).hexdigest()
def replace(s,old,new,path):
    if s.count(old)!=1:raise ValueError(f'Expected unique source anchor in {path}: {old[:100]!r}')
    return s.replace(old,new,1)
def read_payload(name):return (HERE/name).read_text(encoding='utf-8')

def transform(path,s):
    def rep(old,new):
        nonlocal s
        s=replace(s,old,new,path)
    if path=='SAC_workspace/src/config/config.py':
        rep('def load_config(require_data:',read_payload('config.inc')+'def load_config(require_data:')
        rep("    if protocol['evaluation_interval_episodes'] != algo['eval_interval']:","""    diagnostic = read_three_day_diagnostic()
    if diagnostic is not None:
        protocol['three_day_diagnostic'] = diagnostic
        nsrdb['randomize_initial_orientation'] = not diagnostic['fixed_initial_orientation']
        eval_env['randomize_initial_orientation'] = False
        if diagnostic['settings'] == 'reference':
            # Effective successful single-day reference, not a second optimizer.
            algo.update(hidden_sizes=(64,64), replay_size=50_000, start_steps=8_000,
                        updates_per_step=2, lr=3e-4, gamma=1., tau=.005,
                        reward_scale=100., alpha_init=1., target_entropy=-2.,
                        min_alpha=None, batch_size=256)
    if protocol['evaluation_interval_episodes'] != algo['eval_interval']:""")
    elif path=='SAC_workspace/src/training/experiment_protocol.py':
        rep('def build_scenario_protocol(manifest_path:',read_payload('protocol.inc')+'def build_scenario_protocol(manifest_path:')
        rep('    return build_scenario_protocol_from_rows(\n        manifest["scenarios"]','    body = build_scenario_protocol_from_rows(\n        manifest["scenarios"]')
        rep('    )\n\n\ndef persist_scenario_protocol(',"    )\n    diagnostic = protocol_config.get('three_day_diagnostic')\n    return restrict_three_day_protocol(body, diagnostic) if diagnostic is not None else body\n\n\ndef persist_scenario_protocol(")
    elif path=='SB3_workspace/env.py':
        rep("            options = {'scenario_id': self.scenario_id}","""            options = {'scenario_id': self.scenario_id}
            diagnostic = self.protocol.get('three_day_diagnostic')
            if diagnostic is not None and diagnostic['fixed_draw'] is not None:
                options['realization_id'] = diagnostic['fixed_draw']""")
    elif path=='PV_experiments/train.py':
        rep('    specified=parse_seeds(args.seeds)',"""    from SAC_workspace.src.config.config import read_three_day_diagnostic
    diagnostic=read_three_day_diagnostic()
    if diagnostic is not None:
        if not args.name.startswith('three_day_'):
            raise ValueError('Three-day mode is active; use a three_day_* experiment name or disable it')
        if args.model_epochs is not None or args.model_max_train_samples is not None or getattr(args,'readiness_reference',None) is not None:
            raise ValueError('Three-day diagnostic is SAC-only; no MBPO overrides or readiness promotion')
    specified=parse_seeds(args.seeds)""")
        rep("    pairs=[(algorithm,seed) for seed in seeds for algorithm in ('sac','mbpo')]", """    from SAC_workspace.src.config.config import read_three_day_diagnostic
    diagnostic=read_three_day_diagnostic()
    algorithms=('sac',) if diagnostic is not None else ('sac','mbpo')
    pairs=[(algorithm,seed) for seed in seeds for algorithm in algorithms]""")
        rep("    print('Training plan complete. Next: python -m PV_experiments.evaluate --name '","""    if diagnostic is not None:
        print('Three-day SAC training complete. Next: python -m PV_experiments.three_day_eval --name '+cfg['name'],flush=True)
        return
    print('Training plan complete. Next: python -m PV_experiments.evaluate --name '""")
    elif path=='MBPO_workspace/workflows/08_monte_carlo_train.py':
        rep("    if args.algorithm=='sac':", """    from SAC_workspace.src.config.config import read_three_day_diagnostic
    if args.algorithm=='mbpo' and read_three_day_diagnostic() is not None:
        parser.error('Three-day cohort cannot support the independent-day MBPO acceptance protocol')
    if args.algorithm=='sac':""")
    elif path=='pv_experiment_runner_v2/run_pv_experiment.sh':
        rep('identifier name "$name"\nif [[ $phase == status ]]', '''identifier name "$name"
three_day=$("$py" -c 'from SAC_workspace.src.config.config import read_three_day_diagnostic; print(int(read_three_day_diagnostic() is not None))')
if [[ $three_day == 1 ]]; then
  [[ $name == three_day_* ]] || die 'Three-day mode active: use three_day_* or disable the config.'
  [[ $stage == validation ]] || die 'Reserved final test partition is unavailable in diagnostic mode.'
  [[ $phase != readiness ]] || die 'SAC-only diagnostics cannot certify paired production readiness.'
  [[ $model_mode != yes ]] || die 'MBPO model diagnostics unavailable for the three-day cohort.'
  if [[ $phase == status ]]; then mod PV_experiments.three_day_eval --name "$name" --status; exit 0; fi
fi
if [[ $phase == status ]]''')
        rep('# Detect the inspected schema defect before a long combined train/post run.',read_payload('route.inc')+'# Detect the inspected schema defect before a long combined train/post run.')
    else:raise ValueError(path)
    return s

def upgrade_plan(root):
    """Upgrade only the two V1 helper blocks and the exact V1 evaluator.

    Preserve the user's active reference literal, including locally edited dates.
    Other infrastructure is intentionally untouched.
    """
    original={}; changed={}
    for path, old, new in (
        ('SAC_workspace/src/config/config.py','config_v1.inc','config.inc'),
        ('SAC_workspace/src/training/experiment_protocol.py','protocol_v1.inc','protocol.inc'),
    ):
        data=(root/path).read_bytes(); text=data.decode('utf-8')
        original[path]=data
        changed[path]=replace(text,read_payload(old),read_payload(new),path).encode('utf-8')
    data=(root/EVAL).read_bytes()
    if sha(data)!='673762549ed9b8bf4504892366ddbf6deaeabc5acee1b7740597c49d8d7a1a6f':
        raise ValueError('Evaluator is not the exact installed V1; no files written. Already upgraded or locally modified?')
    original[EVAL]=data;changed[EVAL]=(HERE/'three_day_eval.py').read_bytes()
    for path,anchor in (
        ('SB3_workspace/env.py',"diagnostic = self.protocol.get('three_day_diagnostic')"),
        ('PV_experiments/train.py',"algorithms=('sac',) if diagnostic is not None else ('sac','mbpo')"),
        ('MBPO_workspace/workflows/08_monte_carlo_train.py',"if args.algorithm=='mbpo' and read_three_day_diagnostic() is not None:"),
        ('pv_experiment_runner_v2/run_pv_experiment.sh','mod PV_experiments.three_day_eval "${cmd[@]}"'),
    ):
        if (root/path).read_text(encoding='utf-8').count(anchor)!=1:
            raise ValueError(f'Expected V1 integration anchor missing or ambiguous: {path}')
    if git_blob((root/'PV_experiments/single_day.py').read_bytes())!=SINGLE_DAY:
        raise ValueError('Original single_day.py differs from reviewed source; no files written')
    for path,data in changed.items():compile(data,path,'exec')
    return original,changed


def plan(root):
    reference=ast.parse((root/REFERENCE).read_text(encoding='utf-8'))
    if any(isinstance(n,ast.Name) and n.id=='THREE_DAY_DIAGNOSTIC' for n in ast.walk(reference)):
        print('Detected existing diagnostic configuration: checking V1-to-V2 upgrade.')
        return upgrade_plan(root)
    original={}; changed={}
    for path,expected in EXPECTED.items():
        data=(root/path).read_bytes()
        if git_blob(data)!=expected:
            raise ValueError(f'Source differs from reviewed SB3-V1-Server blob: {path}\nExpected {expected}; found {git_blob(data)}. No files written. Do not force this patch.')
        original[path]=data
        changed[path]=transform(path,data.decode('utf-8')).encode('utf-8')
    sd=root/'PV_experiments/single_day.py'
    if sd.is_file():
        if git_blob(sd.read_bytes())!=SINGLE_DAY:
            raise ValueError('Existing single_day.py differs from reviewed diagnostic; no files written')
    else:
        payload=(HERE/'single_day.py').read_bytes()
        if git_blob(payload)!=SINGLE_DAY:raise ValueError('Bundled single_day.py hash mismatch')
        changed['PV_experiments/single_day.py']=payload
    data=(root/REFERENCE).read_bytes(); s=data.decode('utf-8')
    tree=ast.parse(s)
    if not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='build_nsrdb_params' for n in ast.walk(tree)):
        raise ValueError('Not the expected Geometry10 reference config')
    if any(isinstance(n,ast.Name) and n.id=='THREE_DAY_DIAGNOSTIC' for n in ast.walk(tree)):
        raise ValueError('THREE_DAY_DIAGNOSTIC already exists; do not install twice')
    original[REFERENCE]=data
    changed[REFERENCE]=(s.rstrip()+'\n\n'+read_payload('three_day_config.py')+'\n').encode()
    if (root/EVAL).exists():raise FileExistsError(root/EVAL)
    changed[EVAL]=(HERE/'three_day_eval.py').read_bytes()
    for path,data in changed.items():
        if path.endswith('.py'):compile(data,path,'exec')
        else:subprocess.run(['bash','-n'],input=data,check=True)
    return original,changed

def atomic_write(path,data,mode=None):
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        os.chmod(tmp,mode if mode is not None else 0o644)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def self_test():
    import numpy as np
    from datetime import date,timedelta
    from collections import Counter
    ns={'canonical_json_sha256':lambda value:sha(json.dumps(value,sort_keys=True,separators=(',',':')).encode())}
    exec(read_payload('protocol.inc'),ns)
    restrict=ns['restrict_three_day_protocol']
    d=ast.literal_eval(ast.parse(read_payload('three_day_config.py')).body[0].value)
    train=[str(date(2020,1,1)+timedelta(days=i)) for i in range(25)]
    val=[str(date(2021,1,1)+timedelta(days=i)) for i in range(12)]
    original=dict(train_ids=train,validation_ids=val,test_ids=['2024-03-01'],train_probabilities=[1/len(train)]*len(train),protocol_sha256='original')
    source={'literal':None}
    parser_ns={'ast':ast,'_REFERENCE':None,'_parse':lambda _:ast.parse('THREE_DAY_DIAGNOSTIC = '+repr(source['literal']))}
    exec(read_payload('config.inc'),parser_ns)
    read=parser_ns['read_three_day_diagnostic']
    assert read() is None
    for n,m in [(1,1),(1,3),(3,1),(3,3),(6,2),(24,12)]:
        diag={**d,'train_days':train[:n],'eval_days':val[:m]}
        source['literal']=diag;assert read()==diag
        result=restrict(original,diag)
        assert result['train_ids']==train and result['validation_ids']==val and result['test_ids']==original['test_ids']
        assert result['train_probabilities']==[1/n]*n+[0.]*(len(train)-n)
        assert original['train_probabilities']==[1/len(train)]*len(train)
        assert result['protocol_sha256']!='original'
        rng=np.random.default_rng(2026+17); observed=rng.choice(train,size=300*n,p=result['train_probabilities'])
        assert set(observed)==set(diag['train_days'])
        if n==1:assert Counter(observed)=={train[0]:300}
        print(f'PASS {n} training / {m} validation days')
    for bad in ({**d,'train_days':[]},{**d,'eval_days':[]},{**d,'train_days':[train[0]]*2},
                {**d,'eval_days':[val[0]]*2},{**d,'train_days':[val[0]],'eval_days':[val[0]]}):
        source['literal']=bad
        try:read()
        except ValueError:pass
        else:raise AssertionError('Invalid configuration accepted')
    for bad in ({**d,'train_days':[val[0]],'eval_days':[val[1]]},
                {**d,'train_days':[train[0]],'eval_days':original['test_ids']}):
        try:restrict(original,bad)
        except ValueError:pass
        else:raise AssertionError('Partition leakage not rejected')
    for p in (HERE/'three_day_config.py',HERE/'three_day_eval.py',HERE/'apply.py',HERE/'test_three_day_native.py'):
        compile(p.read_bytes(),str(p),'exec')
    print('Isolated config/mask/provenance/leakage checks: PASS')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='.')
    m=p.add_mutually_exclusive_group(required=True);m.add_argument('--check',action='store_true');m.add_argument('--apply',action='store_true');m.add_argument('--self-test',action='store_true')
    p.add_argument('--verify',action='store_true',help='Run native focused pytest suite; restore originals on failure')
    a=p.parse_args()
    if a.self_test:self_test();return
    root=Path(a.root).resolve()
    original,changed=plan(root)
    self_test()
    print('Source compatibility and unique anchors: PASS')
    print('\n'.join('CHANGE '+x for x in changed))
    if a.check:return
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    backup=HERE/'backups'/stamp;backup.mkdir(parents=True,exist_ok=False)
    modes={path:(root/path).stat().st_mode & 0o777 for path in original}
    for path,data in original.items():
        dest=backup/path;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data);dest.chmod(modes[path])
    (backup/'installation.json').write_text(json.dumps({'root':str(root),'original_sha256':{k:sha(v) for k,v in original.items()},'installed_sha256':{k:sha(v) for k,v in changed.items()},'new_files':[k for k in changed if k not in original]},indent=2)+'\n')
    touched=[]
    try:
        for path,data in changed.items():
            if path in original and (root/path).read_bytes()!=original[path]:raise RuntimeError('Source changed during installation: '+path)
            if path not in original and (root/path).exists():raise FileExistsError(root/path)
            atomic_write(root/path,data,modes.get(path));touched.append(path)
        if a.verify:
            subprocess.run([sys.executable,'-m','pytest','-q','SB3_workspace/tests/test_native_runtime.py',str(HERE/'test_three_day_native.py')],cwd=root,check=True)
    except BaseException:
        for path in reversed(touched):
            if path in original:atomic_write(root/path,original[path],modes[path])
            else:(root/path).unlink(missing_ok=True)
        print('Installation reverted; backups retained:',backup,file=sys.stderr);raise
    print('Installed. Persistent backups:',backup)
    print('Regenerate physical convergence certificate before any run. No training was executed.')

if __name__=='__main__':main()
