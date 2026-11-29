#!/usr/bin/env python3
"""Source-guarded V4 migration to native SAC.learn() with audited Geometry10 reward units."""
from __future__ import annotations
import argparse, ast, hashlib, json, os, sys, tempfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
RECEIPT='.geometry10_sb3_native_v4.json'
V3_RECEIPT='.geometry10_sb3_native_v3.json'
OLD_RECEIPT='.geometry10_sb3_remaster_v1.json'
SAC='SAC_workspace/src/training/trainer.py'
MBPO='MBPO_workspace/src/trainer.py'
AGENT='SAC_workspace/src/agents/sac_agent.py'
CFG='SAC_workspace/src/config/config.py'
AUDIT='mbpo/audit_support.py'
ACTUATOR='mbpo/env/pvlib_physics.py'
ENVIRONMENT='SAC_workspace/src/environment/environment.py'
EVAL='SAC_workspace/src/evaluation/evaluation.py'
MBEVAL='MBPO_workspace/src/evaluation.py'
MODELVAL='MBPO_workspace/workflows/06_model_validation.py'
CHECKS=('check_geometry10_components.py','tests/check_geometry10_components.py')
OLD_IMPORT='from SAC_workspace.src.agents.sac_agent import SACAgent'
NEW_IMPORT='from SB3_workspace.policy import NativePolicy as SACAgent'
PINS={
 SAC:'d63380c2856b3ca150170c9298a6debfd89777fc',
 MBPO:'3f4e783d6834790f1b4be9893214fd4146ac3fb2',
 CFG:'8694e8aab98ef188405fb2a2b028d32a42b7e585',
 AUDIT:'312fb0f0b34452ab52fa873d99acaa8ea1de1cac',
 ACTUATOR:'f5df004cbc31ae0f1cf2b5deb3a522754611160c',
 MBEVAL:'5cbf8e4d6743e8fa7283eac7e003f1e562096b97',
 MODELVAL:'18651ed6175cc8d33b52a911d510c485a706209f',
 'mbpo/geometry10.py':'8786639eba69d7ee0ae94ecc80c0c14c6ea3d89b',
 'MBPO_workspace/src/dynamics.py':'00299b1b5db8f4ac553f25f02b6d3b7be8222a30',
 'MBPO_workspace/src/config.py':'53325de3bc5dad90ea41dac9bfa451e3071b434f',
 'SAC_workspace/src/environment/environment.py':'34fbcdc05ac2368b7c535afeedc1d9e63ab22df1',
 'SAC_workspace/src/training/experiment_protocol.py':'9527bba24833d525b72775b8bc6cdf657a2026d3',
 'mbpo/audit_release.py':'fa763551009cba99be4dc2751b5dceb910cebecc',
 'PV_experiments/representation/training.py':'8e9942eedb21b9e6d9d1213b5b81ed16969b0afb',
 **{p:'28b58fbed3e29f37b443b7f2b29b0c95e658a1f6' for p in CHECKS},
}
# V1 postimage pins obtained from the branch's installation receipt. V2 is not
# required and must not be installed first; this supersedes it.
V1={
 AGENT:'e32915604007ceef6a9efc03f532f74d198dc49a204ed9f02e0180447f4e403e',
 'SAC_workspace/src/agents/sb3_backend.py':'96b0da5896f5db26f1fcbfc059edc8306f4686674c95b16e2eb56bb82847efec',
 'SAC_workspace/src/training/replay_buffer.py':'b497e130c7d34fd2ea6c7b544767c071d128437e00429d06556349622e99f9a5',
 'MBPO_workspace/src/ensemble_tools.py':'2b89ca55e3cdf128db0338d7f1aa00fcd7a9d7e3bd9594cf71be725c6149eb41',
 'MBPO_workspace/src/dynamics.py':'721891920e33b105905e4471d1629ac7e92832f62f20db34eae75f70c6e6e7b4',
 'MBPO_workspace/src/config.py':'0864f80460df26ddffde45f897b805faff622a0baf0c2c4b1054fff663fd8be9',
 SAC:'4b299a106a5f518e9e58201eeee9295d32e47d8005a8af59f0ee4598943f3800',
 AUDIT:'6d61546c758c250dae584b5e4562992cab141a5347a2bb4132ef2421df6e67be',
}


def sha(b): return hashlib.sha256(b).hexdigest()
def blob(b): return hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()

def exactly(s,old,new):
    if s.count(old)!=1: raise ValueError(f'Expected exactly one anchor: {old[:120]!r}; found {s.count(old)}')
    return s.replace(old,new,1)

def node(s,cls,method):
    c=[x for x in ast.parse(s).body if isinstance(x,ast.ClassDef) and x.name==cls]
    if len(c)!=1: raise ValueError(f'Expected unique class {cls}')
    f=[x for x in c[0].body if isinstance(x,ast.FunctionDef) and x.name==method]
    if len(f)!=1: raise ValueError(f'Expected unique method {cls}.{method}')
    return f[0]

def top_function(s,name):
    f=[x for x in ast.parse(s).body if isinstance(x,ast.FunctionDef) and x.name==name]
    if len(f)!=1: raise ValueError(f'Expected unique top-level function {name}')
    return f[0]


def replace_node(s,n,replacement):
    lines=s.splitlines(keepends=True)
    # Python AST byte offsets; audited anchors are ASCII on their boundary lines.
    i,j=n.lineno-1,n.end_lineno-1
    start=len(lines[i].encode()[:n.col_offset].decode()); end=len(lines[j].encode()[:n.end_col_offset].decode())
    return ''.join(lines[:i])+lines[i][:start]+replacement+lines[j][end:]+''.join(lines[j+1:])

def assignment(s,cls,name,replacement):
    f=node(s,cls,'__init__')
    hits=[x for x in ast.walk(f) if isinstance(x,ast.Assign) and len(x.targets)==1 and isinstance(x.targets[0],ast.Attribute) and isinstance(x.targets[0].value,ast.Name) and x.targets[0].value.id=='self' and x.targets[0].attr==name]
    if len(hits)!=1: raise ValueError(f'Expected one initializer for {cls}.{name}')
    return replace_node(s,hits[0],replacement)

def method_body(s,cls,name,body):
    f=node(s,cls,name); lines=s.splitlines(keepends=True)
    lines[f.body[0].lineno-1:f.end_lineno]=['        '+line+'\n' for line in body.splitlines()]
    return ''.join(lines)

def dict_value(s,cls,method,key,replacement):
    f=node(s,cls,method); hits=[]
    for d in ast.walk(f):
        if isinstance(d,ast.Dict):
            hits.extend(v for k,v in zip(d.keys,d.values) if isinstance(k,ast.Constant) and k.value==key)
    if len(hits)!=1: raise ValueError(f'Expected one {cls}.{method}[{key}]')
    return replace_node(s,hits[0],replacement)

def trainer(s,mbpo):
    cls='MBPOTrainer' if mbpo else 'SACTrainer'
    s=exactly(s,OLD_IMPORT,'from SB3_workspace.workflow import attach_native, run_native_episode, restore_replay')
    s=assignment(s,cls,'agent','self.agent = None  # constructed after the scenario protocol')
    for key in ('real_pool','model_pool') if mbpo else ('buffer',):
        s=assignment(s,cls,key,f'self.{key} = None  # bound to native SB3 replay')
    anchor='            bind_run(self.outdir, resume is not None, self.env.resolved_mdp)'
    s=exactly(s,anchor,f'            attach_native(self, device, mbpo={mbpo})\n'+anchor)
    s=method_body(s,cls,'train_episode',f'return run_native_episode(self, mbpo={mbpo})')
    s=dict_value(s,cls,'save','scenario_rng','self.native_env.checkpoint_rng()[0]')
    s=dict_value(s,cls,'save','env_rng' if mbpo else 'environment_rng','self.native_env.checkpoint_rng()[1]')
    s=dict_value(s,cls,'save','torch_cuda_rng',"torch.cuda.get_rng_state_all() if self.agent.device.type == 'cuda' else None")
    if mbpo:
        s=exactly(s,'        self.real_pool.load_state_dict(ck[\'real_pool\'])\n        self.model_pool.load_state_dict(ck[\'model_pool\'])',"        restore_replay(self, ck['sb3_replay'], True)\n        if len(self.real_pool) != ck['real_pool']['count'] or len(self.model_pool) != ck['model_pool']['count']:\n            raise ValueError('Native replay and scientific exports disagree')")
        s=exactly(s,"            'agent': self.agent.state_dict(), 'dynamics': self.dynamics.state_dict(),", "            'agent': self.agent.state_dict(), 'dynamics': self.dynamics.state_dict(),\n            'sb3_replay': self.agent.replay_state(),")
        s=exactly(s,"        with torch.no_grad():\n            inputs = torch.as_tensor(states, dtype=torch.float32, device=self.agent.device)\n            actions, _ = self.agent.actor(inputs, with_logprob=False)\n            actions = actions.cpu().numpy().astype(np.float32)","        actions = self.agent.act(states, deterministic=False)")
        s=exactly(s,'seed_all(int(seed))','seed_all(int(seed), device=device)')
        s=exactly(s,"if torch.cuda.is_available() and ck['torch_cuda_rng'] is not None:","if self.agent.device.type == 'cuda' and ck['torch_cuda_rng'] is not None:")
        # The old mixing routine remains for archival tests, not the learner.
        s=exactly(s,'from MBPO_workspace.src.replay import ScenarioReplayBuffer,mix_batches\n','')
    else:
        s=dict_value(s,cls,'save','replay','self.agent.replay_state()')
        s=exactly(s,"        self.buffer.load_state_dict(ckpt['replay'])","        restore_replay(self, ckpt['replay'], False)")
        s=exactly(s,'def seed_all(seed):','def seed_all(seed, device=\'cpu\'):')
        s=exactly(s,'    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)',"    if torch.device(device).type == 'cuda': torch.cuda.manual_seed_all(seed)")
        s=exactly(s,'        seed_all(seed)','        seed_all(seed, device=device)')
        s=exactly(s,"if torch.cuda.is_available() and ckpt.get('torch_cuda_rng') is not None:","if self.agent.device.type == 'cuda' and ckpt.get('torch_cuda_rng') is not None:")
        s=exactly(s,'from SAC_workspace.src.training.replay_buffer import ReplayBuffer\n','')
    return s


def linear_angle_actuator_source(source):
    old = top_function(source, 'actuator_movement_cost_kwh')
    body = '''def actuator_movement_cost_coefficients_kwh_per_degree(
        actuator_power_w=DEFAULT_ACTUATOR_POWER_W,
        slew_rate_tilt_deg_s=DEFAULT_SLEW_RATE_TILT_DEG_S,
        slew_rate_azimuth_deg_s=DEFAULT_SLEW_RATE_AZIMUTH_DEG_S,
        scale=1.0):
    """Constant actuator-energy coefficients [kWh/degree].

    The dimensionless scale is the movement-cost gain. The decision interval
    is deliberately absent: a given angular displacement has the same motor
    energy cost regardless of the controller's sampling interval.
    """
    values = np.asarray([actuator_power_w, slew_rate_tilt_deg_s,
                         slew_rate_azimuth_deg_s, scale], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Non-finite actuator coefficient input')
    power, tilt_rate, azimuth_rate, gain = values
    if power <= 0 or tilt_rate <= 0 or azimuth_rate <= 0 or gain < 0:
        raise ValueError('Actuator power/rates must be positive; gain nonnegative')
    joules_per_kwh = 3.6e6
    return (float(gain * power / (joules_per_kwh * tilt_rate)),
            float(gain * power / (joules_per_kwh * azimuth_rate)))


def actuator_movement_cost_kwh(
        delta_tilt_deg,
        delta_azimuth_deg,
        actuator_power_w=DEFAULT_ACTUATOR_POWER_W,
        slew_rate_tilt_deg_s=DEFAULT_SLEW_RATE_TILT_DEG_S,
        slew_rate_azimuth_deg_s=DEFAULT_SLEW_RATE_AZIMUTH_DEG_S,
        scale=1.0):
    """Linear, time-invariant motor energy cost [kWh] for angular travel.

    C_move = k_tilt*abs(delta_tilt) + k_azimuth*abs(delta_azimuth).
    Coefficients are calibrated from motor power and axis slew rates. The
    interval length is used separately for physical feasibility and PV energy,
    never to scale this per-transition movement cost.
    """
    movement = np.asarray([delta_tilt_deg, delta_azimuth_deg], dtype=float)
    if not np.isfinite(movement).all():
        raise ValueError('Non-finite actuator movement input')
    k_tilt, k_azimuth = actuator_movement_cost_coefficients_kwh_per_degree(
        actuator_power_w, slew_rate_tilt_deg_s, slew_rate_azimuth_deg_s, scale)
    return float(k_tilt * abs(movement[0]) + k_azimuth * abs(movement[1]))
'''
    return replace_node(source, old, body)

def transform(src):
    out={SAC:trainer(src[SAC],False), MBPO:trainer(src[MBPO],True)}
    out[CFG]=exactly(src[CFG],"            'min_alpha': float(skeleton['min_alpha']),","            'min_alpha': None, 'training_backend': 'geometry10_sb3_native_learn_v4',")
    out[ACTUATOR]=linear_angle_actuator_source(src[ACTUATOR])
    out[ENVIRONMENT]=exactly(
        src[ENVIRONMENT],
        "            'movement_penalty': value('movement_penalty'),",
        "            'movement_penalty': value('movement_penalty'),\n"
        "            'movement_cost_contract': 'linear_angle_energy_per_degree_v1',\n"
        "            'movement_cost_coefficients_kwh_per_degree': {\n"
        "                'tilt': float(value('movement_penalty') * value('actuator_power_w') / (3.6e6 * value('slew_rate_tilt_deg_s'))),\n"
        "                'azimuth': float(value('movement_penalty') * value('actuator_power_w') / (3.6e6 * value('slew_rate_azimuth_deg_s'))),\n"
        "            },")
    out[AGENT]=exactly(src[AGENT],'from SAC_workspace.src.agents.sb3_backend import SB3SACAgent as SACAgent','from SB3_workspace.policy import NativePolicy as SACAgent')
    # Actual evaluation loaders use a prediction/serialization-only adapter.
    for p in (EVAL,MBEVAL,MODELVAL):
        out[p]=exactly(src[p],OLD_IMPORT,NEW_IMPORT)
    s=src[AUDIT]
    s=exactly(s,"    policy = physics + ['SAC_workspace/src/agents/sac_agent.py', 'SAC_workspace/src/agents/sb3_backend.py', 'MBPO_workspace/src/ensemble_tools.py']", "    policy = physics + ['SB3_workspace/'+name+'.py' for name in ('__init__','env','replay','policy','workflow')] + ['SAC_workspace/src/agents/sac_agent.py', 'SAC_workspace/src/evaluation/evaluation.py', 'MBPO_workspace/src/evaluation.py', 'MBPO_workspace/src/ensemble_tools.py']")
    out[AUDIT]=s
    for p in (HERE/'payload'/'SB3_workspace').glob('*.py'):
        out['SB3_workspace/'+p.name]=p.read_text()
    out['SB3_workspace/tests/test_native_runtime.py']=(HERE/'tests/test_native_runtime.py').read_text()
    for p in CHECKS:
        depth=0 if p==CHECKS[0] else 1
        out[p] = f'''"""Active Geometry10 SB3 component gate; historical checks remain in the base commit."""
from pathlib import Path
import sys
import pytest
ROOT=Path(__file__).resolve().parents[{depth}]
sys.path.insert(0,str(ROOT))
if __name__=='__main__':
    raise SystemExit(pytest.main(['-q',str(ROOT/'SB3_workspace/tests/test_native_runtime.py')]))
'''
    for p,s in out.items(): compile(s,p,'exec')
    # No training loop is allowed to call the deprecated update interface.
    for p in (SAC,MBPO):
        tree=ast.parse(out[p]); forbidden=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('update','step','sample') and isinstance(n.func.value,ast.Attribute) and n.func.value.attr in ('agent','env','buffer','real_pool')]
        if forbidden: raise ValueError(f'Old RL collection/update remains in {p}')
    return {p:s.encode() for p,s in out.items()}


def safe(root,p):
    f=root/p
    if f.is_symlink() or not f.resolve().is_relative_to(root): raise ValueError(f'Unsafe source path {p}')
    return f

def atomic(f,b):
    f.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=f.parent,prefix='.native-v4-')
    try:
        with os.fdopen(fd,'wb') as stream: stream.write(b); stream.flush(); os.fsync(stream.fileno())
        if f.exists(): os.chmod(tmp,f.stat().st_mode & 0o777)
        os.replace(tmp,f)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def plan(root):
    receipt=safe(root,RECEIPT)
    if receipt.exists():
        data=json.loads(receipt.read_text())
        if data.get('schema')!=1 or data.get('backend')!='geometry10_sb3_native_learn_v4': raise ValueError('Invalid native receipt')
        for p,h in data['postimages'].items():
            if sha(safe(root,p).read_bytes())!=h: raise ValueError(f'Installed source changed: {p}')
        for p,h in data['unchanged'].items():
            if sha(safe(root,p).read_bytes())!=h: raise ValueError(f'Unchanged dependency changed: {p}')
        return {},{},True
    if safe(root,V3_RECEIPT).exists():
        raise ValueError('A V3 receipt is already installed. V4 must be applied to the canonical V1 tree, not layered over V3.')
    old=json.loads(safe(root,OLD_RECEIPT).read_text())
    if old.get('schema')!=1 or old.get('profile')!='canonical': raise ValueError('Expected canonical V1; this patch does not change model-uncertainty profile')
    required=set(PINS)|set(V1)|{AGENT,EVAL,MBEVAL,MODELVAL,SAC,MBPO,CFG,AUDIT,ACTUATOR,ENVIRONMENT}
    src={}; raw={}
    for p in sorted(required):
        f=safe(root,p)
        if not f.is_file(): raise ValueError(f'Missing active local dependency: {p}. The remote snapshot omits the SAC evaluator; obtain the actual local file first.')
        b=f.read_bytes()
        # V1 postimages take precedence for paths modified by the installed V1
        # patch. Checking their old Git blob first makes a valid V1 tree fail.
        if p in V1:
            if sha(b)!=V1[p]: raise ValueError(f'V1 source fingerprint mismatch: {p}; do not apply Target Contract V2 or V3 first')
        elif p in PINS:
            if blob(b)!=PINS[p]: raise ValueError(f'Git source fingerprint mismatch: {p}; expected base SB3 commit 65cfd5d')
        if p in old['postimages'] and sha(b)!=old['postimages'][p]: raise ValueError(f'V1 installation receipt mismatch: {p}')
        raw[p]=b;src[p]=b.decode('utf-8')
    # Local-only evaluator must be present and have a recognizable loader.
    tree=ast.parse(src[EVAL]); funcs=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='load_agent']
    if len(funcs)!=1 or 'load_state_dict(' not in ast.get_source_segment(src[EVAL],funcs[0]): raise ValueError('Local SAC evaluation loader differs; inspect it before migration')
    out=transform(src)
    for p in out:
        if p not in raw and safe(root,p).exists(): raise ValueError(f'New module already exists: {p}')
    return out,raw,False

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=HERE.parent)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--dry-run',action='store_true');g.add_argument('--apply',action='store_true');a=p.parse_args(argv);root=a.root.resolve()
    try:
        out,raw,installed=plan(root)
        if installed: print('Already installed: native V4 receipt and unchanged dependencies match.');return 0
        print('Validated canonical V1 postimages, untouched base-commit fingerprints and local evaluator anchor. Proposed files compile:')
        for p,b in out.items(): print(f'  {"replace" if p in raw else "create "} {p} {sha(b)[:16]}')
        print('Preserved simulator, scenario protocol, dynamics, model gate, scientific reports. Native Adam/entropy/replay/learn; no alpha floor or SAC clipping.')
        if a.dry_run: print('DRY RUN ONLY.');return 0
        if any(safe(root,p).read_bytes()!=b for p,b in raw.items()): raise ValueError('Concurrent source change')
        written=[]
        try:
            for p,b in out.items(): atomic(safe(root,p),b);written.append(p)
            rec={'schema':1,'backend':'geometry10_sb3_native_learn_v4','base_commit':'65cfd5da23c6ef6c54c02829aca0f5eb8ae1d07b','postimages':{p:sha(b) for p,b in out.items()},'unchanged':{p:sha(b) for p,b in raw.items() if p not in out}}
            atomic(safe(root,RECEIPT),(json.dumps(rec,indent=2)+'\n').encode());written.append(RECEIPT)
        except BaseException:
            for p in reversed(written):
                f=safe(root,p)
                if p in raw: atomic(f,raw[p])
                else: f.unlink(missing_ok=True)
            raise
        print('APPLIED. Use new experiment IDs and the V4 acceptance tests. V1 receipt is historical; do not rerun V1/V2 installers.')
        return 0
    except (OSError,ValueError,KeyError,SyntaxError) as e:
        print('ERROR:',e,file=sys.stderr);return 1

if __name__=='__main__': raise SystemExit(main())
