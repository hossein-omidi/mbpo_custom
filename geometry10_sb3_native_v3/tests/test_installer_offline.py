"""Installer and static-contract tests. No SB3 or physical dataset required."""
import ast
import importlib.util
import json
from pathlib import Path
import pytest

P=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('native_installer',P/'install.py')
ins=importlib.util.module_from_spec(spec);spec.loader.exec_module(ins)


def fixture_sources():
    sac='''import torch
from SAC_workspace.src.agents.sac_agent import SACAgent
from SAC_workspace.src.training.replay_buffer import ReplayBuffer

def seed_all(seed):
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

class SACTrainer:
    def __init__(self,cfg,outdir,seed=0,device='cpu',resume=None):
        seed_all(seed)
        try:
            self.agent = SACAgent(
                device=device, env=self.env)
            self.buffer = ReplayBuffer(256,seed=seed)
            bind_run(self.outdir, resume is not None, self.env.resolved_mdp)
        except Exception:
            raise
    def train_episode(self):
        for i in range(195):
            self.env.step(self.agent.act(None))
            self.agent.update(self.buffer.sample(256))
    def save(self):
        data={'scenario_rng': self.scenario_rng.bit_generator.state,
              'torch_cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
              'environment_rng': self.env.unwrapped.np_random.get_state()
                  if hasattr(self.env.unwrapped.np_random, 'get_state')
                  else self.env.unwrapped.np_random.bit_generator.state,
              'replay': self.buffer.state_dict()}
        return data
    def load(self,ckpt):
        self.buffer.load_state_dict(ckpt['replay'])
        if torch.cuda.is_available() and ckpt.get('torch_cuda_rng') is not None:
            pass
'''
    mbpo='''import torch
import numpy as np
from SAC_workspace.src.agents.sac_agent import SACAgent
from MBPO_workspace.src.replay import ScenarioReplayBuffer,mix_batches
class MBPOTrainer:
    def __init__(self,cfg,outdir,seed=0,device='cpu',resume=None):
        seed_all(int(seed))
        try:
            self.agent = SACAgent(device=device,env=self.env)
            self.real_pool = ScenarioReplayBuffer(capacity=256)
            self.model_pool = ReplayBuffer(capacity=20)
            bind_run(self.outdir, resume is not None, self.env.resolved_mdp)
        except Exception:
            raise
    def _fit_and_rollout(self):
        with torch.no_grad():
            inputs = torch.as_tensor(states, dtype=torch.float32, device=self.agent.device)
            actions, _ = self.agent.actor(inputs, with_logprob=False)
            actions = actions.cpu().numpy().astype(np.float32)
    def train_episode(self):
        self.env.step(self.agent.act(None))
        self.agent.update(self.real_pool.sample(256))
    def save(self):
        ck={
            'scenario_rng': self.scenario_rng.bit_generator.state,
            'agent': self.agent.state_dict(), 'dynamics': self.dynamics.state_dict(),
            'torch_cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            'env_rng': rng.get_state() if hasattr(rng, 'get_state') else rng.bit_generator.state,
        }
        return ck
    def load(self,ck):
        self.real_pool.load_state_dict(ck['real_pool'])
        self.model_pool.load_state_dict(ck['model_pool'])
        if torch.cuda.is_available() and ck['torch_cuda_rng'] is not None:
            pass
'''
    out={ins.SAC:sac,ins.MBPO:mbpo,ins.CFG:"def f(skeleton):\n    algo = {\n            'min_alpha': float(skeleton['min_alpha']),\n    }\n    return algo\n",ins.AGENT:'class LegacySACAgent: pass\nfrom SAC_workspace.src.agents.sb3_backend import SB3SACAgent as SACAgent\n',ins.AUDIT:"def f(physics):\n    policy = physics + ['SAC_workspace/src/agents/sac_agent.py', 'SAC_workspace/src/agents/sb3_backend.py', 'MBPO_workspace/src/ensemble_tools.py']\n    return policy\n"}
    for p in (ins.EVAL,ins.MBEVAL,ins.MODELVAL):out[p]=ins.OLD_IMPORT+'\ndef load_agent(state):\n    a=SACAgent();a.load_state_dict(state);return a\n'
    for p in set(ins.PINS)|set(ins.V1):out.setdefault(p,'# fixture dependency\n')
    return out


def test_transform_native_source_contract():
    out=ins.transform(fixture_sources())
    for p in (ins.SAC,ins.MBPO):
        s=out[p].decode();assert 'run_native_episode(self, mbpo=' in s
        assert 'self.agent.update(' not in s and 'self.env.step(' not in s
        assert 'self.native_env.checkpoint_rng()' in s
    assert "'min_alpha': None" in out[ins.CFG].decode()
    native=(P/'payload/SB3_workspace/workflow.py').read_text()
    assert 'model.learn(' in native and 'model.train(' not in native
    tree=ast.parse((P/'payload/SB3_workspace/policy.py').read_text())
    assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('backward','step','clip_grad_norm_') for n in ast.walk(tree))


def test_install_fixture_and_repeat_and_reject(tmp_path,monkeypatch):
    src=fixture_sources();raw={p:s.encode() for p,s in src.items()}
    for p,b in raw.items():
        f=tmp_path/p;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(b)
    monkeypatch.setattr(ins,'PINS',{p:ins.blob(b) for p,b in raw.items() if p in ins.PINS})
    monkeypatch.setattr(ins,'V1',{p:ins.sha(b) for p,b in raw.items() if p in ins.V1})
    (tmp_path/ins.OLD_RECEIPT).write_text(json.dumps({'schema':1,'profile':'canonical','postimages':ins.V1}))
    assert ins.main(['--root',str(tmp_path),'--dry-run'])==0
    assert all((tmp_path/p).read_bytes()==b for p,b in raw.items())
    assert ins.main(['--root',str(tmp_path),'--apply'])==0
    assert ins.main(['--root',str(tmp_path),'--dry-run'])==0
    (tmp_path/ins.SAC).write_text('# unexpected edit\n')
    assert ins.main(['--root',str(tmp_path),'--dry-run'])==1


def test_missing_local_evaluator_fails_closed(tmp_path,monkeypatch):
    src=fixture_sources();raw={p:s.encode() for p,s in src.items()}
    for p,b in raw.items():
        if p==ins.EVAL:continue
        f=tmp_path/p;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(b)
    monkeypatch.setattr(ins,'PINS',{p:ins.blob(b) for p,b in raw.items() if p in ins.PINS})
    monkeypatch.setattr(ins,'V1',{p:ins.sha(b) for p,b in raw.items() if p in ins.V1})
    (tmp_path/ins.OLD_RECEIPT).write_text(json.dumps({'schema':1,'profile':'canonical','postimages':ins.V1}))
    assert ins.main(['--root',str(tmp_path),'--apply'])==1
    assert not (tmp_path/ins.RECEIPT).exists()
