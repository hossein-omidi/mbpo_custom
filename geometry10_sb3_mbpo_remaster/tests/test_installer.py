import importlib.util
from pathlib import Path
import pytest
spec=importlib.util.spec_from_file_location('installer',Path(__file__).resolve().parents[1]/'install.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def fixture():
    return {
        m.AGENT:'class SACAgent:\n    pass\n',
        m.DYN:'''from SAC_workspace.src.agents.sac_agent import mlp

def gaussian_nll(mean, log_std, target):
    return 0

class DynamicsEnsemble:
    def _fit_group(self, nets, optimizers, xtrain, ytrain, xvalid, yvalid, xmean, xstd, ymean, ystd, epochs, patience, batch_size):
        return []
    def fit(self, replay, *, holdout_fraction=.2, max_samples=6000, epochs=12, patience=4, batch_size=256):
        return {}
    def state_dict(self):
        return {}
    def load_state_dict(self, data):
        pass

class StructuredFakeEnv:
    def step(self, states, actions, *, scenario_ids=None, project_to_bounds=False):
        return None
''',
        m.CONFIG:'''class ModelConfig:
    uncertainty_max_std:float|None=None

    def validate(self):
        pass
''',
        m.TRAIN:'''from MBPO_workspace.src.replay import ScenarioReplayBuffer,mix_batches
class MBPOTrainer:
    def __init__(self):
            self.agent = SACAgent(
                device=device,
            )
            self.fake_env = StructuredFakeEnv(self.dynamics, self.env)
    def _fit_and_rollout(self):
        if holdout_scenarios < m.min_holdout_scenarios or train_scenarios < m.min_holdout_scenarios:
            return
        self.latest_model_metrics['model_skill_pass'] = 1
        self.model_pool.add(states[j], actions[j], float(rew[j]), ns[j], bool(dones[j]))
    def train_episode(self):
        with self.history_path.open('a', newline='', encoding='utf-8') as f:
            pass
''',
        m.SAC_TRAIN:'class Trainer:\n    def __init__(self):\n        self.agent = SACAgent(device=device)\n',
        m.AUDIT:"def f():\n    policy = physics + ['SAC_workspace/src/agents/sac_agent.py']\n    for name in ('numpy','pandas','torch','pvlib','gym','scipy'):\n        pass\n"
    }


def test_transforms_compile_for_both_profiles():
    for profile in ('gjs','canonical'):
        out=m.transform(fixture(),profile)
        assert len(out)==9
        for path,b in out.items(): compile(b,path,'exec')
        assert b'SB3SACAgent as SACAgent' in out[m.AGENT]
        assert b'generation=self.dynamics.fit_count' in out[m.TRAIN]
        assert b'env=self.env' in out[m.TRAIN] and b'env=self.env' in out[m.SAC_TRAIN]
        assert (b'gjs_quantile:float|None=0.95' if profile=='gjs' else b'gjs_quantile:float|None=None') in out[m.CONFIG]


def test_reject_unknown_tree_without_writes(tmp_path):
    with pytest.raises(ValueError,match='Source mismatch'): m.plan(tmp_path,'gjs')
    assert not list(tmp_path.iterdir())


def test_fixture_apply_and_repeat(tmp_path,monkeypatch):
    src=fixture(); pins={}
    for path,s in src.items():
        p=tmp_path/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s);pins[path]=m.digest(p.read_bytes())
    p=tmp_path/m.REPLAY;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('old replay\n');pins[m.REPLAY]=m.digest(p.read_bytes())
    monkeypatch.setattr(m,'PINS',pins)
    before={str(p.relative_to(tmp_path)):p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    assert m.main(['--root',str(tmp_path),'--dry-run'])==0
    assert before=={str(p.relative_to(tmp_path)):p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    assert m.main(['--root',str(tmp_path),'--apply'])==0
    assert m.main(['--root',str(tmp_path),'--dry-run'])==0
    (tmp_path/m.AGENT).write_text('unexpected edit')
    assert m.main(['--root',str(tmp_path),'--dry-run'])==1
