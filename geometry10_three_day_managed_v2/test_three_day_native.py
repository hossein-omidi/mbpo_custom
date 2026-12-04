"""Focused tests using the repository's real native PVEnv adapter and fixture."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import numpy as np
import pytest
from SB3_workspace.env import PVEnv
from SAC_workspace.src.training.experiment_protocol import restrict_three_day_protocol,canonical_json_sha256
from SAC_workspace.src.config.config import read_three_day_diagnostic


@pytest.mark.parametrize('n,m',[(1,1),(1,3),(3,1),(3,3),(6,2),(24,12)])
def test_active_config_and_protocol_mask(n,m):
    from datetime import date,timedelta
    d=read_three_day_diagnostic()
    # Use synthetic lists regardless of the user's active dates or disabled mode.
    train=[str(date(2020,1,1)+timedelta(days=i)) for i in range(25)]
    val=[str(date(2021,1,1)+timedelta(days=i)) for i in range(12)]
    d={**(d or {'settings':'reference','fixed_draw':0,'fixed_initial_orientation':True}),
       'train_days':train[:n],'eval_days':val[:m]}
    body=dict(train_ids=train,validation_ids=val,test_ids=['2024-03-01'],train_probabilities=[1/len(train)]*len(train))
    body['protocol_sha256']=canonical_json_sha256(body)
    masked=restrict_three_day_protocol(body,d)
    assert masked['train_probabilities']==[1/n]*n+[0.]*(len(train)-n)
    assert body['train_probabilities']==[1/len(train)]*len(train)
    assert masked['test_ids']==body['test_ids'] and masked['validation_ids']==val
    with pytest.raises(ValueError):restrict_three_day_protocol(body,{**d,'train_days':[val[0]]})
    with pytest.raises(ValueError):restrict_three_day_protocol(body,{**d,'eval_days':[]})


def test_native_iid_and_fixed_draw_checkpoint_reset():
    p=Path('SB3_workspace/tests/test_native_runtime.py').resolve()
    spec=importlib.util.spec_from_file_location('native_fixture_three_day',p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    class Physical(mod.Physical):
        def reset(self,scenario_id=None,realization_id=None):
            self.draw=realization_id
            return super().reset(scenario_id=scenario_id,realization_id=realization_id)
    physical=Physical();physical.seed(7)
    protocol={'train_ids':['a','b','c','excluded'],'train_probabilities':[1/3]*3+[0.],
              'three_day_diagnostic':{'fixed_draw':0}}
    rng=np.random.default_rng(2043);env=PVEnv(physical,protocol,rng)
    reference=np.random.default_rng(2043)
    for _ in range(30):
        obs,info=env.reset();expected=reference.choice(protocol['train_ids'],p=protocol['train_probabilities'])
        assert info['scenario_id']==expected and physical.draw==0
    before=env.checkpoint_rng()
    restored=Physical();restored.seed(7);restored.np_random.set_state(before[1])
    rr=np.random.default_rng();rr.bit_generator.state=deepcopy(before[0])
    new=PVEnv(restored,protocol,rr)
    obs2,info2=new.reset();assert info2==info and np.array_equal(obs2,obs)
    assert restored.draw==0
    # Disabled mode is still the original random-weather reset contract.
    raw=PVEnv(Physical(),{'train_ids':['a'],'train_probabilities':[1.]},np.random.default_rng(1))
    raw.reset();assert raw.physical.draw is None


@pytest.mark.parametrize("n",[1,3,6])
def test_native_learner_auto_reset_restricted_iid(n):
    p=Path('SB3_workspace/tests/test_native_runtime.py').resolve()
    spec=importlib.util.spec_from_file_location('native_fixture_three_day_learn',p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    class Physical(mod.Physical):
        def __init__(self):self.resets=[];super().__init__()
        def reset(self,scenario_id=None,realization_id=None):
            self.resets.append((scenario_id,realization_id))
            return super().reset(scenario_id=scenario_id,realization_id=realization_id)
    from SB3_workspace.policy import NativePolicy
    import torch
    torch.manual_seed(7);np.random.seed(7)
    p=Physical();p.seed(7)
    protocol={'train_ids':[str(i) for i in range(n)]+['excluded'],'train_probabilities':[1/n]*n+[0.],
              'three_day_diagnostic':{'fixed_draw':0}}
    env=PVEnv(p,protocol,np.random.default_rng(2043))
    agent=NativePolicy(env=env,hidden_sizes=(8,8),replay_size=32,start_steps=2,batch_size=2,updates_per_step=1)
    agent.model.action_space.seed(7)
    for _ in range(6):agent.model.learn(3,reset_num_timesteps=False)
    assert agent.model.num_timesteps==18 and agent.updates==16 and env.steps==0
    assert len(p.resets)==7  # six completed episodes and one pending reset
    rng=np.random.default_rng(2043)
    assert p.resets==[(rng.choice(protocol['train_ids'],p=protocol['train_probabilities']),0) for _ in range(7)]
