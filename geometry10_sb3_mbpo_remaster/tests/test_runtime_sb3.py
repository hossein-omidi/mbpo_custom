"""Run from the actual patched repository. Missing dependencies are errors, not skips."""
import copy
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.env_checker import check_env
from SAC_workspace.src.agents.sac_agent import SACAgent
from SAC_workspace.src.agents.sb3_backend import PVGymnasiumAdapter, BACKEND
from SAC_workspace.src.training.replay_buffer import ReplayBuffer
from MBPO_workspace.src.replay import mix_batches


def obs(tau): return np.asarray([.3,.2,.04,.5,0.,1.,.2,0.,1.,tau],np.float32)

def batch(n=32):
    s=np.tile(obs(1/195),(n,1));sn=np.tile(obs(0),(n,1));a=np.zeros((n,2),np.float32)
    return dict(states=s,next_states=sn,actions=a,rewards=np.full((n,1),.01,np.float32),dones=np.ones((n,1),np.float32))


def test_actual_native_sac_update_and_checkpoint():
    torch.manual_seed(123)
    agent=SACAgent(hidden_sizes=(16,16)); assert isinstance(agent.model,SAC)
    b=batch(); torch.testing.assert_close(agent.compute_target(b),torch.ones((32,1)))
    before=copy.deepcopy(agent.actor.state_dict()); original=b['rewards'].copy();metrics=agent.update(b)
    assert agent.updates==1 and all(np.isfinite(list(metrics.values()))) and agent.alpha>=agent.min_alpha
    assert abs(metrics['target_mean']-1.)<1e-6
    assert any(not torch.equal(v,before[k]) for k,v in agent.actor.state_dict().items())
    np.testing.assert_array_equal(b['rewards'],original)
    state=copy.deepcopy(agent.state_dict()); assert state['backend']==BACKEND
    rng=torch.get_rng_state(); a=agent.update(b)
    other=SACAgent(hidden_sizes=(16,16));other.load_state_dict(state)
    torch.set_rng_state(rng); c=other.update(b)
    for k in a: np.testing.assert_allclose(a[k],c[k],rtol=1e-5,atol=1e-7)
    np.testing.assert_allclose(agent.act(obs(1),True),other.act(obs(1),True))
    with torch.no_grad(): other.log_alpha.fill_(-20)
    other._project_alpha_floor(); assert other.alpha>=other.min_alpha-1e-9


def test_native_replay_generation_and_mixing():
    real,model=ReplayBuffer(16,seed=1),ReplayBuffer(8,seed=2)
    for i in range(16): real.add(obs(1/195),np.zeros(2),.01,obs(0),True)
    for i in range(12): model.add(obs(1/195),np.zeros(2),.02,obs(0),True,generation=i//3)
    assert len(model)==8 and model.prune_before_generation(3)==5 and len(model)==3
    b,nr,nm=mix_batches(real,model,8,.5,np.random.default_rng(5)); assert (nr,nm)==(5,3)
    assert (b['rewards']==np.float32(.02)).sum()==3
    saved=model.state_dict(); cloned=ReplayBuffer(8);cloned.load_state_dict(saved)
    for k,v in model.sample(3).items():
        assert v.shape[0]==3
    assert cloned.count==3 and np.all(cloned.generations[:3]==3)
    assert len(real)==16 and np.all(real.generations[:16]==-1)


def test_gymnasium_adapter_mock():
    import gymnasium as gym
    from mbpo.geometry10 import LOW,HIGH
    class Physical:
        observation_space=gym.spaces.Box(LOW,HIGH,dtype=np.float32)
        action_space=gym.spaces.Box(-1.,1.,(2,),dtype=np.float32)
        def seed(self,s): self.rng=np.random.default_rng(s)
        def reset(self,**kw): return obs(1/195)
        def step(self,a): return obs(0),.01,True,{'energy_kwh':.01,'movement_cost':0.}
    e=PVGymnasiumAdapter(Physical());check_env(e,warn=True)
    s,_=e.reset(seed=5);ns,r,term,trunc,info=e.step(np.zeros(2,np.float32));assert term and not trunc and r==.01
