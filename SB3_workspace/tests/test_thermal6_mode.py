"""Thermal6: real observation projection, native SB3 replay and scheduling contracts."""
from types import SimpleNamespace
import numpy as np
import pytest
from mbpo.geometry10 import build, POWER_NORM
from SB3_workspace.env import (THERMAL6, project_policy_observation, PVEnv,
                                check_policy_observation)
from SB3_workspace.policy import NativePolicy
from SB3_workspace.tests.test_native_runtime import Physical
from SB3_workspace.tests.test_day_block_schedule_v2 import base, settings
from SAC_workspace.src.training.experiment_protocol import configure_training_blocks, DayBlockSchedule


def test_thermal6_projection_no_solar_or_clock_leakage():
    env=SimpleNamespace(unwrapped=SimpleNamespace(power_model='pvwatts_sapm',
        _last_power_result=SimpleNamespace(power_w=100.,cell_temperature_c=45.)))
    a=build(500,100,100,45,180,60,90,1.)
    b=build(500,100,100,45,180,80,250,0.)
    x=project_policy_observation(env,a,THERMAL6)
    np.testing.assert_allclose(x,[.25,.05,.05,.5,0.,.2],atol=1e-6)
    np.testing.assert_array_equal(x,project_policy_observation(env,b,THERMAL6))
    assert x.dtype==np.float32 and x.shape==(6,)
    for az, expected in [(45.,-1.),(180.,0.),(315.,1.)]:
        y=project_policy_observation(env,build(500,100,100,45,az,60,90,1.),THERMAL6)
        assert y[4]==pytest.approx(expected,abs=1e-6)
    env.unwrapped._last_power_result.cell_temperature_c=-15.
    assert project_policy_observation(env,a,THERMAL6)[5]==pytest.approx(-.4)
    env.unwrapped._last_power_result.power_w=120.
    with pytest.raises(ValueError):project_policy_observation(env,a,THERMAL6)
    env.unwrapped._last_power_result.power_w=100.
    env.unwrapped._last_power_result.cell_temperature_c=None
    with pytest.raises(ValueError):project_policy_observation(env,a,THERMAL6)
    with pytest.raises(ValueError):check_policy_observation(a,THERMAL6)


class ThermalPhysical(Physical):
    power_model='pvwatts_sapm'
    def reset(self,*args,**kwargs):
        s=super().reset(*args,**kwargs)
        self._last_power_result=SimpleNamespace(power_w=float(s[2])*POWER_NORM,cell_temperature_c=10.)
        return s
    def step(self,a):
        s,r,d,i=super().step(a)
        self._last_power_result=SimpleNamespace(power_w=float(s[2])*POWER_NORM,cell_temperature_c=10.+self.i)
        i=dict(i,cell_temperature_c=self._last_power_result.cell_temperature_c)
        return s,r,d,i


def test_native_sac_thermal6_terminal_replay_and_checkpoint():
    p=ThermalPhysical()
    e=PVEnv(p,observation_mode=THERMAL6)
    a=NativePolicy(env=e,observation_mode=THERMAL6,hidden_sizes=(8,8),
                   replay_size=32,start_steps=0,batch_size=2,updates_per_step=1)
    assert a.model.observation_space.shape==(6,)
    a.model.learn(total_timesteps=3,reset_num_timesteps=False)
    rb=a.model.replay_buffer
    assert rb.size()==3 and a.updates==3
    assert rb.observations.shape[-1]==6
    np.testing.assert_array_equal(rb.dones[:3,0],[0,0,1])
    assert not rb.timeouts[:3,0].any()
    # Terminal cell temperature is 13 C, not 10 C from SB3's automatic reset.
    assert rb.next_observations[2,0,5]==pytest.approx(-.12)
    np.testing.assert_allclose(rb.next_observations[:2,0],rb.observations[1:3,0])
    assert a.actor.latent_pi[0].in_features==6
    assert a.model.critic.q_networks[0][0].in_features==8
    saved=a.state_dict()
    restored=NativePolicy(observation_mode=THERMAL6,hidden_sizes=(8,8))
    restored.load_state_dict(saved)
    restored.load_replay_state(a.replay_state())
    np.testing.assert_allclose(restored.act(rb.observations[0,0],True),a.act(rb.observations[0,0],True))
    with pytest.raises(ValueError):NativePolicy(hidden_sizes=(8,8)).load_state_dict(saved)
    with pytest.raises(ValueError):NativePolicy(env=e,observation_mode=THERMAL6,mbpo_kwargs={})


def test_single_day_and_interleaving_existing_scheduler():
    old=base(5); chosen=old['train_ids'][:3]
    p=configure_training_blocks(old,settings(focus=1,rehearsal=0,focus_ids=chosen[:1]))
    s=DayBlockSchedule(p,0)
    assert all(s.at(i)[0]==chosen[0] for i in (0,1,100,300))
    p=configure_training_blocks(old,settings(focus=1,rehearsal=0,focus_ids=chosen))
    s=DayBlockSchedule(p,0); fresh=DayBlockSchedule(p,0)
    days=[s.at(i)[0] for i in range(900)]
    from collections import Counter
    assert Counter(days)==dict.fromkeys(chosen,300)
    assert all(set(days[i:i+3])==set(chosen) for i in range(0,900,3))
    assert all(days[i]!=days[i-1] for i in range(1,len(days)))
    assert all(fresh.at(i)[0]==days[i] for i in (899,0,17,300))
    assert p['validation_ids']==old['validation_ids'] and p['test_ids']==old['test_ids']
    with pytest.raises(ValueError):configure_training_blocks(old,settings(focus=1,rehearsal=0,focus_ids=old['test_ids']))


def test_thermal6_step_rejects_temperature_metadata_mismatch():
    class BadThermalPhysical(ThermalPhysical):
        def step(self,a):
            s,r,d,i=super().step(a)
            i['cell_temperature_c']+=20.
            return s,r,d,i
    e=PVEnv(BadThermalPhysical(),observation_mode=THERMAL6)
    e.reset()
    with pytest.raises(RuntimeError,match='boundary temperature metadata'):
        e.step(np.zeros(2,dtype=np.float32))


def test_managed_thermal6_resume_across_day_switch(tmp_path):
    """Native collection/optimizer, managed callback, replay and schedule recovery."""
    from copy import deepcopy
    import torch
    from SB3_workspace.workflow import run_native_episode, restore_replay, restore_exploration_rng
    class Fixture(ThermalPhysical):
        randomize_initial_orientation=True
    old=base(5); chosen=old['train_ids'][:3]
    protocol=configure_training_blocks(old,settings(focus=1,rehearsal=0,
        draw=None,pose=False,focus_ids=chosen))
    def make(path):
        e=PVEnv(Fixture(),protocol,np.random.default_rng(17),schedule_seed=7,
                observation_mode=THERMAL6)
        a=NativePolicy(env=e,observation_mode=THERMAL6,hidden_sizes=(8,8),
                       replay_size=32,start_steps=4,batch_size=2,updates_per_step=1)
        a.model.action_space.seed(36)
        return SimpleNamespace(agent=a,native_env=e,env=e.physical,epoch=0,env_steps=0,
            cfg=SimpleNamespace(algo=dict(start_steps=4,updates_per_step=1,batch_size=2)),
            _episode_path=path)
    torch.manual_seed(71);np.random.seed(71)
    owner=make(tmp_path/'original.csv');a=owner.agent;e=owner.native_env
    first=[run_native_episode(owner,False) for _ in range(2)]
    archive=a.state_dict();replay=a.replay_state()
    sr,pr=e.checkpoint_rng();explore=deepcopy(a.model.action_space.np_random.bit_generator.state)
    tr=torch.get_rng_state();nr=np.random.get_state()
    later=[run_native_episode(owner,False) for _ in range(2)]
    expected={k:v.clone() for k,v in a.model.policy.state_dict().items()}
    restored=make(tmp_path/'restored.csv');b=restored.agent;e2=restored.native_env
    b.load_state_dict(archive);restore_replay(restored,replay,False)
    restored.epoch=2;restored.env_steps=6
    assert e2.completed_episodes==2
    e2.scenario_rng.bit_generator.state=sr;e2.physical.np_random.set_state(pr)
    restore_exploration_rng(restored,explore)
    torch.set_rng_state(tr);np.random.set_state(nr)
    repeated=[run_native_episode(restored,False) for _ in range(2)]
    plan=DayBlockSchedule(protocol,7)
    assert [r['scenario_id'] for r in first+later]==[plan.at(i)[0] for i in range(4)]
    assert [r['scenario_id'] for r in repeated]==[r['scenario_id'] for r in later]
    assert restored.epoch==owner.epoch==4 and restored.env_steps==owner.env_steps==12
    assert b.updates==a.updates==8
    assert e2.scenario_id==e.scenario_id==plan.at(4)[0]
    rb=a.model.replay_buffer;other=b.model.replay_buffer
    for k in ('observations','next_observations','actions','rewards','dones','timeouts'):
        np.testing.assert_array_equal(getattr(rb,k)[:12],getattr(other,k)[:12])
    assert rb.dones[:12,0].sum()==4 and not rb.timeouts[:12,0].any()
    np.testing.assert_allclose(rb.next_observations[[2,5,8,11],0,5],-.12)
    np.testing.assert_allclose(rb.observations[[0,3,6,9],0,5],-.15)
    for k,v in b.model.policy.state_dict().items():
        torch.testing.assert_close(v,expected[k],atol=1e-7,rtol=1e-6)
