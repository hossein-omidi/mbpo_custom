"""Compact sensor composition and same-width replay-mode isolation."""
from types import SimpleNamespace
import numpy as np
import pytest
from mbpo.geometry10 import build, IRRADIANCE_NORM
from SB3_workspace.env import (THERMAL6_DIFFUSE, THERMAL6_GHI, diffuse_share,
    policy_bounds, policy_features, project_policy_observation, PVEnv)
from SB3_workspace.policy import NativePolicy
from SB3_workspace.tests.test_thermal6_ghi_mode import PhysicalGHI


def test_diffuse_share_limits_monotonicity_inverse_and_invalid_inputs():
    assert diffuse_share(0,0)==0
    assert diffuse_share(250,250)==pytest.approx(250/520)
    assert diffuse_share(100,900)<diffuse_share(350,500)<diffuse_share(250,250)
    assert diffuse_share(100,100)>diffuse_share(100,800)
    for d,g in [(0,0),(100,800),(350,500),(250,250),(2100,2300)]:
        r=diffuse_share(d,g)
        assert 0<=r<1
        assert r*(g+20)/(1-r)==pytest.approx(d)
    for d,g in [(-1,1),(1,-1),(np.nan,1),(1,np.inf)]:
        with pytest.raises(ValueError):diffuse_share(d,g)


def test_projection_has_no_extra_solar_geometry_or_clock_information():
    base=SimpleNamespace(power_model='pvwatts_sapm',
        _last_power_result=SimpleNamespace(power_w=100.,cell_temperature_c=45.),
        _current_weather=lambda:{'dni':500.,'dhi':100.,'ghi':400.})
    p=SimpleNamespace(unwrapped=base)
    x=build(500,100,100,45,180,60,90,1.)
    other=build(500,100,100,45,180,80,250,0.)
    y=project_policy_observation(p,x,THERMAL6_DIFFUSE)
    raw=project_policy_observation(p,x,THERMAL6_GHI)
    assert y.dtype==np.float32 and y.shape==(7,)
    np.testing.assert_array_equal(y[[0,2,3,4,5,6]],raw[[0,2,3,4,5,6]])
    np.testing.assert_array_equal(y,project_policy_observation(p,other,THERMAL6_DIFFUSE))
    assert y[1]==pytest.approx(100/520)
    assert policy_features(THERMAL6_DIFFUSE)[1]=='diffuse_share_regularized'
    assert len(policy_bounds(THERMAL6_DIFFUSE)[0])==7
    base._current_weather=lambda:{'dhi':120.,'ghi':400.}
    with pytest.raises(ValueError,match='synchronized'):project_policy_observation(p,x,THERMAL6_DIFFUSE)


class DiffusePhysical(PhysicalGHI):
    def _current_weather(self):
        return {'ghi':float(self.ghi),'dhi':40.}


def test_native_replay_terminal_and_cross_mode_rejection():
    env=PVEnv(DiffusePhysical(),observation_mode=THERMAL6_DIFFUSE)
    obs,_=env.reset();assert obs[1]==pytest.approx(40/860)
    agent=NativePolicy(env=env,observation_mode=THERMAL6_DIFFUSE,hidden_sizes=(8,8),
                       replay_size=32,start_steps=2,batch_size=2,updates_per_step=1)
    agent.model.learn(total_timesteps=3,reset_num_timesteps=False)
    rb=agent.model.replay_buffer
    assert rb.size()==3 and rb.observations.shape[-1]==7 and rb.actions.shape[-1]==2
    assert rb.next_observations[2,0,1]==pytest.approx(40/890)
    assert rb.next_observations[2,0,6]==pytest.approx(830/IRRADIANCE_NORM)
    assert agent.model.actor.latent_pi[0].in_features==7
    assert agent.model.critic.q_networks[0][0].in_features==9
    restored=NativePolicy(observation_mode=THERMAL6_DIFFUSE,hidden_sizes=(8,8))
    restored.load_state_dict(agent.state_dict());restored.load_replay_state(agent.replay_state())
    raw=NativePolicy(observation_mode=THERMAL6_GHI,hidden_sizes=(8,8))
    with pytest.raises(ValueError,match='Incompatible'):raw.load_state_dict(agent.state_dict())
    with pytest.raises(ValueError,match='observation mode'):raw.load_replay_state(agent.replay_state())
    with pytest.raises(ValueError,match='synthetic replay'):NativePolicy(env=env,observation_mode=THERMAL6_DIFFUSE,mbpo_kwargs={})


def test_config_is_observation_only(monkeypatch):
    from SAC_workspace.src.config import config
    monkeypatch.setattr(config,'POLICY_ENCODER','mlp')
    monkeypatch.setattr(config,'POLICY_OBSERVATION_MODE',THERMAL6_GHI)
    base=config.load_config(require_data=False)
    monkeypatch.setattr(config,'POLICY_OBSERVATION_MODE',THERMAL6_DIFFUSE)
    new=config.load_config(require_data=False)
    assert base.train_env==new.train_env and base.eval_env==new.eval_env
    assert base.protocol==new.protocol
    old=dict(base.algo);changed=dict(new.algo)
    assert old.pop('policy_observation_mode')==THERMAL6_GHI
    assert changed.pop('policy_observation_mode')==THERMAL6_DIFFUSE
    assert old==changed
