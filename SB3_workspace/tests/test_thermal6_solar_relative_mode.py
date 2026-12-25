"""Ten-input policy projection, synchronized replay and mode isolation."""
from types import SimpleNamespace
import numpy as np
import pytest
from mbpo.geometry10 import build, decode_panel_azimuth, solar_features, PANEL_AZ
from SB3_workspace.env import (THERMAL6_SOLAR_RELATIVE as MODE, THERMAL6_GHI,
    THERMAL6_DIFFUSE, PVEnv, policy_bounds, policy_features, check_policy_observation,
    project_policy_observation, solar_relative_components)
from SB3_workspace.policy import NativePolicy
from SB3_workspace.tests.test_thermal6_ghi_mode import PhysicalGHI


def test_geometry_unit_vector_alignment_and_wrap():
    for z in (0., 30., 90., 120., 180.):
        for sun in (0., 45., 179., 359.999):
            for panel in (45., 180., 315.):
                u = solar_relative_components(z, sun, panel)
                np.testing.assert_allclose(np.linalg.norm(u), 1., atol=1e-6)
                np.testing.assert_allclose(u, solar_relative_components(z, sun+360., panel), atol=1e-6)
                for tilt in (0., 30., 90.):
                    zr, br, dr = np.deg2rad([z, tilt, sun-panel])
                    expected = np.cos(zr)*np.cos(br)+np.sin(zr)*np.sin(br)*np.cos(dr)
                    assert u[0]*np.cos(br)+u[1]*np.sin(br) == pytest.approx(expected, abs=1e-6)
    np.testing.assert_allclose(solar_relative_components(90, 90, 180), [0,0,-1], atol=1e-6)
    np.testing.assert_allclose(solar_relative_components(90, 270, 180), [0,0,1], atol=1e-6)
    assert solar_relative_components(120, 0, 180)[0] < 0


def test_projection_retains_baseline_and_has_no_clock_or_dni_division():
    base = SimpleNamespace(power_model='pvwatts_sapm',
        _last_power_result=SimpleNamespace(power_w=100., cell_temperature_c=45.),
        _current_weather=lambda: {'dni':0., 'dhi':250., 'ghi':250.})
    physical = SimpleNamespace(unwrapped=base)
    x = build(0,250,100,30,180,60,90,1.)
    y = project_policy_observation(physical,x,MODE)
    assert y.shape == (10,) and y.dtype == np.float32
    assert policy_features(MODE) == policy_features(THERMAL6_GHI)+('solar_up','solar_forward','solar_cross')
    np.testing.assert_array_equal(y[:7],project_policy_observation(physical,x,THERMAL6_GHI))
    np.testing.assert_allclose(y[7:], [.5,0,-np.sqrt(3)/2], atol=1e-6)
    assert len(policy_bounds(MODE)[0]) == 10
    x[-1] = 0.
    np.testing.assert_array_equal(y,project_policy_observation(physical,x,MODE))
    invalid=y.copy();invalid[7:]=0.
    with pytest.raises(ValueError,match='unit vector'):check_policy_observation(invalid,MODE)
    base._current_weather=lambda: {'dni':0., 'dhi':260., 'ghi':250.}
    with pytest.raises(ValueError,match='DHI.*synchronized'):project_policy_observation(physical,x,MODE)
    base._current_weather=lambda: {'dni':0., 'dhi':250., 'ghi':-1.}
    with pytest.raises(ValueError,match='GHI'):project_policy_observation(physical,x,MODE)


class PhysicalSolar(PhysicalGHI):
    """Existing native test fixture with changing current ephemeris metadata."""
    def _current_weather(self):
        return {'dni':100., 'dhi':40., 'ghi':float(self.ghi)}

    def step(self, action):
        state,reward,done,info=super().step(action)
        z,sun=70.+self.i,100.+self.i
        state[6:9]=solar_features(z,sun)
        self.state=state.copy()
        return state,reward,done,dict(info,solar_zenith_deg=z,solar_azimuth_deg=sun,
            tilt=float(state[3])*90.,azimuth=float(decode_panel_azimuth(state[PANEL_AZ])))


def test_native_actor_critic_terminal_replay_and_cross_mode_rejection():
    env=PVEnv(PhysicalSolar(),observation_mode=MODE)
    initial,_=env.reset()
    assert initial.shape==(10,) and env.physical.observation_space.shape==(10,)
    assert env.action_space.shape==(2,)
    agent=NativePolicy(env=env,observation_mode=MODE,hidden_sizes=(8,8),
        replay_size=32,start_steps=2,batch_size=2,updates_per_step=1)
    assert agent.model.actor.latent_pi[0].in_features==10
    for critic in agent.model.critic.q_networks:
        assert critic[0].in_features==12
    agent.model.learn(total_timesteps=3,reset_num_timesteps=False)
    rb=agent.model.replay_buffer
    assert rb.size()==3 and rb.observations.shape[-1]==10 and rb.actions.shape[-1]==2
    assert rb.next_observations.shape==rb.observations.shape
    terminal=rb.next_observations[2,0]
    assert terminal[6]==pytest.approx(830/2000)
    expected=solar_relative_components(73.,103.,180.+135.*float(terminal[4]))
    np.testing.assert_allclose(terminal[7:],expected,atol=2e-6)
    assert rb.dones[2,0] and agent.updates==1
    archive=agent.state_dict();replay=agent.replay_state()
    restored=NativePolicy(observation_mode=MODE,hidden_sizes=(8,8))
    restored.load_state_dict(archive);restored.load_replay_state(replay)
    np.testing.assert_array_equal(restored.model.replay_buffer.next_observations[2,0],terminal)
    legacy=NativePolicy(observation_mode='geometry10',hidden_sizes=(8,8))
    with pytest.raises(ValueError,match='Incompatible'):legacy.load_state_dict(archive)
    with pytest.raises(ValueError,match='observation mode'):legacy.load_replay_state(replay)
    with pytest.raises(ValueError,match='synthetic replay'):NativePolicy(env=env,observation_mode=MODE,mbpo_kwargs={})
    # The existing raw/composed 7D modes have identical Box bounds; reject
    # mismatched semantics even when the dimensions and bounds are identical.
    raw=PVEnv(PhysicalGHI(),observation_mode=THERMAL6_GHI)
    with pytest.raises(ValueError,match='contracts differ'):NativePolicy(env=raw,observation_mode=THERMAL6_DIFFUSE)


def test_step_detects_stale_geometry():
    class Bad(PhysicalSolar):
        def step(self, action):
            state,reward,done,info=super().step(action)
            info['solar_azimuth_deg']+=10.
            return state,reward,done,info
    env=PVEnv(Bad(),observation_mode=MODE);env.reset()
    with pytest.raises(RuntimeError,match='boundary geometry'):env.step(np.zeros(2,dtype=np.float32))


def test_config_and_manager_preserve_physics_and_schedule(monkeypatch,tmp_path):
    from SAC_workspace.src.config import config
    from PV_experiments import core
    monkeypatch.setattr(config,'POLICY_ENCODER','mlp')
    monkeypatch.setattr(config,'POLICY_OBSERVATION_MODE',THERMAL6_GHI)
    old=config.load_config(require_data=False)
    monkeypatch.setattr(config,'POLICY_OBSERVATION_MODE',MODE)
    new=config.load_config(require_data=False)
    assert old.train_env==new.train_env and old.eval_env==new.eval_env and old.protocol==new.protocol
    a,b=dict(old.algo),dict(new.algo)
    assert a.pop('policy_observation_mode')==THERMAL6_GHI and b.pop('policy_observation_mode')==MODE
    assert a==b
    # Exercise the actual manifest schema, without requiring the NSRDB files.
    monkeypatch.setattr(core,'require_repo',lambda root:None)
    monkeypatch.setattr(core,'dependency_manifest_identity',lambda root:'test')
    spec=tmp_path/'spec.json';spec.write_text('{"enabled": true}')
    cfg=core.initialize_experiment('solar_test',seeds=[0],epochs=900,uncertainty_file=str(spec),
        algorithms=['sac'],root=tmp_path,dry_run=True)
    assert cfg['policy_observation_features']==list(policy_features(MODE)) and cfg['state_dim']==10
    paired=core.initialize_experiment('paired_test',seeds=[0],epochs=900,uncertainty_file=str(spec),
        algorithms=['sac','mbpo'],root=tmp_path,dry_run=True)
    assert 'policy_observation_mode' not in paired  # paired default remains physical Geometry10
    path=core.config_path('solar_test',tmp_path);path.parent.mkdir(parents=True)
    core.atomic_json(path,cfg);core.atomic_json(path.parent/'uncertainty_spec.json',{'enabled':True})
    assert core.load_experiment('solar_test',tmp_path)==cfg
    cfg['policy_observation_features'][-1]='wrong';core.atomic_json(path,cfg)
    with pytest.raises(ValueError,match='feature contract'):core.load_experiment('solar_test',tmp_path)


@pytest.mark.parametrize("dni,dhi", [(0.,0.), (1030.,596.), (2000.,2000.), (2400.,2200.)])
def test_unclipped_policy_irradiance(dni,dhi):
    from mbpo.geometry10 import IRRADIANCE_NORM
    base = SimpleNamespace(power_model='pvwatts_sapm',
        _last_power_result=SimpleNamespace(power_w=100., cell_temperature_c=45.),
        _current_weather=lambda: {'dni':dni, 'dhi':dhi, 'ghi':dni+dhi})
    physical = SimpleNamespace(unwrapped=base)
    x = build(dni,dhi,100.,30.,180.,60.,90.,1.)
    y = project_policy_observation(physical,x,MODE)
    np.testing.assert_allclose(y[:2], np.array([dni,dhi])/IRRADIANCE_NORM, rtol=1e-6)
    np.testing.assert_allclose(x[:2], np.minimum(np.array([dni,dhi])/IRRADIANCE_NORM,1.))
    assert np.isposinf(policy_bounds(MODE)[1][:2]).all()
    check_policy_observation(y,MODE)


def test_step_rejects_stale_irradiance_metadata():
    class Bad(PhysicalSolar):
        def step(self, action):
            state,reward,done,info=super().step(action)
            info['dni_wm2'] += 100.
            return state,reward,done,info
    env=PVEnv(Bad(),observation_mode=MODE);env.reset()
    with pytest.raises(RuntimeError,match='irradiance disagrees'):
        env.step(np.zeros(2,dtype=np.float32))
