"""Mandatory real SB3 checks for the finite-history Weather-GRU encoder.

Uses the existing numerical PV fixture; no NSRDB data and no dependency skips.
"""
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from stable_baselines3.common.buffers import ReplayBuffer
from SB3_workspace.env import (PVEnv, THERMAL6_SOLAR_RELATIVE as MODE,
                               policy_features, observation_for_policy)
from SB3_workspace.features import (WeatherGRUExtractor, evaluation_environment,
                                    policy_input_bounds, wrap_policy_environment)
from SB3_workspace.policy import NativePolicy
from SB3_workspace.tests.test_thermal6_solar_relative_mode import PhysicalSolar
from SB3_workspace.tests.test_day_block_schedule_v2 import base, settings

ENCODER = dict(type='weather_gru', window_size=8, hidden_size=8, padding_type='reset')


def make_agent(env=None, **kwargs):
    return NativePolicy(env=env, observation_mode=MODE, policy_encoder=ENCODER,
                        hidden_sizes=(8, 8), replay_size=32, start_steps=2,
                        batch_size=2, updates_per_step=1, **kwargs)


def test_extractor_current_features_and_batch_independence():
    import gymnasium as gym
    lo, hi = policy_input_bounds(MODE, ENCODER)
    net = WeatherGRUExtractor(gym.spaces.Box(lo, hi, dtype=np.float32),
                              policy_features(MODE), hidden_size=8)
    assert net.features_dim == 18
    assert sum(p.numel() for p in net.gru.parameters()) == 312
    x = torch.rand(3, 8, 10)
    a = net(x)
    torch.testing.assert_close(a[:, :10], x[:, -1])
    torch.testing.assert_close(net(x[1:2]), a[1:2])
    torch.testing.assert_close(net(x.flip(0)), a.flip(0))
    changed = x.clone()
    changed[:, :-1, 2:6] += 10.  # old non-weather channels must not enter the GRU
    torch.testing.assert_close(net(changed), a)
    changed[:, 0, 0] += .5
    assert not torch.equal(net(changed)[:, 10:], a[:, 10:])
    a.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.gru.parameters())
    assert any(torch.count_nonzero(p.grad).item() for p in net.gru.parameters())


def test_training_and_evaluation_history_parity_and_reset():
    p, q = PhysicalSolar(), PhysicalSolar()
    p.seed(9); q.seed(9)
    adapter = PVEnv(p, observation_mode=MODE)
    train = wrap_policy_environment(adapter, MODE, ENCODER)
    policy = SimpleNamespace(observation_mode=MODE, policy_encoder=ENCODER)
    ev = evaluation_environment(policy, q)
    a, _ = train.reset(options={'scenario_id': 'a', 'realization_id': 0})
    raw = ev.reset(scenario_id='a', realization_id=0)
    b = observation_for_policy(policy, ev, raw)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a, np.repeat(a[-1:], ENCODER['window_size'], axis=0))
    with pytest.raises(RuntimeError, match='history-aware'):
        observation_for_policy(policy, q, raw)
    command = np.array([-.2, .3], dtype=np.float32)
    for i in range(p.horizon):
        previous = a.copy()
        a, r, done, truncated, info = train.step(command)
        raw, rr, dd, ii = ev.step(command)
        b = observation_for_policy(policy, ev, raw)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a[:-1], previous[1:])
        assert r == pytest.approx(rr) and done == dd and not truncated
        assert info['scenario_id'] == ii['scenario_id'] == 'a'
        assert a[-1, 6] == pytest.approx((810+10*i)/2000)
    assert done
    a, _ = train.reset(options={'scenario_id': 'b', 'realization_id': 0})
    raw = ev.reset(scenario_id='b', realization_id=0)
    np.testing.assert_array_equal(a, observation_for_policy(policy, ev, raw))
    np.testing.assert_array_equal(a, np.repeat(a[-1:], ENCODER['window_size'], axis=0))
    assert a[-1, 6] == pytest.approx(.4)
    bad = raw.copy(); bad[2] += .01
    with pytest.raises(RuntimeError, match='boundary disagree'):
        observation_for_policy(policy, ev, bad)


def test_native_optimization_terminal_replay_and_serialization():
    torch.manual_seed(19); np.random.seed(19)
    agent = make_agent(PVEnv(PhysicalSolar(), observation_mode=MODE))
    model = agent.model
    assert agent.state_dim == 10 and agent.observation_shape == (8, 10)
    assert model.actor.latent_pi[0].in_features == 18
    assert all(q[0].in_features == 20 for q in model.critic.q_networks)
    mods = (model.actor, model.critic, model.critic_target)
    before = [{k: v.detach().clone() for k, v in m.features_extractor.gru.named_parameters()} for m in mods]
    for m in mods[:2]:
        ids = {id(p) for g in m.optimizer.param_groups for p in g['params']}
        assert {id(p) for p in m.features_extractor.gru.parameters()} <= ids
    assert len({id(m.features_extractor) for m in mods}) == 3
    from SB3_workspace.workflow import EpisodeCallback
    owner = SimpleNamespace(agent=agent, env=PhysicalSolar())
    for _ in range(2):
        callback = EpisodeCallback(owner, mbpo=False)
        model.learn(total_timesteps=3, reset_num_timesteps=False, callback=callback)
        rb = model.replay_buffer
        assert callback.done and len(callback.infos) == 3
        np.testing.assert_array_equal(rb.next_observations[(rb.pos-1) % rb.buffer_size, 0],
                                      callback.terminal_policy_observation)
    assert agent.updates == 4
    for m, old in zip(mods, before):
        assert any(not torch.equal(p, old[k]) for k, p in m.features_extractor.gru.named_parameters())
        assert all(torch.isfinite(p).all() for p in m.features_extractor.gru.parameters())
    assert all(p.grad is None for p in model.critic_target.parameters())
    rb = model.replay_buffer
    assert type(rb) is ReplayBuffer and rb.size() == 6
    assert rb.observations.shape == rb.next_observations.shape == (32, 1, 8, 10)
    for i in range(6):
        np.testing.assert_array_equal(rb.observations[i, 0, 1:], rb.next_observations[i, 0, :-1])
    for i in (0, 3):
        np.testing.assert_array_equal(rb.observations[i, 0], np.repeat(
            rb.observations[i, 0, -1:], ENCODER['window_size'], axis=0))
    terminal = rb.next_observations[2, 0].copy()
    np.testing.assert_allclose(terminal[:, 6], np.array([800,800,800,800,800,810,820,830])/2000)
    assert rb.dones[2, 0] and not rb.timeouts[2, 0]
    archive, replay = agent.state_dict(), agent.replay_state()
    restored = make_agent()
    restored.load_state_dict(archive); restored.load_replay_state(replay)
    np.testing.assert_array_equal(restored.model.replay_buffer.next_observations[2, 0], terminal)
    np.testing.assert_allclose(restored.act(terminal, True), agent.act(terminal, True), rtol=0., atol=1e-7)
    with pytest.raises(ValueError, match='shape'):
        restored.act(terminal[-1], True)
    mlp = NativePolicy(observation_mode=MODE, hidden_sizes=(8,8))
    with pytest.raises(ValueError, match='Incompatible'):
        mlp.load_state_dict(archive)
    with pytest.raises(ValueError, match='encoder'):
        mlp.load_replay_state(replay)
    with pytest.raises(ValueError, match='standalone SAC'):
        NativePolicy(observation_mode='geometry10', policy_encoder=ENCODER)
    with pytest.raises(ValueError, match='synthetic replay'):
        make_agent(mbpo_kwargs={})
    bad = deepcopy(replay); bad['policy_encoder']['window_size'] = 5
    with pytest.raises(ValueError, match='encoder'):
        restored.load_replay_state(bad)


@pytest.mark.parametrize("architecture,variant", [
    (None, None), ("dueling", None), ("dueling", "paired"),
    ("dueling", "temporal"), ("dueling", "both")])
def test_resume_preserves_schedule_weather_and_temporal_replay(architecture, variant):
    from SAC_workspace.src.training.experiment_protocol import configure_training_blocks, DayBlockSchedule
    from SB3_workspace.workflow import restore_replay
    class Fixture(PhysicalSolar):
        randomize_initial_orientation = True
    protocol = configure_training_blocks(base(5), settings(focus=1, rehearsal=0, draw=None, pose=False))
    def make():
        e = PVEnv(Fixture(), protocol, np.random.default_rng(17), schedule_seed=7, observation_mode=MODE)
        a = make_agent(e, critic_architecture=architecture, sac_variant=variant)
        a.model.action_space.seed(36)
        return e, a
    torch.manual_seed(71); np.random.seed(71)
    e, a = make()
    a.model.learn(3, reset_num_timesteps=False)
    archive, replay = a.state_dict(), a.replay_state()
    sr, pr = e.checkpoint_rng()
    explore = deepcopy(a.model.action_space.np_random.bit_generator.state)
    tr, nr = torch.get_rng_state(), np.random.get_state()
    for _ in range(2):
        a.model.learn(3, reset_num_timesteps=False)
    expected = {k: v.clone() for k, v in a.model.policy.state_dict().items()}
    e2, b = make(); b.load_state_dict(archive)
    restore_replay(SimpleNamespace(agent=b, native_env=e2, env=e2.physical), replay, False)
    e2.scenario_rng.bit_generator.state = sr; e2.physical.np_random.set_state(pr)
    b.model.action_space.np_random.bit_generator.state = explore
    torch.set_rng_state(tr); np.random.set_state(nr)
    for _ in range(2):
        b.model.learn(3, reset_num_timesteps=False)
    assert a.updates == b.updates == 7
    assert e2.completed_episodes == e.completed_episodes == 3
    assert e2.scenario_id == e.scenario_id == DayBlockSchedule(protocol, 7).at(3)[0]
    for k in ('observations','next_observations','actions','rewards','dones','timeouts'):
        np.testing.assert_array_equal(getattr(a.model.replay_buffer,k)[:9], getattr(b.model.replay_buffer,k)[:9])
    if variant in ('paired', 'both'):
        left, right = a.model.replay_buffer, b.model.replay_buffer
        for key in ('paired', 'alternative', 'frame', 'other_reward'):
            np.testing.assert_array_equal(getattr(left, key), getattr(right, key))
        assert left.branches == right.branches
        assert left.pair_updates == right.pair_updates
        assert left.noise_rng.bit_generator.state == right.noise_rng.bit_generator.state
        assert left.branch_rng.bit_generator.state == right.branch_rng.bit_generator.state
    for k,v in b.model.policy.state_dict().items():
        torch.testing.assert_close(v, expected[k], atol=1e-7, rtol=1e-6)


def test_config_and_manifest_contract(monkeypatch, tmp_path):
    from SAC_workspace.src.config import config
    from PV_experiments import core
    monkeypatch.setattr(config, 'POLICY_OBSERVATION_MODE', MODE)
    monkeypatch.setattr(config, 'POLICY_ENCODER', 'mlp')
    old = config.load_config(require_data=False)
    monkeypatch.setattr(config, 'POLICY_ENCODER', 'weather_gru')
    new = config.load_config(require_data=False)
    assert new.train_env == old.train_env and new.eval_env == old.eval_env and new.protocol == old.protocol
    a = dict(new.algo); assert a.pop('policy_encoder') == ENCODER and a == old.algo
    monkeypatch.setattr(core, 'require_repo', lambda root: None)
    monkeypatch.setattr(core, 'dependency_manifest_identity', lambda root: 'test')
    spec = tmp_path/'spec.json'; spec.write_text('{"enabled": true}')
    cfg = core.initialize_experiment('gru_test', seeds=[0], epochs=50, uncertainty_file=str(spec),
                                    algorithms=['sac'], root=tmp_path, dry_run=True)
    assert cfg['policy_encoder'] == ENCODER and cfg['policy_observation_shape'] == [8,10]
    assert cfg['state_dim'] == 10 and cfg['policy_observation_features'] == list(policy_features(MODE))
    path = core.config_path('gru_test', tmp_path); path.parent.mkdir(parents=True, exist_ok=True)
    core.atomic_json(path,cfg); core.atomic_json(path.parent/'uncertainty_spec.json',{'enabled':True})
    assert core.load_experiment('gru_test',tmp_path) == cfg
    monkeypatch.setattr(config,'POLICY_ENCODER','mlp')
    with pytest.raises(ValueError, match='Frozen policy encoder'):
        core.initialize_experiment('gru_test', algorithms=['sac'], root=tmp_path, dry_run=True)
    cfg['policy_observation_shape']=[5,10]; core.atomic_json(path,cfg)
    with pytest.raises(ValueError, match='temporal observation shape'):
        core.load_experiment('gru_test',tmp_path)


@pytest.mark.parametrize("architecture,variant", [
    (None, None), ("dueling", None), ("dueling", "paired"),
    ("dueling", "temporal"), ("dueling", "both")])
def test_periodic_validation_uses_same_temporal_input(architecture, variant):
    from SAC_workspace.src.training.experiment_protocol import PeriodicEvaluator
    agent = make_agent(PVEnv(PhysicalSolar(), observation_mode=MODE), critic_architecture=architecture, sac_variant=variant)
    p, q = PhysicalSolar(), PhysicalSolar()
    p.seed(12); q.seed(12)
    evaluator = PeriodicEvaluator.__new__(PeriodicEvaluator)
    evaluator.env = p
    summary = evaluator._run_episode('a', policy=agent, controller='policy')
    ev = evaluation_environment(agent, q)
    raw = ev.reset(scenario_id='a', realization_id=0)
    net = 0.
    for _ in range(q.horizon):
        action = agent.act(observation_for_policy(agent, ev, raw), deterministic=True)
        raw, reward, done, info = ev.step(action)
        net += reward
    assert done and summary['episode_steps'] == q.horizon
    assert summary['net_energy_kwh'] == pytest.approx(net, abs=1e-10)
