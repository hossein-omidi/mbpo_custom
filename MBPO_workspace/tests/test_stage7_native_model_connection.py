"""Native optimizer integration; numerical fixture, not evidence of NSRDB skill.

The controlled fit result isolates the production gate/rollout/replay/SAC
handoff. Existing Stage 2 tests separately exercise actual neural fitting and
independent-day acceptance. No SB3 loss, sampler or optimizer is substituted.
"""
from copy import deepcopy
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mbpo.env.simulation_clock import CLOCK
from mbpo.geometry10 import build, hold_action, solar_features
from MBPO_workspace.src.config import ModelConfig
from MBPO_workspace.src.dynamics import DynamicsEnsemble, StructuredFakeEnv
from MBPO_workspace.src.ensemble_tools import calibration_ready, model_acceptance_passes
from MBPO_workspace.src.replay import ScenarioReplayBuffer
from MBPO_workspace.src.trainer import MBPOTrainer
from MBPO_workspace.tests.test_stage2_acceptance import valid_stats
from MBPO_workspace.tests.test_stage5_training_recovery import TinyPhysical
from MBPO_workspace.tests.test_stage6_readiness import history
from PV_experiments.readiness import audit_history
from SB3_workspace.env import PVEnv
from SB3_workspace.policy import NativePolicy
from SB3_workspace.workflow import bind_replay, run_native_episode


class ClockFixture(TinyPhysical):
    """Full canonical time grid with controlled numerical power and ephemeris."""
    horizon = CLOCK.horizon
    num_action_steps = CLOCK.horizon
    periods = CLOCK.periods
    interval_hours = CLOCK.control_dt_h
    movement_penalty = 1.
    movement_cost_mode = 'geometry'
    actuator_power_w = 30.
    slew_rate_tilt_deg_s = 1.5
    slew_rate_azimuth_deg_s = 2.


def _historical_days(seed, fraction, minimum):
    # Use the actual sticky-role assignment. Construct a balanced independent
    # day fixture rather than weakening the production acceptance threshold.
    owner = SimpleNamespace(_validation_roles={}, validation_fraction=fraction,
                            validation_seed=seed)
    selected = []
    counts = dict(train=0, holdout=0)
    quotas = dict(train=minimum, holdout=2*minimum)
    for i in range(3650):
        sid = (date(2018, 1, 1)+timedelta(days=i)).isoformat()
        ScenarioReplayBuffer._assign_role(owner, sid)
        role = owner._validation_roles[sid]
        if counts[role] < quotas[role]:
            selected.append(sid); counts[role] += 1
        if counts == quotas:
            return selected
    raise AssertionError('Numerical fixture failed to construct independent day roles')


def _controlled_networks(model, interval):
    # Genuine network inference and stochastic Gaussian sampling, with known
    # means. This is intentionally not an assertion of learned predictive skill.
    with torch.no_grad():
        for nets, mean in ((model.weather_nets, [0., 0.]),
                           (model.power_nets, [0., interval])):
            for net in nets:
                for parameter in net.parameters(): parameter.zero_()
                last = next(layer for layer in reversed(list(net.modules()))
                            if isinstance(layer, torch.nn.Linear))
                last.bias.copy_(torch.tensor([*mean, -10., -10.], dtype=last.bias.dtype))


def _run_connection(directory, monkeypatch, interval, accepted=True):
    directory.mkdir()
    seed = 41
    torch.manual_seed(seed); np.random.seed(seed)
    config = ModelConfig(real_ratio=.5, num_models=2, num_elites=2, hidden_dim=8,
        rollout_length=1, model_train_freq=CLOCK.horizon, rollout_batch_size=4,
        model_pool_capacity=12, model_retain_epochs=4, model_batch_size=16,
        model_max_train_samples=64)
    days = _historical_days(seed+1, config.model_holdout_fraction, config.min_holdout_scenarios)
    before_steps = len(days)*CLOCK.horizon
    physical = ClockFixture(); physical.seed(seed)
    scenario_rng = np.random.default_rng(seed+17)
    native = PVEnv(physical, {'train_ids':[days[0]], 'train_probabilities':[1.]}, scenario_rng)
    algo = dict(start_steps=before_steps+CLOCK.horizon-1, updates_per_step=1, batch_size=4)
    agent = NativePolicy(env=native, hidden_sizes=(8,8), replay_size=before_steps+CLOCK.horizon,
        start_steps=algo['start_steps'], batch_size=algo['batch_size'], updates_per_step=1,
        mbpo_kwargs=dict(real_ratio=config.real_ratio, model_capacity=config.model_pool_capacity,
            reward_scale=100., scenario_seed=seed+1, model_seed=seed+2,
            validation_fraction=config.model_holdout_fraction,
            max_model_reuse_per_episode=config.model_max_reuse_per_episode,
            updates_per_episode=CLOCK.horizon))
    agent.model.action_space.seed(seed+29)
    rb = agent.model.replay_buffer
    # Populate complete historical days through the real native replay.add API.
    # Every transition has valid Geometry10 tau, action, reward and interval label.
    states = np.stack([build(100.,40.,20.,30.,180.,70.,100.,(CLOCK.horizon-t)/CLOCK.horizon)
                       for t in range(CLOCK.periods)])
    action = np.asarray(hold_action(30.,180.), np.float32).reshape(1,-1)
    gross = .01
    for sid in days:
        info = dict(scenario_id=sid, physical_reward_kwh=gross, energy_kwh=gross,
                    movement_cost=0., interval_mean_power_w=gross/CLOCK.kwh_per_w,
                    **{'TimeLimit.truncated':False})
        for t in range(CLOCK.horizon):
            rb.add(states[t:t+1], states[t+1:t+2], action,
                   np.asarray([100*gross],np.float32),
                   np.asarray([t==CLOCK.horizon-1]), [info])
    assert rb.size()==before_steps
    agent.model.num_timesteps=before_steps
    model = DynamicsEnsemble(num_models=2,num_elites=2,hidden_dim=8,seed=seed+100,device='cpu')
    model.require_independent_acceptance = True
    _controlled_networks(model, interval)
    fake = StructuredFakeEnv(model, physical)
    # Cache only the fixed numerical ephemeris; SolarContext.next and actual
    # StructuredFakeEnv.step still enforce the canonical tau/solar transition.
    solar = solar_features(70.,100.)
    for sid in days:
        fake.solar_context.cache[sid] = np.repeat(solar.reshape(1,3), CLOCK.periods, axis=0)
    owner = SimpleNamespace(cfg=SimpleNamespace(sac=SimpleNamespace(algo=algo),model=config),
        agent=agent, native_env=native, env=physical, scenario_rng=scenario_rng,
        env_steps=before_steps, epoch=len(days), seed=seed, dynamics=model,
        fake_env=fake, latest_model_metrics={}, last_model_step=0,
        history_path=directory/'episodes.csv')
    bind_replay(owner, True)
    assert calibration_ready(owner.real_pool, config.model_holdout_fraction,
                             min_days=config.min_holdout_scenarios)
    stats = valid_stats()
    if not accepted: stats['model_skill_power_vs_persistence'] = -1.
    assert model_acceptance_passes(stats,config.min_holdout_scenarios,
                                    config.model_min_acceptance_fraction)==accepted
    def controlled_fit(replay, **kwargs):
        assert replay is owner.real_pool  # not synthetic storage
        assert agent.model.num_timesteps==before_steps+CLOCK.horizon
        assert rb.dones[(rb.pos-1)%rb.buffer_size,0]==1.
        model.fitted=True; model.fit_count+=1
        return dict(stats)
    monkeypatch.setattr(model,'fit',controlled_fit)
    owner._fit_and_rollout=lambda: MBPOTrainer._fit_and_rollout(owner)
    # Capture the actual mixed batch handed to native SAC; never replace it.
    batches=[]; sample=rb.sample
    def observed_sample(*args, **kwargs):
        batch=sample(*args, **kwargs)
        batches.append(tuple(getattr(batch,k).detach().cpu().clone()
                             for k in ('observations','actions','next_observations','dones','rewards')))
        return batch
    monkeypatch.setattr(rb,'sample',observed_sample)
    if not accepted:
        # A stale previously accepted model pool must be removed before the
        # first native optimizer update following a failed refit.
        rb.model_pool.add(states[0],action[0],gross,states[1],False,generation=1)
    row=run_native_episode(owner,mbpo=True)
    assert row['updates']==1 and len(batches)==1
    assert row['model_fit_attempted']==row['model_fit_completed']==1
    assert row['model_skill_pass']==int(accepted)
    if accepted:
        assert row['synthetic_accepted']==config.rollout_batch_size
        assert row['synthetic_samples_used']==2 and row['real_samples_used']==2
        assert row['model_peak_sampling_pool_size']==len(rb.model_pool)==4
        # Synthetic rows have large, distinguishable physical interval energy.
        # Real reward is ~1 scaled unit; the generated rewards are much larger.
        reward=batches[0][-1].numpy().ravel()
        fake_rewards=reward[reward>2.]
        assert len(fake_rewards)==2
        expected=100.*interval*fake.power_norm*CLOCK.kwh_per_w
        np.testing.assert_allclose(fake_rewards,expected,rtol=0.,atol=.2)
        assert row['model_sample_draws_per_pool_item']==.5
        # Explicit terminal-start boundary: the final real control interval
        # is still a valid rollout origin; its next state is terminal.
        next_state, reward, done, _, mask = fake.step(states[-2:-1],action,
            stochastic=False, scenario_ids=[days[0]], project_to_bounds=False)
        assert mask.tolist()==[True] and done.tolist()==[True]
        assert next_state[0,-1]==0.
        np.testing.assert_allclose(reward, [interval*fake.power_norm*CLOCK.kwh_per_w],
                                   atol=1e-7,rtol=0.)
    else:
        assert row['synthetic_samples_used']==0 and len(rb.model_pool)==0
        assert row['model_peak_sampling_pool_size']==0
    # Adam first moments are a direct record of gradients, not just counters.
    moments=[state['exp_avg'].detach().clone() for state in agent.model.critic.optimizer.state.values()]
    assert moments and all(torch.isfinite(v).all() for v in moments)
    return row,batches[0],moments,rb


def test_ensemble_prediction_changes_actual_native_critic_gradient(tmp_path, monkeypatch):
    monkeypatch.setattr('SB3_workspace.workflow.envelope_counts',lambda *args:{
        'envelope_checked':0,'envelope_violations':0,'envelope_irradiance_saturated':0})
    # The only experimental difference is the Gaussian interval-mean output.
    # Same seed, real rows, policy, actions, sampled weather and next states.
    low,batch_low,grad_low,rb_low=_run_connection(tmp_path/'low',monkeypatch,.2)
    high,batch_high,grad_high,rb_high=_run_connection(tmp_path/'high',monkeypatch,.6)
    for a,b in zip(batch_low[:-1],batch_high[:-1]):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert not torch.equal(batch_low[-1],batch_high[-1])
    for field in ('observations','next_observations','actions','rewards','dones','timeouts'):
        np.testing.assert_array_equal(getattr(rb_low,field),getattr(rb_high,field))
    assert not np.isclose(low['critic_loss'],high['critic_loss'])
    assert len(grad_low)==len(grad_high)
    assert any(not torch.equal(a,b) for a,b in zip(grad_low,grad_high))


def test_rejected_ensemble_cannot_supply_native_optimizer(tmp_path, monkeypatch):
    monkeypatch.setattr('SB3_workspace.workflow.envelope_counts',lambda *args:{
        'envelope_checked':0,'envelope_violations':0,'envelope_irradiance_saturated':0})
    _run_connection(tmp_path/'rejected',monkeypatch,.2,accepted=False)


def test_pilot_audit_rejects_reuse_and_generation_mismatches():
    rows,sac,model,protocol=history('mbpo')
    assert audit_history(rows,'mbpo',sac,model,protocol,3,2)['synthetic_draw_fraction']==0.
    for key,value in [('model_fits',1),('synthetic_generated',1),
                      ('model_peak_sampling_pool_size',9),('model_reuse_cap_per_episode',9.),
                      ('model_sample_draws_per_pool_item',1.),('model_replay_size',1)]:
        corrupt=deepcopy(rows); corrupt[-1][key]=value
        with pytest.raises(ValueError):
            audit_history(corrupt,'mbpo',sac,model,protocol,3,2)
    # A nonzero synthetic counter with no accepted generation is impossible.
    corrupt=deepcopy(rows)
    corrupt[-1].update(synthetic_samples_used=4,real_samples_used=12,
                       model_peak_sampling_pool_size=2,model_sample_draws_per_pool_item=2.)
    with pytest.raises(ValueError,match='generated'):
        audit_history(corrupt,'mbpo',sac,model,protocol,3,2)
    # A previous accepted pool may be sampled before the terminal refit clears
    # it. The end-of-episode pool is zero, but earlier usage remains legitimate.
    prior=deepcopy(rows)
    prior[1].update(valid_stats())
    prior[1].update(model_fit_completed=1,model_skill_pass=1,model_fits=1,
                    synthetic_attempted=4,synthetic_accepted=4,synthetic_generated=4,
                    model_replay_size=4,synthetic_samples_used=4,real_samples_used=12,
                    model_peak_sampling_pool_size=4,model_sample_draws_per_pool_item=1.)
    prior[2].update(model_fits=1,synthetic_samples_used=4,real_samples_used=12,
                    model_peak_sampling_pool_size=4,model_sample_draws_per_pool_item=1.)
    assert audit_history(prior,'mbpo',sac,model,protocol,3,2)['synthetic_samples_used']==8
    cap=deepcopy(model); cap['model_max_reuse_per_episode']=1.
    for row in prior: row['model_reuse_cap_per_episode']=1.
    prior[2].update(synthetic_samples_used=6,real_samples_used=10,model_sample_draws_per_pool_item=1.5)
    with pytest.raises(ValueError,match='aggregate budget'):
        audit_history(prior,'mbpo',sac,cap,protocol,3,2)


def test_ensemble_checkpoint_rejects_duplicate_elite_members():
    model=DynamicsEnsemble(num_models=2,num_elites=2,hidden_dim=8,device='cpu',seed=2)
    checkpoint=deepcopy(model.state_dict())
    checkpoint['weather_elites']=[0,0]
    with pytest.raises(ValueError,match='elite'):
        model.load_state_dict(checkpoint)
