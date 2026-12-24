"""Mandatory execution gates with real SB3; no dependency skips."""
from copy import deepcopy
import numpy as np
import torch
import pytest
import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.env_checker import check_env
from mbpo.geometry10 import LOW,HIGH,build,pose_transition,TAU
from mbpo.env.pvlib_physics import actuator_movement_cost_kwh, actuator_movement_cost_coefficients_kwh_per_degree
from SB3_workspace.env import PVEnv
from SB3_workspace.policy import NativePolicy, instrument_sac_training
from SB3_workspace.replay import MixedReplay

torch.set_num_threads(1)


class Physical:
    """Numerical fixture: actual Geometry10 pose transition, not NSRDB data."""
    horizon=3
    observation_space=gym.spaces.Box(LOW,HIGH,dtype=np.float32)
    action_space=gym.spaces.Box(-1.,1.,(2,),dtype=np.float32)
    weather_uncertainty={'enabled':True}
    def __init__(self):
        self.unwrapped=self
        self.seed(42)
    def seed(self,s): self.np_random=np.random.RandomState(s)
    def reset(self,scenario_id=None,realization_id=None):
        self.i=0;self.sid=scenario_id or 'a'
        self._weather_realization_seed=int(self.np_random.randint(2**30))
        self.state=build(100.,40.,20.,float(self.np_random.uniform(0,90)),180.,70.,100.,1.)
        return self.state.copy()
    def step(self,a):
        tilt,az,tau,dt,da,done=pose_transition(self.state[None],a[None],self.horizon)
        sn=self.state.copy();sn[3]=tilt[0];sn[4:6]=az[0];sn[TAU]=tau[0]
        self.state=sn;self.i+=1
        gross=.01;cost=actuator_movement_cost_kwh(float(dt[0]), float(da[0]))
        return sn.copy(),gross-cost,bool(done[0]),{'scenario_id':self.sid,'energy_kwh':gross,'interval_mean_power_w':gross*12000.,'movement_cost':cost,'dni_wm2':100.,'dhi_wm2':40.}


def make(seed=7, start=0, batch=2, mbpo=False):
    p=Physical();p.seed(seed)
    e=PVEnv(p,{'train_ids':['a','b','c'],'train_probabilities':[.25,.25,.5]},np.random.default_rng(seed+17))
    kw=dict(real_ratio=.5,model_capacity=12,reward_scale=100.,scenario_seed=seed+1,model_seed=seed+2,validation_fraction=.2) if mbpo else None
    a=NativePolicy(env=e,hidden_sizes=(8,8),replay_size=32,start_steps=start,batch_size=batch,updates_per_step=1,mbpo_kwargs=kw)
    a.model.action_space.seed(seed+29)
    return e,a


def test_gymnasium_contract_and_native_learning():
    check_env(PVEnv(Physical()),warn=True)
    torch.manual_seed(4);np.random.seed(4)
    e,a=make(start=2)
    m=a.model
    # In SB3 2.7.1, log_std_init is only used by gSDE. Standard SAC
    # (use_sde=False) uses its ordinary Linear log_std head initialization.
    # Validate the actual distribution parameters, not an inapplicable bias.
    assert a.spec['log_std_init'] is None and a.spec['use_sde'] is False
    assert m.use_sde is False
    probe = torch.zeros((2, m.observation_space.shape[0]), dtype=torch.float32, device=m.device)
    with torch.no_grad():
        mean, log_std, _ = m.actor.get_action_dist_params(probe)
    assert torch.isfinite(mean).all() and torch.isfinite(log_std).all()
    assert ((log_std >= -20.0) & (log_std <= 2.0)).all()
    assert torch.isfinite(log_std.exp()).all() and (log_std.exp() > 0).all()
    assert type(m) is SAC and type(m.replay_buffer) is ReplayBuffer
    before={k:v.clone() for k,v in m.actor.state_dict().items()}
    m.learn(3,reset_num_timesteps=False)
    assert m.num_timesteps==3 and a.updates==1 and e.steps==0
    b=m.replay_buffer
    assert b.size()==3 and b.dones[:3,0].tolist()==[0.,0.,1.]
    assert np.isclose(b.next_observations[2,0,TAU],0.) and not b.timeouts[:3].any()
    from mbpo.geometry10 import decode_panel_azimuth, PANEL_AZ
    expected_rewards = []
    for i in range(3):
        delta_tilt = float((b.next_observations[i,0,3] - b.observations[i,0,3]) * 90.0)
        old_azimuth = float(decode_panel_azimuth(b.observations[i,0,PANEL_AZ]))
        new_azimuth = float(decode_panel_azimuth(b.next_observations[i,0,PANEL_AZ]))
        delta_azimuth = new_azimuth - old_azimuth
        expected_rewards.append(100 * (.01 - actuator_movement_cost_kwh(delta_tilt, delta_azimuth)))
    assert np.allclose(b.rewards[:3,0], expected_rewards, atol=2e-6)
    assert any(not torch.equal(v,before[k]) for k,v in m.actor.state_dict().items())
    assert np.isfinite(a.logger.means()['critic_loss'])
    assert np.isfinite(a.alpha) and a.alpha>0
    # Monitor reports physical episode return; the buffer is scaled.
    assert np.isclose(m.ep_info_buffer[-1]['r'],b.rewards[:3].sum()/100.,atol=2e-6)


def test_native_target_update_and_gradient_isolation():
    torch.manual_seed(5);np.random.seed(5)
    _,a=make(start=0)
    m=a.model
    old=[p.detach().clone() for p in m.critic_target.parameters()]
    qold=[p.detach().clone() for p in m.critic.parameters()]
    piold=[p.detach().clone() for p in m.actor.parameters()]
    alpha=m.log_ent_coef.detach().clone()
    m.learn(1,reset_num_timesteps=False)
    assert a.updates==1
    assert any(not torch.equal(x,p) for x,p in zip(qold,m.critic.parameters()))
    assert any(not torch.equal(x,p) for x,p in zip(piold,m.actor.parameters()))
    assert not torch.equal(alpha,m.log_ent_coef)
    optimizer_ids={id(p) for opt in (m.actor.optimizer,m.critic.optimizer,m.ent_coef_optimizer) for g in opt.param_groups for p in g['params']}
    assert not m.critic_target.training
    for p,b,q in zip(m.critic_target.parameters(),old,m.critic.parameters()):
        assert p.grad is None and id(p) not in optimizer_ids
        torch.testing.assert_close(p,b*(1-m.tau)+q.detach()*m.tau,atol=1e-7,rtol=1e-6)
    assert type(m.actor.optimizer) is torch.optim.Adam and type(m.critic.optimizer) is torch.optim.Adam and type(m.ent_coef_optimizer) is torch.optim.Adam


def test_training_diagnostics_are_read_only_and_finite():
    torch.manual_seed(17); np.random.seed(17)
    _env, agent = make(start=2)
    model = agent.model
    replay = model.replay_buffer
    capacity = replay.buffer_size
    agent.logger.reset_episode()
    with instrument_sac_training(model):
        model.learn(total_timesteps=3, reset_num_timesteps=False)
    assert model.replay_buffer is replay
    assert type(model.replay_buffer) is ReplayBuffer
    assert model.replay_buffer.buffer_size == capacity and model.replay_buffer.size() == 3
    metrics = agent.logger.means()
    for key in ('entropy', 'actor_std', 'q_mean', 'target_mean',
                'critic_grad_norm', 'actor_grad_norm'):
        assert np.isfinite(metrics[key]), (key, metrics[key])
    assert all(len(values) == 1 for values in agent.logger.episode.values())


def test_linear_angle_movement_cost_is_sample_time_invariant():
    k_tilt, k_az = actuator_movement_cost_coefficients_kwh_per_degree(
        actuator_power_w=30., slew_rate_tilt_deg_s=1.5,
        slew_rate_azimuth_deg_s=2., scale=1.)
    assert np.isclose(k_tilt, 5.555555555555556e-6, rtol=0, atol=1e-15)
    assert np.isclose(k_az, 4.166666666666667e-6, rtol=0, atol=1e-15)
    # Exact algebraic parity with P_motor * movement_duration / 3.6e6.
    for dt, da in ((0.,0.),(45.,90.),(-90.,180.),(17.5,-63.)):
        linear = actuator_movement_cost_kwh(dt, da)
        duration_based = 30. * (abs(dt)/1.5 + abs(da)/2.) / 3.6e6
        assert np.isclose(linear, duration_based, rtol=0, atol=1e-15)
    assert np.isclose(actuator_movement_cost_kwh(90.,180.), .00125, atol=1e-15)
    # One normalized relative action is bounded to 5 degrees tilt and
    # 10 degrees azimuth; sequential actuator time fits the 300 s interval.
    max_relative_seconds = 5. / 1.5 + 10. / 2.
    assert np.isclose(max_relative_seconds, 8.333333333333334)
    assert max_relative_seconds <= 300.


def test_reference_time_grid_is_strictly_five_minutes():
    from SB3_workspace.env import validate_reference_grid
    from mbpo.env.simulation_clock import CLOCK
    class PhysicalGrid:
        def __init__(self, step_seconds=CLOCK.control_dt_s, multirate=True):
            self.horizon=CLOCK.horizon
            self.unwrapped=self
            self.num_action_steps=CLOCK.horizon
            self.periods=CLOCK.periods
            self.multirate_enabled=multirate
            self.interval_hours=step_seconds/3600.
            self.times=(np.datetime64('2025-01-01T'+CLOCK.episode_start_utc)
                        + np.arange(CLOCK.periods)*np.timedelta64(step_seconds,'s'))
    assert validate_reference_grid(PhysicalGrid())['interval_seconds']==CLOCK.control_dt_s
    with pytest.raises(ValueError, match='multirate'):
        validate_reference_grid(PhysicalGrid(multirate=False))
    with pytest.raises(ValueError, match='interval_hours'):
        validate_reference_grid(PhysicalGrid(step_seconds=2*CLOCK.control_dt_s))
    bad=PhysicalGrid();bad.times[-1]+=np.timedelta64(1,'s')
    with pytest.raises(ValueError, match='uniformly spaced'):
        validate_reference_grid(bad)


class Inject(BaseCallback):
    """Synthetic numeric fixture, at the exact native rollout-end hook."""
    def _on_step(self): return True
    def _on_rollout_end(self):
        b=self.model.replay_buffer
        if self.num_timesteps==3:
            assert b.size()==3 and b.dones[2,0]==1. and b.next_observations[2,0,-1]==0.
            assert self.model._n_updates==0
            # Insert distinct physical reward so the scale and source mix are auditable.
            s=b.observations[2,0].copy();sn=b.next_observations[2,0].copy();a=b.actions[2,0].copy()
            b.model_pool.add(s,a,.02,sn,True,generation=1)


def test_native_mbpo_callback_and_mixed_replay():
    import pytest
    if torch.version.cuda is not None or getattr(torch.version, 'hip', None) is not None:
        pytest.skip('MBPO requires a CPU-only PyTorch build')
    torch.manual_seed(6);np.random.seed(6)
    _,a=make(start=2,batch=2,mbpo=True)
    a.model.learn(3,reset_num_timesteps=False,callback=Inject())
    b=a.model.replay_buffer
    assert isinstance(b,MixedReplay) and b.batch_counts==[(1,1)]
    view=b.real_view();assert len(view)==3 and len(b.model_pool)==1
    assert len(set(view.scenario_ids[:3]))==1
    assert np.isclose(view.rewards[:3].sum(),b.rewards[:3].sum()/100.)
    assert set(view.state_dict()['scenario_names'])==set(view.scenario_names)
    batch=b.sample(2);assert torch.isclose(batch.rewards,torch.tensor(2.)).sum().item()==1
    assert batch.discounts is None
    assert b.model_pool.prune_before_generation(2)==1
    assert b.sample(2).rewards.max()<2. and b.batch_counts[-1]==(2,0)


def test_checkpoint_resume_replays_native_auto_reset():
    # Compare one uninterrupted and one restored run across the warm-up boundary.
    torch.manual_seed(71);np.random.seed(71)
    e,a=make(start=4)
    a.model.learn(3,reset_num_timesteps=False)
    archive=a.state_dict();replay=a.replay_state()
    sr,pr=e.checkpoint_rng();explore=deepcopy(a.model.action_space.np_random.bit_generator.state)
    torch_rng=torch.get_rng_state();numpy_rng=np.random.get_state()
    a.model.learn(3,reset_num_timesteps=False)
    expected={k:v.clone() for k,v in a.model.policy.state_dict().items()}
    real=a.model.replay_buffer
    # Construction/load may consume RNG; restore the experiment streams after it.
    e2,b=make(start=4);b.load_state_dict(archive)
    legacy_replay = dict(replay); legacy_replay.pop('action_semantics', None)
    with pytest.raises(ValueError, match='action semantics'):
        b.load_replay_state(legacy_replay)
    b.load_replay_state(replay)
    e2.scenario_rng.bit_generator.state=sr;e2.physical.np_random.set_state(pr)
    b.model.action_space.np_random.bit_generator.state=explore
    torch.set_rng_state(torch_rng);np.random.set_state(numpy_rng)
    b.model.learn(3,reset_num_timesteps=False)
    assert b.updates==a.updates==2 and b.model.num_timesteps==a.model.num_timesteps==6
    restored=b.model.replay_buffer
    for k in ('observations','next_observations','actions','rewards','dones','timeouts'):
        np.testing.assert_array_equal(getattr(real,k)[:6],getattr(restored,k)[:6])
    for k,v in b.model.policy.state_dict().items():torch.testing.assert_close(v,expected[k],atol=1e-7,rtol=1e-6)
    np.testing.assert_allclose(a.act(e.physical.state,True),b.act(e2.physical.state,True),atol=1e-7,rtol=1e-6)


def test_mbpo_native_serialization_retains_model_storage_aliases():
    import pytest
    if torch.version.cuda is not None or getattr(torch.version, 'hip', None) is not None:
        pytest.skip('MBPO requires a CPU-only PyTorch build')
    torch.manual_seed(9);np.random.seed(9)
    _,a=make(start=2,batch=2,mbpo=True)
    a.model.learn(3,reset_num_timesteps=False,callback=Inject())
    state=a.state_dict(); replay=a.replay_state()
    _,b=make(start=2,batch=2,mbpo=True)
    b.load_state_dict(state);b.load_replay_state(replay)
    rb=b.model.replay_buffer
    assert isinstance(rb,MixedReplay) and rb.size()==3 and len(rb.model_pool)==1
    p=rb.model_pool
    assert np.shares_memory(p.states,p._storage.observations)
    assert np.shares_memory(p.rewards,p._storage.rewards)
    assert torch.isclose(rb.sample(2).rewards,torch.tensor(2.)).sum().item()==1
    assert p.prune_before_generation(2)==1 and len(p)==0
    assert rb.sample(2).rewards.max()<2.


def test_ensemble_fits_only_native_real_rows_and_supplies_mixed_updates():
    from MBPO_workspace.src.dynamics import DynamicsEnsemble, StructuredFakeEnv
    from mbpo.geometry10 import target_orientation_from_action, solar_features
    torch.manual_seed(71);np.random.seed(71)
    rng=np.random.default_rng(71)
    rb=MixedReplay(4096,Physical.observation_space,Physical.action_space,device='cpu',n_envs=1,
        optimize_memory_usage=False,handle_timeout_termination=True,real_ratio=.85,model_capacity=1600,
        reward_scale=100.,scenario_seed=17,model_seed=8,validation_fraction=.2)
    for day in range(30):
        tilt,az,w=30.,315.,100.+day
        for t in range(195):
            a=rng.uniform(-1,1,2).astype(np.float32)
            z,sun=80.-t/4,30.+t
            s=build(w,40+w*.1,20+w*.15,tilt,az,z,sun,(195-t)/195)
            tilt,az,dt,da=target_orientation_from_action(tilt,az,a)
            w+=1.5+.2*np.sin(t/20)
            sn=build(w,40+w*.1,20+w*.15,tilt,az,z-.25,sun+1,(194-t)/195)
            mean=(float(s[2])+float(sn[2]))*.5
            gross=mean*2000./12000.
            cost=30*(abs(dt)/1.5+abs(da)/2)/3.6e6
            r=gross-cost
            rb.add(s[None],sn[None],a[None],np.array([100*r],np.float32),np.array([t==194]),[{'scenario_id':f'day{day}','physical_reward_kwh':r,'energy_kwh':gross,'movement_cost':cost,'interval_mean_power_w':mean*2000.,'TimeLimit.truncated':False}])
    assert rb.size()==4096 and rb.pos==5850%4096
    view=rb.real_view();tr,ho=view.scenario_split(.2,0)
    assert not set(view.scenario_ids[tr]) & set(view.scenario_ids[ho])
    rs,ids=view.rollout_states(400,with_scenarios=True)
    assert all(view._validation_roles[i]=='train' for i in ids)
    model=DynamicsEnsemble(num_models=5,num_elites=3,hidden_dim=64,seed=3,device='cpu')
    nets=model.weather_nets+model.power_nets
    old=[[p.detach().clone() for p in n.parameters()] for n in nets]
    stats=model.fit(view,max_samples=6000,epochs=5,patience=5,batch_size=512)
    assert model.fit_count==1 and model.fitted and np.isfinite(stats['model_val_nll'])
    assert len(set(model.weather_elites))==len(set(model.power_elites))==3
    assert all(len(opt.state)>0 for opt in model.weather_optimizers+model.power_optimizers)
    assert all(any(not torch.equal(p,q) for p,q in zip(before,net.parameters())) for before,net in zip(old,nets))
    _,policy=make(start=2,batch=2)
    actions=policy.act(rs,deterministic=False)
    d1,u1=model.predict_delta(rs,actions,rng=np.random.default_rng(5),clip_to_bounds=False)
    d2,u2=model.predict_delta(rs,-actions,rng=np.random.default_rng(5),clip_to_bounds=False)
    np.testing.assert_array_equal(d1[:,:2],d2[:,:2])
    clone=DynamicsEnsemble(num_models=5,num_elites=3,hidden_dim=64,seed=91,device='cpu')
    clone.load_state_dict(deepcopy(model.state_dict()))
    d1,u1=model.predict_delta(rs,actions);d2,u2=clone.predict_delta(rs,actions)
    np.testing.assert_array_equal(d1,d2);np.testing.assert_array_equal(u1,u2)
    # Numerical ephemeris fixture only; real NSRDB parity/integration is a separate gate.
    class Ref:
        horizon=195;num_action_steps=195;periods=196
        movement_penalty=1.;movement_cost_mode='geometry';actuator_power_w=30.
        slew_rate_tilt_deg_s=1.5;slew_rate_azimuth_deg_s=2.;interval_hours=1/12
        def __init__(self): self.unwrapped=self
    class Ephemeris:
        def next(self,states,scenario_ids):
            assert len(states)==len(scenario_ids)
            return states[:,6:9].copy()
    fake=StructuredFakeEnv(model,Ref());fake.solar_context=Ephemeris()
    ns,rewards,dones,unc,valid=fake.step(rs,actions,stochastic=True,scenario_ids=ids,project_to_bounds=False)
    assert valid.sum()>=39
    for i in np.flatnonzero(valid): rb.model_pool.add(rs[i],actions[i],float(rewards[i]),ns[i],bool(dones[i]),generation=model.fit_count)
    b=rb.sample(256)
    assert rb.batch_counts[-1]==(217,39) and len(b.observations)==256
    assert rb.size()==4096 and len(rb.model_pool)==int(valid.sum())
    np.testing.assert_array_equal(b.dones.cpu().numpy()[:,0].astype(bool),np.isclose(b.next_observations.cpu().numpy()[:,-1],0.,atol=1e-7))


def test_native_gaussian_model_nll_and_gradient():
    from MBPO_workspace.src.dynamics import gaussian_nll
    m=torch.tensor([[.4,-.2]],requires_grad=True);ls=torch.tensor([[.1,-.5]],requires_grad=True);y=torch.tensor([[.2,.3]])
    loss=gaussian_nll(m,ls,y)
    ref=-torch.distributions.Normal(m,ls.exp()).log_prob(y).sum(-1).mean()
    torch.testing.assert_close(loss,ref)
    a=torch.autograd.grad(loss,(m,ls),retain_graph=True);b=torch.autograd.grad(ref,(m,ls))
    for x,z in zip(a,b):torch.testing.assert_close(x,z)

def test_ensemble_initialization_is_rng_isolated_and_actor_paired():
    import pytest
    if torch.version.cuda is not None or getattr(torch.version, 'hip', None) is not None:
        pytest.skip('MBPO actor pairing requires a CPU-only PyTorch build')
    from MBPO_workspace.src.dynamics import DynamicsEnsemble

    # The ensemble seed controls its weights, while construction preserves the
    # process-wide CPU RNG stream that native SB3 SAC uses.
    torch.manual_seed(71)
    before = torch.get_rng_state().clone()
    first = DynamicsEnsemble(num_models=5, num_elites=3, hidden_dim=16,
                             seed=171, device='cpu')
    assert torch.equal(before, torch.get_rng_state())
    first_state = [
        [p.detach().clone() for p in net.parameters()]
        for net in first.weather_nets + first.power_nets
    ]

    # The same ensemble seed gives identical weights even after a different
    # caller RNG state has been established.
    torch.manual_seed(999)
    second = DynamicsEnsemble(num_models=5, num_elites=3, hidden_dim=16,
                              seed=171, device='cpu')
    second_state = [
        [p.detach().clone() for p in net.parameters()]
        for net in second.weather_nets + second.power_nets
    ]
    for left_net, right_net in zip(first_state, second_state):
        for left, right in zip(left_net, right_net):
            torch.testing.assert_close(left, right, rtol=0, atol=0)

    # Reproduce the actual MBPO construction order: the ensemble exists before
    # attach_native constructs SAC. Paired SAC and MBPO runs must start with
    # identical native actor parameters for the same experiment seed.
    torch.manual_seed(73)
    np.random.seed(73)
    _, sac = make(seed=73, start=2, mbpo=False)
    sac_actor = {k: v.detach().clone() for k, v in sac.model.actor.state_dict().items()}

    torch.manual_seed(73)
    np.random.seed(73)
    _ = DynamicsEnsemble(num_models=5, num_elites=3, hidden_dim=16,
                         seed=173, device='cpu')
    _, mbpo = make(seed=73, start=2, mbpo=True)
    for key, value in mbpo.model.actor.state_dict().items():
        torch.testing.assert_close(value, sac_actor[key], rtol=0, atol=0)

