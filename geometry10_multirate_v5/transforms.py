"""Exact anchored source transformations for the audited SB3 commit."""
from pathlib import Path
import re


def one(s, old, new):
    n=s.count(old)
    if n!=1: raise ValueError(f'Expected exactly one source anchor, found {n}: {old[:120]!r}')
    return s.replace(old,new,1)


def many(s, old, new):
    if old not in s:raise ValueError(f'Missing source anchor: {old[:120]!r}')
    return s.replace(old,new)


def block(s,start,end,new):
    if s.count(start)!=1:raise ValueError(f'Invalid block start {start!r}')
    i=s.index(start);j=s.index(end,i+len(start));return s[:i]+new+s[j:]


def pv_tracking(s):
    s=one(s,"DEFAULT_START_TIME = '08:45'\nDEFAULT_PERIODS = 196\nDEFAULT_FREQ = '5min'\nDEFAULT_EPISODE_STEPS = DEFAULT_PERIODS - 1  # 195 transitions per episode\nDEFAULT_CONTROL_INTERVAL_MINUTES = 5.0", """from mbpo.env.simulation_clock import (START_UTC as DEFAULT_START_TIME,
    PERIODS as DEFAULT_PERIODS, FREQUENCY as DEFAULT_FREQ,
    HORIZON as DEFAULT_EPISODE_STEPS, CONTROL_SECONDS)
DEFAULT_CONTROL_INTERVAL_MINUTES = CONTROL_SECONDS / 60.0""")
    s=one(s,'        self.step_index = 0\n        self._episode_obs_noise = None','        self.step_index = 0\n        self._interval_grid = None  # regenerated from the realized weather, without RNG\n        self._episode_obs_noise = None')
    s=one(s,"    def step(self, action):\n        if self.observation_mode == 'geometry10':", """    def step(self, action):
        initial_tilt, initial_azimuth = float(self.tilt), float(self.azimuth)
        decision_index = self.step_index
        if self.observation_mode == 'geometry10':
            if decision_index >= self.num_action_steps:
                raise RuntimeError('Reset required after the last control interval')""")
    s=one(s,'        energy_kwh = power * self.interval_hours / 1000.0', '''        # Endpoint power remains the state feature. Integrate actual slew + hold
        # over the preceding control interval for the physical energy reward.
        interval_mean_power = float(power)
        movement_seconds = None
        if self.observation_mode == 'geometry10':
            from mbpo.env.interval_physics import build_grid, integrate
            if self._interval_grid is None:
                self._interval_grid = build_grid(self)
            interval_mean_power, energy_kwh, movement_seconds = integrate(
                self, self._interval_grid, decision_index, initial_tilt, initial_azimuth,
                executed_delta_tilt, executed_delta_azimuth)
        else:
            energy_kwh = power * self.interval_hours / 1000.0''')
    s=one(s,"            'power_dc_w': float(power),", """            'power_dc_w': float(power),  # instantaneous at response boundary
            'boundary_power_w': float(power),
            'interval_mean_power_w': float(interval_mean_power),
            'decision_timestamp_utc': self.times[decision_index].isoformat(),
            'response_timestamp_utc': self.current_time.isoformat(),
            'control_dt_s': float(self.interval_hours*3600.),
            'initial_tilt_deg': initial_tilt,
            'initial_azimuth_deg': initial_azimuth,
            'movement_seconds': movement_seconds,""")
    s=one(s,'        info.update(time_meta)', '''        if self.observation_mode == 'geometry10':
            info['interval_physics'] = self._interval_grid.clock.metadata()
            # JSON-safe exogenous midpoint nodes, used by matched oracle diagnostics.
            info['interval_weather_nodes'] = self._interval_grid.nodes[decision_index].tolist()
        info.update(time_meta)''')
    s=one(s,'# reward uses NSRDB weather + pvlib geometry at that same timestamp (post-action pose).','# Geometry10 reward integrates finite-rate movement on a finer physics grid;\n# its next observation retains native endpoint weather and instantaneous power.')
    return s


def stage_a(s):
    return one(s,'Uses original discrete-time kinematics, reward, observational POMDP interface,\nNSRDB scenario sampler, and terminal/time conventions without modification.', 'Uses the shared Geometry10 slew/energy quadrature and the original native\nNSRDB decision grid, observational POMDP interface and scenario sampler.')


def physics_revision(s):
    return one(s,"PHYSICS_REVISION = 'stageA_nsrdb_recorded_albedo_v1'", "PHYSICS_REVISION = 'stageA_nsrdb_recorded_albedo_multirate_v2'")


def base_config(s):
    return one(s,"EPISODE_START_TIME = '08:45'\nEPISODE_PERIODS = 196\nEPISODE_FREQ = '5min'\nEPISODE_ACTION_STEPS = EPISODE_PERIODS - 1  # 195", """from mbpo.env.simulation_clock import START_UTC, PERIODS, FREQUENCY, HORIZON
EPISODE_START_TIME = START_UTC
EPISODE_PERIODS = PERIODS
EPISODE_FREQ = FREQUENCY
EPISODE_ACTION_STEPS = HORIZON""")


def config_reader(s):
    # The existing loader intentionally parses literal dictionaries without
    # importing legacy Ray/TensorFlow config. Seed ONLY this named clock module.
    s=one(s,'def _module_constants(path):\n    known = {}', """def _module_constants(path):
    known = (_module_constants(ROOT / 'mbpo/env/simulation_clock.py')
             if Path(path).resolve() == _BASE.resolve() else {})""")
    return s


def nsrdb(s):
    s=one(s,"DEFAULT_EPISODE_START_TIME = '08:45'\nDEFAULT_EPISODE_PERIODS = 196", """from mbpo.env.simulation_clock import (START_UTC as DEFAULT_EPISODE_START_TIME,
    PERIODS as DEFAULT_EPISODE_PERIODS, WEATHER_SECONDS)""")
    s=one(s,'if abs(step_min - 5.0) > 0.01:', 'if abs(step_min - WEATHER_SECONDS/60.0) > 0.01:')
    return s


def sac_env(s):
    s=one(s,'        self.resolved_mdp = {',"""        from mbpo.env.simulation_clock import Clock
        self.resolved_mdp = {
            'interval_physics': Clock(control_seconds=float(source.interval_hours)*3600.).metadata(),""")
    s=one(s,"            expected_energy = float(info['power_dc_w']) * float(self.env.interval_hours) / 1000.0", """            expected_energy = float(info['interval_mean_power_w']) * float(self.env.interval_hours) / 1000.0
            if not np.isclose(info['boundary_power_w'], info['power_dc_w'], rtol=0, atol=1e-10):
                raise RuntimeError('Boundary power metadata mismatch')""")
    s=one(s,"        actual_time = pd.Timestamp(info['timestamp_utc_iso'])", """        actual_time = pd.Timestamp(info['timestamp_utc_iso'])
        if (pd.Timestamp(info['decision_timestamp_utc']) != self.env.times[self.steps-1]
                or pd.Timestamp(info['response_timestamp_utc']) != expected_time
                or info['interval_physics'] != self.resolved_mdp['interval_physics']):
            raise RuntimeError('Physical interval clock or integration contract changed')""")
    s=one(s,'for module in (pv_power_backend, pvlib_physics, pv_tracking, stage_a_pv_tracking, stage_a_data_contract, trajectory_uncertainty):',"""from mbpo.env import interval_physics, simulation_clock
            for module in (pv_power_backend, pvlib_physics, pv_tracking, stage_a_pv_tracking, stage_a_data_contract, trajectory_uncertainty, interval_physics, simulation_clock):""")
    return s


def sb3_env(s):
    s=one(s,'def validate_reference_grid(physical, *, horizon=195, interval_seconds=300):', '''from mbpo.env.simulation_clock import HORIZON, CONTROL_SECONDS


def validate_reference_grid(physical, *, horizon=HORIZON, interval_seconds=CONTROL_SECONDS):''')
    return s


def replay(s):
    s=one(s,'        self.generations = parent.real_generations','        self.generations = parent.real_generations\n        self.interval_mean_power_w = parent.interval_mean_power_w')
    s=one(s,'    def load_state_dict(self, *args, **kwargs):', '''    def state_dict(self):
        state = super().state_dict()
        state['interval_mean_power_w'] = self.interval_mean_power_w[:self.count].copy()
        return state

    def load_state_dict(self, *args, **kwargs):''')
    s=one(s,'        self.real_generations = np.full(self.buffer_size, -1, dtype=np.int64)','        self.real_generations = np.full(self.buffer_size, -1, dtype=np.int64)\n        self.interval_mean_power_w = np.full(self.buffer_size, np.nan, dtype=np.float64)')
    s=one(s,"        raw = float(infos[0]['physical_reward_kwh'])", """        raw = float(infos[0]['physical_reward_kwh'])
        from mbpo.env.simulation_clock import W_TO_KWH
        from mbpo.geometry10 import POWER_NORM
        mean_power = float(infos[0]['interval_mean_power_w'])
        if not np.isfinite(mean_power) or not 0 <= mean_power <= POWER_NORM:
            raise ValueError('Real interval-mean power outside model label support')
        if not np.isclose(mean_power*W_TO_KWH, float(infos[0]['energy_kwh']), rtol=0., atol=1e-9):
            raise ValueError('Real interval-mean power/energy identity failed')
        if not np.isclose(raw, float(infos[0]['energy_kwh'])-float(infos[0]['movement_cost']), rtol=0., atol=1e-9):
            raise ValueError('Real interval reward identity failed')""")
    s=one(s,'        self.scenario_ids[slot] = self._scenario_index[sid]','        self.scenario_ids[slot] = self._scenario_index[sid]\n        self.interval_mean_power_w[slot] = mean_power')
    s=one(s,"        pool_state = state.pop('_model_pool_state')", """        pool_state = state.pop('_model_pool_state')
        if 'interval_mean_power_w' not in state:
            raise ValueError('Endpoint-only replay is incompatible with multirate rewards')""")
    return s


def dynamics(s):
    s=one(s,'DYNAMICS_SCHEMA = 6','DYNAMICS_SCHEMA = 7\nfrom mbpo.geometry10 import POWER_NORM\nfrom mbpo.env.interval_physics import energy_kwh, motor_energy_kwh')
    s=one(s,'GaussianDeltaNet(hidden_dim, POWER_DIM, 1)','GaussianDeltaNet(hidden_dim, POWER_DIM, 2)')
    s=one(s,'self.power_ymean = np.zeros(1, np.float32)','self.power_ymean = np.zeros(2, np.float32)')
    s=one(s,'self.power_ystd = np.ones(1, np.float32)','self.power_ystd = np.ones(2, np.float32)')
    s=one(s,'        yp = (nxt[:, 2:3] - states[:, 2:3]).astype(np.float32)', '''        # Physical interval mean is an independent supervised target, not a
        # next-state feature. Stored from real simulation, never synthesized.
        mean_power = np.asarray(replay.interval_mean_power_w[indices],np.float64)/POWER_NORM
        if mean_power.shape!=(len(states),) or not np.isfinite(mean_power).all() or ((mean_power<0)|(mean_power>1)).any():
            raise ValueError('Missing/invalid interval mean power labels')
        yp = np.column_stack((nxt[:,2]-states[:,2],mean_power)).astype(np.float32)''')
    s=one(s,'        truth = next_states[:, :3]', '''        interval_truth = np.asarray(replay.interval_mean_power_w[holdout],float)/POWER_NORM
        interval_pred = np.clip(mp.mean(0)[:,1],0.,1.)
        interval_rmse = float(np.sqrt(np.mean((interval_pred-interval_truth)**2)))
        interval_base = float(np.sqrt(np.mean((states[:,2]-interval_truth)**2)))
        interval_skill = (interval_base-interval_rmse)/max(interval_base,1e-8)
        truth = next_states[:, :3]''')
    s=one(s,'+ np.mean([ps[i] for i in pe])) / 2.0)', '+ np.mean([ps[i] for i in pe]) / 2.0) / 2.0)')
    s=one(s,"            'model_val_power_rmse_norm': float(rmse[2]),", """            'model_val_power_rmse_norm': float(rmse[2]),
            'model_val_interval_power_rmse_norm': interval_rmse,
            'model_persistence_interval_power_rmse_norm': interval_base,
            'model_skill_interval_vs_persistence': interval_skill,""")
    # Preserve the three-channel diagnostic API unless the caller explicitly
    # asks for the fourth (absolute normalized mean-power) channel.
    s=one(s,'    def predict_distribution(self, states, actions):','    def predict_distribution(self, states, actions, *, include_interval=False):')
    s=one(s,'np.clip(states[:, 2:3]+pmu.mean(0), 0., 1.)-states[:, 2:3]), axis=1)', 'np.clip(states[:, 2:3]+pmu.mean(0)[:,:1], 0., 1.)-states[:, 2:3],\n             np.clip(pmu.mean(0)[:,1:2],0.,1.)), axis=1)')
    s=one(s,'        return (mean.astype(np.float32), ale.astype(np.float32), epi.astype(np.float32),\n                total.astype(np.float32), score.astype(np.float32))','''        n=4 if include_interval else 3
        return (mean[:,:n].astype(np.float32), ale[:,:n].astype(np.float32), epi[:,:n].astype(np.float32),
                total[:,:n].astype(np.float32), score.astype(np.float32))''')
    s=one(s,'                      clip_to_bounds=True):','                      clip_to_bounds=True, include_interval=False):')
    s=one(s,'rng.normal(size=(len(states), 1))','rng.normal(size=(len(states), 2))')
    s=one(s,'        raw_power = states[:, 2:3]+dp','        raw_power = np.column_stack((states[:,2]+dp[:,0], dp[:,1]))')
    s=one(s,'        dp = (np.clip(raw_power, 0., 1.) if clip_to_bounds else raw_power) - states[:, 2:3]', '''        power = np.clip(raw_power, 0., 1.) if clip_to_bounds else raw_power
        dp = np.column_stack((power[:,0]-states[:,2],power[:,1]))''')
    s=one(s,'+ (pmu.std(0)[:,0]/self.power_ystd[0])**2)/3.0)', '+ 2.0*np.mean((pmu.std(0)/self.power_ystd[None,:])**2,axis=1))/4.0)')
    s=one(s,'        return np.concatenate((dw, dp), axis=1).astype(np.float32), score.astype(np.float32)', '''        result=np.concatenate((dw,dp),axis=1).astype(np.float32)
        return (result if include_interval else result[:,:3]), score.astype(np.float32)''')
    s=many(s,"'torch_gaussian_ensemble_v1'","'torch_gaussian_ensemble_interval_v2'")
    s=one(s,'    def _step_base(self, states, actions, max_std=None, stochastic=True, *, scenario_ids=None,', '''    def reward_from_mean_power(self, states, actions, mean_power_norm):
        """Exact physical motor cost + learned mean generation, in raw kWh."""
        _,_,_,dt,da,_ = pose_transition(states, actions, self.horizon)
        cost = motor_energy_kwh(dt,da,self.slew_rate_tilt_deg_s,
            self.slew_rate_azimuth_deg_s,self.actuator_power_w,self.movement_penalty)
        gross = energy_kwh(np.asarray(mean_power_norm,float)*self.power_norm,self.interval_hours*3600.)
        return gross-cost, gross, cost

    def _step_base(self, states, actions, max_std=None, stochastic=True, *, scenario_ids=None,''')
    s=one(s,'states, actions, stochastic=stochastic, clip_to_bounds=bool(project_to_bounds))','states, actions, stochastic=stochastic, clip_to_bounds=bool(project_to_bounds), include_interval=True)')
    s=one(s,'delta.shape != (len(states), 3)','delta.shape != (len(states), 4)')
    s=one(s,'        raw_next = states[:, :3] + delta','        raw_next = states[:, :3] + delta[:,:3]\n        mean_power = delta[:,3]')
    s=one(s,'& ((raw_next >= 0.0) & (raw_next <= 1.0)).all(axis=1))','& ((raw_next >= 0.0) & (raw_next <= 1.0)).all(axis=1)\n                         & (mean_power>=0.) & (mean_power<=1.))')
    s=block(s,'        gross = nxt[:, 2] * self.power_norm * self.interval_hours / 1000.0','        mask = (finite_prediction', '''        reward,_,_ = self.reward_from_mean_power(states,actions,mean_power)
        reward = reward.astype(np.float32)

''')
    return s


def ensemble_tools(s):
    return one(s,'score=(geometric_js(wmu,wsd)+geometric_js(pmu,psd))/3.','score=(geometric_js(wmu,wsd)+geometric_js(pmu,psd))/4.')


def trainer(s):
    s=one(s,"or stats['model_skill_all_channels_vs_persistence'] <= 0):", "or stats['model_skill_all_channels_vs_persistence'] <= 0\n                or stats['model_skill_interval_vs_persistence'] <= 0):")
    s=one(s,"        self.epoch = int(ck['epoch'])", """        np.testing.assert_array_equal(self.real_pool.interval_mean_power_w[:len(self.real_pool)],
            ck['real_pool']['interval_mean_power_w'])
        self.epoch = int(ck['epoch'])""")
    return s


def workflow(s):
    return one(s,"'model_val_power_rmse_norm','model_mean_epistemic_std_norm'", "'model_val_power_rmse_norm','model_val_interval_power_rmse_norm','model_persistence_interval_power_rmse_norm','model_skill_interval_vs_persistence','model_mean_epistemic_std_norm'")


def audit_support(s):
    s=one(s,"'trajectory_uncertainty')]","'trajectory_uncertainty','simulation_clock','interval_physics')]")
    s=one(s, "'SAC_workspace/src/evaluation/evaluation.py', 'MBPO_workspace/src/evaluation.py', ", '')
    s=one(s,'envelope_template=None, env=None, envelope_totals=None):','envelope_template=None, env=None, envelope_totals=None, include_interval=False):')
    s=one(s,'stochastic=True,rng=rng,record=False)','stochastic=True,rng=rng,record=False,include_interval=True) if include_interval else ensemble.predict_delta(np.tile(x,(samples,1)),np.tile(a,(samples,1)),stochastic=True,rng=rng,record=False)')
    s=one(s,'d=np.asarray(d,dtype=float).reshape(samples,n,3)','d=np.asarray(d,dtype=float).reshape(samples,n,4 if include_interval else 3)')
    s=one(s,'+d.reshape(-1,3)','+d[:,:,:3].reshape(-1,3)')
    return s


def model_validation(s):
    s=one(s,'    states, actions, next_states, rewards = [], [], [], []','    states, actions, next_states, rewards, gross = [], [], [], [], []')
    s=one(s,'        rewards.append(float(reward))','        rewards.append(float(reward))\n        gross.append(float(_info["energy_kwh"]))')
    s=one(s,'            np.asarray(rewards, dtype=np.float64))','            np.asarray(rewards, dtype=np.float64), np.asarray(gross,dtype=np.float64))')
    s=one(s,'        external_means=[]; external_quantiles=[]; external_disagreement=[]','        external_means=[]; external_quantiles=[]; external_disagreement=[]\n        external_gross=[]; external_pred_gross=[]; external_interval_sd=[]; external_interval_quantiles=[]')
    s=one(s,'            states, actions, next_states, rewards = _run_policy_trajectory(','            states, actions, next_states, rewards, gross = _run_policy_trajectory(')
    s=one(s,'envelope_template=pred_next,env=env.unwrapped,envelope_totals=external_sample_envelope)','envelope_template=pred_next,env=env.unwrapped,envelope_totals=external_sample_envelope,include_interval=True)')
    s=block(s,'            # Exact reward is affine in clipped power, with fixed movement cost.','            external_means.append', '''            # Boundary power is a next-state variable; interval mean drives reward.
            external_interval_sd.append(total_std[:,3]*fake_env.power_norm)
            external_interval_quantiles.append(quantiles[:,:,3]*fake_env.power_norm)
            pred_rewards,pred_gross,_=fake_env.reward_from_mean_power(states,actions,mean_delta[:,3])
            external_gross.append(gross);external_pred_gross.append(pred_gross)
            mean_delta,total_std,quantiles=mean_delta[:,:3],total_std[:,:3],quantiles[:,:,:3]
            mean_next=states[:,:3]+mean_delta
            pred_next[:,:3]=mean_next
''')
    s=one(s,"seed=diagnostic_seed(seed,sid,int(t),args.realization_id,'counterfactual'))", "seed=diagnostic_seed(seed,sid,int(t),args.realization_id,'counterfactual'),include_interval=True)")
    s=one(s,'                    mean_next=replay_obs[:3]+cf_mean[0]\n                    pred_reward=pred_reward+(mean_next[2]-pred_nxt[0,2])*fake_env.power_norm*fake_env.interval_hours/1000.', '''                    mean_next=replay_obs[:3]+cf_mean[0,:3]
                    pred_reward,cf_gross,_=fake_env.reward_from_mean_power(replay_obs[None,:],candidate[None,:],cf_mean[:,3])''')
    s=one(s,'                        "actual_reward_kwh": float(actual_reward),','''                        "actual_gross_kwh": float(_info['energy_kwh']),
                        "predicted_gross_kwh": float(cf_gross[0]),
                        "actual_interval_mean_power_w": float(_info['interval_mean_power_w']),
                        "predicted_interval_mean_power_w": float(cf_mean[0,3]*fake_env.power_norm),
                        "actual_reward_kwh": float(actual_reward),''')
    s=one(s,'        reward_error = pred_rewards - rewards', '''        gross=np.concatenate(external_gross); pred_gross=np.concatenate(external_pred_gross)
        factor=fake_env.interval_hours/1000.
        mean_actual=gross/factor; mean_pred=pred_gross/factor
        interval_sd=np.concatenate(external_interval_sd)
        interval_q=np.concatenate(external_interval_quantiles,axis=1)
        err=mean_pred-mean_actual
        external_metrics['interval_mean_power_w']={
            'rmse_w':_rmse(err),'mae_w':float(np.mean(np.abs(err))),'bias_w':float(np.mean(err)),
            'persistence_rmse_w':_rmse(states[:,2]*fake_env.power_norm-mean_actual),
            'coverage_90':float(np.mean((mean_actual>=interval_q[1])&(mean_actual<=interval_q[2]))),
            'coverage_95':float(np.mean((mean_actual>=interval_q[0])&(mean_actual<=interval_q[3])))}
        reward_error = pred_rewards - rewards''')
    s=one(s,'            row.update(actual_next_power_norm=float(next_states[i,2]),actual_reward_kwh=float(rewards[i]),predicted_reward_kwh=float(pred_rewards[i]))','''            row.update(actual_next_power_norm=float(next_states[i,2]),actual_reward_kwh=float(rewards[i]),predicted_reward_kwh=float(pred_rewards[i]),
                actual_gross_kwh=float(gross[i]),predicted_gross_kwh=float(pred_gross[i]),
                actual_interval_mean_power_w=float(mean_actual[i]),predicted_interval_mean_power_w=float(mean_pred[i]),
                persistence_interval_power_w=float(states[i,2]*fake_env.power_norm),interval_power_sd_w=float(interval_sd[i]),
                interval_power_q025_w=float(interval_q[0,i]),interval_power_q05_w=float(interval_q[1,i]),
                interval_power_q95_w=float(interval_q[2,i]),interval_power_q975_w=float(interval_q[3,i]))''')
    s=one(s,'        internal_rows = _prediction_rows(holdout_actual_delta, holdout_mean,\n                                         holdout_score, internal_meta, holdout_quantiles, holdout_total)','''        internal_rows = _prediction_rows(holdout_actual_delta, holdout_mean,
                                         holdout_score, internal_meta, holdout_quantiles, holdout_total)
        internal_y=np.asarray(ckpt['real_pool']['interval_mean_power_w'],float)[holdout_idx]
        im,_,_=hierarchical(ensemble,holdout_states,holdout_actions,seed=diagnostic_seed(seed,'interval_internal'),include_interval=True)
        internal_p=im[:,3]*fake_env.power_norm
        internal_metrics['interval_mean_power_w']={'rmse_w':_rmse(internal_p-internal_y)}
        for row,y,p in zip(internal_rows,internal_y,internal_p):
            row.update(actual_interval_mean_power_w=float(y),predicted_interval_mean_power_w=float(p))''')
    s=one(s,'The model predicts normalized DNI, DHI, and PV-power deltas; orientation, solar ephemeris and remaining horizon are reconstructed by the structured fake environment.','The model predicts DNI/DHI and boundary-power deltas plus normalized interval-average power; reward uses the interval mean and exact motor energy.')
    s=many(s,'validation_schema=2','validation_schema=3')
    s=one(s,'"validation_schema": 2','"validation_schema": 3')
    return s


def scientific(s):
    s=one(s,'import pandas as pd','import pandas as pd\nfrom mbpo.env.simulation_clock import W_TO_KWH, HORIZON, PERIODS, START_UTC, FREQUENCY')
    s=many(s,'/12000','*W_TO_KWH')
    s=one(s,"same(r,p/6,'Counterfactual reward/power error identity',atol=2e-8)","""same(r,(cf.predicted_interval_mean_power_w-cf.actual_interval_mean_power_w)*W_TO_KWH,'Counterfactual interval reward/power error identity',atol=2e-8)
    same(cf.actual_gross_kwh,cf.actual_interval_mean_power_w*W_TO_KWH,'Counterfactual actual gross')
    same(cf.predicted_gross_kwh,cf.predicted_interval_mean_power_w*W_TO_KWH,'Counterfactual predicted gross')
    same(r,cf.predicted_gross_kwh-cf.actual_gross_kwh,'Counterfactual identical actuator cost',atol=2e-8)""")
    s=one(s,"    f=predictions.copy(); f['gross_kwh']=f.actual_next_power_norm/6", "    f=predictions.copy(); f['gross_kwh']=f.actual_gross_kwh")
    s=one(s,'    err=f.predicted_reward_kwh-f.actual_reward_kwh', '''    ip=read_csv(directory/'internal_holdout_predictions.csv')
    e=ip.predicted_interval_mean_power_w-ip.actual_interval_mean_power_w
    same(np.sqrt(np.mean(e**2)),summary['internal_whole_day_holdout']['interval_mean_power_w']['rmse_w'],'Internal interval mean RMSE')
    e=f.predicted_interval_mean_power_w-f.actual_interval_mean_power_w
    m=metrics['interval_mean_power_w']; y=f.actual_interval_mean_power_w
    same([np.sqrt(np.mean(e**2)),np.mean(np.abs(e)),np.mean(e),np.sqrt(np.mean((f.persistence_interval_power_w-y)**2)),
          np.mean((y>=f.interval_power_q05_w)&(y<=f.interval_power_q95_w)),np.mean((y>=f.interval_power_q025_w)&(y<=f.interval_power_q975_w))],
         [m[k] for k in ('rmse_w','mae_w','bias_w','persistence_rmse_w','coverage_90','coverage_95')],'Interval power diagnostics')
    same(f.actual_gross_kwh,y*W_TO_KWH,'Actual interval gross')
    same(f.predicted_gross_kwh,f.predicted_interval_mean_power_w*W_TO_KWH,'Predicted interval gross')
    err=f.predicted_reward_kwh-f.actual_reward_kwh
    same(err,f.predicted_gross_kwh-f.actual_gross_kwh,'On-policy identical actuator cost',atol=2e-8)''')
    s=one(s,"expected=pd.date_range(f'{sid} 08:45',periods=196,freq='5min',tz='UTC')[1:]", "expected=pd.date_range(f'{sid} {START_UTC}',periods=PERIODS,freq=FREQUENCY,tz='UTC')[1:]")
    return s


def monte_carlo(s):
    s=one(s,'        power.append(float(info[\'power_dc_w\']))',"        power.append(float(info['interval_mean_power_w']))  # interval ending at time_utc")
    s=one(s,'if times and (utc-times[-1]).total_seconds()!=300:',"if times and (utc-times[-1]).total_seconds()!=float(info['control_dt_s']):")
    s=many(s,'PV DC power (W)','Interval-mean PV DC power (W)')
    s=one(s,"        'power_output':'daily_power_mean_std_by_utc_step.csv (every selected historical day)',", "        'power_output':'daily_power_mean_std_by_utc_step.csv (interval-mean DC power, indexed by interval end UTC)',\n        'power_semantics':'interval_mean_dc_w_v1',")
    return s


def stats(s):
    s=one(s,"def clock_grid(sid,start='08:45',horizon=195):\n    return pd.date_range(f'{pd.Timestamp(sid).date()} {start}',periods=horizon+1,freq='5min',tz='UTC')[1:]", """from mbpo.env.simulation_clock import START_UTC, HORIZON, FREQUENCY, CONTROL_HOURS


def clock_grid(sid,start=START_UTC,horizon=HORIZON):
    return pd.date_range(f'{pd.Timestamp(sid).date()} {start}',periods=horizon+1,freq=FREQUENCY,tz='UTC')[1:]""")
    s=one(s,'def trajectory_clock(quantity,horizon=195):','def trajectory_clock(quantity,horizon=HORIZON):')
    s=one(s,"    return 8.75+(np.arange(horizon)+(0 if decision else 1))/12., ('decision' if decision else 'response')", """    hour,minute=map(int,START_UTC.split(':'))
    return hour+minute/60.+(np.arange(horizon)+(0 if decision else 1))*CONTROL_HOURS, ('decision' if decision else 'response')""")
    s=one(s, 'clock[0]-1/12.', 'clock[0]-CONTROL_HOURS')
    return s


def trajectories(s):
    s=one(s,"'poa_wm2','cell_temp_c')", "'poa_wm2','cell_temp_c','boundary_power_w','movement_seconds','initial_tilt_deg','initial_azimuth_deg')")
    s=one(s,"info['power_dc_w']*u.interval_hours/1000,","info['interval_mean_power_w']*u.interval_hours/1000,")
    s=one(s,"self.records.append([info['power_dc_w'],info['energy_kwh'],cost,reward,\n            tilt,az,a[0],a[1],dt,da,info['poa_global'],info['cell_temperature_c']])", """self.records.append([info['interval_mean_power_w'],info['energy_kwh'],cost,reward,
            tilt,az,a[0],a[1],dt,da,info['poa_global'],info['cell_temperature_c'],
            info['boundary_power_w'],info['movement_seconds'],previous[0],previous[1]])""")
    s=block(s,'def oracle_from_weather(u,infos):','def load_physics_config', '''def oracle_from_weather(u,infos):
    """Gross-only integrated oracle on the same exogenous midpoint grid."""
    from mbpo.env.interval_physics import oracle_interval
    rows=[]
    for info in infos:
        if info['albedo_source'] not in ('nsrdb_recorded','nsrdb_recorded_with_assumed_uncertainty'):
            raise ValueError('Oracle requires paired NSRDB albedo provenance')
        rows.append(oracle_interval(u,info['interval_weather_nodes'],info['control_dt_s']))
    return finite(rows)


''')
    s=one(s,'from .common import Figures,save_csv,write_json,atomic_json,read_json,sha,style,line,plt', '''from .common import Figures,save_csv,write_json,atomic_json,read_json,sha,style,line,plt
from mbpo.env.simulation_clock import W_TO_KWH, CONTROL_HOURS, Clock
from mbpo.env.interval_physics import midpoint_seconds, pose_at''')
    s=many(s,'/12000','*W_TO_KWH')
    s=one(s, 'plan=dict(schema=1,stage=stage', "plan=dict(schema=2,power_semantics='interval_mean_dc_w_v1',interval_physics=Clock().metadata(),stage=stage")
    s=one(s, "required={'schema':1,'stage':stage", "required={'schema':2,'power_semantics':'interval_mean_dc_w_v1','interval_physics':Clock().metadata(),'stage':stage")
    s=one(s,'clock=8.75+np.arange(1,196)/12','clock=trajectory_clock(\'power_w\')[0]')
    s=one(s,"vals={'power_w':p[:,:, :,0],", "vals={'power_w':p[:,:, :,0],'boundary_power_w':p[:,:,:,12],'movement_seconds':p[:,:,:,13],")
    s=one(s,'            hist,_,_=np.histogram2d(p[:,:,:,4].ravel(),p[:,:,:,5].ravel(),bins=(np.linspace(0,90,19),np.linspace(0,360,37)));occupancy[method]+=hist', '''            # Equal-duration midpoint samples represent occupancy during both slew and hold.
            b,g=pose_at(p[:,:,:,14],p[:,:,:,15],p[:,:,:,8],p[:,:,:,9],
                actuator['tilt_rate_deg_s'],actuator['azimuth_rate_deg_s'],midpoint_seconds(clock_spec))
            hist,_,_=np.histogram2d(b.ravel(),g.ravel(),bins=(np.linspace(0,90,19),np.linspace(0,360,37)));occupancy[method]+=hist''')
    s=one(s,"    figs=Figures(out); moments={}; effort=[];", """    actuator=read_json(directory/'baseline_audit.json')['actuator_parameters']
    clock_spec=Clock()
    figs=Figures(out); moments={}; effort=[];""")
    s=one(s,"axes[0].set_ylabel('DC power (W)')","axes[0].set_ylabel('Interval-mean DC power (W)')")
    s=one(s,"'Fraction of recorded control intervals'","'Fraction of elapsed integration time'")
    s=one(s,'Equal 5-min interval occupancy across collected paired paths; includes dark intervals; azimuth is circular.','Equal-duration midpoint pose occupancy across collected paired paths; includes slew, hold and dark intervals; azimuth is circular.')
    s=one(s,'    figs.finish();write_json(out/\'rich_scope.json\'', '''    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True)
    for method in METHODS:
        for ax,key in zip(axes,('boundary_power_w','movement_seconds')):
            z=summary[(method,key)];line(ax,clock,z['mean'],method,z['sd_total'])
    axes[0].set_ylabel('Boundary DC power (W)');axes[1].set(ylabel='Actuator travel duration (s)',xlabel='Interval-end UTC hour (unwrapped)')
    axes[0].legend(ncol=2,fontsize=7)
    for ax in axes:style(ax)
    figs.save(fig,'R11_boundary_power_and_slew_duration','Separate observed endpoint power from interval energy and motor runtime.','Mean and descriptive mixture SD; boundary observations and actual motor duration are different quantities.','rich_curve_statistics.csv')
    figs.finish();write_json(out/'rich_scope.json' ''').replace("'rich_scope.json' ,", "'rich_scope.json',")
    s=many(s,'instantaneous dual-axis target, darkness holds','sampled dual-axis target, sequential slew and hold, darkness holds')
    s=many(s,'isotropic POA maximizer, DC monotonicity certified for each exact perturbed weather row','isotropic POA maximizer integrated on the common midpoint grid; DC monotonicity certified at each reconstructed node')
    # This comment was no longer true after finite-rate integration.
    s=one(s,'        # The target is instantaneous in the MDP; motor energy still reflects\n        # physical travel time.', '        # Target is reached within the interval by finite-rate sequential motion;\n        # motor energy reflects the same physical travel time.')
    return s


def offline(s):
    s=one(s,'import pandas as pd','import pandas as pd\nfrom mbpo.env.simulation_clock import W_TO_KWH')
    s=many(s,'/12000','*W_TO_KWH')
    s=one(s,'clock=8.75+np.arange(1,196)/12',"clock=trajectory_clock('power_w')[0]")
    s=one(s,'from .statistics import METHODS,PAIRS,LABELS,COLORS,equal_mixture,from_day_moments,clock_grid,check_close,season,finite,daily_spread','from .statistics import METHODS,PAIRS,LABELS,COLORS,equal_mixture,from_day_moments,clock_grid,check_close,season,finite,daily_spread,trajectory_clock')
    s=many(s,"ylabel='DC power (W)'","ylabel='Interval-mean DC power (W)'")
    return s


def training_figures(s):
    s=one(s,"        p2=path/'counterfactual_predictions.csv';ff=pd.read_csv(p2);", """        im=d['external_on_policy_one_step']['interval_mean_power_w']
        rows.append(dict(seed=seed,channel='interval_power_norm',rmse=im['rmse_w']/2000.,persistence_rmse=im['persistence_rmse_w']/2000.,bias=im['bias_w']/2000.,coverage90=im['coverage_90'],coverage95=im['coverage_95']))
        p2=path/'counterfactual_predictions.csv';ff=pd.read_csv(p2);""")
    s=one(s,"channels=['dni_norm','dhi_norm','power_norm'];x=np.arange(3)","channels=['dni_norm','dhi_norm','power_norm','interval_power_norm'];x=np.arange(4)")
    s=one(s,"xticklabels=['DNI','DHI','Power'],ylabel='Mean per-fitted-seed delta RMSE (normalized)'", "xticklabels=['DNI Δ','DHI Δ','Boundary P Δ','Interval mean P'],ylabel='Mean per-fitted-seed RMSE (normalized)'")
    return s


def eval_manager(s):
    s=one(s,"d.get('validation_schema')!=2", "d.get('validation_schema')!=3")
    s=one(s,"    info=read_json(report)\n    role=", "    info=read_json(report)\n    if info.get('power_semantics')!='interval_mean_dc_w_v1':raise ValueError('Endpoint-only MC report; use a new experiment')\n    role=")
    return s


def report(s):
    s=one(s,'import argparse,csv,json,sys,math,statistics,hashlib','import argparse,csv,json,sys,math,statistics,hashlib\nfrom mbpo.env.simulation_clock import CONTROL_HOURS, START_UTC')
    s=one(s,'8.75+step/12',"int(START_UTC[:2])+int(START_UTC[3:])/60.+step*CONTROL_HOURS")
    s=one(s,"xlabel='Post-action UTC hour (unwrapped)',ylabel='PV DC power (W)'","xlabel='Interval-end UTC hour (unwrapped)',ylabel='Interval-mean PV DC power (W)'")
    return s


def curve_statistics(s):
    return one(s,"ylabel='PV DC power (W)'", "ylabel='Interval-mean PV DC power (W)'")


def dataset(s):
    # Native weather catalogue remains a separate native-data description.
    s=one(s,'import pandas as pd','import pandas as pd\nfrom mbpo.env.simulation_clock import CONTROL_HOURS')
    return one(s,'hours=1/12;', 'hours=CONTROL_HOURS;')


def verification(s):
    return one(s,"P=float(info['power_dc_w']); E=float(info['energy_kwh']); C=float(info['movement_cost'])", "P=float(info['interval_mean_power_w']); E=float(info['energy_kwh']); C=float(info['movement_cost'])")


def native_tests(s):
    s=one(s,"'energy_kwh':gross,'movement_cost':cost,'dni_wm2':100.", "'energy_kwh':gross,'movement_cost':cost,'interval_mean_power_w':gross*12000.,'dni_wm2':100.")
    s=one(s,"            r=float(sn[2])*2000./12000.-30*(abs(dt)/1.5+abs(da)/2)/3.6e6", "            mean_power=float((.6*s[2]+.4*sn[2])*2000.+.5*(a[0]+1.))\n            r=mean_power/12000.-30*(abs(dt)/1.5+abs(da)/2)/3.6e6")
    s=one(s,"'physical_reward_kwh':r,'TimeLimit.truncated':False}", "'physical_reward_kwh':r,'energy_kwh':mean_power/12000.,'movement_cost':30*(abs(dt)/1.5+abs(da)/2)/3.6e6,'interval_mean_power_w':mean_power,'TimeLimit.truncated':False}")
    s=one(s,'    assert rb.size()==4096 and rb.pos==5850%4096','    assert rb.size()==4096 and rb.pos==5850%4096\n    assert np.isfinite(rb.interval_mean_power_w).all() and not np.allclose(rb.interval_mean_power_w,rb.next_observations[:,0,2]*2000.)')
    s=one(s,'    assert model.fit_count==1 and model.fitted and np.isfinite(stats[\'model_val_nll\'])',"    assert model.fit_count==1 and model.fitted and np.isfinite(stats['model_val_nll'])\n    assert np.isfinite(stats['model_val_interval_power_rmse_norm'])")
    s=one(s,'    np.testing.assert_array_equal(d1,d2);np.testing.assert_array_equal(u1,u2)','''    np.testing.assert_array_equal(d1,d2);np.testing.assert_array_equal(u1,u2)
    d1,u1=model.predict_delta(rs,actions,include_interval=True,rng=np.random.default_rng(99))
    d2,u2=clone.predict_delta(rs,actions,include_interval=True,rng=np.random.default_rng(99))
    assert d1.shape==(len(rs),4)
    np.testing.assert_array_equal(d1,d2);np.testing.assert_array_equal(u1,u2)''')
    return s

TRANSFORMS={
 'mbpo/env/pv_tracking.py':pv_tracking,'mbpo/env/stage_a_pv_tracking.py':stage_a,
 'mbpo/env/pv_power_backend.py':physics_revision,'examples/config/pv_tracking/_nsrdb_base.py':base_config,
 'SAC_workspace/src/config/config.py':config_reader,'mbpo/env/nsrdb_weather.py':nsrdb,
 'SAC_workspace/src/environment/environment.py':sac_env,'SB3_workspace/env.py':sb3_env,
 'SB3_workspace/replay.py':replay,'MBPO_workspace/src/dynamics.py':dynamics,
 'MBPO_workspace/src/ensemble_tools.py':ensemble_tools,'MBPO_workspace/src/trainer.py':trainer,
 'SB3_workspace/workflow.py':workflow,'mbpo/audit_support.py':audit_support,
 'MBPO_workspace/workflows/06_model_validation.py':model_validation,
 'PV_experiments/scientific_checks.py':scientific,'MBPO_workspace/workflows/09_monte_carlo_evaluate.py':monte_carlo,
 'PV_experiments/representation/statistics.py':stats,'PV_experiments/representation/trajectories.py':trajectories,
 'PV_experiments/representation/offline.py':offline,'PV_experiments/representation/training.py':training_figures,
 'PostProcessing_MC_patch/tools/verify_mc_environment.py':verification,
 'SB3_workspace/tests/test_native_runtime.py':native_tests,
 'PV_experiments/evaluate.py':eval_manager,'PV_experiments/report.py':report,
 'PV_experiments/representation/dataset.py':dataset,
 'MBPO_workspace/src/curve_statistics.py':curve_statistics}
