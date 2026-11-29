#!/usr/bin/env python3
"""Install the audited Geometry10 multirate migration; no remote writes or fuzzy edits."""
from pathlib import Path
import argparse, ast, hashlib, json, os, tempfile, sys
HERE=Path(__file__).resolve().parent
BASE='e0392b65540d6e500bf4dace2239e8913e3c52a3'
RECEIPT='.geometry10_multirate_v1.json'
PINS={
'mbpo/geometry10.py':'8786639eba69d7ee0ae94ecc80c0c14c6ea3d89b',
'mbpo/env/pv_tracking.py':'b8a99c107ce494686820f8d543a4daf2d3f4164f',
'mbpo/env/stage_a_pv_tracking.py':'92b32a769bf4502f699b4cb65f77bf7c254d13d1',
'mbpo/env/pv_power_backend.py':'263ba194dfb7a30b9e4b526279ce1226920714c4',
'mbpo/env/pvlib_physics.py':'59063fa01665ca417d8776cd317c136ee8a0138a',
'mbpo/env/nsrdb_weather.py':'01689dce6f15426a8537f9e46879744876afb3bd',
'mbpo/env/baseline_contract.py':'1581e2f9da38fcad33bb8f9d2929d6e6bca5effd',
'mbpo/audit_support.py':'b7d38ca9e6fab70e5e81621277294bf6d926ed5d',
'mbpo/audit_release.py':'fa763551009cba99be4dc2751b5dceb910cebecc',
'SAC_workspace/src/environment/environment.py':'43ed96e60048bed0846b76666f081e25def972af',
'SAC_workspace/src/config/config.py':'f3f94b27d5c58af0761a66723c3e6ba8af37a75d',
'SAC_workspace/src/training/experiment_protocol.py':'9527bba24833d525b72775b8bc6cdf657a2026d3',
'SAC_workspace/src/training/replay_buffer.py':'f8607a18dbd611f7bfe9d4400f48a857acee8e4c',
'SB3_workspace/__init__.py':'7a70880ac075b0b9646d9326e9e9ac5c7ea87303',
'SB3_workspace/env.py':'9b2ca20825c620913a1cdc8003f898c9bffd23f9',
'SB3_workspace/policy.py':'f0855dd736f14d721f3f02d000ddd1f7dddf61b5',
'SB3_workspace/replay.py':'17b3c526076c06da8f4b9de913c461beb33af2e9',
'SB3_workspace/workflow.py':'23a4003e8e8c72021d10142cce431bbdf3c24db7',
'SB3_workspace/tests/test_native_runtime.py':'896dadbbff7dc6a177f262c9bac75512bb55c99d',
'MBPO_workspace/src/dynamics.py':'3e156fead9424d215bbba0181475d30bd8e1074f',
'MBPO_workspace/src/replay.py':'0c5e9d758106516d8627b26c1ffabe9accfef934',
'MBPO_workspace/src/ensemble_tools.py':'11049d76c4246cbcaaa321eabd5293d0f1dfe016',
'MBPO_workspace/src/trainer.py':'a0aa36cc7b2340ce68a8732d2821058487a7f99f',
'MBPO_workspace/src/stage_a_reference.py':'21cdabbc688c73b0ee327e137343681051c2295f',
'MBPO_workspace/src/power_references.py':'77e0c8baab79eda3aca526a2b24a5195cd820bf6',
'MBPO_workspace/src/evaluation.py':'8fa468116da075650871046a50f11f7f46487aba',
'MBPO_workspace/workflows/06_model_validation.py':'89095548314269eb98d1b0f65bc464953cc7cf34',
'MBPO_workspace/workflows/09_monte_carlo_evaluate.py':'2df33122c5151f0640f326c437201daa6f48983f',
'PV_experiments/evaluate.py':'8a42b111c3f7314159a1f571892775f83a0bbda8',
'PV_experiments/scientific_checks.py':'2c831c94f160259b9c95b95c3be771f1674956a3',
'PV_experiments/representation/trajectories.py':'3c9cbcf091d6e50419e4aec79a971539c26d697b',
'PV_experiments/representation/training.py':'8e9942eedb21b9e6d9d1213b5b81ed16969b0afb',
'PV_experiments/representation/offline.py':'6376e1c39b1bab79d2424981c0c535387760ad88',
'PV_experiments/representation/statistics.py':'4b0c6bf2c57317ee127e685e0bccd0b556210e49',
'PostProcessing_MC_patch/tools/verify_mc_environment.py':'ae60e1d8554c7c5f03cb858e699fec9f95570792',
'examples/config/pv_tracking/_nsrdb_base.py':'b2248f88c0bd54555f56a918cdf8169572eadf4e',
}
LOCAL_EVAL='SAC_workspace/src/evaluation/evaluation.py'

def sha(b):return hashlib.sha256(b).hexdigest()
def blob(b):return hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()
class Edits:
    def __init__(self,src):self.src=src;self.out={}
    def edit(self,p,a,b,count=1):
        s=self.out.get(p,self.src[p]);n=s.count(a)
        if n!=count:raise ValueError(f'{p}: expected {count} anchor(s), found {n}: {a[:110]!r}')
        self.out[p]=s.replace(a,b)
    def text(self,p):return self.out.get(p,self.src[p])
    def set(self,p,s):self.out[p]=s

def transform(src):
    e=Edits(src); r=e.edit
    p='mbpo/env/pv_tracking.py'
    r(p,'        self._episode_obs_noise = None\n        if self.weather_source', '        self._episode_obs_noise = None\n        self._interval_grid = None  # a new realized weather day\n        if self.weather_source')
    r(p,"    def step(self, action):\n        if self.observation_mode", "    def step(self, action):\n        interval_result = None\n        if self.observation_mode")
    r(p,'''            self.tilt, self.azimuth, executed_delta_tilt, executed_delta_azimuth = (
                target_orientation_from_action(self.tilt, self.azimuth, action))''','''            target_tilt, target_azimuth, executed_delta_tilt, executed_delta_azimuth = (
                target_orientation_from_action(self.tilt, self.azimuth, action))
            if getattr(self, 'multirate_enabled', False):
                from mbpo.env.interval_physics import integrate_control_interval
                interval_result = integrate_control_interval(self, self.tilt, self.azimuth,
                    executed_delta_tilt, executed_delta_azimuth)
            self.tilt, self.azimuth = target_tilt, target_azimuth''')
    r(p,'        energy_kwh = power * self.interval_hours / 1000.0','''        energy_kwh = (interval_result.gross_energy_kwh if interval_result is not None
                      else power * self.interval_hours / 1000.0)''')
    r(p,"        info.update(time_meta)",'''        info['boundary_power_w'] = float(power)
        info['interval_mean_power_w'] = (interval_result.mean_power_w if interval_result is not None else float(power))
        if interval_result is not None:
            from mbpo.env.simulation_clock import CLOCK
            info.update(integration_dt_s=CLOCK.integration_dt_s, control_dt_s=CLOCK.control_dt_s,
                decision_timestamp_utc=self.times[self.step_index-1].isoformat(),
                response_timestamp_utc=self.current_time.isoformat(),
                movement_seconds=interval_result.movement_seconds,
                integration_weather_nodes=interval_result.nodes.tolist())
        info.update(time_meta)''')
    p='mbpo/env/stage_a_pv_tracking.py'
    r(p,'    def set_weather_realization(self, realization_id=None):','''    @property
    def multirate_enabled(self):
        return self.observation_mode == 'geometry10' and self.weather_source == 'nsrdb_multiyear'

    def set_weather_realization(self, realization_id=None):''')
    p='mbpo/env/pv_power_backend.py'
    r(p,"PHYSICS_REVISION = 'stageA_nsrdb_recorded_albedo_v1'", "PHYSICS_REVISION = 'stageA_nsrdb_multirate_midpoint_v1'\nfrom mbpo.env.pv_power_batch import compute_pv_power_batch")
    p='mbpo/geometry10.py';r(p,'# Exact instantaneous target-pose and finite-horizon transition.','# Exact boundary target pose after finite-rate travel within the control interval.')
    p='SAC_workspace/src/environment/environment.py'
    r(p,'        self.resolved_mdp = {','''        from mbpo.env.simulation_clock import CLOCK
        if self.env.multirate_enabled and (self.horizon != CLOCK.horizon or not np.isclose(self.env.interval_hours, CLOCK.control_dt_h)):
            raise ValueError('Canonical clock mismatch')
        self.resolved_mdp = {
            'interval_physics': CLOCK.contract() if self.env.multirate_enabled else 'legacy_endpoint_non_nsrdb', ''')
    r(p,"float(info['power_dc_w']) * float(self.env.interval_hours) / 1000.0", "float(info['interval_mean_power_w']) * float(self.env.interval_hours) / 1000.0")
    # Native policy implementation and optimizer remain untouched. Only compatibility identity changes.
    for p in ('SB3_workspace/__init__.py','SAC_workspace/src/config/config.py'):
        r(p,'geometry10_sb3_native_learn_v4','geometry10_sb3_native_multirate_v1')
    p='SAC_workspace/src/config/config.py'
    r(p,"    expected_tz = str(_constant(_BASE, 'EPISODE_TZ'))","    expected_tz = str(_constant(_BASE, 'EPISODE_TZ'))\n    from mbpo.env.simulation_clock import CLOCK\n    if (expected_start,expected_periods,expected_freq,expected_tz)!=(CLOCK.episode_start_utc,CLOCK.periods,CLOCK.freq,'UTC'):\n        raise ValueError('Literal NSRDB reference disagrees with the shared clock')")
    p='SB3_workspace/env.py'
    r(p,'def validate_reference_grid(physical, *, horizon=195, interval_seconds=300):','''from mbpo.env.simulation_clock import CLOCK

def validate_reference_grid(physical, *, horizon=CLOCK.horizon, interval_seconds=CLOCK.control_dt_s):''')
    # Slot-aligned mean-power target, saved both in native replay pickle and model-only export.
    p='SB3_workspace/replay.py'
    r(p,'from mbpo.geometry10 import TAU','from mbpo.geometry10 import TAU, POWER_NORM')
    r(p,'        self.scenario_ids = parent.scenario_ids','        self.interval_mean_power_norm = parent.interval_mean_power_norm\n        self.scenario_ids = parent.scenario_ids')
    r(p,'        self.real_generations = np.full(self.buffer_size, -1, dtype=np.int64)','        self.real_generations = np.full(self.buffer_size, -1, dtype=np.int64)\n        self.interval_mean_power_norm = np.full(self.buffer_size, np.nan, dtype=np.float64)')
    r(p,"        raw = float(infos[0]['physical_reward_kwh'])",'''        raw = float(infos[0]['physical_reward_kwh'])
        from mbpo.env.simulation_clock import CLOCK
        mean = float(infos[0]['interval_mean_power_w']) / POWER_NORM
        gross = float(infos[0]['energy_kwh'])
        cost = float(infos[0]['movement_cost'])
        if not np.isfinite([mean,gross,cost]).all() or not 0 <= mean <= 1 or cost < 0 or not np.isclose(gross, mean*POWER_NORM*CLOCK.kwh_per_w, rtol=0, atol=1e-10) or not np.isclose(raw,gross-cost,rtol=0,atol=1e-9):
            raise ValueError('Real interval energy label or reward mismatch')''')
    r(p,'        self.scenario_ids[slot] = self._scenario_index[sid]','        self.scenario_ids[slot] = self._scenario_index[sid]\n        self.interval_mean_power_norm[slot] = mean')
    r(p,"        self.__dict__.update(state)\n        self.model_pool", "        self.__dict__.update(state)\n        if 'interval_mean_power_norm' not in state:\n            raise ValueError('Endpoint replay cannot resume multirate training')\n        self.model_pool")
    p='MBPO_workspace/src/replay.py'
    r(p,'        self.scenario_ids=np.empty(self.capacity,dtype=np.int32)','        self.scenario_ids=np.empty(self.capacity,dtype=np.int32)\n        self.interval_mean_power_norm=np.full(self.capacity,np.nan,dtype=np.float64)')
    r(p,'def add(self,state,action,reward,next_state,done,scenario_id):','def add(self,state,action,reward,next_state,done,scenario_id,*,interval_mean_power_norm=None):')
    r(p,'        self.scenario_ids[slot]=self._scenario_index[sid]','        self.scenario_ids[slot]=self._scenario_index[sid]\n        self.interval_mean_power_norm[slot]=np.nan if interval_mean_power_norm is None else float(interval_mean_power_norm)')
    r(p,"        state['scenario_ids']=self.scenario_ids[:self.count].copy()", "        state['scenario_ids']=self.scenario_ids[:self.count].copy()\n        state['interval_mean_power_norm']=self.interval_mean_power_norm[:self.count].copy()")
    r(p,'        self.scenario_ids[:self.count]=ids','''        self.scenario_ids[:self.count]=ids
        if 'interval_mean_power_norm' in data:
            labels=np.asarray(data['interval_mean_power_norm'],float)
            if labels.shape!=(self.count,) or np.isinf(labels).any() or ((labels<0)|(labels>1)).any():
                raise ValueError('Corrupt interval mean power labels')
            self.interval_mean_power_norm[:self.count]=labels
        else:
            self.interval_mean_power_norm[:self.count]=np.nan''')
    # Ensemble outcome vector: first three deltas, fourth absolute interval mean.
    p='MBPO_workspace/src/dynamics.py'
    r(p,'DYNAMICS_SCHEMA = 6','DYNAMICS_SCHEMA = 7')
    r(p,'GaussianDeltaNet(hidden_dim, POWER_DIM, 1)','GaussianDeltaNet(hidden_dim, POWER_DIM, 2)')
    r(p,'self.power_ymean = np.zeros(1, np.float32)','self.power_ymean = np.zeros(2, np.float32)')
    r(p,'self.power_ystd = np.ones(1, np.float32)','self.power_ystd = np.ones(2, np.float32)')
    r(p,'        yp = (nxt[:, 2:3] - states[:, 2:3]).astype(np.float32)','''        mean = np.asarray(replay.interval_mean_power_norm[indices],np.float32)
        if mean.shape!=(len(states),) or not np.isfinite(mean).all() or ((mean<0)|(mean>1)).any():
            raise ValueError('Missing or invalid real interval-average power labels')
        yp = np.column_stack((nxt[:,2]-states[:,2],mean)).astype(np.float32)''')
    r(p,'        predicted = np.column_stack((weather, np.clip(states[:, 2] + mp.mean(0)[:, 0], 0., 1.)))\n        truth = next_states[:, :3]\n        persist = states[:, :3]', '''        # Score raw conditional means, not clipped predictions, for the skill gate.
        predicted = np.column_stack((states[:,:2]+mw.mean(0),states[:,2]+mp.mean(0)[:,0],mp.mean(0)[:,1]))
        truth = np.column_stack((next_states[:,:3],ypv[:,1]))
        persist = np.column_stack((states[:,:3],states[:,2]))''')
    r(p,'        skill_all = (p_all-e_all)/max(p_all,1e-8)','''        skill_all = (p_all-e_all)/max(p_all,1e-8)
        p_interval,e_interval=float(persist_rmse[3]),float(rmse[3])
        skill_interval=(p_interval-e_interval)/max(p_interval,1e-8)''')
    r(p,'+ np.mean([ps[i] for i in pe])) / 2.0)', '+ np.mean([ps[i] for i in pe]) / 2.0) / 2.0)')
    r(p,"            'model_skill_all_channels_vs_persistence': float(skill_all),",'''            'model_skill_all_channels_vs_persistence': float(skill_all),
            'model_val_interval_mean_power_rmse_norm': e_interval,
            'model_persistence_interval_mean_power_rmse_norm': p_interval,
            'model_skill_interval_mean_power_vs_persistence': skill_interval,''')
    r(p,'    def predict_distribution(self, states, actions):','    def predict_outcome_distribution(self, states, actions):')
    r(p,'''        mean = np.concatenate((weather-states[:, :2],
             np.clip(states[:, 2:3]+pmu.mean(0), 0., 1.)-states[:, 2:3]), axis=1)''','''        mean = np.column_stack((weather-states[:,:2],
             np.clip(states[:,2]+pmu.mean(0)[:,0],0.,1.)-states[:,2],np.clip(pmu.mean(0)[:,1],0.,1.)))''')
    r(p,'    def predict_delta(self, states, actions, stochastic=True, *, rng=None, record=True,','    def predict_outcome(self, states, actions, stochastic=True, *, rng=None, record=True,')
    r(p,'rng.normal(size=(len(states), 1))','rng.normal(size=(len(states), 2))')
    r(p,'        raw_power = states[:, 2:3]+dp','        raw_power = states[:, 2:3]+dp[:,:1]\n        raw_mean = dp[:,1:2]')
    r(p,'        if not np.isfinite(raw_power).all():','        if not np.isfinite(raw_power).all() or not np.isfinite(raw_mean).all():')
    r(p,"                'raw_power_outside':int(((raw_power<0)|(raw_power>1)).any(axis=1).sum())}","                'raw_power_outside':int(((raw_power<0)|(raw_power>1)).any(axis=1).sum()),\n                'raw_interval_power_outside':int(((raw_mean<0)|(raw_mean>1)).any(axis=1).sum())}")
    r(p,'''        score = np.sqrt((2.0*np.mean((wmu.std(0)/self.weather_ystd[None, :])**2,axis=1)
                          + (pmu.std(0)[:,0]/self.power_ystd[0])**2)/3.0)
        return np.concatenate((dw, dp), axis=1).astype(np.float32), score.astype(np.float32)''','''        score = np.sqrt(np.mean(np.column_stack((wmu.std(0)/self.weather_ystd,pmu.std(0)/self.power_ystd))**2,axis=1))
        mean = np.clip(raw_mean,0.,1.) if clip_to_bounds else raw_mean
        return np.concatenate((dw,dp,mean),axis=1).astype(np.float32),score.astype(np.float32)

    def predict_delta(self,states,actions,stochastic=True,**kwargs):
        # Compatibility: state delta remains strictly three-dimensional.
        outcome,score=self.predict_outcome(states,actions,stochastic=stochastic,**kwargs)
        return outcome[:,:3],score

    def predict_distribution(self,states,actions):
        mean,ale,epi,total,score=self.predict_outcome_distribution(states,actions)
        return mean[:,:3],ale[:,:3],epi[:,:3],total[:,:3],score''')
    r(p,"'torch_gaussian_ensemble_v1'","'torch_gaussian_interval_ensemble_v2'",2)
    r(p,'delta, uncertainty = self.ensemble.predict_delta(', 'delta, uncertainty = self.ensemble.predict_outcome(')
    r(p,'if delta.shape != (len(states), 3)', 'if delta.shape != (len(states), 4)')
    r(p,'        raw_next = states[:, :3] + delta','        raw_next = states[:, :3] + delta[:,:3]\n        interval_mean = delta[:,3]')
    r(p,'& ((raw_next >= 0.0) & (raw_next <= 1.0)).all(axis=1))','& ((raw_next >= 0.0) & (raw_next <= 1.0)).all(axis=1)\n                         & (interval_mean>=0.) & (interval_mean<=1.))')
    r(p,'        gross = nxt[:, 2] * self.power_norm * self.interval_hours / 1000.0','''        self.last_interval_mean_power_norm = interval_mean.copy()
        gross = interval_mean * self.power_norm * self.interval_hours / 1000.0''')
    r(p,"        self.fitted = True\n        return dict(self.last_metrics)","""        self.fitted = True
        # Assess the raw stochastic distribution on reserved selection days.
        # Independent diagnostic RNG: fitting/rollout stream is unaffected.
        draws,_=self.predict_outcome(states,actions,stochastic=True,
            rng=np.random.default_rng(12801+self.fit_count),record=False,clip_to_bounds=False)
        samples=np.column_stack((states[:,:3]+draws[:,:3],draws[:,3]))
        accepted=np.isfinite(samples).all(1)&((samples>=0)&(samples<=1)).all(1)
        self.last_metrics['model_holdout_stochastic_acceptance']=float(accepted.mean())
        if accepted.any():
            self.last_metrics['model_holdout_accepted_interval_rmse_norm']=float(np.sqrt(np.mean((samples[accepted,3]-truth[accepted,3])**2)))
        return dict(self.last_metrics)""")
    r(p,"        return apply_gjs_gate(self, states, actions, self._step_base(states, actions, *args, **kwargs))", """        result=self._step_base(states, actions, *args, **kwargs)
        # Bounded predictions are diagnostics, not training data. The training
        # call explicitly passes project_to_bounds=False and retains every gate.
        return result if kwargs.get('project_to_bounds',True) else apply_gjs_gate(self,states,actions,result)""")
    # Preserve model distribution APIs used by old state-only diagnostic callers.
    p='MBPO_workspace/src/ensemble_tools.py'
    r(p,'score=(geometric_js(wmu,wsd)+geometric_js(pmu,psd))/3.','score=(geometric_js(wmu,wsd)+geometric_js(pmu,psd))/4.')
    r(p,'prediction=np.column_stack((weather,np.clip(states[:,2]+pmu.mean(0)[:,0],0.,1.)))','prediction=np.column_stack((weather,np.clip(states[:,2]+pmu.mean(0)[:,0],0.,1.),np.clip(pmu.mean(0)[:,1],0.,1.)))')
    r(p,'    error=pred[:,2]-replay.next_states[cal,2]','    error=pred[:,2]-replay.next_states[cal,2]\n    interval_error=pred[:,3]-replay.interval_mean_power_norm[cal]')
    r(p,'                 gjs_calibration_power_rmse=float(np.sqrt(np.mean(error**2))),','                 gjs_calibration_power_rmse=float(np.sqrt(np.mean(error**2))),\n                 gjs_calibration_interval_rmse=float(np.sqrt(np.mean(interval_error**2))),\n                 gjs_calibration_accepted_interval_rmse=float(np.sqrt(np.mean(interval_error[accepted]**2))),')
    p='MBPO_workspace/src/trainer.py'
    r(p,"        if len(self.real_pool) != ck['real_pool']['count'] or len(self.model_pool) != ck['model_pool']['count']:","        if not np.array_equal(self.real_pool.interval_mean_power_norm[:len(self.real_pool)],ck['real_pool']['interval_mean_power_norm']):\n            raise ValueError('Native and exported interval energy labels differ')\n        if len(self.real_pool) != ck['real_pool']['count'] or len(self.model_pool) != ck['model_pool']['count']:")
    r(p,"                or stats['model_skill_all_channels_vs_persistence'] <= 0):", "                or stats['model_skill_interval_mean_power_vs_persistence'] <= 0\n                or stats['model_holdout_stochastic_acceptance'] <= 0\n                or stats['model_skill_all_channels_vs_persistence'] <= 0):")
    p='SB3_workspace/workflow.py'
    r(p,'geometry10_sb3_native_learn_v4','geometry10_sb3_native_multirate_v1')
    r(p,"'raw_power_outside','model_support_rejected'","'raw_power_outside','raw_interval_power_outside','model_support_rejected'")
    r(p,"'model_val_power_rmse_norm','model_mean_epistemic_std_norm'", "'model_val_power_rmse_norm','model_val_interval_mean_power_rmse_norm','model_persistence_interval_mean_power_rmse_norm','model_skill_interval_mean_power_vs_persistence','model_holdout_stochastic_acceptance','model_holdout_accepted_interval_rmse_norm','model_mean_epistemic_std_norm'")
    r(p,"'gjs_calibration_accepted_power_rmse','gjs_rejected'", "'gjs_calibration_accepted_power_rmse','gjs_calibration_interval_rmse','gjs_calibration_accepted_interval_rmse','gjs_rejected'")
    # Add four-channel hierarchical diagnostics without changing the existing three-delta API.
    p='mbpo/audit_support.py'
    r(p,"'pv_power_backend','pv_tracking'", "'pv_power_backend','pv_power_batch','simulation_clock','interval_physics','pv_tracking'")
    r(p,'envelope_template=None, env=None, envelope_totals=None):','envelope_template=None, env=None, envelope_totals=None, include_interval=False):')
    r(p,'''        d,_=ensemble.predict_delta(np.tile(x,(samples,1)),np.tile(a,(samples,1)),stochastic=True,rng=rng,record=False)
        d=np.asarray(d,dtype=float).reshape(samples,n,3)''','''        method=ensemble.predict_outcome if include_interval else ensemble.predict_delta
        d,_=method(np.tile(x,(samples,1)),np.tile(a,(samples,1)),stochastic=True,rng=rng,record=False)
        d=np.asarray(d,dtype=float).reshape(samples,n,4 if include_interval else 3)
        if include_interval:
            # Diagnostic fourth channel is mean power minus initial boundary power,
            # so a zero delta is the declared persistence reference.
            d[:,:,3]-=x[None,:,2]''')
    r(p,'+d.reshape(-1,3)','+d[:,:,:3].reshape(-1,3)')
    p='mbpo/audit_release.py'
    r(p,'if q.shape!=(4,len(y),3) or len(metadata)!=len(y) or len(x)!=len(y):','if y.ndim!=2 or y.shape[1] not in (3,4) or q.shape!=(4,len(y),y.shape[1]) or len(metadata)!=len(y) or len(x)!=len(y):')
    r(p,"'channels':['dni_norm','dhi_norm','power_norm']", "'channels':['dni_norm','dhi_norm','power_norm']+(['interval_mean_power_norm'] if y.shape[1]==4 else [])")
    r(p,'"""Power agreement for action aliases: same executed orientation, same weather."""','"""Endpoint-power agreement only: equal final pose does not imply equal path energy."""')
    # Model validation: preserve the first three state deltas, add a fourth diagnostic delta.
    p='MBPO_workspace/workflows/06_model_validation.py'
    r(p,'CHANNELS = ("dni_norm", "dhi_norm", "power_norm")','CHANNELS = ("dni_norm", "dhi_norm", "power_norm", "interval_mean_power_norm")')
    r(p,'actual.shape[1] != 3','actual.shape[1] != len(CHANNELS)')
    r(p,'shape [n, 3]','shape [n, 4]')
    r(p,'q.shape!=(4,len(actual),3)','q.shape!=(4,len(actual),len(CHANNELS))')
    r(p,'states, actions, next_states, rewards = [], [], [], []','states, actions, next_states, rewards, interval_power = [], [], [], [], []')
    r(p,'        rewards.append(float(reward))','        rewards.append(float(reward))\n        interval_power.append(float(_info["interval_mean_power_w"])/2000.)')
    r(p,'np.asarray(rewards, dtype=np.float64))','np.asarray(rewards, dtype=np.float64),np.asarray(interval_power,dtype=np.float64))')
    r(p,'        ("diagonal_negative", np.asarray([-1.0, -0.5], dtype=np.float32)),','''        ("diagonal_negative", np.asarray([-1.0, -0.5], dtype=np.float32)),
        ("azimuth_halfturn_positive", np.asarray([hold[0], 1.0],dtype=np.float32)),
        ("azimuth_halfturn_negative", np.asarray([hold[0],-1.0],dtype=np.float32)),''')
    r(p,'        from mbpo.audit_support import hierarchical,','        holdout_actual_delta=np.column_stack((holdout_actual_delta,real_pool.interval_mean_power_norm[holdout_idx]-holdout_states[:,2]))\n        from mbpo.audit_support import hierarchical,')
    r(p,"seed=diagnostic_seed(seed,'internal'))", "seed=diagnostic_seed(seed,'internal'),include_interval=True)")
    r(p,'        external_meta = []','        external_meta = []\n        external_interval=[]; external_pred_interval=[]')
    r(p,'states, actions, next_states, rewards = _run_policy_trajectory(', 'states, actions, next_states, rewards, interval_power = _run_policy_trajectory(')
    r(p,'envelope_template=pred_next,env=env.unwrapped,envelope_totals=external_sample_envelope)', 'envelope_template=pred_next,env=env.unwrapped,envelope_totals=external_sample_envelope,include_interval=True)')
    r(p,'''            mean_next=states[:,:3]+mean_delta
            pred_rewards=pred_rewards+(mean_next[:,2]-pred_next[:,2])*fake_env.power_norm*fake_env.interval_hours/1000.''','''            mean_next=states[:,:3]+mean_delta[:,:3]
            mean_interval=states[:,2]+mean_delta[:,3]
            pred_rewards=pred_rewards+(mean_interval-fake_env.last_interval_mean_power_norm)*fake_env.power_norm*fake_env.interval_hours/1000.
            external_interval.append(interval_power)
            external_pred_interval.append(mean_interval)''')
    r(p,"seed=diagnostic_seed(seed,sid,int(t),args.realization_id,'counterfactual'))", "seed=diagnostic_seed(seed,sid,int(t),args.realization_id,'counterfactual'),include_interval=True)")
    r(p,'''                    mean_next=replay_obs[:3]+cf_mean[0]
                    pred_reward=pred_reward+(mean_next[2]-pred_nxt[0,2])*fake_env.power_norm*fake_env.interval_hours/1000.''','''                    mean_next=replay_obs[:3]+cf_mean[0,:3]
                    cf_interval=float(replay_obs[2]+cf_mean[0,3])
                    pred_reward=pred_reward+(cf_interval-fake_env.last_interval_mean_power_norm[0])*fake_env.power_norm*fake_env.interval_hours/1000.''')
    r(p,'                        "actual_next_power_norm": float(actual_nxt[2]),','''                        "actual_interval_mean_power_norm": float(_info['interval_mean_power_w'])/2000.,
                        "predicted_interval_mean_power_norm": cf_interval,
                        "actual_next_power_norm": float(actual_nxt[2]),''')
    # Only final external truth matrix (the local unused actual_delta inside loop can stay three).
    r(p,'        predicted_delta=np.concatenate(external_means,axis=0)','''        interval_power=np.concatenate(external_interval)
        pred_interval=np.concatenate(external_pred_interval)
        actual_delta=np.column_stack((actual_delta,interval_power-states[:,2]))
        predicted_delta=np.concatenate(external_means,axis=0)''')
    r(p,'row.update(actual_next_power_norm=float(next_states[i,2]),actual_reward_kwh=float(rewards[i]),predicted_reward_kwh=float(pred_rewards[i]))','row.update(actual_next_power_norm=float(next_states[i,2]),actual_interval_mean_power_norm=float(interval_power[i]),predicted_interval_mean_power_norm=float(pred_interval[i]),actual_reward_kwh=float(rewards[i]),predicted_reward_kwh=float(pred_rewards[i]))')
    r(p,'The model predicts normalized DNI, DHI, and PV-power deltas;','The model predicts normalized DNI, DHI, and boundary PV-power deltas plus interval-average power;')
    r(p,'validation_schema=2,model_status=', 'validation_schema=3,model_status=')
    r(p,'"validation_schema": 2,','"validation_schema": 3,')
    r(p,'        ("power", "actual_delta_power_norm", "predicted_delta_power_norm", "Power normalized delta"),','        ("power", "actual_delta_power_norm", "predicted_delta_power_norm", "Boundary power normalized delta"),\n        ("interval_power", "actual_delta_interval_mean_power_norm", "predicted_delta_interval_mean_power_norm", "Interval mean power minus initial power (normalized)"),')
    p='PV_experiments/evaluate.py'
    r(p,"d.get('validation_schema')!=2", "d.get('validation_schema')!=3")
    # Model table checks and representation consume mean power, not endpoint.
    p='PV_experiments/scientific_checks.py'
    r(p,"'diagonal_positive','diagonal_negative')", "'diagonal_positive','diagonal_negative','azimuth_halfturn_positive','azimuth_halfturn_negative')")
    r(p,"CHANNELS=('dni_norm','dhi_norm','power_norm')", "CHANNELS=('dni_norm','dhi_norm','power_norm','interval_mean_power_norm')")
    r(p,"    same(r,p/6,'Counterfactual reward/power error identity',atol=2e-8)","    same(r,(cf.predicted_interval_mean_power_norm-cf.actual_interval_mean_power_norm)/6,'Counterfactual reward/interval power error identity',atol=2e-8)")
    r(p,'f.actual_next_power_norm/6','f.actual_interval_mean_power_norm/6')
    p='PV_experiments/representation/training.py'
    r(p,"for ch in ('dni_norm','dhi_norm','power_norm'):","for ch in ('dni_norm','dhi_norm','power_norm','interval_mean_power_norm'):")
    r(p,"channels=['dni_norm','dhi_norm','power_norm'];x=np.arange(3)","channels=['dni_norm','dhi_norm','power_norm','interval_mean_power_norm'];x=np.arange(len(channels))")
    r(p,"xticklabels=['DNI','DHI','Power']","xticklabels=['DNI','DHI','Endpoint P','Mean P']")
    # MC compatibility: existing power_w arrays/curves now explicitly interval mean.
    p='MBPO_workspace/workflows/09_monte_carlo_evaluate.py'
    r(p,'times=[];power=[];weather=[];rewards=[]','times=[];power=[];boundary_power=[];weather=[];rewards=[]')
    r(p,"power.append(float(info['power_dc_w']))","power.append(float(info['interval_mean_power_w']))\n        boundary_power.append(float(info['power_dc_w']))")
    r(p,"'power_w':np.asarray(power),'weather':np.asarray(weather)","'power_w':np.asarray(power),'boundary_power_w':np.asarray(boundary_power),'weather':np.asarray(weather)")
    r(p,"ax.set_ylabel('PV DC power (W)')","ax.set_ylabel('Interval-mean PV DC power (W)')")
    r(p,"'power_output':'daily_power_mean_std_by_utc_step.csv (every selected historical day)'","'power_output':'daily_power_mean_std_by_utc_step.csv (interval-mean W, response timestamps; every selected historical day)'")
    r(p,"'evaluation_model':'Original pvlib Stage A physical environment; no MBPO fake rollouts'","'evaluation_model':'Multirate pvlib Stage A physical environment; no MBPO fake rollouts'")
    p='PV_experiments/representation/trajectories.py'
    r(p,"'poa_wm2','cell_temp_c')","'poa_wm2','cell_temp_c','boundary_power_w','movement_seconds')")
    r(p,"ORACLE_FIELDS=('power_w','gross_kwh','tilt_deg','azimuth_deg','poa_wm2')","ORACLE_FIELDS=('power_w','gross_kwh','tilt_deg','azimuth_deg','poa_wm2','boundary_power_w')")
    r(p,"info['energy_kwh'],info['power_dc_w']*u.interval_hours/1000","info['energy_kwh'],info['interval_mean_power_w']*u.interval_hours/1000")
    r(p,"self.records.append([info['power_dc_w'],info['energy_kwh'],cost,reward,\n            tilt,az,a[0],a[1],dt,da,info['poa_global'],info['cell_temperature_c']])","self.records.append([info['interval_mean_power_w'],info['energy_kwh'],cost,reward,\n            tilt,az,a[0],a[1],dt,da,info['poa_global'],info['cell_temperature_c'],info['power_dc_w'],seconds])")
    r(p,'        rows.append([res.power_w,res.power_w*u.interval_hours/1000,tilt,az,res.poa_global_wm2])','''        from mbpo.env.interval_physics import reference_interval
        mean=reference_interval(u,info)
        rows.append([mean,mean*u.interval_hours/1000,tilt,az,res.poa_global_wm2,res.power_w])''')
    r(p,"astronomical='current decision-time sun position, instantaneous dual-axis target, darkness holds; no future-weather access'", "astronomical='current decision-time sun position, finite-rate tilt-first target execution, darkness holds; no future-weather access'")
    r(p,'plan=dict(schema=1,','plan=dict(schema=2,')
    r(p,"required={'schema':1,'stage'","required={'schema':2,'stage'")
    r(p,"axes[0].set_ylabel('DC power (W)')","axes[0].set_ylabel('Interval-mean DC power (W)')")
    r(p,"'Actual physical path, first selected training seed, draw 0; outcome-blind seasonal selection. Azimuth shown as points to avoid wrap artifacts.'","'Interval-mean power and response-boundary orientations; first selected seed/draw. Azimuth shown as points to avoid wrap artifacts.'")
    r(p,'azimuth uses shortest wrapped movement.','azimuth uses signed commanded travel.')
    r(p,'Equal 5-min interval occupancy across collected paired paths; includes dark intervals; azimuth is circular.','Response-boundary orientation frequency across collected paired paths; not continuous-time occupancy; includes dark intervals.')
    p='PV_experiments/representation/offline.py'
    s=e.text(p); e.set(p,s.replace("ylabel='DC power (W)'","ylabel='Interval-mean DC power (W)'"))
    p='PostProcessing_MC_patch/tools/verify_mc_environment.py'
    r(p,"E,P*u.interval_hours/1000.","E,float(info['interval_mean_power_w'])*u.interval_hours/1000.")
    # Optional older reference pipeline is kept consistent with the new integrated gross objective.
    p='MBPO_workspace/src/stage_a_reference.py'
    r(p,'            energy=power*hours/1000.','''            from mbpo.env.interval_physics import reference_interval
            if getattr(u,'multirate_enabled',False) and 'integration_weather_nodes' not in info:
                raise ValueError('Paired multirate weather nodes missing')
            mean=reference_interval(u,info) if 'integration_weather_nodes' in info else power
            energy=mean*hours/1000.''')
    r(p,'            metadata.update(power=power,power_dc_w=power,','            metadata.update(power=power,power_dc_w=power,boundary_power_w=power,interval_mean_power_w=mean,energy_kwh=energy,')
    p='MBPO_workspace/src/power_references.py'
    r(p,'            energy = power * float(u.interval_hours) / 1000.0','''            from mbpo.env.interval_physics import reference_interval
            if getattr(u,'multirate_enabled',False) and 'integration_weather_nodes' not in info:
                raise ValueError('Paired multirate weather nodes missing')
            mean=reference_interval(u,info,oracle=False) if 'integration_weather_nodes' in info else power
            energy = mean * float(u.interval_hours) / 1000.0''')
    r(p,'                power=power, power_dc_w=power,','                power=power, power_dc_w=power, boundary_power_w=power, interval_mean_power_w=mean, energy_kwh=energy,')
    p='mbpo/env/baseline_contract.py'
    r(p,'energy, power * interval / 1000.,','energy, float(observed.get(\'interval_mean_power_w\',power)) * interval / 1000.,')
    r(p,"for t, (upper, actual) in enumerate(zip(ideal['power'], path['power'])):","for t, (upper, actual) in enumerate(zip(ideal['energy'], path['energy'])):")
    r(p,"tol = max(1e-5, 1e-7 * abs(float(actual)))","tol = max(1e-9, 1e-7 * abs(float(actual)))")
    r(p,"            power = float(path['power'][t])", """            if 'integration_weather_nodes' in ref:
                if 'interval_mean_power_w' not in observed or not np.array_equal(np.asarray(observed.get('integration_weather_nodes')),np.asarray(ref['integration_weather_nodes'])):
                    raise ValueError('Unpaired multirate physical reference')
            power = float(path['power'][t])""")
    p='MBPO_workspace/src/evaluation.py'
    r(p,"'observation_mode','horizon','albedo_model','nsrdb_albedo_contract')", "'observation_mode','horizon','albedo_model','nsrdb_albedo_contract','interval_physics')")
    # Native runtime fixture labels now independent of endpoint power.
    p='SB3_workspace/tests/test_native_runtime.py'
    r(p,"'energy_kwh':gross,'movement_cost':cost", "'energy_kwh':gross,'interval_mean_power_w':gross*12000.,'movement_cost':cost")
    r(p,'            r=float(sn[2])*2000./12000.-30*(abs(dt)/1.5+abs(da)/2)/3.6e6','''            mean=(float(s[2])+float(sn[2]))*.5
            gross=mean*2000./12000.
            cost=30*(abs(dt)/1.5+abs(da)/2)/3.6e6
            r=gross-cost''')
    r(p,"'physical_reward_kwh':r,'TimeLimit.truncated':False", "'physical_reward_kwh':r,'energy_kwh':gross,'movement_cost':cost,'interval_mean_power_w':mean*2000.,'TimeLimit.truncated':False")
    # Shared reference clock conversions; the five-minute dataset contract stays fixed.
    p='mbpo/env/nsrdb_weather.py'
    r(p,"        step_min = times.to_series().diff().dropna().median().total_seconds() / 60.0", "        from mbpo.env.simulation_clock import CLOCK\n        intervals=times.to_series().diff().dropna().dt.total_seconds().to_numpy()\n        step_min=float(np.median(intervals))/60.\n        if not np.all(intervals==CLOCK.weather_dt_s):\n            raise ValueError('Nonuniform native NSRDB time grid')")
    p='PV_experiments/representation/statistics.py'
    r(p,'import pandas as pd','import pandas as pd\nfrom mbpo.env.simulation_clock import CLOCK')
    r(p,"sun_tracking='Astronomical (instantaneous)'","sun_tracking='Astronomical (finite-rate)'")
    r(p,"def clock_grid(sid,start='08:45',horizon=195):","def clock_grid(sid,start=CLOCK.episode_start_utc,horizon=CLOCK.horizon):")
    r(p,"freq='5min',tz='UTC'","freq=CLOCK.freq,tz='UTC'")
    r(p,'def trajectory_clock(quantity,horizon=195):','def trajectory_clock(quantity,horizon=CLOCK.horizon):')
    r(p,'(np.arange(horizon)+(0 if decision else 1))/12.','(np.arange(horizon)+(0 if decision else 1))*CLOCK.control_dt_h')
    r(p,'clock[0]-1/12.','clock[0]-CLOCK.control_dt_h')
    p='PV_experiments/scientific_checks.py'
    s=e.text(p); s=s.replace("v[...,0].sum(axis=2)/12000", "v[...,0].sum(axis=2)*CLOCK.kwh_per_w").replace("(cf.predicted_interval_mean_power_norm-cf.actual_interval_mean_power_norm)/6", "(cf.predicted_interval_mean_power_norm-cf.actual_interval_mean_power_norm)*POWER_NORM*CLOCK.kwh_per_w").replace("f.actual_interval_mean_power_norm/6", "f.actual_interval_mean_power_norm*POWER_NORM*CLOCK.kwh_per_w")
    # Insert after all future imports, before first ordinary import.
    e.set(p,add_import(s,'from mbpo.env.simulation_clock import CLOCK\nfrom mbpo.geometry10 import POWER_NORM'))
    p='PV_experiments/representation/offline.py'
    s=e.text(p).replace('values[:,:,:,0].sum(axis=2)/12000','values[:,:,:,0].sum(axis=2)*CLOCK.kwh_per_w')
    e.set(p,add_import(s,'from mbpo.env.simulation_clock import CLOCK'))
    p='PV_experiments/representation/trajectories.py'
    s=e.text(p).replace('raw[:,:,:,0]/12000','raw[:,:,:,0]*CLOCK.kwh_per_w').replace('o[:,:,0]/12000','o[:,:,0]*CLOCK.kwh_per_w')
    e.set(p,add_import(s,'from mbpo.env.simulation_clock import CLOCK'))
    p='MBPO_workspace/workflows/09_monte_carlo_evaluate.py'
    r(p,"(utc-times[-1]).total_seconds()!=300","(utc-times[-1]).total_seconds()!=CLOCK.control_dt_s")
    e.set(p,add_import(e.text(p),'from mbpo.env.simulation_clock import CLOCK'))
    # Physical source fingerprint includes all new modules, not just the old scalar backend.
    p='SAC_workspace/src/environment/environment.py'
    r(p,'from mbpo.env import pv_power_backend, pvlib_physics, pv_tracking, stage_a_pv_tracking, stage_a_data_contract, trajectory_uncertainty','from mbpo.env import pv_power_backend, pvlib_physics, pv_tracking, stage_a_pv_tracking, stage_a_data_contract, trajectory_uncertainty, simulation_clock, interval_physics, pv_power_batch')
    r(p,'for module in (pv_power_backend, pvlib_physics, pv_tracking, stage_a_pv_tracking, stage_a_data_contract, trajectory_uncertainty):','for module in (pv_power_backend, pvlib_physics, pv_tracking, stage_a_pv_tracking, stage_a_data_contract, trajectory_uncertainty, simulation_clock, interval_physics, pv_power_batch):')
    # Preserve exact raw movement costs for offline validation, without float32 cancellation.
    p='MBPO_workspace/src/dynamics.py'
    r(p,'movement = np.zeros(len(states), dtype=np.float32)','movement = np.zeros(len(states), dtype=np.float64)')
    r(p,'            ], dtype=np.float32)\n        reward = (gross - movement).astype(np.float32)','            ], dtype=np.float64)\n        self.last_movement_kwh = movement.copy()\n        reward = (gross - movement).astype(np.float32)')
    p='MBPO_workspace/workflows/06_model_validation.py'
    r(p,'pred_rewards=pred_rewards+(mean_interval-fake_env.last_interval_mean_power_norm)*fake_env.power_norm*fake_env.interval_hours/1000.','pred_rewards=mean_interval.astype(np.float64)*fake_env.power_norm*fake_env.interval_hours/1000.-fake_env.last_movement_kwh')
    r(p,'pred_reward=pred_reward+(cf_interval-fake_env.last_interval_mean_power_norm[0])*fake_env.power_norm*fake_env.interval_hours/1000.','pred_reward=cf_interval*fake_env.power_norm*fake_env.interval_hours/1000.-fake_env.last_movement_kwh')
    # Report the explicit signed half-turn contrast; endpoint aliases remain endpoint-only.
    p='mbpo/audit_release.py'
    r(p,"    return {'n_equivalent_pose_pairs':len(diff)","    contrast=[]; actual_contrast=[]\n    for block in groups.values():\n        by_name={r.get('action_type'):r for r in block}\n        a=by_name.get('azimuth_halfturn_positive'); b=by_name.get('azimuth_halfturn_negative')\n        if a is not None and b is not None:\n            actual_gap=a['actual_reward_kwh']-b['actual_reward_kwh']\n            predicted_gap=a['predicted_reward_kwh']-b['predicted_reward_kwh']\n            contrast.append(predicted_gap-actual_gap); actual_contrast.append(actual_gap)\n    return {'halfturn_pair_count':len(contrast),'halfturn_reward_contrast_rmse_kwh':float(np.sqrt(np.mean(np.square(contrast)))) if contrast else None,'halfturn_mean_absolute_actual_reward_gap_kwh':float(np.mean(np.abs(actual_contrast))) if contrast else None,'n_equivalent_pose_pairs':len(diff)")
    # Reconstruct midpoint pose occupancy from signed displacement, not just endpoint counts.
    p='PV_experiments/representation/trajectories.py'
    r(p,"            hist,_,_=np.histogram2d(p[:,:,:,4].ravel(),p[:,:,:,5].ravel(),bins=(np.linspace(0,90,19),np.linspace(0,360,37)));occupancy[method]+=hist", """            from mbpo.env.interval_physics import recorded_midpoint_poses
            actuator=read_json(directory/'baseline_audit.json')['actuator_parameters']
            tilt_nodes,az_nodes=recorded_midpoint_poses(p[:,:,:,4],p[:,:,:,5],p[:,:,:,8],p[:,:,:,9],actuator['tilt_rate_deg_s'],actuator['azimuth_rate_deg_s'])
            hist,_,_=np.histogram2d(tilt_nodes.ravel(),az_nodes.ravel(),bins=(np.linspace(0,90,19),np.linspace(0,360,37)));occupancy[method]+=hist""")
    r(p,'Response-boundary orientation frequency across collected paired paths; not continuous-time occupancy; includes dark intervals.','Time-weighted midpoint approximation of physical orientation occupancy; includes dark intervals.')
    r(p,'Fraction of recorded control intervals','Fraction of simulated time (midpoint quadrature)')
    # Add a representative actual substep pose figure; boundary traces stay available.
    r(p,"            fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True)","""            fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True)
            subclock=8.75+(np.arange(CLOCK.horizon*CLOCK.substeps)+.5)*CLOCK.integration_dt_s/3600.
            for mi,method in enumerate(METHODS):
                path=raw[0,0,mi]; b,g=recorded_midpoint_poses(path[:,4],path[:,5],path[:,8],path[:,9],actuator['tilt_rate_deg_s'],actuator['azimuth_rate_deg_s'])
                line(axes[0],subclock,b.ravel(),method); axes[1].scatter(subclock,g.ravel(),s=2,color=COLORS[method],label=LABELS[method])
            axes[0].set_ylabel('Physical tilt (deg)');axes[1].set(ylabel='Physical azimuth (deg)',xlabel='UTC hour (unwrapped)',ylim=(0,360));axes[0].legend(ncol=2,fontsize=7)
            for ax in axes:style(ax)
            figs.save(fig,f'R11_substep_motion_{sid}','How does the tracker physically slew and hold between decisions?','Signed analytic tilt-first trajectory at common quadrature midpoints; same selected seed and draw as R01.',f'{sid}.npz')
            fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True)""")
    # Existing albedo provenance allows both recorded and explicitly perturbed recorded values.
    for p in ('mbpo/env/baseline_contract.py','MBPO_workspace/src/stage_a_reference.py','MBPO_workspace/src/power_references.py'):
        s=e.text(p).replace("observed.get('albedo_source') != 'nsrdb_recorded'","observed.get('albedo_source') not in ('nsrdb_recorded','nsrdb_recorded_with_assumed_uncertainty')").replace("info.get('albedo_source')!='nsrdb_recorded'","info.get('albedo_source') not in ('nsrdb_recorded','nsrdb_recorded_with_assumed_uncertainty')").replace("albedo_source != 'nsrdb_recorded'","albedo_source not in ('nsrdb_recorded','nsrdb_recorded_with_assumed_uncertainty')")
        e.set(p,s)
    # Local-only evaluator: adapt only structurally recognized producer contracts;
    # preserve the actual native checkpoint loader instead of substituting an archive.
    if LOCAL_EVAL in src:
        local=src[LOCAL_EVAL]
        if 'energy_kwh' not in local or 'load_agent' not in local:
            raise ValueError('Local SAC evaluator does not match expected interface')
        e.set(LOCAL_EVAL,adapt_local_evaluator(local))
    return e.out


def add_import(source, statement):
    tree=ast.parse(source); lines=source.splitlines(keepends=True)
    at=0
    for n in tree.body:
        if isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant) and isinstance(n.value.value,str) and at==0:
            at=n.end_lineno
        elif isinstance(n,ast.ImportFrom) and n.module=='__future__':at=n.end_lineno
        else:break
    lines.insert(at,statement+'\n');return ''.join(lines)


def adapt_local_evaluator(source):
    tree=ast.parse(source)
    funcs={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
    # Managed learning and MC use their own paths. If the optional legacy
    # producer exists, its schema must preserve signed execution and nodes.
    f=funcs.get('run_episode')
    if f is None: return source
    changes=[]
    for n in ast.walk(f):
        if not isinstance(n,ast.Call) or not isinstance(n.func,ast.Attribute) or n.func.attr!='append' or len(n.args)!=1:continue
        base=n.func.value
        if not isinstance(base,ast.Subscript) or not isinstance(base.value,ast.Name) or base.value.id!='path' or not isinstance(base.slice,ast.Constant):continue
        field=base.slice.value
        if field=='infos':changes.append((n.args[0],'dict(info)'))
        if field in ('delta_tilt_deg','delta_azimuth_deg'):changes.append((n.args[0],f'float(info[{field!r}])'))
    if len(changes)!=3:
        raise ValueError('Local SAC run_episode layout differs; need its actual source to migrate signed travel and weather metadata')
    lines=source.splitlines(keepends=True)
    # AST offsets are UTF-8 bytes, not character counts.
    for n,replacement in sorted(changes,key=lambda pair:(pair[0].lineno,pair[0].col_offset),reverse=True):
        a,b=n.lineno-1,n.end_lineno-1
        start=lines[a].encode()[:n.col_offset].decode(); end=lines[b].encode()[n.end_col_offset:].decode()
        lines[a:b+1]=[start+replacement+end]
    result=''.join(lines)
    tree=ast.parse(result); f=next((x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='_controller_action'),None)
    if f is not None:
        if [a.arg for a in f.args.args]!=['env','method','agent']:
            raise ValueError('Local controller interface differs; inspect it before applying')
        lines=result.splitlines(keepends=True)
        lines[f.body[0].lineno-1:f.end_lineno]=['    from mbpo.geometry10 import hold_action\n','    from mbpo.env.baseline_contract import astronomical_action\n',
            "    if method=='sac': return agent.act(env.state,deterministic=True)\n",
            "    if method=='fixed_no_motion': return hold_action(env.unwrapped.tilt)\n",
            "    if method=='dual_axis_slew_limited': return astronomical_action(env.unwrapped)\n",
            "    raise ValueError(f'Unknown controller {method}')\n"]
        result=''.join(lines)
    # Delegate existing offline sun-pointing reference to shared integrated physics
    # when the local function has the expected three-argument interface.
    tree=ast.parse(result); f=next((x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='ideal_instantaneous_dual_axis'),None)
    if f is not None:
        names=[a.arg for a in f.args.args]
        if names[:3]!=['cfg','fixed_path','env']:
            raise ValueError('Local standalone oracle interface differs; inspect it before applying')
        lines=result.splitlines(keepends=True)
        lines[f.body[0].lineno-1:f.end_lineno]=['    from MBPO_workspace.src.power_references import selected_instantaneous_dual_axis\n','    return selected_instantaneous_dual_axis(cfg,fixed_path,env=env)\n']
        result=''.join(lines)
    return result


def safe(root,p):
    f=root/p
    if f.is_symlink() or not f.resolve().is_relative_to(root):raise ValueError(f'Unsafe path {p}')
    return f

def atomic(f,b):
    f.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=f.parent,prefix='.multirate-')
    try:
        with os.fdopen(fd,'wb') as o:o.write(b);o.flush();os.fsync(o.fileno())
        if f.exists():os.chmod(tmp,f.stat().st_mode & 0o777)
        os.replace(tmp,f)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def plan(root,integration_step=None):
    receipt=safe(root,RECEIPT)
    if receipt.exists():
        data=json.loads(receipt.read_text())
        if data.get('base')!=BASE or data.get('schema')!=1:raise ValueError('Unexpected multirate receipt')
        if integration_step is not None and integration_step!=data.get('integration_step'):raise ValueError('Choose a fresh audited checkout for a different integration step')
        for p,h in data['sha256'].items():
            if sha(safe(root,p).read_bytes())!=h:raise ValueError(f'Installed source changed: {p}')
        return {},{},True
    raw={}
    for p,h in sorted(PINS.items()):
        b=safe(root,p).read_bytes()
        if blob(b)!=h:raise ValueError(f'Source differs from audited commit: {p}; actual {blob(b)}, expected {h}')
        raw[p]=b
    # This file is absent in GitHub's audited tree but imported by active code.
    # Require it; do not overwrite or invent its implementation.
    raw[LOCAL_EVAL]=safe(root,LOCAL_EVAL).read_bytes()
    src={p:b.decode('utf-8') for p,b in raw.items()}
    changed=transform(src)
    for path in (HERE/'payload').rglob('*.py'):
        p=path.relative_to(HERE/'payload').as_posix()
        if safe(root,p).exists():raise ValueError(f'New module already exists: {p}')
        changed[p]=path.read_text()
        if p=='mbpo/env/simulation_clock.py' and integration_step is not None:
            changed[p]=changed[p].replace('CLOCK = SimulationClock(integration_dt_s=30)',f'CLOCK = SimulationClock(integration_dt_s={integration_step})')
    out={p:s.encode('utf-8') for p,s in changed.items() if s!=src.get(p)}
    for p,b in out.items():compile(b,p,'exec')
    return out,raw,False

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=HERE.parent);p.add_argument('--integration-step',type=int,choices=(60,30,15,10,5,1),default=None,help='Numerical quadrature seconds; default 30; fresh source only')
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--dry-run',action='store_true');g.add_argument('--apply',action='store_true');a=p.parse_args();root=a.root.resolve()
    try:
        out,raw,installed=plan(root,a.integration_step)
        if installed:print('Already installed; all recorded source hashes match.');return 0
        for f,b in sorted(out.items()):print(('replace ' if f in raw else 'create  ')+f+' '+sha(b)[:12])
        print('Native SAC policy, collection, optimizer and sample budget preserved. New physical and dynamics checkpoint semantics.')
        if a.dry_run:print('DRY RUN ONLY; all proposed Python sources compile.');return 0
        if any(safe(root,f).read_bytes()!=b for f,b in raw.items()):raise ValueError('Concurrent source change')
        written=[]
        try:
            for f,b in out.items():atomic(safe(root,f),b);written.append(f)
            state={**raw,**out}
            atomic(safe(root,RECEIPT),(json.dumps({'schema':1,'base':BASE,'integration_step':a.integration_step or 30,'sha256':{f:sha(b) for f,b in state.items()}},indent=2)+'\n').encode());written.append(RECEIPT)
        except BaseException:
            for f in reversed(written):
                if f in raw:atomic(safe(root,f),raw[f])
                else:safe(root,f).unlink(missing_ok=True)
            raise
        print('APPLIED. Start fresh runs only. Run acceptance gates before training.');return 0
    except (OSError,ValueError,SyntaxError,KeyError) as err:print('ERROR:',err,file=sys.stderr);return 1
if __name__=='__main__':raise SystemExit(main())
