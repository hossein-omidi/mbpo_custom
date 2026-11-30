#!/usr/bin/env python3
# POSTPROCESSING_MC_CURVE_STATS_AND_VERIFY_FIX_V1
"""Real-data Monte Carlo environment integration test (NO training required).

Run from the root of the PostProcessing repo after applying the patch:

  python PostProcessing_MC_patch/tools/verify_mc_environment.py \
      --uncertainty-spec PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json \
      --out outputs/monte_carlo_environment_audit.json

Requires the local 2018–2024 NSRDB files, pvlib, Gym, PyTorch dependencies
and existing valid Stage-A environment. Never downloads or modifies sources.
"""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path

REPO_ROOT=Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0,str(REPO_ROOT))

from mbpo.geometry10 import MODE, STATE_DIM
from mbpo.env.simulation_clock import CLOCK
from datetime import timedelta
import numpy as np


def one_episode(env,sid,rid):
    import pandas as pd
    env.seed(819)
    obs=env.reset(scenario_id=sid,realization_id=rid)
    u=env.unwrapped
    if not bool(getattr(u,'multirate_enabled',False)): raise AssertionError('Physical preflight did not activate multirate integration')
    if env.resolved_mdp.get('interval_physics') != CLOCK.contract(): raise AssertionError('Resolved MDP clock contract differs from the shared clock')
    from mbpo.geometry10 import STATE_DIM, check_batch, SOLAR, solar_features
    if env.horizon!=195 or obs.shape!=(STATE_DIM,) or env.action_space.shape!=(2,):
        raise AssertionError('Wrong observation/action dimensions or 195-step horizon')
    signature=str(u._weather_profile_sha256)
    if not signature or signature=='None':raise AssertionError('Missing weather fingerprint')
    baseline=u.weather_profile.copy(deep=True)
    power=[];gross=[];cost=[];clock=[];albedo=[]
    from mbpo.audit_support import envelope_counts
    checked=violations=saturated=0
    from mbpo.geometry10 import pose_transition
    from mbpo.env.pvlib_physics import actuator_movement_cost_kwh
    moving_steps=0
    for t in range(env.horizon):
        action=np.array([.7,.8] if t%4==0 else [-.5,-.6] if t%4==1 else [0.,0.],dtype=np.float32)
        tilt,az,tau,dt,da,terminal=pose_transition(obs[None,:],action[None,:],env.horizon)
        obs,reward,done,info=env.step(action)
        nodes=np.asarray(info.get('integration_weather_nodes'),dtype=float)
        if (info.get('integration_dt_s') != CLOCK.integration_dt_s
                or info.get('control_dt_s') != CLOCK.control_dt_s
                or nodes.ndim != 2 or nodes.shape[0] != CLOCK.substeps
                or nodes.shape[1] < 6 or not np.isfinite(nodes).all()):
            raise AssertionError('Step info does not match the active multirate integration grid')
        if not np.allclose(obs[3:6],np.r_[tilt,az[0]],rtol=0,atol=4e-5) or not np.isclose(obs[-1],tau[0],atol=1e-7) or bool(done)!=bool(terminal[0]):
            raise AssertionError('Scripted movement pose/horizon parity failed')
        expected_cost=actuator_movement_cost_kwh(float(dt[0]),float(da[0]),actuator_power_w=u.actuator_power_w,slew_rate_tilt_deg_s=u.slew_rate_tilt_deg_s,slew_rate_azimuth_deg_s=u.slew_rate_azimuth_deg_s,scale=u.movement_penalty)
        if not np.isclose(float(info['movement_cost']),expected_cost,rtol=0,atol=1e-8):raise AssertionError('Scripted executed-motion cost mismatch')
        moving_steps+=int(abs(dt[0])+abs(da[0])>1e-6)
        expected=u.times[t+1]
        actual=pd.Timestamp(info['timestamp_utc_iso'])
        if expected!=actual or actual.utcoffset().total_seconds()!=0:
            raise AssertionError('UTC timestamp differs from configured 5-minute profile')
        if t and (actual-clock[-1]).total_seconds()!=CLOCK.control_dt_s:
            raise AssertionError('Wrong five-minute interval')
        if bool(done)!=(t==env.horizon-1):raise AssertionError('Wrong terminal signal')
        if info['weather_profile_sha256']!=signature:
            raise AssertionError('Weather realization changed within an episode')
        P=float(info['power_dc_w']); E=float(info['energy_kwh']); C=float(info['movement_cost'])
        if not all(np.isfinite(v) for v in (P,E,C,float(reward))):
            raise AssertionError('Nonfinite power/energy/reward')
        if not np.isclose(E,float(info['interval_mean_power_w'])*CLOCK.kwh_per_w,rtol=0,atol=1e-10):
            raise AssertionError('Power-to-energy conversion incorrect')
        if not np.isclose(float(reward),E-C,rtol=0,atol=1e-10):
            raise AssertionError('Net-energy reward identity failed')
        if float(info['dhi_wm2'])>float(info['ghi_wm2'])+1e-8:
            raise AssertionError('Physical GHI>=DHI bound violated')
        if not 0<=float(info['surface_albedo'])<=1:
            raise AssertionError('Albedo out of physical bounds')
        if any(float(info[x])<0 for x in ('dni_wm2','dhi_wm2','ghi_wm2','wind_speed_m_s')):
            raise AssertionError('Negative irradiance or wind after perturbation')
        check_batch(obs)
        if not np.allclose(obs[SOLAR],solar_features(info['solar_zenith_deg'],info['solar_azimuth_deg']),atol=1e-6,rtol=0):
            raise AssertionError('Observed solar geometry disagrees with physical timestamp')
        power.append(P);gross.append(E);cost.append(C);clock.append(actual);albedo.append(info['surface_albedo'])
        if max(float(info['dni_wm2']),float(info['dhi_wm2']))>=2000.: saturated+=1
        else:
            counts=envelope_counts(obs[None,:],u)
            checked+=counts['envelope_checked']; violations+=counts['envelope_violations']
    if len(clock)!=195 or str(clock[-1].date())==str(clock[0].date()):
        raise AssertionError('195-step midnight rollover was not observed')
    if not baseline.equals(u.weather_profile):
        raise AssertionError('Weather changed after reset during episode; expected frozen exogenous trajectory')
    return {
        'scenario_id':sid,'realization_id':rid,
        'weather_profile_sha256':signature,
        'weather_realization_seed':int(u._weather_realization_seed),
        'first_post_action_utc':clock[0].isoformat(),
        'last_post_action_utc':clock[-1].isoformat(),
        'total_gross_kwh':float(sum(gross)),
        'total_move_kwh':float(sum(cost)),
        'total_net_kwh':float(sum(gross)-sum(cost)),
        'power_sha256':hashlib.sha256(np.asarray(power,dtype='<f8').tobytes()).hexdigest(),
        'scripted_moving_steps':moving_steps,'sample_count':len(power),'real_envelope_checked':checked,'real_envelope_violations':violations,'real_irradiance_saturated':saturated,
        'max_closure_residual_wm2':float(u._weather_uncertainty_diagnostics.get('max_post_closure_residual_wm2',0)),
        'projection_count':int(u._weather_uncertainty_diagnostics.get('clip_count',0)),
    }


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--uncertainty-spec',required=True)
    parser.add_argument('--scenario-id',default=None,
                        help='Optional TRAIN-only historical day; never inspect test days during tuning')
    parser.add_argument('--out',default='outputs/monte_carlo_environment_audit.json')
    parser.add_argument('--convergence-report',default='multirate_convergence.json')
    args=parser.parse_args(argv)
    # Direct-file execution does not automatically add the repo root to
    # sys.path. Validate the expected checkout layout before importing the
    # project. `python -m PostProcessing_MC_patch.tools.verify_mc_environment`
    # also works and does not need this adjustment.
    import sys
    repo_root=Path(__file__).resolve().parents[2]
    if not (repo_root/'mbpo'/'env').is_dir() or not (repo_root/'SAC_workspace'/'src').is_dir():
        raise RuntimeError(f'This verifier must be placed inside a complete PostProcessing checkout: {repo_root}')
    if str(repo_root) not in sys.path:
        sys.path.insert(0,str(repo_root))
    from mbpo.env.trajectory_uncertainty import normalized_spec, spec_fingerprint
    from mbpo.env.simulation_clock import CLOCK
    from mbpo.audit_support import runtime_identity, dataset_identity, sha_file
    from SAC_workspace.src.config.config import load_config
    from SAC_workspace.src.environment.environment import SACEnvironment
    from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol
    spec=normalized_spec(json.loads(Path(args.uncertainty_spec).read_text(encoding='utf-8')))
    if not spec['enabled']:parser.error('The sensitivity assumption must enable weather uncertainty')
    cfg=load_config(weather_uncertainty=spec,require_data=True)
    if CLOCK.weather_dt_s != 300 or CLOCK.control_dt_s != 300 or CLOCK.control_dt_s % CLOCK.integration_dt_s:
        raise RuntimeError('Invalid Geometry10 multirate clock: weather/control must be 300 s and integration must divide 300 s')
    convergence_path=Path(args.convergence_report)
    if not convergence_path.is_absolute(): convergence_path=repo_root/convergence_path
    if not convergence_path.is_file(): raise RuntimeError('Missing expanded multirate convergence report; run geometry10_multirate_v1/verify_convergence.py first')
    convergence=json.loads(convergence_path.read_text(encoding='utf-8'))
    coverage=convergence.get('scenario_coverage',{})
    season_counts=coverage.get('season_counts',{})
    if convergence.get('convergence_schema') != 2: raise RuntimeError('Unsupported or legacy convergence report schema')
    if convergence.get('installed_resolution_pass') is not True: raise RuntimeError('Installed integration resolution failed the convergence gate')
    if convergence.get('clock') != CLOCK.contract(): raise RuntimeError('Convergence report clock differs from active production clock')
    if convergence.get('reference_seconds') != 1: raise RuntimeError('Convergence report must use a 1 s reference')
    expected_tolerances={'daily_relative':0.001,'step_p95_wh':0.05,'min_action_gap_wh':0.05}
    if convergence.get('tolerances') != expected_tolerances: raise RuntimeError('Convergence report tolerances differ from the frozen protocol')
    if len(set(convergence.get('scenario_ids',[]))) < 24 or int(coverage.get('n_scenarios',0)) < 24: raise RuntimeError('Convergence requires at least 24 distinct training days')
    if int(coverage.get('n_years',0)) < 4 or any(int(season_counts.get(str(q),0)) < 6 for q in range(4)): raise RuntimeError('Convergence days must cover at least six days per season and four source years')
    if convergence.get('draw_ids') is None or len(convergence.get('draw_ids',[])) < 1: raise RuntimeError('Convergence report has no uncertainty draw record')
    if convergence.get('weather_reconstruction') != CLOCK.contract().get('weather_reconstruction'): raise RuntimeError('Convergence report uses a different weather reconstruction assumption')
    if convergence.get('uncertainty_spec_sha256') != spec_fingerprint(spec): raise RuntimeError('Convergence report uses a different uncertainty specification')
    if convergence.get('source_identity') != runtime_identity(repo_root,'physical'): raise RuntimeError('Convergence report was generated from different physical source code')
    if convergence.get('dataset_identity') != dataset_identity(repo_root): raise RuntimeError('Convergence report was generated against different NSRDB data')
    if convergence.get('convergence_script_sha256') != sha_file(repo_root/'geometry10_multirate_v1/verify_convergence.py'): raise RuntimeError('Convergence report was generated by a different convergence script')
    split=build_scenario_protocol(cfg.manifest,cfg.protocol)
    if not set(convergence.get('scenario_ids',[])).issubset(set(split['train_ids'])): raise RuntimeError('Convergence scenario set must be a subset of the frozen TRAIN partition')
    sid=args.scenario_id or split['train_ids'][len(split['train_ids'])//2]
    if sid not in split['train_ids']:
        parser.error('Use a training-only historical day for the preliminary simulator audit')
    kwargs=dict(cfg.train_env)
    kwargs.update(randomize_initial_orientation=False,randomize_scenario=False)
    env=SACEnvironment(kwargs)
    try:
        first=one_episode(env,sid,0)
        second=one_episode(env,sid,0)
        other=one_episode(env,sid,1)
    finally:env.close()
    if first['scripted_moving_steps']<=0:raise AssertionError('No nonzero movement exercised')
    for field in ('weather_profile_sha256','power_sha256','total_gross_kwh','total_net_kwh','scripted_moving_steps'):
        if first[field]!=second[field]:
            raise AssertionError('Fixed-day fixed-draw Monte Carlo replay is not deterministic: '+field)
    if first['weather_profile_sha256']==other['weather_profile_sha256']:
        raise AssertionError('Distinct Monte Carlo draw IDs generated an identical weather profile')
    # The unperturbed NSRDB profile is obtained independently from an env
    # with weather uncertainty disabled. Avoid changing or overwriting source
    # weather data; this is a diagnostic, not a fitted calibration check.
    nominal_kwargs=dict(cfg.train_env)
    nominal_kwargs.pop('weather_uncertainty',None)
    nominal_kwargs.update(randomize_initial_orientation=False,randomize_scenario=False)
    baseline=SACEnvironment(nominal_kwargs)
    try:
        baseline.seed(819)
        baseline.reset(scenario_id=sid)
        raw=baseline.unwrapped.weather_profile.copy(deep=True)
        physical=baseline.unwrapped
        from mbpo.geometry10 import hold_action
        nominal_energy=0.
        for t in range(baseline.horizon):
            _obs,_rew,done,info=baseline.step(hold_action(physical.tilt))
            nominal_energy+=float(info['energy_kwh'])
        if not raw.equals(physical.weather_profile):
            raise AssertionError('Unperturbed NSRDB weather changed during nominal episode')
        baseline_profile={'nominal_gross_kwh':float(nominal_energy),
                          'nominal_input_count':len(raw),
                          'nominal_input_columns':list(raw.columns)}
    finally:baseline.close()
    report={'status':'passed','observation_mode':MODE,'state_dim':STATE_DIM,'clock_contract':CLOCK.contract(),'multirate_active':True,'multirate_convergence_report_sha256':sha_file(convergence_path),'convergence_scenario_coverage':coverage,'source':'real historical TRAIN day plus hypothetical uncertainty realizations',
        'unperturbed_baseline':baseline_profile,
        'scenario_id':sid,'fixed_draw_replay':True,'distinct_uncertainty_draws':True,
        'draw_zero':first,'draw_one':other,
        'limitations':'This checks the physical simulator and observed trajectory wiring; not SAC/MBPO learning or field accuracy'}
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    from mbpo.audit_support import runtime_identity,dataset_identity,atomic_json
    from PV_experiments.core import canonical,sha256
    report['audit_identity']={'runtime':runtime_identity(repo_root,'physical'),'dataset':dataset_identity(repo_root),'uncertainty':sha256(canonical(json.loads(Path(args.uncertainty_spec).read_text(encoding='utf-8')))),'clock_contract':CLOCK.contract(),'multirate_convergence_report_sha256':sha_file(convergence_path)}
    atomic_json(out,report)
    print(f'PASS: {CLOCK.horizon} post-action 5-minute UTC transitions; {CLOCK.substeps} physical midpoint nodes per decision; active multirate clock and convergence provenance validated')
    print('Audit:',out.resolve())

if __name__=='__main__':main()
