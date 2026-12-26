"""Replay verified physical evaluations through an observer, without changing core code."""
from __future__ import annotations
from mbpo.env.simulation_clock import CLOCK
from mbpo.env.simulation_clock import JOULES_PER_KWH
import importlib,os,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from .statistics import METHODS,ORACLE,LABELS,COLORS,clock_grid,check_close,finite,from_day_moments,circular_stats,season,trajectory_clock,cumulative_plot_series
from .common import Figures,save_csv,write_json,atomic_json,read_json,sha,style,line,plt
from .motion_diagnostics import bounded_azimuth_path
from mbpo.geometry10 import (ACTION_SEMANTICS, hold_action,
    action_for_target_orientation, target_orientation_from_action,
    AZIMUTH_MIN_DEG, AZIMUTH_MAX_DEG)

FIELDS=('power_w','gross_kwh','movement_kwh','net_kwh','tilt_deg','azimuth_deg','action_tilt','action_azimuth','delta_tilt_deg','delta_azimuth_deg','poa_wm2','cell_temp_c','boundary_power_w','movement_seconds')
WEATHER=('dni_wm2','ghi_wm2','dhi_wm2','ambient_temperature_c','wind_speed_m_s','surface_albedo','solar_zenith_deg','solar_azimuth_deg')
ORACLE_FIELDS=('power_w','gross_kwh','tilt_deg','azimuth_deg','poa_wm2','boundary_power_w')


def shortest(a,b):return (a-b+180)%360-180


def representative_days(days):
    """Outcome-blind calendar rule, one middle chronological day per season."""
    groups={s:[] for s in ('DJF','MAM','JJA','SON')}
    for d in sorted(days):groups[season(pd.Timestamp(d).month)].append(d)
    return [v[(len(v)-1)//2] for v in groups.values() if v]



class Recorder:
    # Observation-only adapter; delegates the full Gymnasium interface.
    def __init__(self, env, method):
        self.env = env
        self.method = method
        self.records = []
        self.info = []

    def __getattr__(self, name):
        # TemporalEvaluationEnv/PVEnv need spaces, horizon and reset/step
        # attributes from the physical environment while recording is active.
        return getattr(self.env, name)

    @property
    def unwrapped(self):
        return self.env.unwrapped

    @property
    def horizon(self):
        return self.env.horizon

    def reset(self, *args, **kwargs):
        self.records = []
        self.info = []
        obs = self.env.reset(*args, **kwargs)
        u = self.unwrapped
        self.pose = (float(u.tilt), float(u.azimuth))
        return obs

    def step(self, action):
        u = self.unwrapped
        previous = (float(u.tilt), float(u.azimuth))
        a = finite(action)
        if a.shape != (2,) or (np.abs(a) > 1.0).any():
            raise ValueError("Invalid normalized relative action")
        if self.method in ("fixed_no_motion", "fixed"):
            check_close(a, hold_action(*previous), "Fixed baseline hold action")
        if self.method in ("sun_tracking", "astronomical"):
            sp = u._solar_position(u.current_time)
            if sp.zenith >= 90:
                expected = hold_action(*previous)
            else:
                from mbpo.env.pvlib_physics import dual_axis_tracking_targets
                target_tilt, target_azimuth = dual_axis_tracking_targets(
                    float(sp.zenith), float(sp.azimuth))
                expected = action_for_target_orientation(
                    previous[0], previous[1], float(target_tilt), float(target_azimuth),
                    max_delta_tilt_deg=u.max_delta_tilt,
                    max_delta_azimuth_deg=u.max_delta_azimuth)
            check_close(a, expected, "Astronomical relative target command", atol=1e-6)
        if self.method == "horizontal":
            expected = action_for_target_orientation(
                previous[0], previous[1], 0.0, self.pose[1],
                max_delta_tilt_deg=u.max_delta_tilt,
                max_delta_azimuth_deg=u.max_delta_azimuth)
            check_close(a, expected, "Horizontal relative target command", atol=1e-6)

        obs, reward, done, info = self.env.step(action)
        if info.get("action_semantics") != ACTION_SEMANTICS:
            raise ValueError("Physical transition used an unexpected action contract")
        dt, da = float(info["delta_tilt_deg"]), float(info["delta_azimuth_deg"])
        tilt, az = float(info["tilt"]), float(info["azimuth"])
        if not (0 <= tilt <= 90 and AZIMUTH_MIN_DEG <= az <= AZIMUTH_MAX_DEG):
            raise ValueError("Panel orientation outside valid domain")
        target_tilt, target_azimuth, expected_dt, expected_da = target_orientation_from_action(
            previous[0], previous[1], a,
            max_delta_tilt_deg=u.max_delta_tilt,
            max_delta_azimuth_deg=u.max_delta_azimuth)
        check_close([dt, da], [expected_dt, expected_da], "Executed relative displacement")
        check_close([tilt, az], [target_tilt, target_azimuth],
                    "Relative action-to-pose mapping", atol=1e-5)
        seconds = abs(dt)/u.slew_rate_tilt_deg_s + abs(da)/u.slew_rate_azimuth_deg_s
        if seconds > CLOCK.control_dt_s + 1e-7:
            raise ValueError("Sequential actuator time exceeds interval")
        cost = u.movement_penalty*u.actuator_power_w*seconds/JOULES_PER_KWH
        if u.movement_cost_mode != "geometry":
            raise ValueError("Nonphysical movement cost mode")
        check_close(info["movement_cost"], cost, "Actuator energy", atol=1e-10)
        check_close(info["energy_kwh"], info["interval_mean_power_w"]*CLOCK.kwh_per_w,
                    "Physical power integration", atol=1e-10)
        check_close(reward, info["energy_kwh"]-cost, "Net reward", atol=1e-10)
        if self.method in ("fixed_no_motion", "fixed"):
            check_close([tilt, az, dt, da, cost], [*self.pose, 0, 0, 0],
                        "Fixed pose and cost", atol=3e-6)
        self.records.append([
            info["interval_mean_power_w"], info["energy_kwh"], cost, reward,
            tilt, az, a[0], a[1], dt, da, info["poa_global"],
            info["cell_temperature_c"], info["power_dc_w"], seconds])
        self.info.append(dict(info))
        return obs, reward, done, info

def oracle_from_weather(u,infos):
    """Certified instantaneous maximum of isotropic POA and monotone PVWatts DC.

    Reuse actual physical backend with the exact perturbed albedo/weather.
    No env.step, no movement/reward/feasible trajectory for this reference.
    """
    from mbpo.env.baseline_contract import isotropic_max_poa_tilt,certify_pvwatts_monotonicity
    from mbpo.env.pv_power_backend import compute_pv_power
    rows=[]
    for info in infos:
        if info['albedo_source'] not in ('nsrdb_recorded','nsrdb_recorded_with_assumed_uncertainty'):raise ValueError('Oracle requires paired NSRDB albedo provenance')
        z,az,dn,gh,dh=map(float,[info['solar_zenith_deg'],info['solar_azimuth_deg'],info['dni_wm2'],info['ghi_wm2'],info['dhi_wm2']]);rho=float(info['surface_albedo'])
        tilt=isotropic_max_poa_tilt(z,dn,gh,dh,rho); az=az%360
        res=compute_pv_power(tilt,az,z,az,dn,gh,dh,area=u.area,efficiency=u.efficiency,power_model=u.power_model,temp_air_c=info['ambient_temperature_c'],wind_speed_ms=info['wind_speed_m_s'],wind_reference_height_m=u.wind_reference_height_m,gamma_pdc=u.gamma_pdc,sapm_mount=u.sapm_mount,wind_powerlaw_exponent=u.wind_powerlaw_exponent,surface_albedo=rho)
        if u.power_model!='pvwatts_sapm':raise ValueError('Expected PVWatts/SAPM model')
        certify_pvwatts_monotonicity(res,info['ambient_temperature_c'],u.gamma_pdc)
        from mbpo.env.interval_physics import reference_interval
        mean=reference_interval(u,info)
        rows.append([mean,mean*CLOCK.kwh_per_w,tilt,az,res.poa_global_wm2,res.power_w])
    return finite(rows)


def load_physics_config(cfg,root):
    from MBPO_workspace.src.config import load_config
    from PV_experiments.core import uncertainty_path
    overrides={k:cfg[k] for k in ('model_epochs','model_max_train_samples') if cfg.get(k) is not None}
    phys=load_config(weather_uncertainty=read_json(uncertainty_path(cfg,root)),model_overrides=overrides)
    if cfg.get('critic_architecture') is not None:
        phys.sac.algo['critic_architecture'] = cfg['critic_architecture']
    if cfg.get('sac_variant') is not None:
        phys.sac.algo['sac_variant'] = cfg['sac_variant']
    return phys


def collect(cfg,split,data,stage,scope,root,out):
    from PV_experiments.core import run_path
    from SAC_workspace.src.environment.environment import SACEnvironment
    mc=importlib.import_module('MBPO_workspace.workflows.09_monte_carlo_evaluate')
    if tuple(mc.METHODS)!=METHODS:raise ValueError('Current evaluation registry differs from audited representation contract')
    phys=load_physics_config(cfg,root); days=data['days'] if scope=='full' else representative_days(data['days']);M=data['draws'];
    probe=SACEnvironment(phys.sac.eval_env)
    try:
        action_scales=dict(max_delta_tilt_deg=float(probe.unwrapped.max_delta_tilt),max_delta_azimuth_deg=float(probe.unwrapped.max_delta_azimuth))
    finally: probe.close()
    initial_pose_deg=[30.0,180.0]
    plan=dict(schema=4,stage=stage,scope=scope,days=days,draws=M,seeds=data['seeds'],fields=list(FIELDS),weather_fields=list(WEATHER),oracle_fields=list(ORACLE_FIELDS),methods=list(METHODS),action_semantics=ACTION_SEMANTICS,action_scales=action_scales,initial_pose_deg=initial_pose_deg,clock_contract=CLOCK.contract(),sources=data['sources'],collector_sha256=sha(Path(__file__)))
    planfile=out/'collection_plan.json';progress=out/'collection_progress.json'
    if planfile.exists():
        if read_json(planfile)!=plan:raise ValueError('Existing collection inputs or code changed; select a new trajectory tag')
    else:
        if any(out.iterdir()):raise ValueError('Unowned trajectory output directory')
        atomic_json(planfile,plan)
    files=read_json(progress) if progress.exists() else {}
    expected={f'seed{s}/{d}.npz' for s in data['seeds'] for d in days}
    if not set(files).issubset(expected):raise ValueError('Unexpected files in collection progress')
    for name,record in files.items():
        if sha(out/name)!=record['sha256']:raise ValueError(f'Corrupted completed trajectory: {name}')
    # Reject a partially written/unregistered file after an interrupted rename.
    if {p.relative_to(out).as_posix() for p in out.rglob('*.npz')}!=set(files):raise ValueError('Unregistered trajectory file after interruption; inspect it before removing only that incomplete record')
    if (out/'trajectory_manifest.json').exists():
        final=read_json(out/'trajectory_manifest.json')
        if set(files)!=expected or final.get('files')!={k:v['sha256'] for k,v in files.items()}:raise ValueError('Completed collection manifest mismatch')
        print('Verified completed trajectory collection; no replay needed.');return
    for si,seed in enumerate(data['seeds']):
        agents={m:mc.load_policy(phys,m,run_path(cfg,m,seed,root)/'latest.pt',cfg['device'],expected_protocol_sha256=split['protocol_sha256'],expected_seed=seed,expected_epoch=cfg['epochs'],expected_sha=data['sources'][f'{m}_seed{seed}/latest.pt']) for m in ('sac','mbpo')}
        env=SACEnvironment(phys.sac.eval_env)
        try:
            if env.horizon!=195 or env.unwrapped.randomize_initial_orientation:raise ValueError('Unexpected evaluation horizon or random initial pose')
            for sid in days:
                name=f'seed{seed}/{sid}.npz'
                if name in files:print(f'SKIP verified collection seed {seed} {sid}',flush=True);continue
                di=data['days'].index(sid); raw=np.empty((M,len(METHODS),195,len(FIELDS)),dtype=np.float64);weather=np.empty((M,195,len(WEATHER))); oracle=np.empty((M,195,len(ORACLE_FIELDS)));hashes=[]
                for draw in range(M):
                    expected_sha=data['fingerprints'][(sid,draw)]; paired=None
                    for mi,method in enumerate(METHODS):
                        rec=Recorder(env,method);res=mc.run_one(rec,method,sid,draw,agents.get(method)); arr=finite(rec.records)
                        if arr.shape!=(195,len(FIELDS)):raise ValueError('Incomplete rich trajectory')
                        sig=(res['profile_sha256'],res['pose'],res['timestamps_utc']);
                        if sig[0]!=expected_sha or not pd.DatetimeIndex(pd.to_datetime(sig[2],utc=True)).equals(clock_grid(sid)):raise ValueError('Replay weather/UTC differs from original evaluation')
                        check_close(sig[1],[30,180],'Configured common initial pose')
                        w=finite([[i[k] for k in WEATHER] for i in rec.info]);
                        if mi==0:
                            paired=sig;weather[draw]=w;oracle[draw]=oracle_from_weather(env.unwrapped,rec.info);hashes.append(expected_sha)
                        elif sig!=paired or not np.array_equal(w,weather[draw]):raise ValueError('Paired physical realization mismatch')
                        check_close(arr[:,1:4].sum(axis=0),data['daily'][si,di,draw,mi],'Rich replay versus existing evaluated daily energy',atol=1e-7)
                        if (oracle[draw,:,0]+np.maximum(1e-5,1e-7*np.abs(arr[:,0]))<arr[:,0]).any():raise ValueError('Gross oracle below feasible DC generation')
                        raw[draw,mi]=arr
                check_close(raw[:,:,:,0].mean(axis=0),data['moments'][si,di,:,:,0],'Rich replay mean power versus original',atol=1e-5)
                check_close(raw[:,:,:,0].std(axis=0,ddof=1),data['moments'][si,di,:,:,1],'Rich replay power SD versus original',atol=1e-5)
                p=out/name;p.parent.mkdir(parents=True,exist_ok=True)
                fd,tmp=tempfile.mkstemp(prefix='.trajectory-',dir=p.parent)
                try:
                    with os.fdopen(fd,'wb') as stream:
                        np.savez_compressed(stream,raw=raw,weather=weather,oracle=oracle,profile_sha256=np.asarray(hashes,dtype='U64'),timestamps=np.asarray([t.isoformat() for t in clock_grid(sid)],dtype='U40'));stream.flush();os.fsync(stream.fileno())
                    if p.exists():raise FileExistsError(p)
                    os.replace(tmp,p)
                finally:
                    if os.path.exists(tmp):os.unlink(tmp)
                u=env.unwrapped
                audit=dict(min_oracle_margin_w=float((oracle[:,None,:,0]-raw[:,:,:,0]).min()),max_actuator_seconds=float((np.abs(raw[:,:,:,8])/u.slew_rate_tilt_deg_s+np.abs(raw[:,:,:,9])/u.slew_rate_azimuth_deg_s).max()),max_fixed_movement_kwh=float(raw[:,0,:,2].max()),checked_feasible_steps=int(M*len(METHODS)*195),actuator_parameters=dict(power_w=float(u.actuator_power_w),tilt_rate_deg_s=float(u.slew_rate_tilt_deg_s),azimuth_rate_deg_s=float(u.slew_rate_azimuth_deg_s),cost_gain=float(u.movement_penalty),max_delta_tilt_deg=float(u.max_delta_tilt),max_delta_azimuth_deg=float(u.max_delta_azimuth)))
                files[name]=dict(sha256=sha(p),audit=audit);atomic_json(progress,files);print(f'Collected {stage} seed {seed} {sid} ({M} paired draws)',flush=True)
        finally:env.close()
    if set(files)!=expected:raise ValueError('Incomplete rich trajectory collection')
    audits=[v['audit'] for v in files.values()]
    if any(a['actuator_parameters']!=audits[0]['actuator_parameters'] for a in audits):raise ValueError('Actuator parameters changed across collection')
    atomic_json(out/'baseline_audit.json',dict(scope=scope,stage=stage,days=days,seeds=data['seeds'],draws=M,checked_feasible_steps=sum(a['checked_feasible_steps'] for a in audits),min_oracle_margin_w=min(a['min_oracle_margin_w'] for a in audits),max_actuator_seconds=max(a['max_actuator_seconds'] for a in audits),max_fixed_movement_kwh=max(a['max_fixed_movement_kwh'] for a in audits),fixed_pose_deg=[30,180],initial_pose_deg=initial_pose_deg,action_semantics=ACTION_SEMANTICS,action_scales=action_scales,actuator_parameters=audits[0]['actuator_parameters'],oracle='isotropic POA maximizer, DC monotonicity certified for each exact perturbed weather row; no movement or net energy',astronomical='current decision-time sun position, finite-rate tilt-first target execution, darkness holds; no future-weather access',cost='executed angular movement, sequential motors; excludes overnight reset, holding/idle and other losses'))
    atomic_json(out/'trajectory_manifest.json',dict(**plan,files={k:v['sha256'] for k,v in files.items()},note='Full paired physical replay on selected days; oracle is gross only and unconstrained. No simulated net oracle.'))


def load_rich_day(directory,manifest,data,sid):
    arrays=[];weather=None;oracle=None
    for si,seed in enumerate(data['seeds']):
        name=f'seed{seed}/{sid}.npz';p=directory/name
        if sha(p)!=manifest['files'][name]:raise ValueError('Rich trajectory content changed')
        with np.load(p,allow_pickle=False) as z:
            raw=finite(z['raw']);w=finite(z['weather']);o=finite(z['oracle']);ids=list(z['profile_sha256']);time=list(z['timestamps'])
        M=data['draws'];di=data['days'].index(sid)
        if raw.shape!=(M,4,195,len(FIELDS)) or w.shape!=(M,195,len(WEATHER)) or o.shape!=(M,195,len(ORACLE_FIELDS)):raise ValueError('Rich trajectory shape mismatch')
        if ids!=[data['fingerprints'][(sid,r)] for r in range(M)] or time!=[t.isoformat() for t in clock_grid(sid)]:raise ValueError('Rich trajectory provenance mismatch')
        check_close(raw[:,:,:,1:4].sum(axis=2),data['daily'][si,di],'Stored rich replay energy totals');check_close(raw[:,:,:,1]-raw[:,:,:,2],raw[:,:,:,3],'Rich net accounting')
        check_close(raw[:,:,:,0].mean(axis=0),data['moments'][si,di,:,:,0],'Stored rich power mean',atol=1e-5)
        check_close(raw[:,:,:,0].std(axis=0,ddof=1),data['moments'][si,di,:,:,1],'Stored rich power SD',atol=1e-5)
        check_close(raw[:,:,:,0]*CLOCK.kwh_per_w,raw[:,:,:,1],'Rich per-step power to gross energy')
        if ((raw[...,4]<0).any() or (raw[...,4]>90).any()
                or (raw[...,5]<AZIMUTH_MIN_DEG).any() or (raw[...,5]>AZIMUTH_MAX_DEG).any()
                or (np.abs(raw[...,6:8])>1).any()):
            raise ValueError('Stored trajectory outside bounded MDP')
        scales=manifest.get('action_scales') or {}
        if set(scales)!={'max_delta_tilt_deg','max_delta_azimuth_deg'}:
            raise ValueError('Rich trajectory is missing the actual relative-action scales')
        initial=manifest.get('initial_pose_deg')
        if not isinstance(initial,list) or len(initial)!=2:
            raise ValueError('Rich trajectory is missing its initial physical pose')
        start_b=np.concatenate([np.full_like(raw[:,:,:1,4],float(initial[0])),raw[:,:,:-1,4]],axis=2)
        start_g=np.concatenate([np.full_like(raw[:,:,:1,5],float(initial[1])),raw[:,:,:-1,5]],axis=2)
        target_b,target_g,expected_dt,expected_da=target_orientation_from_action(
            start_b,start_g,raw[...,6:8],
            max_delta_tilt_deg=float(scales['max_delta_tilt_deg']),
            max_delta_azimuth_deg=float(scales['max_delta_azimuth_deg']))
        check_close(raw[...,4],target_b,'Stored relative-action tilt target',atol=1e-7)
        check_close(raw[...,5],target_g,'Stored relative-action azimuth target',atol=1e-7)
        check_close(raw[...,8],expected_dt,'Stored executed tilt displacement',atol=1e-7)
        check_close(raw[...,9],expected_da,'Stored executed azimuth displacement',atol=1e-7)
        check_close(o[:,:,0]*CLOCK.kwh_per_w,o[:,:,1],'Oracle per-step power to gross energy')
        if (o[:,None,:,0]+np.maximum(1e-5,1e-7*np.abs(raw[:,:,:,0]))<raw[:,:,:,0]).any():raise ValueError('Oracle below feasible generation')
        if weather is None:weather=w;oracle=o
        else:
            check_close(w,weather,'Weather across seeds');check_close(o,oracle,'Oracle across seeds');check_close(raw[:,:2],arrays[0][:,:2],'Physical baseline across seeds',atol=1e-7)
        arrays.append(raw)
    return np.stack(arrays),weather,oracle


def render_rich(directory,data,stage,scope,out):
    directory=Path(directory);m=read_json(directory/'trajectory_manifest.json');days=data['days'] if scope=='full' else representative_days(data['days']);M=data['draws'];S=len(data['seeds']);
    required={'schema':4,'stage':stage,'scope':scope,'days':days,'draws':M,'seeds':data['seeds'],'fields':list(FIELDS),'weather_fields':list(WEATHER),'oracle_fields':list(ORACLE_FIELDS),'methods':list(METHODS),'action_semantics':ACTION_SEMANTICS,'action_scales':m.get('action_scales'),'initial_pose_deg':m.get('initial_pose_deg'),'clock_contract':CLOCK.contract(),'sources':data['sources']}
    if any(m.get(k)!=v for k,v in required.items()):raise ValueError('Rich collection is stale or not the requested scope')
    if set(m['files'])!={f'seed{s}/{d}.npz' for s in data['seeds'] for d in days}:raise ValueError('Rich collection coverage mismatch')
    figs=Figures(out); moments={}; effort=[]; occupancy={method:np.zeros((18,36),dtype=float) for method in METHODS}; circ=[]; gap_heat=[]; selected=set(representative_days(days)); clock=trajectory_clock('power_w')[0]
    for sid in days:
        raw,w,oracle=load_rich_day(directory,m,data,sid) # seed × draw × method × time × field
        gap_heat.append((raw[:,:,METHODS.index('mbpo'),:,0]-raw[:,:,METHODS.index('sac'),:,0]).mean(axis=(0,1)))
        # Actual path integrals calculated BEFORE moments, retaining temporal covariance.
        for mi,method in enumerate(METHODS):
            p=raw[:,:,mi];vals={'power_w':p[:,:, :,0],'cumulative_gross_kwh':np.cumsum(p[:,:,:,1],axis=-1),'cumulative_net_kwh':np.cumsum(p[:,:,:,3],axis=-1),'cumulative_actuator_kwh':np.cumsum(p[:,:,:,2],axis=-1),'tilt_deg':p[:,:,:,4],'action_tilt':p[:,:,:,6],'action_azimuth':p[:,:,:,7],'abs_action_tilt':np.abs(p[:,:,:,6]),'abs_action_azimuth':np.abs(p[:,:,:,7]),'abs_delta_tilt_deg':np.abs(p[:,:,:,8]),'abs_delta_azimuth_deg':np.abs(p[:,:,:,9])}
            for key,a in vals.items():moments.setdefault((method,key),[]).append((a.mean(axis=1),a.std(axis=1,ddof=1)))
            az,r=circular_stats(p[:,:,:,5],axis=(0,1));circ.extend(dict(scenario_id=sid,method=method,step=i+1,circular_mean_azimuth_deg=v,resultant_length=r[i]) for i,v in enumerate(az))
            from mbpo.env.interval_physics import recorded_midpoint_poses
            actuator=read_json(directory/'baseline_audit.json')['actuator_parameters']
            tilt_nodes,az_nodes=recorded_midpoint_poses(p[:,:,:,4],p[:,:,:,5],p[:,:,:,8],p[:,:,:,9],actuator['tilt_rate_deg_s'],actuator['azimuth_rate_deg_s'])
            hist,_,_=np.histogram2d(tilt_nodes.ravel(),az_nodes.ravel(),bins=(np.linspace(0,90,19),np.linspace(0,360,37)));occupancy[method]+=hist
            for si,seed in enumerate(data['seeds']):
                for draw in range(M):
                    # Boundary-only directionality, not interval-energy estimates.
                    from pvlib.irradiance import aoi_projection
                    z=w[draw,:,6];sun=w[draw,:,7];dn=w[draw,:,0]
                    daylight=z<90.; beam_weight=np.where(daylight,dn,0.)
                    cos_aoi=np.asarray(aoi_projection(p[si,draw,:,4],p[si,draw,:,5],z,sun),float)
                    front=cos_aoi>=-1e-10
                    front_fraction=float(front[daylight].mean()) if daylight.any() else np.nan
                    beam_total=float(beam_weight.sum())
                    weighted_front=float(beam_weight[front].sum()/beam_total) if beam_total>0 else np.nan
                    beam_alignment=float(np.dot(beam_weight,np.clip(cos_aoi,0.,1.))/beam_total) if beam_total>0 else np.nan
                    effort.append(dict(seed=seed,scenario_id=sid,draw=draw,method=method,tilt_travel_deg=np.abs(p[si,draw,:,8]).sum(),azimuth_travel_deg=np.abs(p[si,draw,:,9]).sum(),movement_kwh=p[si,draw,:,2].sum(),gross_kwh=p[si,draw,:,1].sum(),net_kwh=p[si,draw,:,3].sum(),diffuse_fraction=w[draw,:,2].sum()/w[draw,:,1].sum() if w[draw,:,1].sum()>0 else np.nan,daylight_front_facing_boundary_fraction=front_fraction,dni_weighted_front_facing_boundary_fraction=weighted_front,dni_weighted_boundary_beam_projection=beam_alignment,oracle_gross_kwh=oracle[draw,:,1].sum()))
        for name,a in [('power_w',oracle[:,:,0]),('cumulative_gross_kwh',np.cumsum(oracle[:,:,1],axis=-1))]:
            a=np.broadcast_to(a,(S,)+a.shape);moments.setdefault((ORACLE,name),[]).append((a.mean(axis=1),a.std(axis=1,ddof=1)))
        for a,b in [('mbpo','sac'),('mbpo','sun_tracking')]:
            x=raw[:,:,METHODS.index(a)];y=raw[:,:,METHODS.index(b)]
            for key,v in [('power_difference_w',x[:,:,:,0]-y[:,:,:,0]),('cumulative_net_difference_kwh',np.cumsum(x[:,:,:,3]-y[:,:,:,3],axis=-1))]:moments.setdefault((f'{a}_minus_{b}',key),[]).append((v.mean(axis=1),v.std(axis=1,ddof=1)))
        for method in ('sac','mbpo','sun_tracking','fixed_no_motion'):
            gap=oracle[None,:,:,0]-raw[:,:,METHODS.index(method),:,0];moments.setdefault((method,'oracle_gross_power_gap_w'),[]).append((gap.mean(axis=1),gap.std(axis=1,ddof=1)))
        if sid in selected:
            # Deterministic, outcome-blind selected seed/draw, no averaged circular coordinates.
            fig,axes=plt.subplots(3,1,figsize=(10,9),sharex=True)
            # Equal trajectories are explicitly identified rather than overplotted.
            coincident=np.array_equal(raw[0,0,METHODS.index('sac')],raw[0,0,METHODS.index('mbpo')])
            initial_azimuth=float(read_json(directory/'baseline_audit.json')['fixed_pose_deg'][1])
            def draw_path(ax,t,v,method):
                line(ax,t,v,method)
                if method=='mbpo' and coincident:ax.lines[-1].set_label('SAC = MBPO (identical)')
                elif method=='sac':ax.lines[-1].set_linestyle('--')
            for mi,method in enumerate(METHODS):
                if coincident and method=='sac':continue
                p=raw[0,0,mi]
                az=bounded_azimuth_path(p[:,5],p[:,9],initial_azimuth)
                draw_path(axes[0],clock,p[:,0],method);draw_path(axes[1],clock,p[:,4],method);draw_path(axes[2],clock,az,method)
            line(axes[0],clock,oracle[0,:,0],ORACLE);axes[1].plot(clock,w[0,:,6],color='k',ls=':',label='Solar zenith');axes[2].plot(clock,np.where(w[0,:,6]<90.,w[0,:,7],np.nan),color='black',ls=':',label='Sun azimuth');axes[0].set_ylabel('Interval-mean DC power (W)');axes[1].set_ylabel('Tilt (deg)');axes[2].set(ylabel='Mechanical azimuth (deg)',xlabel='UTC hour (unwrapped)',ylim=(AZIMUTH_MIN_DEG-5,AZIMUTH_MAX_DEG+5));axes[0].legend(ncol=2,fontsize=7);axes[1].legend(fontsize=7);axes[2].legend(ncol=2,fontsize=7)
            for ax in axes:style(ax)
            fig.suptitle(f'{sid} — seed {data["seeds"][0]}, draw 0 (actual trajectory)');figs.save(fig,f'R01_daily_trajectory_{sid}','How does the policy move under the same realized weather?','Interval-mean power and response-boundary orientations; first selected seed/draw. Bounded mechanical azimuth, verified against signed direct travel; solar azimuth shown during geometric daylight. Identical policies shown together only when recorded trajectories are exactly equal.',f'{sid}.npz')
            fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True)
            subclock=trajectory_clock('action_tilt')[0][0]+(np.arange(CLOCK.horizon*CLOCK.substeps)+.5)*CLOCK.integration_dt_s/3600.
            for mi,method in enumerate(METHODS):
                if coincident and method=='sac':continue
                path=raw[0,0,mi]; b,g=recorded_midpoint_poses(path[:,4],path[:,5],path[:,8],path[:,9],actuator['tilt_rate_deg_s'],actuator['azimuth_rate_deg_s'])
                az=bounded_azimuth_path(path[:,5],path[:,9],initial_azimuth)
                check_close(g[:,-1],az,'Midpoint endpoint pose',atol=1e-5)
                lifted=g
                draw_path(axes[0],subclock,b.ravel(),method);draw_path(axes[1],subclock,lifted.ravel(),method)
            axes[0].set_ylabel('Physical tilt (deg)');axes[1].set(ylabel='Mechanical azimuth (deg)',xlabel='UTC hour (unwrapped)',ylim=(AZIMUTH_MIN_DEG-5,AZIMUTH_MAX_DEG+5));axes[0].legend(ncol=2,fontsize=7);axes[1].legend(ncol=2,fontsize=7)
            for ax in axes:style(ax)
            figs.save(fig,f'R11_substep_motion_{sid}','How does the tracker physically slew and hold between decisions?','Signed analytic tilt-first trajectory at common quadrature midpoints; same selected seed and draw as R01. Direct mechanical azimuth validated against signed endpoints, not a smoothed trajectory.',f'{sid}.npz')
            fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True)
            for mi,method in enumerate(METHODS):
                p=raw[:,:,mi]
                for ax,field in zip(axes,(6,7)):
                    a=p[:,:,:,field].reshape(S*M,195);line(ax,trajectory_clock('action_tilt')[0],a.mean(axis=0),method,a.std(axis=0,ddof=0))
            axes[0].set_ylabel('Normalized relative tilt command');axes[1].set(ylabel='Normalized relative azimuth command',xlabel='Decision UTC hour (unwrapped)');axes[0].legend(ncol=2,fontsize=8)
            for ax in axes:style(ax)
            fig.suptitle(f'{sid} — signed commands, mean ± empirical seed/draw SD');figs.save(fig,f'R02_daily_actions_{sid}','What are the signed control commands during the day?','Same historical day; equal seed/draw empirical mean ± population SD. Commands timestamped at decision time; normalized relative movement requests in [-1,1], scaled by persisted per-step tilt/azimuth limits. They are not absolute orientation targets.',f'{sid}.npz')
    # Compact sufficient statistics over all collected historical days.
    summary={}; rows=[]
    for (method,key),pairs in moments.items():
        mu=np.stack([p[0] for p in pairs],axis=1); sd=np.stack([p[1] for p in pairs],axis=1);s=from_day_moments(mu,sd,M);summary[(method,key)]=s; times,basis=trajectory_clock(key);rows.extend(dict(method=method,quantity=key,step=i+1,utc_hour_unwrapped=times[i],clock_basis=basis,n_days=len(days),**{k:v[i] for k,v in s.items()}) for i in range(195))
    save_csv(out,'rich_curve_statistics.csv',rows);save_csv(out,'circular_azimuth_statistics.csv',circ);eff=pd.DataFrame(effort);save_csv(out,'daily_effort_and_oracle.csv',eff)
    for names,keys,filename,question in [((METHODS+(ORACLE,)),('cumulative_gross_kwh','cumulative_net_kwh','cumulative_actuator_kwh'),'R03_cumulative_energy','Where during the day do gross gains and movement costs accumulate?'),(('mbpo_minus_sac','mbpo_minus_sun_tracking'),('power_difference_w','cumulative_net_difference_kwh'),'R04_paired_response','When does MBPO gain or lose relative to competing feasible controllers?'),(METHODS,('oracle_gross_power_gap_w',),'R05_oracle_gap','How far are feasible controllers from instantaneous gross generation capacity?')]:
        fig,axes=plt.subplots(len(keys),1,figsize=(9,3.3*len(keys)),sharex=True,squeeze=False)
        for ax,key in zip(axes[:,0],keys):
            for name in names:
                if (name,key) not in summary:continue
                z=summary[(name,key)]; tx,mu,sd=clock,z['mean'],z['sd_total']
                if key.startswith('cumulative_'):tx,mu,sd=cumulative_plot_series(tx,mu,sd)
                line(ax,tx,mu,name,sd)
            ax.set_ylabel(key.replace('_',' '));ax.legend(fontsize=8,ncol=2);style(ax)
            if 'difference' in key:ax.axhline(0,color='black',lw=.7)
        axes[-1,0].set_xlabel('UTC hour (unwrapped)');figset_title=f'{scope.capitalize()} scope: {len(days)} days — mean ± empirical mixture SD';fig.suptitle(figset_title)
        figs.save(fig,filename,question,'Mean ± empirical mixture SD across seed/day/weather; pairing and path integration precede aggregation. Cumulative curves begin at deterministic zero (plot only). No oracle net/cost.', 'rich_curve_statistics.csv')
    # Magnitudes expose cancellation in signed command averages. Executed motion
    # is shown at the resulting response timestamp, not assumed equal to request.
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=False)
    for ax,key,label in zip(axes.flat,('abs_action_tilt','abs_action_azimuth','abs_delta_tilt_deg','abs_delta_azimuth_deg'),('Magnitude of normalized relative tilt command','Magnitude of normalized relative azimuth command','Absolute executed tilt (deg)','Absolute executed azimuth (deg)')):
        tx,basis=trajectory_clock(key)
        for name in METHODS:
            z=summary[(name,key)];line(ax,tx,z['mean'],name,z['sd_total'])
        ax.set(ylabel=label,xlabel=f'{basis.capitalize()} UTC hour (unwrapped)');style(ax)
    axes[0,0].legend(ncol=2,fontsize=7);fig.suptitle(f'{scope.capitalize()} scope: {len(days)} days — mean ± empirical mixture SD')
    figs.save(fig,'R10_motion_magnitudes','How much motion is requested and actually executed at each step?','Absolute value before averaging; empirical mixture SD, not a CI. Commands at decision time, executed movements at response time.','rich_curve_statistics.csv')
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True)
    for ax,method in zip(axes.flat,METHODS):
        h=occupancy[method];h=h/h.sum();im=ax.imshow(h,origin='lower',aspect='auto',interpolation='nearest',extent=[0,360,0,90],vmin=0,vmax=max((a/a.sum()).max() for a in occupancy.values()),cmap='viridis');ax.set_title(LABELS[method]);ax.set(xlabel='Azimuth (deg)',ylabel='Tilt (deg)');save_csv(out,f'occupancy_{method}.csv',pd.DataFrame(h))
    fig.subplots_adjust(right=.87,wspace=.25,hspace=.3);cax=fig.add_axes([.89,.17,.025,.66]);fig.colorbar(im,cax=cax,label='Fraction of simulated time (midpoint quadrature)');fig._pv_layout_done=True;figs.save(fig,'R06_orientation_occupancy','Which physical orientations are used?','Time-weighted midpoint approximation of physical orientation occupancy; includes dark intervals.', 'stored rich trajectories')
    # Paired gains by actual perturbed diffuse fraction, with each day/draw matched across methods.
    p=eff.pivot(index=['seed','scenario_id','draw','diffuse_fraction'],columns='method',values='net_kwh').reset_index();p['regime']=pd.cut(p.diffuse_fraction,[-np.inf,.35,.7,np.inf],labels=['<0.35','0.35–<0.70','≥0.70'],right=False);p['gain']=p.mbpo-p.sac
    reg=p.groupby(['seed','regime'],observed=True).gain.agg(['mean','count']).reset_index();save_csv(out,'diffuse_regime_paired_gain.csv',reg)
    fig,ax=plt.subplots(figsize=(7.5,4.4));
    for seed,g in reg.groupby('seed'):ax.scatter(g.regime.cat.codes,g['mean'],marker='o',label=f'Seed {seed}')
    ax.set_xticks(range(3),['<0.35','0.35–<0.70','≥0.70'])
    ax.axhline(0,color='k',lw=.8);ax.set(xlabel='Integrated DHI / GHI regime (assumed weather draw)',ylabel='MBPO − SAC net energy (kWh/day)');ax.legend();style(ax);figs.save(fig,'R07_diffuse_regime_gain','Does paired benefit change with diffuse fraction?','Per-seed means of matched day/draw differences in predeclared diffuse-fraction bins; no inference over independent draws as historical days.','daily_effort_and_oracle.csv')
    # Daily integrated angular travel by calendar month (not cumulative orientation change).
    eff['month']=pd.to_datetime(eff.scenario_id).dt.month
    travel=eff.groupby(['seed','month','method'])[['tilt_travel_deg','azimuth_travel_deg']].mean().reset_index();save_csv(out,'monthly_travel_by_seed.csv',travel)
    fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True)
    for ax,field in zip(axes,('tilt_travel_deg','azimuth_travel_deg')):
        for method,g in travel.groupby('method'):
            t=g.groupby('month')[field].agg(['mean','std']);ax.errorbar(t.index.to_numpy()+(METHODS.index(method)-1.5)*.10,t['mean'].to_numpy(),yerr=t['std'].to_numpy() if S>1 else None,fmt='o',capsize=2,color=COLORS[method],label=LABELS[method])
        ax.set_ylabel(field.replace('_',' '));style(ax)
    axes[0].legend(ncol=2,fontsize=7);axes[1].set_xlabel('Calendar month (collected days only)');axes[1].set_xticks(sorted(travel.month.unique()));figs.save(fig,'R08_angular_travel','How much actual angular movement is used by each controller?','Mean total absolute applied angular increments per day; sample SD of seed means; azimuth uses signed commanded travel.','monthly_travel_by_seed.csv')
    matrix=np.asarray(gap_heat);order=np.argsort(days);matrix=matrix[order];ordered=[days[i] for i in order];bound=max(float(np.abs(matrix).max()),1e-10)
    fig,ax=plt.subplots(figsize=(9,5));im=ax.imshow(matrix,aspect='auto',origin='lower',interpolation='nearest',cmap='RdBu_r',vmin=-bound,vmax=bound,extent=[clock[0]-CLOCK.control_dt_h/2,clock[-1]+CLOCK.control_dt_h/2,-.5,len(days)-.5]);ticks=np.unique(np.linspace(0,len(days)-1,min(12,len(days)),dtype=int));ax.set(yticks=ticks,yticklabels=[ordered[i] for i in ticks],xlabel='UTC hour (unwrapped)',ylabel='Historical scenario');fig.colorbar(im,ax=ax,label='Paired MBPO − SAC power (W)');save_csv(out,'paired_power_day_time_heatmap.csv',pd.DataFrame(matrix,columns=[f'step_{i+1}' for i in range(195)]).assign(scenario_id=ordered));figs.save(fig,'R09_paired_power_heatmap','When and on which days does MBPO improve generation?','Mean of matched seed/draw power differences for each collected day and UTC interval. Symmetric color scale about zero.','paired_power_day_time_heatmap.csv')
    figs.finish();write_json(out/'rich_scope.json',dict(stage=stage,scope=scope,n_days=len(days),days=days,draws=M,seeds=data['seeds'],note='Representative scope is not full partition. Oracle is only instantaneous gross DC bound.'))

STANDALONE_METHODS = ("sac", "astronomical", "fixed", "horizontal")
STANDALONE_LABELS = {
    "sac": "SAC",
    "astronomical": "Astronomical",
    "fixed": "Fixed",
    "horizontal": "Horizontal",
}


def collect_standalone(cfg, seeds, stage, scope, root, out):
    """Collect rich SAC/baseline trajectories through the exact Weather-GRU evaluator."""
    from PV_experiments.standalone_sac import verify_seed, sealed_data, evaluation_dir, FILES
    from PV_experiments.core import run_path
    from SAC_workspace.src.environment.environment import SACEnvironment
    from PV_experiments.single_day import evaluate
    mc = importlib.import_module("MBPO_workspace.workflows.09_monte_carlo_evaluate")

    verified = {seed: verify_seed(cfg, seed, root) for seed in seeds}
    splits = [verified[seed][2] for seed in seeds]
    if any(split["protocol_sha256"] != splits[0]["protocol_sha256"] for split in splits[1:]):
        raise ValueError("Standalone trajectory seeds use different frozen partitions")

    data_by_seed = {}
    days_by_seed = []
    draws_by_seed = []
    source_hashes = {}
    for seed in seeds:
        daily, trace = sealed_data(cfg, seed, stage, root, verified[seed])
        data_by_seed[seed] = (daily, trace)
        days_by_seed.append(sorted(daily.scenario_id.astype(str).unique()))
        draws_by_seed.append(sorted(int(x) for x in daily.draw.unique()))
        folder = evaluation_dir(cfg, stage, seed, root)
        for filename in (*FILES, "manager_provenance.json"):
            source_hashes[f"seed{seed}/{filename}"] = sha(folder/filename)
    if any(days != days_by_seed[0] for days in days_by_seed[1:]):
        raise ValueError("Standalone trajectory seeds use different evaluation days")
    if any(draws != draws_by_seed[0] for draws in draws_by_seed[1:]):
        raise ValueError("Standalone trajectory seeds use different Monte Carlo budgets")
    reference_weather = None
    reference_baselines = {}
    for seed in seeds:
        daily, _ = data_by_seed[seed]
        weather = (daily.drop_duplicates(["scenario_id", "draw"])
                   .set_index(["scenario_id", "draw"])["weather_sha256"].sort_index())
        if reference_weather is None:
            reference_weather = weather
        elif not reference_weather.equals(weather):
            raise ValueError(f"Seed {seed}: weather fingerprints differ across rich-trajectory seeds")
        for method in ("astronomical", "fixed", "horizontal"):
            baseline = (daily[daily.method == method].set_index(["scenario_id", "draw"])
                        .sort_index()[["gross_kwh", "movement_kwh", "net_kwh",
                                       "initial_tilt_deg", "initial_azimuth_deg"]])
            if method not in reference_baselines:
                reference_baselines[method] = baseline
            else:
                reference = reference_baselines[method]
                if not reference.index.equals(baseline.index):
                    raise ValueError(f"Seed {seed}: {method} baseline coverage differs")
                for field in baseline.columns:
                    if not np.allclose(reference[field].to_numpy(float),
                                       baseline[field].to_numpy(float), rtol=0.0, atol=1e-10):
                        raise ValueError(f"Seed {seed}: deterministic {method} baseline differs in {field}")
    all_days, draws = days_by_seed[0], draws_by_seed[0]
    if not draws:
        raise ValueError("Missing sealed historical/MC rollouts")
    days = all_days if scope == "full" else representative_days(all_days)

    phys = load_physics_config(cfg, root)
    probe = SACEnvironment(phys.sac.eval_env)
    try:
        action_scales = dict(
            max_delta_tilt_deg=float(probe.unwrapped.max_delta_tilt),
            max_delta_azimuth_deg=float(probe.unwrapped.max_delta_azimuth))
        if probe.horizon != CLOCK.horizon or probe.unwrapped.randomize_initial_orientation:
            raise ValueError("Unexpected horizon or randomized evaluation pose")
    finally:
        probe.close()
    initial_pose_deg = [30.0, 180.0]
    plan = dict(
        schema=1, algorithm="standalone_sac", stage=stage, scope=scope,
        days=days, draws=len(draws), draw_ids=draws, seeds=list(seeds),
        methods=list(STANDALONE_METHODS), fields=list(FIELDS),
        weather_fields=list(WEATHER), oracle_fields=list(ORACLE_FIELDS),
        action_semantics=ACTION_SEMANTICS, action_scales=action_scales,
        initial_pose_deg=initial_pose_deg, clock_contract=CLOCK.contract(),
        sources=source_hashes, collector_sha256=sha(Path(__file__)))
    plan_path, progress_path = out/"collection_plan.json", out/"collection_progress.json"
    if plan_path.exists():
        if read_json(plan_path) != plan:
            raise ValueError("Existing standalone trajectory inputs/code changed; choose a new trajectory tag")
    else:
        if any(out.iterdir()):
            raise ValueError("Unowned standalone trajectory output directory")
        atomic_json(plan_path, plan)

    files = read_json(progress_path) if progress_path.exists() else {}
    expected_files = {f"seed{seed}/{sid}.npz" for seed in seeds for sid in days}
    if not set(files).issubset(expected_files):
        raise ValueError("Unexpected standalone trajectory progress entry")
    for name, record in files.items():
        if sha(out/name) != record["sha256"]:
            raise ValueError(f"Corrupted completed standalone trajectory: {name}")
    if {p.relative_to(out).as_posix() for p in out.rglob("*.npz")} != set(files):
        raise ValueError("Unregistered partial standalone trajectory file")
    if (out/"trajectory_manifest.json").exists():
        final = read_json(out/"trajectory_manifest.json")
        if (set(files) != expected_files or final.get("files") != {k:v["sha256"] for k,v in files.items()}
                or any(final.get(key) != value for key, value in plan.items())
                or final.get("baseline_audit_sha256") != sha(out/"baseline_audit.json")):
            raise ValueError("Completed standalone trajectory manifest mismatch")
        print("Verified completed standalone trajectory collection; no replay needed.")
        return

    for seed in seeds:
        run, meta, split = verified[seed]
        daily, trace = data_by_seed[seed]
        daily_index = daily.set_index(["scenario_id", "draw", "method"], verify_integrity=True)
        agent = mc.load_policy(
            phys, "sac", run_path(cfg, "sac", seed, root)/"latest.pt", cfg["device"],
            expected_protocol_sha256=split["protocol_sha256"],
            expected_seed=seed, expected_epoch=cfg["epochs"],
            expected_sha=meta["final_checkpoint_sha256"])
        env = SACEnvironment(phys.sac.eval_env)
        try:
            if env.horizon != CLOCK.horizon or env.unwrapped.randomize_initial_orientation:
                raise ValueError("Unexpected standalone rich-collection horizon or initial pose")
            for sid in days:
                name = f"seed{seed}/{sid}.npz"
                if name in files:
                    print(f"SKIP verified standalone trajectory seed {seed} {sid}", flush=True)
                    continue
                raw = np.empty((len(draws), len(STANDALONE_METHODS), CLOCK.horizon, len(FIELDS)))
                weather = np.empty((len(draws), CLOCK.horizon, len(WEATHER)))
                oracle = np.empty((len(draws), CLOCK.horizon, len(ORACLE_FIELDS)))
                hashes = []
                expected_grid = clock_grid(sid)
                timestamps = [t.isoformat() for t in expected_grid]
                for draw_ix, draw in enumerate(draws):
                    paired_signature, paired_weather = None, None
                    for method_ix, method in enumerate(STANDALONE_METHODS):
                        recorder = Recorder(env, method)
                        summary, trace_rows, _ = evaluate(
                            recorder, agent if method == "sac" else None,
                            sid, draw, method, trace=True)
                        arr = finite(recorder.records)
                        if arr.shape != (CLOCK.horizon, len(FIELDS)):
                            raise ValueError("Incomplete standalone rich trajectory")
                        stamp = pd.DatetimeIndex(pd.to_datetime(
                            [row["timestamp_utc"] for row in trace_rows], utc=True))
                        if not stamp.equals(expected_grid):
                            raise ValueError("Standalone rich replay UTC grid mismatch")
                        signature = (
                            summary["weather_sha256"],
                            float(summary["initial_tilt_deg"]),
                            float(summary["initial_azimuth_deg"]))
                        expected_hash = str(daily_index.loc[(sid, draw, method)]["weather_sha256"])
                        if signature[0] != expected_hash:
                            raise ValueError("Rich replay weather fingerprint differs from sealed MC")
                        check_close(signature[1:3], initial_pose_deg, "Standalone initial pose")
                        weather_rows = finite([[info[k] for k in WEATHER] for info in recorder.info])
                        if method_ix == 0:
                            paired_signature, paired_weather = signature, weather_rows
                            weather[draw_ix] = weather_rows
                            oracle[draw_ix] = oracle_from_weather(env.unwrapped, recorder.info)
                            hashes.append(expected_hash)
                        elif signature != paired_signature or not np.array_equal(weather_rows, paired_weather):
                            raise ValueError("Standalone controllers do not share identical weather/clock/pose")
                        energy = arr[:, 1:4].sum(axis=0)
                        expected_energy = daily_index.loc[(sid, draw, method)][
                            ["gross_kwh", "movement_kwh", "net_kwh"]].to_numpy(float)
                        check_close(energy, expected_energy, "Rich replay versus sealed daily MC", atol=1e-7)
                        raw[draw_ix, method_ix] = arr
                        if draw == 0:
                            saved = trace[(trace.scenario_id.astype(str) == sid) &
                                          (trace.draw.astype(int) == 0) &
                                          (trace.method == method)].sort_values("step")
                            if len(saved) != CLOCK.horizon:
                                raise ValueError("Sealed draw-zero trajectory trace is incomplete")
                            for raw_col, saved_col in (
                                (0, "interval_mean_power_w"), (1, "gross_kwh"),
                                (2, "movement_kwh"), (3, "net_kwh"),
                                (4, "tilt_deg"), (5, "azimuth_deg"),
                                (6, "action_tilt"), (7, "action_azimuth"),
                                (8, "delta_tilt_deg"), (9, "delta_azimuth_deg")):
                                check_close(arr[:, raw_col], saved[saved_col].to_numpy(float),
                                            f"Draw-zero sealed trace {method}/{saved_col}", atol=1e-8)
                if (oracle[:, None, :, 0] + np.maximum(
                        1e-5, 1e-7*np.abs(raw[:, :, :, 0])) < raw[:, :, :, 0]).any():
                    raise ValueError("Instantaneous gross oracle below feasible DC generation")
                target = out/name
                target.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp = tempfile.mkstemp(prefix=".trajectory-", dir=target.parent)
                try:
                    with os.fdopen(fd, "wb") as stream:
                        np.savez_compressed(
                            stream, raw=raw, weather=weather, oracle=oracle,
                            profile_sha256=np.asarray(hashes, dtype="U64"),
                            timestamps=np.asarray(timestamps, dtype="U40"))
                        stream.flush()
                        os.fsync(stream.fileno())
                    if target.exists():
                        raise FileExistsError(target)
                    os.replace(tmp, target)
                finally:
                    if os.path.exists(tmp):
                        os.unlink(tmp)
                u = env.unwrapped
                audit = dict(
                    max_actuator_seconds=float((
                        np.abs(raw[:, :, :, 8])/u.slew_rate_tilt_deg_s +
                        np.abs(raw[:, :, :, 9])/u.slew_rate_azimuth_deg_s).max()),
                    max_fixed_movement_kwh=float(raw[:, STANDALONE_METHODS.index("fixed"), :, 2].max()),
                    checked_feasible_steps=int(len(draws)*len(STANDALONE_METHODS)*CLOCK.horizon),
                    action_scales=action_scales,
                    actuator_parameters=dict(
                        power_w=float(u.actuator_power_w),
                        tilt_rate_deg_s=float(u.slew_rate_tilt_deg_s),
                        azimuth_rate_deg_s=float(u.slew_rate_azimuth_deg_s),
                        cost_gain=float(u.movement_penalty)))
                files[name] = dict(sha256=sha(target), audit=audit)
                atomic_json(progress_path, files)
                print(f"Collected standalone {stage} seed {seed} {sid} ({len(draws)} paired draws)", flush=True)
        finally:
            env.close()

    if set(files) != expected_files:
        raise ValueError("Incomplete standalone rich trajectory collection")
    audits = [record["audit"] for record in files.values()]
    if any(record["action_scales"] != action_scales for record in audits):
        raise ValueError("Action scales changed across standalone trajectory collection")
    atomic_json(out/"baseline_audit.json", dict(
        algorithm="standalone_sac", stage=stage, scope=scope, days=days,
        seeds=list(seeds), draws=len(draws), methods=list(STANDALONE_METHODS),
        initial_pose_deg=initial_pose_deg, action_semantics=ACTION_SEMANTICS,
        action_scales=action_scales, actuator_parameters=audits[0]["actuator_parameters"],
        max_actuator_seconds=max(x["max_actuator_seconds"] for x in audits),
        checked_feasible_steps=sum(x["checked_feasible_steps"] for x in audits),
        oracle="Instantaneous isotropic-POA/PVWatts gross upper reference; no movement or net-energy claim.",
        note="All SAC actions are normalized relative movement commands, not absolute orientation targets."))
    atomic_json(out/"trajectory_manifest.json", dict(
        **plan, files={k:v["sha256"] for k,v in files.items()},
        baseline_audit_sha256=sha(out/"baseline_audit.json"),
        note="Weather-GRU-aware deterministic policy replay on the original physical simulator."))


def load_standalone_rich_day(directory, manifest, seed, sid):
    name = f"seed{seed}/{sid}.npz"
    path = Path(directory)/name
    if sha(path) != manifest["files"][name]:
        raise ValueError("Standalone rich trajectory content changed")
    with np.load(path, allow_pickle=False) as archive:
        raw = finite(archive["raw"])
        weather = finite(archive["weather"])
        oracle = finite(archive["oracle"])
        hashes = list(archive["profile_sha256"])
        timestamps = list(archive["timestamps"])
    m = int(manifest["draws"])
    if (raw.shape != (m, len(STANDALONE_METHODS), CLOCK.horizon, len(FIELDS)) or
            weather.shape != (m, CLOCK.horizon, len(WEATHER)) or
            oracle.shape != (m, CLOCK.horizon, len(ORACLE_FIELDS))):
        raise ValueError("Standalone rich trajectory shape mismatch")
    if len(hashes) != m or len(timestamps) != CLOCK.horizon:
        raise ValueError("Standalone rich trajectory provenance shape mismatch")
    if timestamps != [t.isoformat() for t in clock_grid(sid)]:
        raise ValueError("Standalone rich trajectory response UTC grid mismatch")
    check_close(raw[:, :, :, 1] - raw[:, :, :, 2], raw[:, :, :, 3],
                "Standalone rich net-energy identity")
    check_close(raw[:, :, :, 0]*CLOCK.kwh_per_w, raw[:, :, :, 1],
                "Standalone rich power integration")
    initial = manifest["initial_pose_deg"]
    scales = manifest["action_scales"]
    start_b = np.concatenate([np.full_like(raw[:, :, :1, 4], float(initial[0])),
                              raw[:, :, :-1, 4]], axis=2)
    start_g = np.concatenate([np.full_like(raw[:, :, :1, 5], float(initial[1])),
                              raw[:, :, :-1, 5]], axis=2)
    target_b, target_g, dt, da = target_orientation_from_action(
        start_b, start_g, raw[:, :, :, 6:8],
        max_delta_tilt_deg=float(scales["max_delta_tilt_deg"]),
        max_delta_azimuth_deg=float(scales["max_delta_azimuth_deg"]))
    check_close(raw[:, :, :, 4], target_b, "Standalone stored relative tilt target", atol=1e-7)
    check_close(raw[:, :, :, 5], target_g, "Standalone stored relative azimuth target", atol=1e-7)
    check_close(raw[:, :, :, 8], dt, "Standalone stored tilt displacement", atol=1e-7)
    check_close(raw[:, :, :, 9], da, "Standalone stored azimuth displacement", atol=1e-7)
    if ((np.abs(raw[:, :, :, 6:8]) > 1.0).any() or
            (raw[:, :, :, 4] < 0).any() or (raw[:, :, :, 4] > 90).any() or
            (raw[:, :, :, 5] < AZIMUTH_MIN_DEG).any() or
            (raw[:, :, :, 5] > AZIMUTH_MAX_DEG).any() or
            (raw[:, :, :, 0] < -1e-10).any() or (raw[:, :, :, 1] < -1e-10).any() or
            (raw[:, :, :, 2] < -1e-10).any()):
        raise ValueError("Standalone trajectory outside bounded relative-action/energy contract")
    if ((weather[:, :, :3] < -1e-10).any() or (weather[:, :, 4] < -1e-10).any() or
            (weather[:, :, 5] < -1e-10).any() or (weather[:, :, 5] > 1.0+1e-8).any()):
        raise ValueError("Standalone trajectory contains invalid irradiance/wind/albedo")
    if (oracle[:, :, 0] + np.maximum(1e-5, 1e-7*np.abs(raw[:, :, :, 0])).max(axis=1)
            < raw[:, :, :, 0].max(axis=1)).any():
        raise ValueError("Stored instantaneous gross oracle is below feasible DC generation")
    return raw, weather, oracle


def _curve_moments(paths):
    """One day, axes seed × matched rollout × step."""
    return (paths.mean(axis=1),
            paths.std(axis=1, ddof=1) if paths.shape[1] > 1 else None)


def _standalone_curve_stats(day_pairs, draws):
    mu = np.stack([pair[0] for pair in day_pairs], axis=1)
    if draws == 1:
        # Fixed historical panel. No conditional weather variance estimate.
        seed_means = mu.mean(axis=1)
        return dict(mean=seed_means.mean(axis=0), sd_total=mu.std(axis=(0, 1)),
                    sd_seed_means=seed_means.std(axis=0, ddof=1) if len(mu) > 1
                    else np.full_like(mu[0, 0], np.nan),
                    var_seed=seed_means.var(axis=0),
                    var_day_given_seed=mu.var(axis=1).mean(axis=0),
                    var_draw_given_seed_day=np.full_like(mu[0, 0], np.nan))
    return from_day_moments(mu, np.stack([pair[1] for pair in day_pairs], axis=1), draws)


def _paired_net_curve(raw, baseline):
    # Subtract at matched seed, day, draw and step before any averaging.
    net = raw[..., FIELDS.index("net_kwh")]
    delta = net[:, :, STANDALONE_METHODS.index("sac")] - net[:, :, STANDALONE_METHODS.index(baseline)]
    return _curve_moments(np.cumsum(delta, axis=-1))


def render_standalone_rich(directory, seeds, stage, scope, out, *, expected_sources=None):
    directory = Path(directory)
    manifest = read_json(directory/"trajectory_manifest.json")
    plan = read_json(directory/"collection_plan.json")
    progress = read_json(directory/"collection_progress.json")
    if any(manifest.get(key) != value for key, value in plan.items()):
        raise ValueError("Standalone rich manifest differs from its frozen collection plan")
    if manifest.get("collector_sha256") != sha(Path(__file__)):
        raise ValueError("Standalone rich collector code changed; recollect trajectories")
    if expected_sources is not None and manifest.get("sources") != expected_sources:
        raise ValueError("Standalone rich collection no longer matches the sealed MC inputs")
    if manifest.get("files") != {key: value.get("sha256") for key, value in progress.items()}:
        raise ValueError("Standalone rich manifest differs from its committed collection progress")
    audit_path = directory/"baseline_audit.json"
    if not audit_path.is_file() or manifest.get("baseline_audit_sha256") != sha(audit_path):
        raise ValueError("Standalone rich baseline audit is missing or changed")
    baseline_audit = read_json(audit_path)
    for key in ("algorithm", "stage", "scope", "days", "seeds", "draws", "methods",
                "initial_pose_deg", "action_semantics", "action_scales"):
        expected_value = manifest.get(key)
        if baseline_audit.get(key) != expected_value:
            raise ValueError(f"Standalone rich baseline audit mismatch: {key}")
    days = list(manifest["days"])
    if (manifest.get("schema") != 1 or manifest.get("algorithm") != "standalone_sac" or
            manifest.get("stage") != stage or manifest.get("scope") != scope or
            manifest.get("seeds") != list(seeds) or
            manifest.get("methods") != list(STANDALONE_METHODS) or
            manifest.get("action_semantics") != ACTION_SEMANTICS):
        raise ValueError("Standalone rich collection is stale or incompatible")
    expected = {f"seed{seed}/{sid}.npz" for seed in seeds for sid in days}
    if set(manifest.get("files", {})) != expected:
        raise ValueError("Standalone rich collection coverage mismatch")

    out = Path(out)
    figs = Figures(out)
    moments, effort = {}, []
    selected = set(representative_days(days))
    response_clock = trajectory_clock("power_w")[0]
    action_clock = trajectory_clock("action_tilt")[0]
    action_scales = manifest["action_scales"]

    for sid in days:
        raw_by_seed, weather_ref, oracle_ref = [], None, None
        for seed in seeds:
            raw, weather, oracle = load_standalone_rich_day(directory, manifest, seed, sid)
            if weather_ref is None:
                weather_ref, oracle_ref = weather, oracle
            else:
                check_close(weather, weather_ref, "Weather across standalone training seeds")
                check_close(oracle, oracle_ref, "Oracle across standalone training seeds")
                check_close(raw[:, 1:], raw_by_seed[0][:, 1:],
                            "Deterministic physical baselines across training seeds", atol=1e-7)
            raw_by_seed.append(raw)
        raw_all = np.stack(raw_by_seed)  # seed × draw × method × step × field
        for method_ix, method in enumerate(STANDALONE_METHODS):
            p = raw_all[:, :, method_ix]
            values = {
                "power_w": p[:, :, :, 0],
                "cumulative_gross_kwh": np.cumsum(p[:, :, :, 1], axis=2),
                "cumulative_net_kwh": np.cumsum(p[:, :, :, 3], axis=2),
                "tilt_deg": p[:, :, :, 4],
                "azimuth_deg": p[:, :, :, 5],
                "action_tilt": p[:, :, :, 6],
                "action_azimuth": p[:, :, :, 7],
                "abs_action_tilt": np.abs(p[:, :, :, 6]),
                "abs_action_azimuth": np.abs(p[:, :, :, 7]),
            }
            for key, values_by_draw in values.items():
                moments.setdefault((method, key), []).append(_curve_moments(values_by_draw))
            if method != "sac":
                moments.setdefault(("sac_minus_" + method, "cumulative_net_kwh"), []).append(
                    _paired_net_curve(raw_all, method))
            for seed_ix, seed in enumerate(seeds):
                for draw_ix in range(raw_all.shape[1]):
                    path = raw_all[seed_ix, draw_ix, method_ix]
                    effort.append(dict(
                        seed=int(seed), scenario_id=sid, draw=draw_ix, method=method,
                        gross_kwh=float(path[:, 1].sum()),
                        movement_kwh=float(path[:, 2].sum()),
                        net_kwh=float(path[:, 3].sum()),
                        tilt_travel_deg=float(np.abs(path[:, 8]).sum()),
                        azimuth_travel_deg=float(np.abs(path[:, 9]).sum()),
                        diffuse_fraction=float(weather_ref[draw_ix, :, 2].sum() /
                            weather_ref[draw_ix, :, 1].sum())
                            if weather_ref[draw_ix, :, 1].sum() > 0 else np.nan))

        if sid in selected:
            path = raw_all[0, 0]
            fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
            for method_ix, method in enumerate(STANDALONE_METHODS):
                axes[0].plot(response_clock, path[method_ix, :, 0],
                             label=STANDALONE_LABELS[method])
                axes[1].plot(response_clock, path[method_ix, :, 4],
                             label=STANDALONE_LABELS[method])
                axes[2].plot(response_clock, path[method_ix, :, 5],
                             label=STANDALONE_LABELS[method])
            axes[0].set_ylabel("Interval-mean DC power (W)")
            axes[1].set_ylabel("Panel tilt (deg)")
            axes[2].set(ylabel="Mechanical azimuth (deg)",
                        xlabel="Response UTC hour (unwrapped)",
                        ylim=(AZIMUTH_MIN_DEG-5, AZIMUTH_MAX_DEG+5))
            for ax in axes:
                style(ax)
                ax.legend(ncol=2, fontsize=8)
            figs.save(fig, f"R01_daily_trajectory_{sid}",
                "How do SAC and physical baselines behave under the same weather realization?",
                "Seed-first, draw-zero physical trajectory; policy actions are applied to the original simulator.",
                f"seed{seeds[0]}/{sid}.npz")

            fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
            for method_ix, method in enumerate(STANDALONE_METHODS):
                axes[0].plot(action_clock, path[method_ix, :, 6],
                             label=STANDALONE_LABELS[method])
                axes[1].plot(action_clock, path[method_ix, :, 7],
                             label=STANDALONE_LABELS[method])
            axes[0].set_ylabel("Normalized relative tilt command")
            axes[1].set(ylabel="Normalized relative azimuth command",
                        xlabel="Decision UTC hour (unwrapped)")
            axes[0].set_ylim(-1.05, 1.05)
            axes[1].set_ylim(-1.05, 1.05)
            for ax in axes:
                style(ax)
                ax.legend(ncol=2, fontsize=8)
            figs.save(fig, f"R02_relative_actions_{sid}",
                "What normalized relative movement commands are requested?",
                f"Signed relative actions in [-1,1]; physical scales are {action_scales}. Commands are not absolute tilt/azimuth targets.",
                f"seed{seeds[0]}/{sid}.npz")

    statistic_rows = []
    for (method, key), day_pairs in moments.items():
        stats = _standalone_curve_stats(day_pairs, int(manifest["draws"]))
        baseline = method in STANDALONE_METHODS and method != "sac"
        if baseline:
            stats["sd_seed_means"] = np.full_like(stats["mean"], np.nan)
        times, basis = trajectory_clock(key)
        for step in range(CLOCK.horizon):
            statistic_rows.append(dict(
                method=method, quantity=key, step=step+1,
                utc_hour_unwrapped=float(times[step]), clock_basis=basis,
                n_days=len(days), n_seeds=0 if baseline else len(seeds),
                **{name: float(value[step]) for name, value in stats.items()}))
    save_csv(out, "rich_curve_statistics.csv", statistic_rows)
    save_csv(out, "daily_effort.csv", pd.DataFrame(effort))

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for method in STANDALONE_METHODS:
        power = next(row for row in statistic_rows
                     if row["method"] == method and row["quantity"] == "power_w")
        block = [row for row in statistic_rows
                 if row["method"] == method and row["quantity"] == "power_w"]
        x = np.asarray([row["utc_hour_unwrapped"] for row in block])
        y = np.asarray([row["mean"] for row in block])
        sd = np.asarray([row["sd_total"] for row in block])
        axes[0].plot(x, y, label=STANDALONE_LABELS[method])
        axes[0].fill_between(x, y-sd, y+sd, alpha=.12)
        block = [row for row in statistic_rows
                 if row["method"] == method and row["quantity"] == "cumulative_net_kwh"]
        x = np.asarray([row["utc_hour_unwrapped"] for row in block])
        y = np.asarray([row["mean"] for row in block])
        sd = np.asarray([row["sd_total"] for row in block])
        axes[1].plot(np.r_[x[0]-CLOCK.control_dt_h, x], np.r_[0., y],
                     label=STANDALONE_LABELS[method])
        axes[1].fill_between(np.r_[x[0]-CLOCK.control_dt_h, x],
                             np.r_[0., y-sd], np.r_[0., y+sd], alpha=.12)
    axes[0].set_ylabel("Mean interval power (W)")
    axes[1].set(xlabel="UTC hour (unwrapped)", ylabel="Cumulative net energy (kWh)")
    for ax in axes:
        style(ax)
        ax.legend(ncol=2, fontsize=8)
    figs.save(fig, "R03_power_and_cumulative_net",
        "How do power and net energy accumulate over the evaluated day?",
        ("Mean ± empirical seed/day mixture SD; no added weather perturbations. " if int(manifest["draws"])==1 else "Mean ± empirical seed/day/weather mixture SD. ") + "Cumulative energy is integrated before aggregation.",
        "rich_curve_statistics.csv")

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for method in STANDALONE_METHODS:
        for ax, key, label in (
            (axes[0], "action_tilt", "Normalized relative tilt command"),
            (axes[1], "action_azimuth", "Normalized relative azimuth command")):
            block = [row for row in statistic_rows
                     if row["method"] == method and row["quantity"] == key]
            x = np.asarray([row["utc_hour_unwrapped"] for row in block])
            y = np.asarray([row["mean"] for row in block])
            sd = np.asarray([row["sd_total"] for row in block])
            ax.plot(x, y, label=STANDALONE_LABELS[method])
            ax.fill_between(x, y-sd, y+sd, alpha=.12)
            ax.set_ylabel(label)
    axes[1].set_xlabel("Decision UTC hour (unwrapped)")
    for ax in axes:
        ax.set_ylim(-1.05, 1.05)
        style(ax)
        ax.legend(ncol=2, fontsize=8)
    figs.save(fig, "R04_relative_action_statistics",
        "How variable are the signed relative movement commands?",
        "Mean ± empirical mixture SD of normalized relative actions; command coordinates are not absolute orientations.",
        "rich_curve_statistics.csv")
    figs.finish()
    write_json(out/"rich_scope.json", dict(
        algorithm="standalone_sac", stage=stage, scope=scope, days=days,
        seeds=list(seeds), draws=int(manifest["draws"]),
        action_semantics=ACTION_SEMANTICS, action_scales=action_scales,
        note="Relative commands are validated with target_orientation_from_action. "
             "sac_minus_* rows are paired cumulative net gains. sd_total is empirical "
             "mixture SD. sd_seed_means is sample SD across policy means. "
             "Conditional weather variance is unavailable for historical trajectories."))
