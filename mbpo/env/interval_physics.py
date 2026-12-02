"""Shared, deterministic within-control-interval physics for canonical NSRDB.
Native boundary observations are untouched. No new stochastic weather or RL steps.
"""
from dataclasses import dataclass
import numpy as np
from .simulation_clock import CLOCK, JOULES_PER_KWH
from mbpo.geometry10 import AZIMUTH_MIN_DEG, AZIMUTH_MAX_DEG, AZIMUTH_SPAN_DEG, validate_daylight_azimuth

NODE_FIELDS = ('solar_zenith_deg','solar_azimuth_deg','dni','ghi','dhi','temperature','wind_speed','surface_albedo')


def pose_at_time(initial_tilt, initial_azimuth, delta_tilt, delta_azimuth, elapsed_s,
                 tilt_rate, azimuth_rate, control_dt_s=300):
    """Direct mechanical travel inside the bounded sector; never wrap or take a circular shortcut."""
    vals = np.asarray([initial_tilt, initial_azimuth, delta_tilt, delta_azimuth, tilt_rate, azimuth_rate, control_dt_s], float)
    u = np.asarray(elapsed_s, float)
    if not np.isfinite(vals).all() or not np.isfinite(u).all() or min(tilt_rate,azimuth_rate,control_dt_s)<=0:
        raise ValueError('Invalid actuator input')
    if not (0 <= initial_tilt <= 90 and -1e-10 <= initial_tilt+delta_tilt <= 90+1e-10 and AZIMUTH_MIN_DEG <= initial_azimuth <= AZIMUTH_MAX_DEG and AZIMUTH_MIN_DEG-1e-10 <= initial_azimuth+delta_azimuth <= AZIMUTH_MAX_DEG+1e-10 and abs(delta_azimuth)<=AZIMUTH_SPAN_DEG+1e-10):
        raise ValueError('Invalid commanded pose or signed travel')
    if (u<0).any() or (u>control_dt_s).any(): raise ValueError('Actuator time outside interval')
    t_tilt=abs(delta_tilt)/tilt_rate; t_az=abs(delta_azimuth)/azimuth_rate
    if t_tilt+t_az > control_dt_s+1e-8: raise ValueError('Command cannot finish before next decision')
    beta=initial_tilt+np.sign(delta_tilt)*np.minimum(tilt_rate*u,abs(delta_tilt))
    az=initial_azimuth+np.sign(delta_azimuth)*np.minimum(azimuth_rate*np.maximum(u-t_tilt,0),abs(delta_azimuth))
    return np.clip(beta,0.,90.),np.clip(az,AZIMUTH_MIN_DEG,AZIMUTH_MAX_DEG)


def integrate_power(power_w, dt_s):
    p=np.asarray(power_w,dtype=float); dt=np.asarray(dt_s,dtype=float)
    if p.size==0 or not np.isfinite(p).all() or not np.isfinite(dt).all() or (p<0).any() or (dt<=0).any():
        raise ValueError('Invalid power integration inputs')
    return float(np.sum(p*dt,dtype=np.float64)/JOULES_PER_KWH)


def reconstruct_weather(boundary, boundary_zenith, internal_zenith, fractions):
    """Point-sample assumption. Keep GHI closure residual, interpolate, enforce admissibility.
    Only internal nodes are reconstructed; measured boundaries are not overwritten.
    Columns: DNI,GHI,DHI,air temperature,wind,albedo.
    """
    b=np.asarray(boundary,float); z=np.asarray(boundary_zenith,float); zz=np.asarray(internal_zenith,float); f=np.asarray(fractions,float)
    if b.ndim!=2 or b.shape[1]!=6 or z.shape!=(len(b),) or zz.shape!=(len(b)-1,len(f)) or not all(np.isfinite(v).all() for v in (b,z,zz,f)):
        raise ValueError('Invalid weather grid')
    if (b[:,[0,1,2,4,5]]<0).any() or (b[:,5]>1).any() or (f<=0).any() or (f>=1).any(): raise ValueError('Invalid weather support')
    w=b[:-1,None,:]*(1-f[None,:,None])+b[1:,None,:]*f[None,:,None]
    residual=b[:,1]-b[:,2]-b[:,0]*np.maximum(np.cos(np.deg2rad(z)),0.)
    res=residual[:-1,None]*(1-f[None,:])+residual[1:,None]*f[None,:]
    w[:,:,0]=np.where(zz>=90,0.,w[:,:,0])
    w[:,:,1]=np.maximum(w[:,:,2],w[:,:,2]+w[:,:,0]*np.maximum(np.cos(np.deg2rad(zz)),0.)+res)
    return w


@dataclass(frozen=True)
class IntervalResult:
    mean_power_w: float
    gross_energy_kwh: float
    movement_seconds: float
    nodes: np.ndarray


def prepare_grid(env, clock=CLOCK):
    import pandas as pd
    from .stage_a_pv_tracking import ALBEDO_COLUMNS
    times=env.times; frame=env.weather_profile
    if len(times)!=clock.periods or not frame.index.equals(times) or not np.isclose(env.interval_hours,clock.control_dt_h,rtol=0,atol=1e-12):
        raise ValueError('NSRDB multirate grid does not match native control grid')
    if any((b-a).total_seconds()!=clock.control_dt_s for a,b in zip(times[:-1],times[1:])) or times[0].strftime('%H:%M')!=clock.episode_start_utc or times[0].utcoffset().total_seconds()!=0:
        raise ValueError('Unexpected physical clock')
    cols=[c for c in ALBEDO_COLUMNS if c in frame]
    if not cols: raise ValueError('Recorded NSRDB albedo required')
    rho=np.asarray(frame[cols[0]],float)
    if any(not np.allclose(frame[c],rho,rtol=0,atol=1e-8) for c in cols[1:]): raise ValueError('Conflicting albedo columns')
    b=np.column_stack([np.asarray(frame[k],float) for k in ('dni','ghi','dhi','temperature','wind_speed')]+[rho])
    u=(np.arange(clock.substeps,dtype=float)+.5)*clock.integration_dt_s
    # Common fixed quadrature, independent of actions. Cache per realized day.
    absolute=np.arange(clock.horizon)[:,None]*clock.control_dt_s+u[None,:]
    nodes_time=times[0]+pd.to_timedelta(absolute.ravel(),unit='s')
    solar=env.location.get_solarposition(pd.DatetimeIndex(nodes_time))
    sb=env.location.get_solarposition(times)
    z=np.asarray(solar['zenith'],float).reshape(clock.horizon,clock.substeps)
    az=np.asarray(solar['azimuth'],float).reshape(z.shape)
    validate_daylight_azimuth(sb['zenith'], sb['azimuth'])
    validate_daylight_azimuth(z, az)
    w=reconstruct_weather(b,np.asarray(sb['zenith'],float),z,u/clock.control_dt_s)
    nodes=np.concatenate((z[...,None],az[...,None],w),axis=-1)
    nodes.setflags(write=False)
    return nodes


def evaluate_nodes(env,nodes,tilt,azimuth):
    from .pv_power_backend import compute_pv_power_batch
    n=np.asarray(nodes,float)
    if n.ndim!=2 or n.shape[1]!=len(NODE_FIELDS): raise ValueError('Invalid integration nodes')
    z,az,dn,gh,dh,air,wind,rho=n.T
    return compute_pv_power_batch(tilt,azimuth,z,az,dn,gh,dh,area=env.area,efficiency=env.efficiency,
        power_model=env.power_model,temp_air_c=air,wind_speed_ms=wind,
        wind_reference_height_m=env.wind_reference_height_m,gamma_pdc=env.gamma_pdc,
        sapm_mount=env.sapm_mount,wind_powerlaw_exponent=env.wind_powerlaw_exponent,surface_albedo=rho)


def integrate_control_interval(env, initial_tilt, initial_azimuth, delta_tilt, delta_azimuth, clock=CLOCK):
    if not 0<=env.step_index<clock.horizon: raise ValueError('Reset required after terminal transition')
    if env._interval_grid is None or env._interval_grid.shape[1]!=clock.substeps: env._interval_grid=prepare_grid(env,clock)
    nodes=env._interval_grid[env.step_index]
    u=(np.arange(clock.substeps,dtype=float)+.5)*clock.integration_dt_s
    beta,az=pose_at_time(initial_tilt,initial_azimuth,delta_tilt,delta_azimuth,u,
        env.slew_rate_tilt_deg_s,env.slew_rate_azimuth_deg_s,clock.control_dt_s)
    p,_,_=evaluate_nodes(env,nodes,beta,az)
    gross=integrate_power(p,clock.integration_dt_s)
    from mbpo.geometry10 import POWER_NORM
    if not 0<=gross/clock.kwh_per_w<=POWER_NORM: raise ValueError('Interval mean power outside normalized model support')
    return IntervalResult(gross/clock.kwh_per_w,gross,
        abs(delta_tilt)/env.slew_rate_tilt_deg_s+abs(delta_azimuth)/env.slew_rate_azimuth_deg_s,nodes)


def reference_interval(env, info, *, oracle=True):
    """Same fixed quadrature nodes and weather as feasible controllers; no future policy access."""
    from .baseline_contract import isotropic_max_poa_tilt
    n=np.asarray(info['integration_weather_nodes'],float)
    if n.shape!=(CLOCK.substeps,len(NODE_FIELDS)) or info['integration_dt_s']!=CLOCK.integration_dt_s:
        raise ValueError('Reference and simulator quadrature differ')
    z,az,dn,gh,dh,air,wind,rho=n.T
    beta=np.asarray([isotropic_max_poa_tilt(*row) for row in zip(z,dn,gh,dh,rho)]) if oracle else np.clip(z,0,90)
    p,poa,cell=evaluate_nodes(env,n,beta,az)
    if oracle and env.power_model=='pvwatts_sapm':
        # SAPM temperature is affine in POA for fixed air/wind. Certify the
        # minimum derivative of the PVWatts quadratic on [0, max POA].
        if (cell<air-1e-8).any() or (1+env.gamma_pdc*(air-25)+2*env.gamma_pdc*(cell-air)<-1e-9).any():
            raise ValueError('DC oracle monotonicity failed at an integration node')
    return integrate_power(p,CLOCK.integration_dt_s)/CLOCK.kwh_per_w


def recorded_midpoint_poses(final_tilt, final_azimuth, delta_tilt, delta_azimuth, tilt_rate, azimuth_rate, clock=CLOCK):
    """Reconstruct all physical midpoint poses from boundary telemetry. Last axis is numerical time."""
    b,az,db,da=np.broadcast_arrays(*[np.asarray(v,float) for v in (final_tilt,final_azimuth,delta_tilt,delta_azimuth)])
    if not all(np.isfinite(v).all() for v in (b,az,db,da)) or min(tilt_rate,azimuth_rate)<=0:
        raise ValueError('Invalid recorded motion')
    if (np.abs(db)/tilt_rate+np.abs(da)/azimuth_rate>clock.control_dt_s+1e-8).any():
        raise ValueError('Recorded motion exceeds clock')
    u=(np.arange(clock.substeps)+.5)*clock.integration_dt_s
    b0=b-db; az0=az-da
    if ((b < -1e-8).any() or (b > 90+1e-8).any() or (b0 < -1e-8).any()
            or (b0 > 90+1e-8).any() or (az < AZIMUTH_MIN_DEG-1e-8).any()
            or (az > AZIMUTH_MAX_DEG+1e-8).any() or (az0 < AZIMUTH_MIN_DEG-1e-8).any()
            or (az0 > AZIMUTH_MAX_DEG+1e-8).any() or (np.abs(da)>AZIMUTH_SPAN_DEG+1e-8).any()):
        raise ValueError('Recorded motion outside bounded mechanical domain')
    x=b0[...,None]+np.sign(db[...,None])*np.minimum(tilt_rate*u,np.abs(db[...,None]))
    y=az0[...,None]+np.sign(da[...,None])*np.minimum(azimuth_rate*np.maximum(u-np.abs(db[...,None])/tilt_rate,0.),np.abs(da[...,None]))
    return np.clip(x,0.,90.),np.clip(y,AZIMUTH_MIN_DEG,AZIMUTH_MAX_DEG)
