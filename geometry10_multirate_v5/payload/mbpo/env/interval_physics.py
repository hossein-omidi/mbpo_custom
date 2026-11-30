"""Vectorized interval quadrature. No policy, replay, optimizer or RNG dependencies.

The native 5-minute rows are unchanged. Linear interpolation is a stated
reconstruction assumption, not measured sub-minute weather. A fixed common
midpoint grid is used for every controller and the gross-only reference.
"""
from dataclasses import dataclass
import numpy as np
from .simulation_clock import Clock, JOULES_PER_KWH

NODE_FIELDS = ('solar_zenith_deg','solar_azimuth_deg','dni_wm2','ghi_wm2',
               'dhi_wm2','ambient_temperature_c','wind_speed_m_s','surface_albedo')


def midpoint_seconds(clock):
    return (np.arange(clock.substeps, dtype=float)+0.5)*clock.step_seconds


def pose_at(initial_tilt, initial_azimuth, delta_tilt, delta_azimuth,
            tilt_rate, azimuth_rate, seconds):
    """Analytic sequential motion; broadcast leading dimensions, final axis time."""
    b,g,db,dg = [np.asarray(v,dtype=float)[...,None] for v in
                 (initial_tilt,initial_azimuth,delta_tilt,delta_azimuth)]
    t=np.asarray(seconds,dtype=float)
    if not all(np.isfinite(v).all() for v in (b,g,db,dg,t)) or min(tilt_rate,azimuth_rate)<=0:
        raise ValueError('Invalid motion inputs')
    if (t<0).any(): raise ValueError('Negative elapsed time')
    tb=np.abs(db)/tilt_rate
    tilt=b+np.sign(db)*np.minimum(tilt_rate*t,np.abs(db))
    az=(g+np.sign(dg)*np.minimum(azimuth_rate*np.maximum(t-tb,0),np.abs(dg)))%360
    return tilt,np.where(az==360,0.,az)


def energy_kwh(mean_power_w, control_seconds):
    return np.asarray(mean_power_w,dtype=float)*float(control_seconds)/JOULES_PER_KWH


def motor_energy_kwh(delta_tilt,delta_azimuth,tilt_rate,azimuth_rate,power_w,gain=1.):
    if not all(np.isfinite(v) for v in (tilt_rate,azimuth_rate,power_w,gain)) or min(tilt_rate,azimuth_rate,power_w)<=0 or gain<0:
        raise ValueError('Invalid actuator constants')
    return (np.abs(delta_tilt)/tilt_rate+np.abs(delta_azimuth)/azimuth_rate)*power_w*gain/JOULES_PER_KWH


def linear_midpoints(boundaries, clock):
    x=np.asarray(boundaries,dtype=float)
    if x.ndim!=2 or len(x)<2 or not np.isfinite(x).all():
        raise ValueError('Invalid boundary weather matrix')
    f=midpoint_seconds(clock)/clock.control_seconds
    return x[:-1,None,:]*(1-f[None,:,None])+x[1:,None,:]*f[None,:,None]


@dataclass(frozen=True)
class IntervalGrid:
    clock: Clock
    nodes: np.ndarray  # interval × quadrature node × NODE_FIELDS


def build_grid(env, clock=None):
    """Prepare realized exogenous trajectory once per reset; no extra RNG draws."""
    import pandas as pd
    clock=clock or Clock(control_seconds=float(env.interval_hours)*3600.)
    if not np.isclose(clock.control_seconds,env.interval_hours*3600.,rtol=0,atol=1e-9):
        raise ValueError('Physics/control interval mismatch')
    times=pd.DatetimeIndex(env.times)
    ns=times.to_numpy(dtype='datetime64[ns]').astype(np.int64)
    if len(times)<2 or not np.all(np.diff(ns)==round(clock.control_seconds*1e9)):
        raise ValueError('Invalid native boundary grid')
    frame=env.weather_profile
    if not frame.index.equals(times):raise ValueError('Weather/clock alignment failure')
    weather=frame[['dni','ghi','dhi','temperature','wind_speed']].to_numpy(dtype=float)
    # Match the exact endpoint backend. Stage A requires recorded NSRDB albedo.
    cols=[c for c in ('surface_albedo','albedo','Surface Albedo','Surface_Albedo') if c in frame]
    if env.weather_source=='nsrdb_multiyear' and hasattr(env,'_surface_albedo_at_current_time'):
        if not cols:raise ValueError('Missing recorded NSRDB albedo')
        rho=frame[cols[0]].to_numpy(dtype=float)
        if any(not np.allclose(rho,frame[c].to_numpy(dtype=float),rtol=0,atol=1e-8) for c in cols[1:]):
            raise ValueError('Conflicting recorded albedo columns')
    else:
        from .pv_power_backend import DEFAULT_ALBEDO
        rho=np.full(len(times),DEFAULT_ALBEDO)
    if (rho<0).any() or (rho>1).any():raise ValueError('Invalid albedo')
    met=linear_midpoints(np.column_stack((weather,rho)),clock)
    # Cache only deterministic solar geometry, not stochastic weather. One-entry
    # cache makes counterfactual resets of the same day inexpensive.
    key=(tuple(ns),clock.control_seconds,clock.substeps,
         float(env.location.latitude),float(env.location.longitude),float(env.location.altitude))
    cache=getattr(env,'_multirate_solar_cache',None)
    if cache is not None and cache[0]==key: solar=cache[1]
    else:
        ticks=(ns[:-1,None]+np.rint(midpoint_seconds(clock)*1e9).astype('int64')[None,:]).ravel()
        index=pd.to_datetime(ticks,utc=True)
        sp=env.location.get_solarposition(index)
        solar=sp[['zenith','azimuth']].to_numpy(dtype=float).reshape(len(times)-1,clock.substeps,2)
        env._multirate_solar_cache=(key,solar)
    # A straight line through sunrise/sunset can otherwise assign direct
    # beam to a below-horizon sun. Keep interpolated diffuse/GHI unchanged.
    met[:,:,0]=np.where(solar[:,:,0]>=90.,0.,met[:,:,0])
    nodes=np.concatenate((solar,met),axis=-1)
    if not np.isfinite(nodes).all():raise ValueError('Nonfinite integration weather')
    nodes.setflags(write=False)
    return IntervalGrid(clock,nodes)


def power_nodes(env,tilt,azimuth,nodes):
    """Same pvlib isotropic/PVWatts/SAPM equations as scalar endpoint backend."""
    from pvlib import atmosphere,irradiance,pvsystem,temperature
    z,az,dn,gh,dh,air,wind,rho=np.moveaxis(np.asarray(nodes,dtype=float),-1,0)
    if (np.minimum.reduce([dn,gh,dh,wind])<0).any() or (rho<0).any() or (rho>1).any():
        raise ValueError('Invalid integration weather support')
    poa=np.asarray(irradiance.get_total_irradiance(surface_tilt=tilt,surface_azimuth=azimuth,
        solar_zenith=z,solar_azimuth=az,dni=dn,ghi=gh,dhi=dh,albedo=rho,model='isotropic')['poa_global'],dtype=float)
    if not np.isfinite(poa).all() or (poa < -1e-8).any():raise ValueError('Invalid POA quadrature')
    poa=np.maximum(poa,0.)
    if env.power_model=='legacy': return poa*env.area*env.efficiency,poa
    if env.power_model!='pvwatts_sapm':raise ValueError('Unsupported physical power backend')
    wind10=atmosphere.windspeed_powerlaw(wind,height_reference=env.wind_reference_height_m,
        height_desired=10.,exponent=env.wind_powerlaw_exponent)
    params=temperature.TEMPERATURE_MODEL_PARAMETERS['sapm'][env.sapm_mount]
    cell=temperature.sapm_cell(poa_global=poa,temp_air=air,wind_speed=wind10,**params)
    power=np.asarray(pvsystem.pvwatts_dc(effective_irradiance=poa,temp_cell=cell,
        pdc0=1000.*env.area*env.efficiency,gamma_pdc=env.gamma_pdc,temp_ref=25.),dtype=float)
    if not np.isfinite(power).all():raise ValueError('Nonfinite DC quadrature')
    return np.maximum(power,0.),poa


def integrate(env, grid, index, initial_tilt, initial_azimuth, delta_tilt, delta_azimuth):
    c=grid.clock
    seconds=abs(delta_tilt)/env.slew_rate_tilt_deg_s+abs(delta_azimuth)/env.slew_rate_azimuth_deg_s
    if seconds>c.control_seconds+1e-7:raise ValueError('Target cannot be reached in one control interval')
    b,g=pose_at(initial_tilt,initial_azimuth,delta_tilt,delta_azimuth,
                 env.slew_rate_tilt_deg_s,env.slew_rate_azimuth_deg_s,midpoint_seconds(c))
    p,_=power_nodes(env,b,g,grid.nodes[index])
    mean=float(np.mean(p))
    return mean,float(energy_kwh(mean,c.control_seconds)),float(seconds)


def oracle_interval(env,nodes,control_seconds,*,sun_pointing=False):
    """Shared gross-only reference. Return mean power/energy, last node pose/POA."""
    from .baseline_contract import isotropic_max_poa_tilt,certify_pvwatts_monotonicity
    from .pv_power_backend import compute_pv_power
    from .pvlib_physics import dual_axis_tracking_targets
    x=np.asarray(nodes,dtype=float)
    if x.ndim!=2 or x.shape[1]!=len(NODE_FIELDS) or not len(x):raise ValueError('Missing oracle weather nodes')
    poses=[]; powers=[]; poas=[]
    for z,az,dn,gh,dh,air,wind,rho in x:
        if sun_pointing: b,g=dual_axis_tracking_targets(z,az)
        else: b,g=isotropic_max_poa_tilt(z,dn,gh,dh,rho),az%360
        r=compute_pv_power(b,g,z,az,dn,gh,dh,area=env.area,efficiency=env.efficiency,
            power_model=env.power_model,temp_air_c=air,wind_speed_ms=wind,
            wind_reference_height_m=env.wind_reference_height_m,gamma_pdc=env.gamma_pdc,
            sapm_mount=env.sapm_mount,wind_powerlaw_exponent=env.wind_powerlaw_exponent,surface_albedo=rho)
        if not sun_pointing and env.power_model=='pvwatts_sapm':certify_pvwatts_monotonicity(r,air,env.gamma_pdc)
        poses.append((b,g));powers.append(r.power_w);poas.append(r.poa_global_wm2)
    p=float(np.mean(powers));return p,float(energy_kwh(p,control_seconds)),*poses[-1],float(np.mean(poas))
