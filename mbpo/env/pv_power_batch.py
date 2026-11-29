"""Vectorized counterpart of the audited scalar Stage-A PVLib DC backend."""
import numpy as np


def compute_pv_power_batch(surface_tilt,surface_azimuth,solar_zenith,solar_azimuth,dni,ghi,dhi,*,
                           area,efficiency,power_model,temp_air_c,wind_speed_ms,wind_reference_height_m,
                           gamma_pdc,sapm_mount,wind_powerlaw_exponent,surface_albedo):
    from pvlib import atmosphere, irradiance, pvsystem, temperature
    b,az,z,saz,dn,gh,dh,air,wind,rho=np.broadcast_arrays(*[np.asarray(v,float) for v in (
        surface_tilt,surface_azimuth,solar_zenith,solar_azimuth,dni,ghi,dhi,temp_air_c,wind_speed_ms,surface_albedo)])
    if not all(np.isfinite(v).all() for v in (b,az,z,saz,dn,gh,dh,air,wind,rho)) or (b<0).any() or (b>90).any() or (z<0).any() or (z>180).any() or any((v<0).any() for v in (dn,gh,dh,wind,rho)) or (rho>1).any():
        raise ValueError('Invalid PV integration input')
    if not np.isfinite([area,efficiency]).all() or area<=0 or not 0<efficiency<=1: raise ValueError('Invalid PV area/efficiency')
    parts=irradiance.get_total_irradiance(surface_tilt=b,surface_azimuth=az%360,solar_zenith=z,solar_azimuth=saz%360,
        dni=dn,ghi=gh,dhi=dh,albedo=rho,model='isotropic')
    poa=np.asarray(parts['poa_global'],float)
    if not np.isfinite(poa).all() or (poa<-1e-8).any(): raise ValueError('Invalid vectorized POA')
    poa=np.maximum(poa,0.)
    if power_model=='legacy': return poa*area*efficiency,poa,None
    if power_model!='pvwatts_sapm' or not np.isfinite([wind_reference_height_m,gamma_pdc,wind_powerlaw_exponent]).all() or wind_reference_height_m<=0 or not -.02<gamma_pdc<=0 or not 0<=wind_powerlaw_exponent<=1:
        raise ValueError('Invalid PVWatts/SAPM parameters')
    wind10=atmosphere.windspeed_powerlaw(wind,height_reference=wind_reference_height_m,height_desired=10.,exponent=wind_powerlaw_exponent)
    cell=np.asarray(temperature.sapm_cell(poa_global=poa,temp_air=air,wind_speed=wind10,**temperature.TEMPERATURE_MODEL_PARAMETERS['sapm'][sapm_mount]),float)
    dc=np.asarray(pvsystem.pvwatts_dc(effective_irradiance=poa,temp_cell=cell,pdc0=1000.*area*efficiency,gamma_pdc=gamma_pdc,temp_ref=25.),float)
    if not np.isfinite(dc).all() or not np.isfinite(cell).all(): raise ValueError('Nonfinite vectorized DC output')
    return np.maximum(dc,0.),poa,cell
