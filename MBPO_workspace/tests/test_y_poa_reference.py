import sys
import types
import unittest
from unittest.mock import patch
import numpy as np
from MBPO_workspace.src.evaluation import ideal_instantaneous_poa
from mbpo.env.simulation_clock import CLOCK
from mbpo.env.pv_power_backend import compute_pv_power
from mbpo.env.interval_physics import reference_interval
from datetime import datetime, timedelta, timezone


class MinimalEnv:
    """Short numerical counterfactual fixture, not a production day or real weather."""
    horizon=3
    def __init__(self):
        self.unwrapped=self
        self.tilt=30.;self.azimuth=180.;self.area=1.;self.efficiency=.18
        self.interval_hours=CLOCK.control_dt_h
        self.weather_source='nsrdb_multiyear'
        self.power_model='pvwatts_sapm'
        self.wind_reference_height_m=2.;self.gamma_pdc=-.004
        self.sapm_mount='open_rack_glass_polymer';self.wind_powerlaw_exponent=.14
        self.multirate_enabled=True
    def seed(self,*args,**kwargs):raise AssertionError('Counterfactual must not seed')
    def reset(self,*args,**kwargs):raise AssertionError('Counterfactual must not reset')
    def step(self,*args,**kwargs):raise AssertionError('Counterfactual must not step')
    def close(self):pass
    @staticmethod
    def _cos_angle_of_incidence(z,saz,b,az):
        z,saz,b,az=np.deg2rad([z,saz,b,az])
        return float(np.cos(z)*np.cos(b)+np.sin(z)*np.sin(b)*np.cos(saz-az))


def recorded_fixed_path(env, sid='2020-06-21'):
    """Deterministic recorded-input schema; deliberately not an NSRDB sample."""
    u=env.unwrapped
    t0=datetime.fromisoformat(sid+'T'+CLOCK.episode_start_utc).replace(tzinfo=timezone.utc)
    p=dict(scenario_id=sid,seed=42,initial_pose=[u.tilt,u.azimuth],power=[],energy=[],infos=[])
    for i in range(env.horizon):
        z=50.-i; saz=180.+i; dni=800.+i*5; ghi=900.; dhi=100.; rho=.23
        # Midpoint weather differs from the endpoint: energy must integrate
        # these common nodes, not multiply the endpoint power by five minutes.
        nodes=np.tile([z,saz,dni,ghi,dhi,25.,2.,rho],(CLOCK.substeps,1))
        nodes[:,2]-=np.linspace(30.,5.,CLOCK.substeps)
        info=dict(timestamp_utc_iso=(t0+timedelta(seconds=(i+1)*CLOCK.control_dt_s)).isoformat(),
                  solar_zenith_deg=z,solar_azimuth_deg=saz,dni_wm2=dni,ghi_wm2=ghi,dhi_wm2=dhi,
                  surface_albedo=rho,albedo_source='nsrdb_recorded',temperature_c=25.,ambient_temperature_c=25.,wind_speed_m_s=2.,
                  integration_weather_nodes=nodes.tolist(),integration_dt_s=CLOCK.integration_dt_s)
        kwargs=dict(area=u.area,efficiency=u.efficiency,power_model=u.power_model,temp_air_c=25.,
                    wind_speed_ms=2.,wind_reference_height_m=u.wind_reference_height_m,gamma_pdc=u.gamma_pdc,
                    sapm_mount=u.sapm_mount,wind_powerlaw_exponent=u.wind_powerlaw_exponent,surface_albedo=rho)
        boundary=compute_pv_power(u.tilt,u.azimuth,z,saz,dni,ghi,dhi,**kwargs).power_w
        from mbpo.env.interval_physics import evaluate_nodes, integrate_power
        midpoint,_,_=evaluate_nodes(u,nodes,np.full(CLOCK.substeps,u.tilt),np.full(CLOCK.substeps,u.azimuth))
        p['power'].append(boundary);p['energy'].append(integrate_power(midpoint,CLOCK.integration_dt_s));p['infos'].append(info)
    return p


def assert_sunpoint_reference(test, function):
    from mbpo.env.pvlib_physics import dual_axis_tracking_targets
    from MBPO_workspace.src import power_references
    env=MinimalEnv(); fixed=recorded_fixed_path(env)
    with patch.object(power_references,'compute_pv_power',wraps=compute_pv_power) as backend:
        out=function(None,fixed,env=env)
    test.assertEqual(backend.call_count,env.horizon)
    test.assertEqual(out['initial_pose'],fixed['initial_pose'])
    test.assertIsNone(out['net_energy_kwh']);test.assertIsNone(out['movement_cost_kwh'])
    expected=[]
    for j,info in enumerate(fixed['infos']):
        tilt,az=dual_axis_tracking_targets(info['solar_zenith_deg'],info['solar_azimuth_deg'])
        test.assertAlmostEqual(out['tilt'][j],tilt);test.assertAlmostEqual(out['azimuth'][j],az)
        test.assertEqual(out['infos'][j]['timestamp_utc_iso'],info['timestamp_utc_iso'])
        test.assertEqual(out['infos'][j]['surface_albedo'],info['surface_albedo'])
        expected.append(reference_interval(env,info,oracle=False)*CLOCK.kwh_per_w)
    np.testing.assert_allclose(out['energy'],expected,rtol=0,atol=1e-12)
    test.assertAlmostEqual(out['gross_energy_kwh'],sum(expected),places=12)
    test.assertTrue(np.any(np.abs(np.asarray(out['energy'])-np.asarray(out['power'])*CLOCK.kwh_per_w)>1e-7))
    broken=recorded_fixed_path(env);broken['infos'][0].pop('surface_albedo')
    with test.assertRaisesRegex(ValueError,'albedo'):function(None,broken,env=env)


class IdealReferenceTest(unittest.TestCase):
    def test_poa_optimization_uses_project_physics_function_and_no_net_claim(self):
        from MBPO_workspace.src import stage_a_reference
        env=MinimalEnv(); fixed=recorded_fixed_path(env)
        with patch.object(stage_a_reference,'compute_pv_power',wraps=compute_pv_power) as backend:
            p=ideal_instantaneous_poa(None,fixed,env=env)
        self.assertEqual(backend.call_count,env.horizon)
        self.assertEqual(len(p['energy']),env.horizon)
        self.assertIsNone(p['net_energy_kwh']);self.assertIsNone(p['movement_cost_kwh'])
        expected=[]
        for j,info in enumerate(fixed['infos']):
            # Independently evaluate a dense tilt grid with the physical backend.
            from mbpo.env.pv_power_backend import compute_pv_power_batch
            tilts=np.linspace(0.,90.,901)
            powers,_,_=compute_pv_power_batch(tilts,info['solar_azimuth_deg'],
                info['solar_zenith_deg'],info['solar_azimuth_deg'],info['dni_wm2'],info['ghi_wm2'],info['dhi_wm2'],
                area=env.area,efficiency=env.efficiency,power_model=env.power_model,
                temp_air_c=info['temperature_c'],wind_speed_ms=info['wind_speed_m_s'],
                wind_reference_height_m=env.wind_reference_height_m,gamma_pdc=env.gamma_pdc,
                sapm_mount=env.sapm_mount,wind_powerlaw_exponent=env.wind_powerlaw_exponent,
                surface_albedo=info['surface_albedo'])
            self.assertGreaterEqual(p['power'][j]+1e-7,float(np.max(powers)))
            self.assertGreaterEqual(p['energy'][j]+1e-10,fixed['energy'][j])
            self.assertEqual(p['infos'][j]['surface_albedo'],info['surface_albedo'])
            expected.append(reference_interval(env,info)*CLOCK.kwh_per_w)
        np.testing.assert_allclose(p['energy'],expected,atol=1e-12,rtol=0)
        self.assertAlmostEqual(p['gross_energy_kwh'],sum(expected),places=12)
        bad=recorded_fixed_path(env);bad['infos'][0]['albedo_source']='assumed'
        with self.assertRaisesRegex(ValueError,'albedo'):
            ideal_instantaneous_poa(None,bad,env=env)

def test_managed_oracle_preserves_boundary_and_interval_power_semantics():
    from PV_experiments.representation.trajectories import oracle_from_weather, ORACLE_FIELDS
    env=MinimalEnv(); fixed=recorded_fixed_path(env)
    observed=oracle_from_weather(env,fixed['infos'])
    independent=ideal_instantaneous_poa(None,fixed,env=env)
    mean=observed[:,ORACLE_FIELDS.index('power_w')]
    energy=observed[:,ORACLE_FIELDS.index('gross_kwh')]
    boundary=observed[:,ORACLE_FIELDS.index('boundary_power_w')]
    np.testing.assert_allclose(energy,mean*CLOCK.kwh_per_w,rtol=0,atol=1e-12)
    np.testing.assert_allclose(energy,independent['energy'],rtol=0,atol=1e-12)
    np.testing.assert_allclose(boundary,independent['power'],rtol=0,atol=1e-8)
    assert np.any(np.abs(mean-boundary)>1e-6)
    assert np.all(energy+1e-10>=fixed['energy'])


if __name__=='__main__':unittest.main()
