"""End-to-end contract against the *real* PVTrackingEnv, not a mock.

Run inside the cloned repository with data/pv_weather/nsrdb manifest present.
This test is SKIPPED otherwise; a skip is NOT evidence of full integration.
"""
from pathlib import Path
import unittest
import numpy as np

from SAC_workspace.src.config.config import load_config, _BASE
from mbpo.geometry10 import TAU
from mbpo.env.simulation_clock import CLOCK


class RealPhysicsParityTests(unittest.TestCase):
    def test_direct_pvtracking_matches_sac_wrapper_for_117_steps(self):
        if not _BASE.is_file():
            self.skipTest('Not executed inside full repository checkout')
        try:
            cfg = load_config(require_data=True)
            from mbpo.env.stage_a_pv_tracking import StageAPVTrackingEnv
            from SAC_workspace.src.environment.environment import SACEnvironment
        except (ImportError, FileNotFoundError) as e:
            self.skipTest(f'Original pvlib/gym/NSRDB runtime not installed: {e}')
        from mbpo.env.nsrdb_weather import load_scenario_manifest
        reference_ids = {row['scenario_id'] for row in load_scenario_manifest(cfg.manifest)['scenarios']}
        sid = '2018-02-15' if '2018-02-15' in reference_ids else sorted(reference_ids)[0]
        raw = StageAPVTrackingEnv(**cfg.train_env)
        sac = SACEnvironment(cfg.train_env)
        try:
            raw.seed(42)
            sac.seed(42)
            direct_s = raw.reset(scenario_id=sid)
            wrapped_s = sac.reset(scenario_id=sid)
            np.testing.assert_array_equal(direct_s, wrapped_s)
            for step in range(CLOCK.horizon):
                a = np.array([0.6 * np.sin(step/7.), -0.7 * np.cos(step/9.)], dtype=np.float32)
                ds, dr, dd, di = raw.step(a)
                ws, wr, wd, wi = sac.step(a)
                np.testing.assert_array_equal(ds, ws)
                self.assertEqual(dr, wr)
                self.assertEqual(dd, wd)
                self.assertEqual(dd, step == CLOCK.horizon-1)
                self.assertEqual(di['timestamp_utc_iso'], wi['timestamp_utc_iso'])
                self.assertEqual(wi['weather_resampling'], 'none_native_5min')
                self.assertAlmostEqual(wr, wi['energy_kwh'] - wi['movement_cost'], places=10)
                self.assertAlmostEqual(float(ws[TAU]), (CLOCK.horizon-1-step)/CLOCK.horizon, places=5)
            self.assertEqual(sac.steps, CLOCK.horizon)
        finally:
            raw.close()
            sac.close()

    def test_ideal_counterfactual_matches_original_pvlib_power(self):
        """Real NSRDB episode: ideal power is computed from fixed path without resimulation."""
        if not _BASE.is_file():
            self.skipTest('Not executed inside full repository checkout')
        try:
            cfg = load_config(require_data=True)
            from SAC_workspace.src.evaluation.evaluation import (
                run_episode, ideal_instantaneous_dual_axis)
            from SAC_workspace.src.environment.environment import SACEnvironment
            from mbpo.env.pvlib_physics import dual_axis_tracking_targets
            from mbpo.env.pv_power_backend import compute_pv_power
            from mbpo.env.interval_physics import reference_interval
        except (ImportError, FileNotFoundError) as e:
            self.skipTest(f'Original pvlib/gym/NSRDB runtime not installed: {e}')
        env = SACEnvironment(cfg.eval_env)
        try:
            fixed = run_episode(cfg,'fixed_no_motion','2018-02-15',42,env=env)
            ideal = ideal_instantaneous_dual_axis(cfg,fixed,env=env)
            self.assertEqual(len(ideal['power']),CLOCK.horizon)
            self.assertIsNone(ideal['net_energy_kwh'])
            for i in (0, CLOCK.horizon//4, CLOCK.horizon//2, CLOCK.horizon-1):
                info=fixed['infos'][i]
                tilt,az=dual_axis_tracking_targets(
                    info['solar_zenith_deg'],info['solar_azimuth_deg'])
                u=env.unwrapped
                expected=compute_pv_power(
                    tilt,az,info['solar_zenith_deg'],info['solar_azimuth_deg'],
                    info['dni_wm2'],info['ghi_wm2'],info['dhi_wm2'],
                    area=u.area,efficiency=u.efficiency,power_model=u.power_model,
                    temp_air_c=info.get('temperature_c',info.get('ambient_temperature_c')),
                    wind_speed_ms=info.get('wind_speed_m_s'),wind_reference_height_m=u.wind_reference_height_m,
                    gamma_pdc=u.gamma_pdc,sapm_mount=u.sapm_mount,
                    wind_powerlaw_exponent=u.wind_powerlaw_exponent,surface_albedo=info['surface_albedo'])
                self.assertAlmostEqual(ideal['power'][i],expected.power_w,places=10)
                self.assertIn('integration_weather_nodes',info)
                mean=reference_interval(u,info,oracle=False)
                self.assertAlmostEqual(ideal['energy'][i],mean*CLOCK.kwh_per_w,places=10)
                self.assertEqual(ideal['infos'][i]['timestamp_utc_iso'],
                                 fixed['infos'][i]['timestamp_utc_iso'])
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
