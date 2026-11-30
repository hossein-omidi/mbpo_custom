import unittest
from SAC_workspace.src.evaluation.evaluation import summary, _ci_clustered
from mbpo.env.simulation_clock import CLOCK
from datetime import datetime, timedelta, timezone

class PairedEvaluationTests(unittest.TestCase):
    def test_ci_deterministic(self):
        a=_ci_clustered({'d1':[1,1.2],'d2':[2,2.2]},seed=12)
        b=_ci_clustered({'d1':[1,1.2],'d2':[2,2.2]},seed=12)
        self.assertEqual(a,b)
        self.assertGreaterEqual(a[0],a[1]);self.assertLessEqual(a[0],a[2])
    def test_paired_energy_metrics(self):
        paths=[]
        for method,energy in [('sac',.8),('dual_axis_slew_limited',.9),('fixed_no_motion',.4),('dual_axis_instant_ideal',1.0)]:
            for sid in ('2019-01-01','2019-01-02'):
                paths.append({'method':method,'scenario_id':sid,'seed':42,'net_energy_kwh':energy,
                              'gross_energy_kwh':energy,'movement_cost_kwh':None if method=='dual_axis_instant_ideal' else 0,
                              'infos':[{'timestamp_utc_iso':(datetime.fromisoformat(sid+'T'+CLOCK.episode_start_utc).replace(tzinfo=timezone.utc)+timedelta(seconds=(j+1)*CLOCK.control_dt_s)).isoformat()} for j in range(CLOCK.horizon)]})
                if method=='dual_axis_instant_ideal': paths[-1]['net_energy_kwh']=None
        s=summary(paths)
        self.assertAlmostEqual(s['paired_vs_sac']['dual_axis_slew_limited']['sac_minus_reference_net_kwh'],-.1)
        self.assertEqual(s['scenario_count'],2)


class ReferenceScenarioAndIdealReuseTests(unittest.TestCase):
    """Regression: no empty default eval and no fourth simulator rollout."""

    def test_default_scenarios_from_original_reference_when_compact_is_none(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from SAC_workspace.src.evaluation import evaluation
        cfg=SimpleNamespace(eval_env={'fixed_eval_scenarios':None})
        with patch.object(evaluation.reference_config, '_constant',
                          return_value=['2018-02-15','2019-05-15']) as source:
            self.assertEqual(evaluation.resolve_scenario_ids(cfg),
                             ['2018-02-15','2019-05-15'])
            source.assert_called_once()
        cfg_user = SimpleNamespace(eval_env={'fixed_eval_scenarios': ['2024-06-21']})
        self.assertEqual(evaluation.resolve_scenario_ids(cfg_user), ['2024-06-21'])
        cfg_dup = SimpleNamespace(
            eval_env={'fixed_eval_scenarios': ['2024-06-21', '2024-06-21']})
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            evaluation.resolve_scenario_ids(cfg_dup)

    def test_ideal_uses_recorded_weather_without_stepping_env(self):
        from SAC_workspace.src.evaluation.evaluation import ideal_instantaneous_dual_axis
        from MBPO_workspace.tests.test_y_poa_reference import assert_sunpoint_reference
        assert_sunpoint_reference(self,ideal_instantaneous_dual_axis)

if __name__ == '__main__':
    unittest.main()
