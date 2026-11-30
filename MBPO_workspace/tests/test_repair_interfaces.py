"""Regression tests for the missing-foundation and SAC counterfactual errors."""
import sys
import types
import unittest
from unittest.mock import Mock, patch
from pathlib import Path

import numpy as np

from SAC_workspace.src.config.config import SACConfig
from SAC_workspace.src.evaluation import evaluation as sac_evaluation
from MBPO_workspace.src.evaluation import METHODS, FEASIBLE
from MBPO_workspace.src.config import load_config as load_mbpo_config
from MBPO_workspace.src.paper_reporting import expand_paths


class RepairInterfacesTest(unittest.TestCase):
    def test_both_mbpo_and_reporting_imports(self):
        import MBPO_workspace.src.config
        import MBPO_workspace.src.evaluation
        import MBPO_workspace.src.plots
        import MBPO_workspace.src.dynamics
        import MBPO_workspace.src.replay
        import MBPO_workspace.src.trainer

    def test_reference_fallback_when_compact_sets_none(self):
        cfg = SACConfig({}, {'fixed_eval_scenarios': None}, {}, Path('mock'), tuple(), {})
        with patch.object(sac_evaluation.reference_config, '_constant', return_value=['2018-02-15', '2024-06-21']) as ref:
            self.assertEqual(sac_evaluation.reference_scenario_ids(cfg), ['2018-02-15', '2024-06-21'])
            ref.assert_called_once()
        cfg2 = SACConfig({}, {'fixed_eval_scenarios': ['2019-05-15']}, {}, Path('mock'), tuple(), {})
        self.assertEqual(sac_evaluation.reference_scenario_ids(cfg2), ['2019-05-15'])

    def test_sun_pointing_reuses_fixed_weather_without_any_simulator_steps(self):
        from MBPO_workspace.tests.test_y_poa_reference import assert_sunpoint_reference
        assert_sunpoint_reference(self,sac_evaluation.ideal_instantaneous_dual_axis)

    def test_no_missing_workflow_imports(self):
        import importlib
        importlib.import_module('MBPO_workspace.workflows.01_setup_config')
        importlib.import_module('MBPO_workspace.workflows.02_train')
        importlib.import_module('MBPO_workspace.workflows.03_evaluate')
        importlib.import_module('MBPO_workspace.workflows.04_advanced_report')


if __name__=='__main__':unittest.main()
