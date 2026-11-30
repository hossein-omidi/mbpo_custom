"""Lightweight tests; no pvlib/NSRDB dataset needed until integration checks."""
import unittest
import numpy as np
from SAC_workspace.src.config import config as config_module
from SAC_workspace.src.representation.representation import encode, decode
from SAC_workspace.src.config.config import load_config
from mbpo.geometry10 import build, STATE_DIM

class ContractTests(unittest.TestCase):
    def test_source_config_parses_without_legacy_tensorflow(self):
        if not config_module._BASE.is_file():
            self.skipTest('Reference repository not mounted: config AST tested separately in integration fixture')
        cfg = load_config(require_data=False)
        self.assertEqual(cfg.train_env['observation_mode'], 'geometry10')
        self.assertEqual(cfg.train_env['weather_source'], 'nsrdb_multiyear')
        self.assertEqual(cfg.algo['gamma'], 1.)
        self.assertEqual(cfg.algo['hidden_sizes'], (64,64))
        self.assertEqual(cfg.algo['reward_scale'], 100.)
        self.assertEqual(cfg.algo['updates_per_step'], 2)
        self.assertEqual(cfg.algo['epochs'], 2000)
    def test_compact_is_not_rescaled(self):
        # Legacy test name retained for CI selectors; exercise current encoding.
        s = build(800.,400.,180.,27.,252.,60.,180.,.5)
        np.testing.assert_array_equal(encode(s), s)
        self.assertAlmostEqual(decode(s)['power_w'], 180., places=4)
    def test_reject_inconsistent_observations(self):
        for s in (np.zeros(12), np.zeros(6), np.full(STATE_DIM,np.nan),
                  np.ones(STATE_DIM)*3, np.zeros(STATE_DIM)):
            with self.assertRaises(ValueError): encode(s)

if __name__ == '__main__':
    unittest.main()
