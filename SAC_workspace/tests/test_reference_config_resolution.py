# THERMAL6_MODE_V2
"""Regression tests for config extraction without importing the TF/Ray stack."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from SAC_workspace.src.config import config as reference
from mbpo.env.simulation_clock import CLOCK


class ReferenceResolutionTests(unittest.TestCase):
    def test_evaluation_builder_is_independent_of_training_override(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = root / '_nsrdb_base.py'
            compact = root / 'conf_geometry10.py'
            skeleton = root / '0.py'
            base.write_text('''
NSRDB_MANIFEST = 'data/weather.json'
NSRDB_VALIDATION_SCENARIO_IDS = ['2018-02-15']
EPISODE_TZ = 'UTC'
EPISODE_PERIODS = 196
EPISODE_START_TIME = '08:45'
EPISODE_FREQ = '5min'
def nsrdb_environment_kwargs(**overrides):
    kw = {'observation_mode': 'physical', 'start_time': EPISODE_START_TIME,
          'periods': EPISODE_PERIODS, 'freq': EPISODE_FREQ, 'tz': EPISODE_TZ,
          'randomize_initial_orientation': True, 'randomize_scenario': True,
          'movement_penalty': 1., 'movement_cost_mode': 'geometry'}
    kw.update(overrides)
    return kw
def nsrdb_evaluation_environment_kwargs(**overrides):
    kw = nsrdb_environment_kwargs(randomize_initial_orientation=False,
                                  randomize_scenario=False,
                                  fixed_eval_scenarios=list(NSRDB_VALIDATION_SCENARIO_IDS))
    kw.update(overrides)
    kw.pop('fixed_eval_dates', None)
    return kw
def default_nsrdb_algo_kwargs(**overrides):
    kw = dict(_base.params['kwargs'])
    kw.update({'discount': 1., 'reward_scale':100., 'min_alpha':0.001,
               'n_epochs':2000, 'n_initial_exploration_steps':8000, 'n_train_repeat':2})
    kw.update(overrides)
    return kw
'''.replace('EPISODE_PERIODS = 196',f'EPISODE_PERIODS = {CLOCK.periods}')
               .replace("EPISODE_START_TIME = '08:45'",f'EPISODE_START_TIME = {CLOCK.episode_start_utc!r}'), encoding='utf-8')
            compact.write_text("""params = build_nsrdb_params('x', 'y',
    algo_kwargs={'discount':1.},
    policy_params_kwargs={'hidden_layer_sizes':(64,64)},
    q_params_kwargs={'hidden_layer_sizes':(64,64)},
    train_env_kwargs={'observation_mode':'geometry10', 'randomize_initial_orientation':True},
    eval_env_kwargs={'observation_mode':'geometry10', 'fixed_eval_scenarios':None},
    replay_pool_params_kwargs={'kwargs':{'max_size':50000}})
""", encoding='utf-8')
            skeleton.write_text("params={'kwargs': {'discount': 0.995, 'tau':0.005, 'reward_scale':1.}}",encoding='utf-8')
            with (patch.object(reference, 'ROOT', root),
                  patch.object(reference, '_BASE', base),
                  patch.object(reference, '_REFERENCE', compact),
                  patch.object(reference, '_SKELETON', skeleton),
                  patch.object(reference, 'TRAINING_BLOCKS', None),
                  patch.object(reference, 'POLICY_OBSERVATION_MODE', 'geometry10')):
                cfg = reference.load_config(require_data=False, power_model='legacy')
                with patch.object(reference, 'TRAINING_BLOCKS', dict(
                        focus_episodes=1, rehearsal_episodes=0, fixed_draw=0,
                        fixed_initial_orientation=True, focus_ids=['2018-01-01'])):
                    focused = reference.load_config(require_data=False, power_model='legacy')
                self.assertFalse(focused.train_env['randomize_initial_orientation'])
                self.assertEqual(focused.eval_env, cfg.eval_env)
                self.assertNotIn('training_blocks', cfg.protocol)
                self.assertEqual(focused.protocol['training_blocks']['focus_ids'], ['2018-01-01'])
            self.assertTrue(cfg.train_env['randomize_initial_orientation'])
            self.assertFalse(cfg.eval_env['randomize_initial_orientation'])
            self.assertTrue(cfg.train_env['randomize_scenario'])
            self.assertFalse(cfg.eval_env['randomize_scenario'])
            self.assertIsNone(cfg.eval_env['fixed_eval_scenarios'])
            self.assertIsNone(cfg.algo['min_alpha'])
            self.assertEqual(cfg.algo['training_backend'],'geometry10_sb3_native_multirate_v1')
            self.assertEqual(cfg.train_env['periods'],CLOCK.periods)
            self.assertEqual(cfg.algo['reward_scale'], 100.)
            self.assertEqual(cfg.algo['replay_size'], 50000)


if __name__ == '__main__':
    unittest.main()
