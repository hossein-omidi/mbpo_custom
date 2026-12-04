
# PVWATT_DEV_REPAIR_V3
"""Geometry10 managed SAC/MBPO reference.

Native SB3 SAC with shared actor-critic architecture,
bounded physical actions, and scenario-aware MBPO replay.
"""

from examples.config.pv_tracking._nsrdb_base import (
    NSRDB_MANIFEST,
    NSRDB_VALIDATION_SCENARIO_IDS,
    assert_nsrdb_validation_scenarios,
    build_nsrdb_params,
)

assert_nsrdb_validation_scenarios(
    NSRDB_MANIFEST,
    NSRDB_VALIDATION_SCENARIO_IDS,
)

CONFIG_VERSION = 'pv_tracking_conf_geometry10_nsrdb_2026'
TRAINING_STAGE = 'conf_geometry10'

# Geometry10: preserve state and action dimensions.
# Increase actor-critic width, not network depth.
_SAC_HIDDEN = (128, 128)

params = build_nsrdb_params(
    CONFIG_VERSION,
    TRAINING_STAGE,

    algo_kwargs={
        'n_epochs': 6000,
        'n_initial_exploration_steps': 8000,

        'real_ratio': 0.85,
        'discount': 1.0,

        'max_model_rollout_length': 1,
        'rollout_schedule': [30, 400, 1, 1],

        'n_train_repeat': 2,
        'model_retain_epochs': 4,
        'max_model_t': 60,

        # Preserve the existing ensemble architecture.
        'num_networks': 5,
        'num_elites': 3,
        'hidden_dim': 64,
    },

    policy_params_kwargs={
        'hidden_layer_sizes': (128, 128),
    },

    q_params_kwargs={
        'hidden_layer_sizes': (128, 128),
    },

    train_env_kwargs={
        'observation_mode': 'geometry10',

        # Preserve the physical net-energy objective.
        'movement_penalty': 1.0,
        'movement_cost_mode': 'geometry',

        # Match the successful single-day initialization.
        'randomize_initial_orientation': False,
    },

    eval_env_kwargs={
        'observation_mode': 'geometry10',
        'fixed_eval_scenarios': None,
        'randomize_scenario': True,
        'randomize_initial_orientation': False,
        'movement_penalty': 1.0,
        'movement_cost_mode': 'geometry',
    },

    run_params_kwargs={
        'checkpoint_replay_pool': True,
    },

    replay_pool_params_kwargs={
        'kwargs': {
            'max_size': 200000,
        }
    },
)

# Appended to the existing conf_geometry10.py by apply.py.
# Literal configuration; included in existing runtime/checkpoint source hashes.
THREE_DAY_DIAGNOSTIC = {
    'train_days': [
        '2023-04-02',
    ],

    'eval_days': [
        '2021-03-02',
    ],

    'settings': 'reference',
    'fixed_draw': 0,
    'fixed_initial_orientation': True,
}
