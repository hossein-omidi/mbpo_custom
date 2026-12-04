"""Gymnasium protocol adapter; the PV simulator owns all physics."""
from copy import deepcopy
import numpy as np
import gymnasium as gym
from mbpo.geometry10 import LOW, HIGH, STATE_DIM, ACTION_DIM, TAU, PANEL_AZ, check_batch, decode_panel_azimuth


def rng_state(rng):
    return deepcopy(rng.get_state() if hasattr(rng, 'get_state') else rng.bit_generator.state)


from mbpo.env.simulation_clock import CLOCK

def validate_reference_grid(physical, *, horizon=CLOCK.horizon, interval_seconds=CLOCK.control_dt_s):
    """Enforce the audited 195 x 300-second PV control grid.

    The interval is used for gross-energy integration and actuator feasibility.
    It is not a multiplier in the per-degree movement-cost function.
    """
    base = physical.unwrapped
    if (CLOCK.weather_dt_s != int(interval_seconds)
            or CLOCK.control_dt_s != int(interval_seconds)
            or CLOCK.control_dt_s % CLOCK.integration_dt_s != 0):
        raise ValueError('Geometry10 requires aligned 300 s weather/control intervals and an integer multirate integration grid')
    if not bool(getattr(base, 'multirate_enabled', False)):
        raise ValueError('Geometry10 production environment is not using the multirate physical integration path')
    if int(getattr(physical, 'horizon', -1)) != int(horizon):
        raise ValueError(f'Expected {horizon} physical transitions per PV day')
    if int(getattr(base, 'num_action_steps', -1)) != int(horizon):
        raise ValueError('Physical action-step count differs from the Geometry10 horizon')
    if int(getattr(base, 'periods', -1)) != int(horizon) + 1:
        raise ValueError('Physical timestamp count differs from horizon + 1')
    if not np.isclose(float(getattr(base, 'interval_hours', np.nan)),
                       float(interval_seconds) / 3600.0, rtol=0.0, atol=1e-12):
        raise ValueError('Physical interval_hours is not the audited 5-minute interval')
    times = getattr(base, 'times', None)
    if times is None or len(times) != int(horizon) + 1:
        raise ValueError('Physical timestamp grid is missing or has the wrong length')
    ticks = np.asarray(times, dtype='datetime64[ns]').astype(np.int64)
    expected_ns = int(interval_seconds) * 1_000_000_000
    if not np.all(np.diff(ticks) == expected_ns):
        raise ValueError('Physical timestamps are not uniformly spaced at 5 minutes')
    return {'horizon': int(horizon), 'interval_seconds': int(interval_seconds),
            'interval_hours': float(interval_seconds) / 3600.0}


class PVEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, physical, protocol=None, scenario_rng=None, *, schedule_seed=None):
        super().__init__()
        self.physical = physical
        self.protocol = protocol
        self.scenario_rng = scenario_rng
        self.observation_space = gym.spaces.Box(LOW.astype(np.float32), HIGH.astype(np.float32), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1., 1., (ACTION_DIM,), dtype=np.float32)
        for ours, theirs in ((self.observation_space, physical.observation_space), (self.action_space, physical.action_space)):
            if ours.shape != theirs.shape or not np.allclose(ours.low, theirs.low) or not np.allclose(ours.high, theirs.high):
                raise ValueError('PV/Gymnasium space mismatch')
        if protocol is not None:
            self.ids = tuple(protocol['train_ids'])
            self.probabilities = np.asarray(protocol['train_probabilities'], dtype=float)
            if scenario_rng is None or not self.ids or len(set(self.ids)) != len(self.ids) or self.probabilities.shape != (len(self.ids),) or not np.isfinite(self.probabilities).all() or (self.probabilities < 0).any() or not np.isclose(self.probabilities.sum(), 1):
                raise ValueError('Invalid training scenario scheduler')
        self.block_schedule = None
        self.completed_episodes = 0
        if protocol is not None and protocol.get('training_blocks') is not None:
            from SAC_workspace.src.training.experiment_protocol import DayBlockSchedule
            if schedule_seed is None:
                raise ValueError('Block scheduling requires the frozen training seed')
            self.block_schedule = DayBlockSchedule(protocol, schedule_seed)
            if bool(physical.unwrapped.randomize_initial_orientation) == self.block_schedule.spec['fixed_initial_orientation']:
                raise ValueError('Physical initial-pose policy differs from frozen block schedule')
        self.before_reset = None
        self.scenario_id = None
        self.steps = 0
        self.terminal = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            if self.protocol is not None:
                raise ValueError('Managed training seed is established once by the experiment runner')
            self.physical.seed(seed)
        options = dict(options or {})
        if set(options) - {'scenario_id', 'realization_id'}:
            raise ValueError('Unsupported reset options')
        if self.protocol is not None:
            if options:
                raise ValueError('Managed training cannot override its scenario scheduler')
            # DummyVecEnv auto-resets before storing the terminal transition. Save
            # the RNG state just before this reset, so resume can replay the reset.
            if self.block_schedule is not None and self.steps and not self.terminal:
                raise RuntimeError('Cannot reset an incomplete managed block episode')
            self.before_reset = (rng_state(self.scenario_rng), rng_state(self.physical.unwrapped.np_random))
            if self.block_schedule is None:
                self.scenario_id = self.ids[int(self.scenario_rng.choice(len(self.ids), p=self.probabilities))]
                options = {'scenario_id': self.scenario_id}
            else:
                self.scenario_id = self.block_schedule.at(self.completed_episodes)[0]
                options = {'scenario_id': self.scenario_id, 'realization_id': self.block_schedule.spec['fixed_draw']}
        else:
            self.scenario_id = options.get('scenario_id')
        obs = check_batch(self.physical.reset(**options))
        decode_panel_azimuth(obs[PANEL_AZ])
        if obs.shape != (STATE_DIM,) or not np.isclose(obs[TAU], 1., atol=1e-6):
            raise ValueError('Invalid initial Geometry10 observation')
        if self.block_schedule is not None:
            draw = self.block_schedule.spec['fixed_draw']
            base = self.physical.unwrapped
            if draw is not None and base.weather_uncertainty['enabled'] and base._weather_realization_id != draw:
                raise RuntimeError('Physical reset did not honor the frozen weather draw')
        self.steps, self.terminal = 0, False
        return obs, {'scenario_id': self.scenario_id}

    def step(self, action):
        if self.terminal:
            raise RuntimeError('Reset required before stepping a completed day')
        a = np.asarray(action, np.float32)
        if not self.action_space.contains(a):
            raise ValueError('Invalid normalized action')
        obs, reward, done, info = self.physical.step(a)
        obs = check_batch(obs)
        decode_panel_azimuth(obs[PANEL_AZ])
        self.steps += 1
        self.terminal = bool(done)
        if self.terminal != (self.steps == self.physical.horizon) or not np.isclose(obs[TAU], (self.physical.horizon-self.steps)/self.physical.horizon, atol=1e-6):
            raise ValueError('Physical terminal flag disagrees with remaining horizon')
        info = dict(info)
        if self.scenario_id is not None and str(info.get('scenario_id')) != str(self.scenario_id):
            raise ValueError('Physical scenario changed within an episode')
        if not np.isclose(reward, float(info['energy_kwh'])-float(info['movement_cost']), rtol=0., atol=1e-9):
            raise ValueError('Physical net-energy identity failed')
        info['physical_reward_kwh'] = float(reward)
        # Capture before SB3 auto-reset changes the underlying physical metadata.
        info['pv_weather_realization_seed'] = getattr(self.physical.unwrapped, '_weather_realization_seed', None)
        info['pv_weather_uncertainty_enabled'] = bool(self.physical.unwrapped.weather_uncertainty['enabled'])
        if self.block_schedule is not None and self.terminal:
            self.completed_episodes += 1
        return obs, float(reward), self.terminal, False, info

    def close(self):
        # The existing experiment manager owns physical-environment lifetime.
        pass

    def restore_schedule_index(self, completed_episodes):
        if self.block_schedule is not None:
            if self.steps != 0 or self.before_reset is not None:
                raise RuntimeError('Block schedule recovery requires a fresh native adapter')
            self.block_schedule.at(completed_episodes)  # validate index
            self.completed_episodes = completed_episodes

    def checkpoint_rng(self):
        if self.protocol is None:
            raise RuntimeError('Not a managed training environment')
        if self.before_reset is None:
            return rng_state(self.scenario_rng), rng_state(self.physical.unwrapped.np_random)
        if self.steps != 0:
            raise RuntimeError('Checkpoint must occur at an auto-reset episode boundary')
        return deepcopy(self.before_reset)
