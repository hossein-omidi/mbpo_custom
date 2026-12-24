# THERMAL6_MODE_V2
"""Gymnasium protocol adapter; the PV simulator owns all physics."""
from copy import deepcopy
import numpy as np
import gymnasium as gym
from mbpo.geometry10 import LOW, HIGH, STATE_DIM, ACTION_DIM, TAU, PANEL_AZ, check_batch, decode_panel_azimuth, POWER_NORM, FEATURE_NAMES, IRRADIANCE_NORM

# Policy observation contracts. The physical simulator always keeps Geometry10.
THERMAL6 = 'thermal6'
THERMAL6_GHI = 'thermal6_ghi'
THERMAL6_DIFFUSE = 'thermal6_diffuse'
THERMAL6_SOLAR_RELATIVE = 'thermal6_solar_relative'
THERMAL6_FEATURES = ('dni_norm', 'dhi_norm', 'power_norm', 'panel_tilt_norm',
                     'panel_azimuth_bounded_norm', 'cell_temperature_norm')
THERMAL6_GHI_FEATURES = THERMAL6_FEATURES + ('ghi_norm',)
THERMAL6_SOLAR_RELATIVE_FEATURES = THERMAL6_GHI_FEATURES + (
    'solar_up', 'solar_forward', 'solar_cross')
THERMAL6_DIFFUSE_FEATURES = (THERMAL6_GHI_FEATURES[0], 'diffuse_share_regularized', *THERMAL6_GHI_FEATURES[2:])
DIFFUSE_REGULARIZER_WM2 = 20.0
# Affine, invertible normalizations; neither temperature nor GHI is clipped.
THERMAL6_TEMP_OFFSET_C = 25.0
THERMAL6_TEMP_SCALE_C = 100.0
THERMAL6_GHI_NORM = IRRADIANCE_NORM
THERMAL6_LOW = np.array([0., 0., 0., 0., -1., -np.inf], dtype=np.float32)
THERMAL6_HIGH = np.array([1., 1., 1., 1., 1., np.inf], dtype=np.float32)
THERMAL6_GHI_LOW = np.array([0., 0., 0., 0., -1., -np.inf, 0.], dtype=np.float32)
THERMAL6_GHI_HIGH = np.array([1., 1., 1., 1., 1., np.inf, np.inf], dtype=np.float32)
THERMAL6_SOLAR_RELATIVE_LOW = np.r_[THERMAL6_GHI_LOW, [-1., -1., -1.]].astype(np.float32)
THERMAL6_SOLAR_RELATIVE_HIGH = np.r_[THERMAL6_GHI_HIGH, [1., 1., 1.]].astype(np.float32)
# The policy receives raw boundary irradiance divided by the existing gain.
# Geometry10 remains unchanged; its legacy clipped values are only a cross-check.
THERMAL6_SOLAR_RELATIVE_HIGH[:2] = np.inf


def diffuse_share(dhi, ghi):
    """Current scalar sensor composition; no sun position or model-derived action."""
    dhi, ghi = float(dhi), float(ghi)
    if not np.isfinite([dhi, ghi]).all() or min(dhi, ghi) < 0.0:
        raise ValueError('Diffuse composition requires finite nonnegative DHI and GHI')
    # Scale before summation to avoid overflow for extreme finite inputs.
    scale = max(dhi, ghi, DIFFUSE_REGULARIZER_WM2)
    return (dhi/scale)/(dhi/scale + ghi/scale + DIFFUSE_REGULARIZER_WM2/scale)


def solar_relative_components(zenith_deg, solar_azimuth_deg, panel_azimuth_deg):
    """Current ephemeris in the panel-azimuth frame; no optimal action or forecast."""
    z, sun, panel = map(float, (zenith_deg, solar_azimuth_deg, panel_azimuth_deg))
    if not np.isfinite([z, sun, panel]).all() or not 0. <= z <= 180.:
        raise ValueError('Invalid solar-relative geometry')
    z, delta = np.deg2rad([z, sun-panel])
    return np.array([np.cos(z), np.sin(z)*np.cos(delta),
                     np.sin(z)*np.sin(delta)], dtype=np.float32)


def policy_bounds(mode):
    if mode == 'geometry10':
        return LOW, HIGH
    if mode == THERMAL6:
        return THERMAL6_LOW, THERMAL6_HIGH
    if mode in (THERMAL6_GHI, THERMAL6_DIFFUSE):
        return THERMAL6_GHI_LOW, THERMAL6_GHI_HIGH
    if mode == THERMAL6_SOLAR_RELATIVE:
        return THERMAL6_SOLAR_RELATIVE_LOW, THERMAL6_SOLAR_RELATIVE_HIGH
    raise ValueError(f'Unknown policy observation mode: {mode!r}')


def policy_features(mode):
    if mode == 'geometry10':
        return FEATURE_NAMES
    if mode == THERMAL6:
        return THERMAL6_FEATURES
    if mode == THERMAL6_GHI:
        return THERMAL6_GHI_FEATURES
    if mode == THERMAL6_DIFFUSE:
        return THERMAL6_DIFFUSE_FEATURES
    if mode == THERMAL6_SOLAR_RELATIVE:
        return THERMAL6_SOLAR_RELATIVE_FEATURES
    raise ValueError(f'Unknown policy observation mode: {mode!r}')


def check_policy_observation(observation, mode):
    if mode == 'geometry10':
        return check_batch(observation)
    low, high = policy_bounds(mode)
    x = np.asarray(observation, dtype=np.float32)
    if x.ndim < 1 or x.shape[-1] != len(low) or not np.isfinite(x).all():
        raise ValueError(f'Invalid {mode} observation shape or nonfinite value')
    if np.any(x < low - 1e-5) or np.any(x > high + 1e-5):
        raise ValueError(f'{mode} observation outside bounds')
    if mode == THERMAL6_SOLAR_RELATIVE and not np.allclose(
            np.linalg.norm(x[..., 7:10], axis=-1), 1., rtol=0., atol=2e-5):
        raise ValueError('Invalid solar-relative unit vector')
    return x


def project_policy_observation(physical, observation, mode):
    x = check_batch(observation)
    if mode == 'geometry10':
        return x
    if mode not in (THERMAL6, THERMAL6_GHI, THERMAL6_DIFFUSE, THERMAL6_SOLAR_RELATIVE) or x.shape != (STATE_DIM,):
        raise ValueError(f'{mode} projection requires one current physical observation')
    from mbpo.geometry10 import AZIMUTH_CENTER_DEG, AZIMUTH_HALF_RANGE_DEG, azimuth
    base = physical.unwrapped
    if getattr(base, 'power_model', None) != 'pvwatts_sapm':
        raise ValueError('Thermal6-family modes require the physical PVWatts/SAPM backend')
    result = getattr(base, '_last_power_result', None)
    temp = getattr(result, 'cell_temperature_c', None)
    if temp is None or not np.isfinite(temp):
        raise ValueError('Thermal6-family modes require finite current-boundary cell temperature')
    if not np.isclose(float(result.power_w), float(x[2])*POWER_NORM, rtol=2e-6, atol=2e-4):
        raise ValueError('Cell temperature and boundary power are not synchronized')
    panel_azimuth = float(decode_panel_azimuth(x[PANEL_AZ]))
    az = (panel_azimuth - AZIMUTH_CENTER_DEG) / AZIMUTH_HALF_RANGE_DEG
    values = [*x[:4], az, (float(temp)-THERMAL6_TEMP_OFFSET_C)/THERMAL6_TEMP_SCALE_C]
    if mode in (THERMAL6_GHI, THERMAL6_DIFFUSE, THERMAL6_SOLAR_RELATIVE):
        current_weather = getattr(base, '_current_weather', None)
        if not callable(current_weather):
            raise ValueError('Thermal6+GHI requires the current synchronized NSRDB weather row')
        weather = current_weather()
        try:
            ghi = float(weather['ghi'])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('Thermal6+GHI requires a numeric current weather-profile GHI') from exc
        if not np.isfinite(ghi) or ghi < 0.0:
            raise ValueError('Thermal6+GHI requires finite nonnegative current weather-profile GHI')
        # Same episode-realized GHI as the physical pvlib power calculation.
        # Do not reconstruct it from DNI/DHI/solar zenith or clip it.
        values.append(ghi / THERMAL6_GHI_NORM)
        if mode == THERMAL6_DIFFUSE:
            try:
                dhi = float(weather['dhi'])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError('Diffuse composition requires current weather-profile DHI') from exc
            values[1] = diffuse_share(dhi, ghi)
            # Cross-check the raw boundary DHI against the inherited Geometry10
            # observation. The inherited DNI/DHI normalization saturates at one;
            # the composed feature itself uses the actual weather value.
            if not np.isclose(x[1], min(dhi/IRRADIANCE_NORM, 1.0), rtol=2e-6, atol=1e-7):
                raise ValueError('Current DHI is not synchronized with physical observation')
        if mode == THERMAL6_SOLAR_RELATIVE:
            # Preserve feature order and gain, but recover unclipped DNI/DHI.
            # Check that weather and physical observation share the decision row.
            for k, field in enumerate(('dni', 'dhi')):
                try:
                    raw = float(weather[field])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f'Missing or invalid current {field.upper()}') from exc
                if not np.isfinite(raw) or raw < 0. or not np.isclose(
                        x[k], min(raw/IRRADIANCE_NORM, 1.), rtol=2e-6, atol=1e-7):
                    raise ValueError(f'Current {field.upper()} is not synchronized with physical observation')
                values[k] = raw / IRRADIANCE_NORM
            values.extend(solar_relative_components(
                float(x[6])*180., float(azimuth(x[7:9])), panel_azimuth))
    return check_policy_observation(np.asarray(values, dtype=np.float32), mode)


def observation_for_policy(policy, physical, observation):
    mode = getattr(policy, 'observation_mode', 'geometry10')
    if getattr(policy, 'policy_encoder', None) is not None:
        from .features import TemporalEvaluationEnv
        if not isinstance(physical, TemporalEvaluationEnv):
            raise RuntimeError('Temporal inference requires a reset, history-aware evaluation environment')
        return physical.observation_for(policy, observation)
    if mode == 'geometry10':
        return observation  # preserve the original evaluator interface
    return project_policy_observation(physical, observation, mode)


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

    def __init__(self, physical, protocol=None, scenario_rng=None, *, schedule_seed=None, observation_mode="geometry10"):
        super().__init__()
        self.physical = physical
        self.protocol = protocol
        self.scenario_rng = scenario_rng
        self.observation_space = gym.spaces.Box(LOW.astype(np.float32), HIGH.astype(np.float32), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1., 1., (ACTION_DIM,), dtype=np.float32)
        for ours, theirs in ((self.observation_space, physical.observation_space), (self.action_space, physical.action_space)):
            if ours.shape != theirs.shape or not np.allclose(ours.low, theirs.low) or not np.allclose(ours.high, theirs.high):
                raise ValueError('PV/Gymnasium space mismatch')
        self.observation_mode = observation_mode
        low, high = policy_bounds(observation_mode)
        self.observation_space = gym.spaces.Box(low, high, dtype=np.float32)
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
        self.last_physical_observation = obs.copy()
        self.steps, self.terminal = 0, False
        return project_policy_observation(self.physical, obs, self.observation_mode), {'scenario_id': self.scenario_id}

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
        info['pv_remaining_fraction'] = float(obs[TAU])
        # Capture before SB3 auto-reset changes the underlying physical metadata.
        info['pv_weather_realization_seed'] = getattr(self.physical.unwrapped, '_weather_realization_seed', None)
        info['pv_weather_uncertainty_enabled'] = bool(self.physical.unwrapped.weather_uncertainty['enabled'])
        if self.block_schedule is not None and self.terminal:
            self.completed_episodes += 1
        policy_obs = project_policy_observation(self.physical, obs, self.observation_mode)
        if self.observation_mode in (THERMAL6, THERMAL6_GHI, THERMAL6_DIFFUSE, THERMAL6_SOLAR_RELATIVE):
            temp = info.get("cell_temperature_c")
            if (temp is None or not np.isfinite(temp) or not np.isclose(
                    policy_obs[5], (float(temp)-THERMAL6_TEMP_OFFSET_C)/THERMAL6_TEMP_SCALE_C,
                    rtol=2e-6, atol=1e-6)):
                raise RuntimeError("Thermal6 next observation disagrees with boundary temperature metadata")
        if self.observation_mode in (THERMAL6_GHI, THERMAL6_DIFFUSE, THERMAL6_SOLAR_RELATIVE):
            ghi = info.get("ghi_wm2")
            if (ghi is None or not np.isfinite(ghi) or ghi < 0.0 or not np.isclose(
                    policy_obs[6], float(ghi)/THERMAL6_GHI_NORM,
                    rtol=2e-6, atol=1e-7)):
                raise RuntimeError("Thermal6+GHI next observation disagrees with boundary weather GHI")
        if self.observation_mode == THERMAL6_DIFFUSE:
            try:
                expected = diffuse_share(info['dhi_wm2'], info['ghi_wm2'])
            except (KeyError, TypeError, ValueError) as exc:
                raise RuntimeError('Missing or invalid boundary diffuse composition metadata') from exc
            if not np.isclose(policy_obs[1], expected, rtol=2e-6, atol=1e-7):
                raise RuntimeError('Diffuse composition disagrees with boundary weather metadata')
        if self.observation_mode == THERMAL6_SOLAR_RELATIVE:
            try:
                irradiance = np.asarray([info['dni_wm2'], info['dhi_wm2']], dtype=float)
                if (not np.isfinite(irradiance).all() or np.any(irradiance < 0.)
                        or not np.allclose(policy_obs[:2], irradiance / IRRADIANCE_NORM,
                                           rtol=2e-6, atol=1e-7)):
                    raise RuntimeError('Solar-relative irradiance disagrees with boundary weather')
                expected = solar_relative_components(info['solar_zenith_deg'],
                    info['solar_azimuth_deg'], info['azimuth'])
                from mbpo.geometry10 import AZIMUTH_CENTER_DEG, AZIMUTH_HALF_RANGE_DEG
                expected_pose = [float(info['tilt'])/90.,
                    (float(info['azimuth'])-AZIMUTH_CENTER_DEG)/AZIMUTH_HALF_RANGE_DEG]
            except (KeyError, TypeError, ValueError) as exc:
                raise RuntimeError('Missing or invalid solar-relative boundary metadata') from exc
            if (not np.allclose(policy_obs[7:10], expected, rtol=0., atol=2e-6)
                    or not np.allclose(policy_obs[3:5], expected_pose, rtol=0., atol=2e-6)):
                raise RuntimeError('Solar-relative observation disagrees with boundary geometry')
        self.last_physical_observation = obs.copy()
        return policy_obs, float(reward), self.terminal, False, info

    def close(self):
        # The existing experiment manager owns physical-environment lifetime.
        pass

    def restore_schedule_index(self, completed_episodes):
        if self.block_schedule is not None:
            if self.steps != 0:
                raise RuntimeError('Block schedule recovery requires an episode boundary')
            self.block_schedule.at(completed_episodes)  # validate index
            self.completed_episodes = completed_episodes
            # SB3's DummyVecEnv resets a new adapter while wrapping/loading it.
            # That constructor reset is disposable. The trainer restores the
            # checkpointed RNG states immediately after restore_replay().
            self.before_reset = None
            self.scenario_id = None
            self.terminal = True

    def checkpoint_rng(self):
        if self.protocol is None:
            raise RuntimeError('Not a managed training environment')
        if self.before_reset is None:
            return rng_state(self.scenario_rng), rng_state(self.physical.unwrapped.np_random)
        if self.steps != 0:
            raise RuntimeError('Checkpoint must occur at an auto-reset episode boundary')
        return deepcopy(self.before_reset)
