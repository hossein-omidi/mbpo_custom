"""Geometry-aware state contract, independent of the RL and physics backends.

Only current observations enter the policy. The calendar context is used by
MBPO solely to compute the deterministic ephemeris of synthetic transitions.
"""
from __future__ import annotations
import numpy as np

MODE = 'geometry10'
STATE_DIM = 10
ACTION_DIM = 2
ACTION_SEMANTICS = 'geometry10_normalized_relative_increment_bounded_v1'
DEFAULT_ACTION_DELTA_TILT_DEG = 5.0
DEFAULT_ACTION_DELTA_AZIMUTH_DEG = 10.0
TILT_MIN_DEG, TILT_MAX_DEG = 0., 90.
AZIMUTH_MIN_DEG, AZIMUTH_MAX_DEG = 45., 315.
AZIMUTH_CENTER_DEG = (AZIMUTH_MIN_DEG + AZIMUTH_MAX_DEG) / 2.
AZIMUTH_HALF_RANGE_DEG = (AZIMUTH_MAX_DEG - AZIMUTH_MIN_DEG) / 2.
AZIMUTH_SPAN_DEG = AZIMUTH_MAX_DEG - AZIMUTH_MIN_DEG
TAU = 9
PANEL_AZ = slice(4, 6)
SOLAR = slice(6, 9)
WEATHER_INPUTS = (0, 1, 6, 7, 8, 9)
WEATHER_DIM = len(WEATHER_INPUTS)
POWER_DIM = STATE_DIM + ACTION_DIM + 2
FEATURE_NAMES = ('dni_norm', 'dhi_norm', 'power_norm', 'panel_tilt_norm',
                 'panel_azimuth_sin', 'panel_azimuth_cos', 'solar_zenith_norm',
                 'solar_azimuth_sin', 'solar_azimuth_cos', 'tau')
LOW = np.array([0,0,0,0,-1,-1,0,-1,-1,0], dtype=np.float32)
HIGH = np.ones(STATE_DIM, dtype=np.float32)
IRRADIANCE_NORM = 2000.
POWER_NORM = 2000.


def circular(deg):
    a = np.deg2rad(deg)
    return np.stack((np.sin(a), np.cos(a)), axis=-1)


def azimuth(pair):
    a = np.asarray(pair)
    return np.mod(np.rad2deg(np.arctan2(a[..., 0], a[..., 1])), 360.)


def validate_target_actuation(mode, penalty, power_w, tilt_rate, azimuth_rate, interval_hours,
                              *, max_delta_tilt_deg=None, max_delta_azimuth_deg=None):
    """Validate that the maximum normalized relative action is physically executable.

    Tilt and azimuth are moved sequentially, matching the actuator-energy model.
    The validated displacement is the per-step action scale, not the full
    mechanical travel from one end stop to the other.
    """
    if mode != 'geometry':
        raise ValueError('Geometry10 relative actions require geometry movement cost')
    vals = np.asarray([penalty, power_w, tilt_rate, azimuth_rate, interval_hours], dtype=float)
    if not np.isfinite(vals).all() or vals[0] < 0 or np.any(vals[1:] <= 0):
        raise ValueError('Invalid Geometry10 actuator parameters')
    tilt_scale = _validate_action_scale(
        max_delta_tilt_deg, 'max_delta_tilt_deg',
        TILT_MAX_DEG - TILT_MIN_DEG, DEFAULT_ACTION_DELTA_TILT_DEG)
    azimuth_scale = _validate_action_scale(
        max_delta_azimuth_deg, 'max_delta_azimuth_deg',
        AZIMUTH_MAX_DEG - AZIMUTH_MIN_DEG, DEFAULT_ACTION_DELTA_AZIMUTH_DEG)
    worst_seconds = tilt_scale / vals[2] + azimuth_scale / vals[3]
    if worst_seconds > 3600.0 * vals[4] + 1e-9:
        raise ValueError('Maximum Geometry10 relative action cannot fit the control interval')
    return float(worst_seconds)


def _validate_pose(tilt, azimuth_deg):
    b, g = np.broadcast_arrays(np.asarray(tilt, dtype=np.float64),
                               np.asarray(azimuth_deg, dtype=np.float64))
    if (not np.isfinite(b).all() or not np.isfinite(g).all()
            or np.any((b < TILT_MIN_DEG) | (b > TILT_MAX_DEG))
            or np.any((g < AZIMUTH_MIN_DEG) | (g > AZIMUTH_MAX_DEG))):
        raise ValueError('Current or target panel pose outside bounded mechanical domain')
    return b, g


def decode_panel_azimuth(pair):
    # Float32 sin/cos observations may decode a mechanical endpoint a few
    # microdegrees outside its exact bound. Only correct that roundoff.
    a = azimuth(np.asarray(pair, dtype=np.float64))
    if (not np.isfinite(a).all() or np.any(a < AZIMUTH_MIN_DEG - 2e-5)
            or np.any(a > AZIMUTH_MAX_DEG + 2e-5)):
        raise ValueError('Panel azimuth observation outside bounded mechanical domain')
    return np.clip(a, AZIMUTH_MIN_DEG, AZIMUTH_MAX_DEG)


def validate_daylight_azimuth(zenith_deg, solar_azimuth_deg):
    """Site coverage contract, not a policy action filter. Never clip the sun."""
    z, g = np.broadcast_arrays(np.asarray(zenith_deg, float),
                               np.asarray(solar_azimuth_deg, float))
    if (not np.isfinite(z).all() or not np.isfinite(g).all()
            or np.any((z < 0) | (z > 180)) or np.any((g < 0) | (g >= 360))):
        raise ValueError('Invalid solar ephemeris')
    daylight = z < 90.
    if np.any(daylight & ((g < AZIMUTH_MIN_DEG) | (g > AZIMUTH_MAX_DEG))):
        raise ValueError('Daylight sun outside mechanical domain; site/bounds must be reviewed')


def _validate_action_scale(value, name, maximum, default):
    """Validate one normalized relative-action scale in degrees per step."""
    if value is None:
        value = default
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be a positive finite scalar')
    try:
        scale = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must be a positive finite scalar') from exc
    if not np.isfinite(scale) or not 0.0 < scale <= float(maximum):
        raise ValueError(f'{name} must be in (0, {maximum}] degrees')
    return scale


def requested_delta_from_action(actions, *, max_delta_tilt_deg=None,
                                max_delta_azimuth_deg=None):
    """Convert normalized action coordinates into requested angular increments.

    These are the commanded increments before mechanical end-stop clipping.
    The action is dimensionless; each axis is scaled by its configured
    maximum movement per control step.
    """
    a = np.asarray(actions, dtype=np.float64)
    if (a.ndim < 1 or a.shape[-1] != ACTION_DIM
            or not np.isfinite(a).all() or np.any(np.abs(a) > 1.0)):
        raise ValueError('Actions must be finite and inside [-1, 1]')
    tilt_scale = _validate_action_scale(
        max_delta_tilt_deg, 'max_delta_tilt_deg',
        TILT_MAX_DEG - TILT_MIN_DEG, DEFAULT_ACTION_DELTA_TILT_DEG)
    azimuth_scale = _validate_action_scale(
        max_delta_azimuth_deg, 'max_delta_azimuth_deg',
        AZIMUTH_MAX_DEG - AZIMUTH_MIN_DEG, DEFAULT_ACTION_DELTA_AZIMUTH_DEG)
    return tilt_scale * a[..., 0], azimuth_scale * a[..., 1]


def target_orientation_from_action(current_tilt_deg, current_azimuth_deg, actions,
                                   *, max_delta_tilt_deg=None,
                                   max_delta_azimuth_deg=None):
    """Apply a normalized relative movement action to the current panel pose.

    Each coordinate requests a fraction of the configured maximum per-step
    angular displacement. Mechanical boundaries clip only infeasible outward
    motion; azimuth follows the direct bounded mechanical path and never wraps.
    Returned deltas are the physically executed displacements.
    """
    requested_tilt, requested_azimuth = requested_delta_from_action(
        actions, max_delta_tilt_deg=max_delta_tilt_deg,
        max_delta_azimuth_deg=max_delta_azimuth_deg)
    old_tilt, old_azimuth = _validate_pose(current_tilt_deg, current_azimuth_deg)
    try:
        old_tilt, old_azimuth, requested_tilt, requested_azimuth = np.broadcast_arrays(
            old_tilt, old_azimuth, requested_tilt, requested_azimuth)
    except ValueError as exc:
        raise ValueError('Current pose and action batch shapes are incompatible') from exc
    target_tilt = np.clip(old_tilt + requested_tilt, TILT_MIN_DEG, TILT_MAX_DEG)
    target_azimuth = np.clip(
        old_azimuth + requested_azimuth, AZIMUTH_MIN_DEG, AZIMUTH_MAX_DEG)
    target_tilt = np.where(np.abs(target_tilt-old_tilt) <= 1e-12, old_tilt, target_tilt)
    target_azimuth = np.where(np.abs(target_azimuth-old_azimuth) <= 1e-12, old_azimuth, target_azimuth)
    delta_tilt = target_tilt - old_tilt
    delta_azimuth = target_azimuth - old_azimuth
    if np.ndim(target_tilt) == 0:
        return tuple(map(float, (target_tilt, target_azimuth, delta_tilt, delta_azimuth)))
    return target_tilt, target_azimuth, delta_tilt, delta_azimuth


def action_for_target_orientation(current_tilt_deg, current_azimuth_deg,
                                  target_tilt_deg, target_azimuth_deg,
                                  *, max_delta_tilt_deg=None,
                                  max_delta_azimuth_deg=None):
    """Encode the one-step reachable movement toward a physical target.

    A distant target is converted to the maximum feasible signed movement for
    the next control interval. This is the inverse of the relative action map
    on the reachable interior and yields zero for a hold command.
    """
    b, g = _validate_pose(current_tilt_deg, current_azimuth_deg)
    tb, tg = _validate_pose(target_tilt_deg, target_azimuth_deg)
    b, g, tb, tg = np.broadcast_arrays(b, g, tb, tg)
    tilt_scale = _validate_action_scale(
        max_delta_tilt_deg, 'max_delta_tilt_deg',
        TILT_MAX_DEG - TILT_MIN_DEG, DEFAULT_ACTION_DELTA_TILT_DEG)
    azimuth_scale = _validate_action_scale(
        max_delta_azimuth_deg, 'max_delta_azimuth_deg',
        AZIMUTH_MAX_DEG - AZIMUTH_MIN_DEG, DEFAULT_ACTION_DELTA_AZIMUTH_DEG)
    delta_tilt = np.clip(tb - b, -tilt_scale, tilt_scale)
    delta_azimuth = np.clip(tg - g, -azimuth_scale, azimuth_scale)
    return np.stack((delta_tilt / tilt_scale,
                     delta_azimuth / azimuth_scale), axis=-1)


def hold_action(current_tilt_deg, current_azimuth_deg):
    """The zero relative action holds every valid panel orientation."""
    return action_for_target_orientation(current_tilt_deg, current_azimuth_deg,
                                         current_tilt_deg, current_azimuth_deg)


def solar_features(zenith, solar_azimuth):
    z = np.asarray(zenith, dtype=float)
    a = np.asarray(solar_azimuth, dtype=float)
    if not np.isfinite(z).all() or not np.isfinite(a).all() or np.any((z<0)|(z>180)):
        raise ValueError('Invalid solar geometry')
    return np.concatenate((z[..., None]/180., circular(a)), axis=-1).astype(np.float32)


def check_batch(states):
    x = np.asarray(states, dtype=np.float32)
    if x.ndim < 1 or x.shape[-1] != STATE_DIM or not np.isfinite(x).all():
        raise ValueError('Expected finite geometry10 observation(s)')
    if np.any(x<LOW-1e-5) or np.any(x>HIGH+1e-5):
        raise ValueError('Geometry10 observation outside physical bounds')
    for block in (PANEL_AZ, slice(7,9)):
        if not np.allclose(np.linalg.norm(x[...,block], axis=-1), 1., atol=2e-5, rtol=0):
            raise ValueError('Invalid azimuth unit-circle encoding')
    decode_panel_azimuth(x[..., PANEL_AZ])
    return x


def build(dni, dhi, power, tilt, panel_azimuth, zenith, solar_azimuth, tau):
    raw = np.array([dni,dhi,power,tilt,panel_azimuth,zenith,solar_azimuth,tau], dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError('Nonfinite physical observation')
    _validate_pose(tilt, panel_azimuth)
    # Synthetic reward reconstructs power from the normalized state. Never
    # silently saturate actual power, which would make that reconstruction biased.
    if not 0 <= power <= POWER_NORM:
        raise ValueError(f"DC power {power} W outside geometry10 normalization range [0,{POWER_NORM}]")
    obs = np.array([np.clip(dni/IRRADIANCE_NORM,0,1),np.clip(dhi/IRRADIANCE_NORM,0,1),
                    power/POWER_NORM,tilt/90., *circular(panel_azimuth),
                    *solar_features(zenith,solar_azimuth),tau], dtype=np.float32)
    return check_batch(obs)


def weather_features(states):
    return check_batch(states)[..., list(WEATHER_INPUTS)].astype(np.float32)


def angular_rmse_deg(a,b):
    d = (azimuth(a)-azimuth(b)+180.)%360.-180.
    return float(np.sqrt(np.mean(d*d)))


def pose_transition(states, actions, horizon, *, max_delta_tilt_deg=None,
                    max_delta_azimuth_deg=None):
    # Exact boundary pose after normalized relative movement and mechanical clipping.
    x = check_batch(states)
    a = np.asarray(actions, dtype=np.float32)
    if (x.ndim != 2 or a.shape != (len(x), ACTION_DIM)
            or not np.isfinite(a).all() or np.any(np.abs(a) > 1.0)):
        raise ValueError("Invalid geometry10 action batch")
    if (not np.isfinite(horizon) or horizon <= 0 or np.any(x[:, TAU] <= 0)):
        raise ValueError("Invalid horizon or terminal starting state")
    old_tilt = x[:, 3].astype(float) * 90.0
    old_azimuth = decode_panel_azimuth(x[:, PANEL_AZ])
    new_tilt, new_azimuth, delta_tilt, delta_azimuth = target_orientation_from_action(
        old_tilt, old_azimuth, a,
        max_delta_tilt_deg=max_delta_tilt_deg,
        max_delta_azimuth_deg=max_delta_azimuth_deg)
    remaining = np.rint(x[:, TAU].astype(float) * horizon).astype(int)
    if (np.any(remaining < 1) or np.any(remaining > horizon)
            or not np.allclose(x[:, TAU], remaining / horizon, atol=2e-6, rtol=0)):
        raise ValueError("Remaining time does not match finite-horizon grid")
    tau = (remaining - 1) / horizon
    return (new_tilt / 90.0, circular(new_azimuth), tau,
            delta_tilt, delta_azimuth, remaining == 1)


class SolarContext:
    """Cache ephemeris only; never read future meteorological/power observations.

    Uses the physical environment's own scenario date, clock grid, location and
    pvlib solar position convention. One-step rollouts require the originating
    real replay scenario ID. No context is added to the actor observation.
    """
    def __init__(self, reference_env):
        self.env=reference_env.unwrapped
        self.horizon=int(reference_env.horizon)
        self.cache={}

    def grid(self,sid):
        sid=str(sid)
        if sid not in self.cache:
            from mbpo.env.nsrdb_weather import scenario_episode_date
            if sid not in self.env._nsrdb_by_id:
                raise ValueError(f'Unknown geometry scenario {sid!r}')
            date=scenario_episode_date(self.env._nsrdb_by_id[sid],tz=self.env.location.tz)
            times=self.env._build_times(date)
            if len(times)!=self.horizon+1:
                raise ValueError('Ephemeris grid and episode horizon differ')
            sp=self.env.location.get_solarposition(times)
            self.cache[sid]=solar_features(sp['zenith'].to_numpy(),sp['azimuth'].to_numpy())
        return self.cache[sid]

    def next(self,states,scenario_ids):
        x=check_batch(states)
        if x.ndim!=2 or scenario_ids is None or len(scenario_ids)!=len(x):
            raise ValueError('One scenario ID per synthetic state is mandatory')
        remain=np.rint(x[:,TAU].astype(float)*self.horizon).astype(int)
        if np.any(remain<1) or np.any(remain>self.horizon) or not np.allclose(x[:,TAU],remain/self.horizon,atol=2e-6,rtol=0):
            raise ValueError('Invalid synthetic episode clock')
        step=self.horizon-remain
        ids=np.asarray(scenario_ids,dtype=str)
        if ids.shape!=(len(x),):
            raise ValueError("Scenario IDs must be a one-dimensional sequence aligned with replay rows")
        result=np.empty((len(x),3),dtype=np.float32)
        for sid in np.unique(ids):
            mask=ids==sid
            grid=self.grid(sid)
            if not np.allclose(x[mask,SOLAR],grid[step[mask]],atol=3e-5,rtol=0):
                raise ValueError(f'Current replay solar geometry inconsistent with scenario/time: {sid}')
            result[mask]=grid[step[mask]+1]
        return result
