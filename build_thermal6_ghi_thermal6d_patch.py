#!/usr/bin/env python3
# Build a Git-compatible Thermal6+GHI patch for the exact Thermal6D branch.
# Run from the mbpo_custom repository root:
#   python build_thermal6_ghi_thermal6d_patch.py --check
#   python build_thermal6_ghi_thermal6d_patch.py --diff
from __future__ import annotations

import argparse
import difflib
import hashlib
from pathlib import Path
import subprocess
import sys

EXPECTED_BRANCH = "Thermal6D"
EXPECTED_COMMIT = "3a6642fd8b06315f83a812f3d08b8748c9c6e2c1"
PATCH_NAME = "thermal6_ghi_thermal6d.patch"
TARGET_FILES = (
    "SB3_workspace/env.py",
    "SAC_workspace/src/config/config.py",
    "SAC_workspace/src/training/experiment_protocol.py",
    "SB3_workspace/policy.py",
    "SB3_workspace/workflow.py",
    "MBPO_workspace/src/trainer.py",
    "MBPO_workspace/workflows/08_monte_carlo_train.py",
    "PV_experiments/train.py",
    "PV_experiments/single_day.py",
)
NEW_FILES = (
    "SB3_workspace/tests/test_thermal6_ghi_mode.py",
    "SAC_workspace/tests/test_thermal6_ghi_config.py",
)


def git(*args):
    p = subprocess.run(["git", *args], text=True, capture_output=True)
    if p.returncode:
        raise RuntimeError(p.stderr.strip() or f"git {' '.join(args)} failed")
    return p.stdout.strip()


def replace_once(source, old, new, label):
    n = source.count(old)
    if n != 1:
        raise RuntimeError(f"{label}: expected exactly one anchor, found {n}")
    return source.replace(old, new, 1)


def read(root, rel):
    path = root / rel
    if not path.is_file():
        raise FileNotFoundError(f"Missing source file: {rel}")
    return path.read_text(encoding="utf-8")


def build_updates(root):
    updates = {}

    # Policy projection: seven policy features, ten physical simulator features.
    rel = "SB3_workspace/env.py"
    s = read(root, rel)
    s = replace_once(
        s,
        "from mbpo.geometry10 import LOW, HIGH, STATE_DIM, ACTION_DIM, TAU, PANEL_AZ, check_batch, decode_panel_azimuth, POWER_NORM",
        "from mbpo.geometry10 import LOW, HIGH, STATE_DIM, ACTION_DIM, TAU, PANEL_AZ, check_batch, decode_panel_azimuth, POWER_NORM, FEATURE_NAMES, IRRADIANCE_NORM",
        rel + " imports",
    )
    old = '''# Policy observation contracts. The physical simulator always keeps Geometry10.
THERMAL6 = 'thermal6'
THERMAL6_FEATURES = ('dni_norm', 'dhi_norm', 'power_norm', 'panel_tilt_norm',
                     'panel_azimuth_bounded_norm', 'cell_temperature_norm')
# Affine, invertible normalization in Celsius, not a physical temperature clamp.
THERMAL6_TEMP_OFFSET_C = 25.0
THERMAL6_TEMP_SCALE_C = 100.0
THERMAL6_LOW = np.array([0., 0., 0., 0., -1., -np.inf], dtype=np.float32)
THERMAL6_HIGH = np.array([1., 1., 1., 1., 1., np.inf], dtype=np.float32)


def policy_bounds(mode):
    if mode == 'geometry10':
        return LOW, HIGH
    if mode == THERMAL6:
        return THERMAL6_LOW, THERMAL6_HIGH
    raise ValueError(f'Unknown policy observation mode: {mode!r}')


def check_policy_observation(observation, mode):
    if mode == 'geometry10':
        return check_batch(observation)
    low, high = policy_bounds(mode)
    x = np.asarray(observation, dtype=np.float32)
    if x.ndim < 1 or x.shape[-1] != len(low) or not np.isfinite(x).all():
        raise ValueError('Invalid Thermal6 observation shape or nonfinite value')
    if np.any(x < low - 1e-5) or np.any(x > high + 1e-5):
        raise ValueError('Thermal6 observation outside bounds')
    return x


def project_policy_observation(physical, observation, mode):
    x = check_batch(observation)
    if mode == 'geometry10':
        return x
    if mode != THERMAL6 or x.shape != (STATE_DIM,):
        raise ValueError('Thermal6 projection requires one current physical observation')
    from mbpo.geometry10 import AZIMUTH_CENTER_DEG, AZIMUTH_HALF_RANGE_DEG
    base = physical.unwrapped
    if getattr(base, 'power_model', None) != 'pvwatts_sapm':
        raise ValueError('Thermal6 requires the physical PVWatts/SAPM cell-temperature backend')
    result = getattr(base, '_last_power_result', None)
    temp = getattr(result, 'cell_temperature_c', None)
    if temp is None or not np.isfinite(temp):
        raise ValueError('Thermal6 requires finite current-boundary cell temperature')
    if not np.isclose(float(result.power_w), float(x[2])*POWER_NORM, rtol=2e-6, atol=2e-4):
        raise ValueError('Cell temperature and boundary power are not synchronized')
    az = (float(decode_panel_azimuth(x[PANEL_AZ])) - AZIMUTH_CENTER_DEG) / AZIMUTH_HALF_RANGE_DEG
    y = np.array([*x[:4], az, (float(temp)-THERMAL6_TEMP_OFFSET_C)/THERMAL6_TEMP_SCALE_C], dtype=np.float32)
    return check_policy_observation(y, mode)


def observation_for_policy(policy, physical, observation):
    mode = getattr(policy, 'observation_mode', 'geometry10')
    if mode == 'geometry10':
        return observation  # preserve the original evaluator interface
    return project_policy_observation(physical, observation, mode)
'''
    new = '''# Policy observation contracts. The physical simulator always keeps Geometry10.
THERMAL6 = 'thermal6'
THERMAL6_GHI = 'thermal6_ghi'
THERMAL6_FEATURES = ('dni_norm', 'dhi_norm', 'power_norm', 'panel_tilt_norm',
                     'panel_azimuth_bounded_norm', 'cell_temperature_norm')
THERMAL6_GHI_FEATURES = THERMAL6_FEATURES + ('ghi_norm',)
# Affine, invertible normalizations; neither temperature nor GHI is clipped.
THERMAL6_TEMP_OFFSET_C = 25.0
THERMAL6_TEMP_SCALE_C = 100.0
THERMAL6_GHI_NORM = IRRADIANCE_NORM
THERMAL6_LOW = np.array([0., 0., 0., 0., -1., -np.inf], dtype=np.float32)
THERMAL6_HIGH = np.array([1., 1., 1., 1., 1., np.inf], dtype=np.float32)
THERMAL6_GHI_LOW = np.array([0., 0., 0., 0., -1., -np.inf, 0.], dtype=np.float32)
THERMAL6_GHI_HIGH = np.array([1., 1., 1., 1., 1., np.inf, np.inf], dtype=np.float32)


def policy_bounds(mode):
    if mode == 'geometry10':
        return LOW, HIGH
    if mode == THERMAL6:
        return THERMAL6_LOW, THERMAL6_HIGH
    if mode == THERMAL6_GHI:
        return THERMAL6_GHI_LOW, THERMAL6_GHI_HIGH
    raise ValueError(f'Unknown policy observation mode: {mode!r}')


def policy_features(mode):
    if mode == 'geometry10':
        return FEATURE_NAMES
    if mode == THERMAL6:
        return THERMAL6_FEATURES
    if mode == THERMAL6_GHI:
        return THERMAL6_GHI_FEATURES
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
    return x


def project_policy_observation(physical, observation, mode):
    x = check_batch(observation)
    if mode == 'geometry10':
        return x
    if mode not in (THERMAL6, THERMAL6_GHI) or x.shape != (STATE_DIM,):
        raise ValueError(f'{mode} projection requires one current physical observation')
    from mbpo.geometry10 import AZIMUTH_CENTER_DEG, AZIMUTH_HALF_RANGE_DEG
    base = physical.unwrapped
    if getattr(base, 'power_model', None) != 'pvwatts_sapm':
        raise ValueError('Thermal6-family modes require the physical PVWatts/SAPM backend')
    result = getattr(base, '_last_power_result', None)
    temp = getattr(result, 'cell_temperature_c', None)
    if temp is None or not np.isfinite(temp):
        raise ValueError('Thermal6-family modes require finite current-boundary cell temperature')
    if not np.isclose(float(result.power_w), float(x[2])*POWER_NORM, rtol=2e-6, atol=2e-4):
        raise ValueError('Cell temperature and boundary power are not synchronized')
    az = (float(decode_panel_azimuth(x[PANEL_AZ])) - AZIMUTH_CENTER_DEG) / AZIMUTH_HALF_RANGE_DEG
    values = [*x[:4], az, (float(temp)-THERMAL6_TEMP_OFFSET_C)/THERMAL6_TEMP_SCALE_C]
    if mode == THERMAL6_GHI:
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
    return check_policy_observation(np.asarray(values, dtype=np.float32), mode)


def observation_for_policy(policy, physical, observation):
    mode = getattr(policy, 'observation_mode', 'geometry10')
    if mode == 'geometry10':
        return observation  # preserve the original evaluator interface
    return project_policy_observation(physical, observation, mode)
'''
    s = replace_once(s, old, new, rel + " observation contract")
    old_step = '''        if self.observation_mode == THERMAL6:
            temp = info.get("cell_temperature_c")
            if (temp is None or not np.isfinite(temp) or not np.isclose(
                    policy_obs[5], (float(temp)-THERMAL6_TEMP_OFFSET_C)/THERMAL6_TEMP_SCALE_C,
                    rtol=2e-6, atol=1e-6)):
                raise RuntimeError("Thermal6 next observation disagrees with boundary temperature metadata")
'''
    new_step = '''        if self.observation_mode in (THERMAL6, THERMAL6_GHI):
            temp = info.get("cell_temperature_c")
            if (temp is None or not np.isfinite(temp) or not np.isclose(
                    policy_obs[5], (float(temp)-THERMAL6_TEMP_OFFSET_C)/THERMAL6_TEMP_SCALE_C,
                    rtol=2e-6, atol=1e-6)):
                raise RuntimeError("Thermal6 next observation disagrees with boundary temperature metadata")
        if self.observation_mode == THERMAL6_GHI:
            ghi = info.get("ghi_wm2")
            if (ghi is None or not np.isfinite(ghi) or ghi < 0.0 or not np.isclose(
                    policy_obs[6], float(ghi)/THERMAL6_GHI_NORM,
                    rtol=2e-6, atol=1e-7)):
                raise RuntimeError("Thermal6+GHI next observation disagrees with boundary weather GHI")
'''
    updates[rel] = replace_once(s, old_step, new_step, rel + " step synchronization")

    # Configuration: activate the 7D mode, require NSRDB, preserve TRAINING_BLOCKS.
    rel = "SAC_workspace/src/config/config.py"
    s = read(root, rel)
    s = replace_once(
        s,
        "POLICY_OBSERVATION_MODE = 'thermal6'  # or 'thermal6' (native SAC only)",
        "POLICY_OBSERVATION_MODE = 'thermal6_ghi'  # seven-feature native-SAC policy; physical MDP remains Geometry10",
        rel + " active mode",
    )
    old = '''if POLICY_OBSERVATION_MODE not in ('geometry10', 'thermal6'):
        raise ValueError('Unknown policy observation mode')
    if POLICY_OBSERVATION_MODE == 'thermal6':
        if power_model != 'pvwatts_sapm':
            raise ValueError('Thermal6 requires PVWatts/SAPM')
        algo['policy_observation_mode'] = POLICY_OBSERVATION_MODE'''
    new = '''if POLICY_OBSERVATION_MODE not in ('geometry10', 'thermal6', 'thermal6_ghi'):
        raise ValueError('Unknown policy observation mode')
    if POLICY_OBSERVATION_MODE in ('thermal6', 'thermal6_ghi'):
        if power_model != 'pvwatts_sapm':
            raise ValueError('Thermal6-family modes require PVWatts/SAPM')
        algo['policy_observation_mode'] = POLICY_OBSERVATION_MODE
    if POLICY_OBSERVATION_MODE == 'thermal6_ghi':
        for env_name, env in (('training', nsrdb), ('evaluation', eval_env)):
            if env.get('weather_source') != 'nsrdb_multiyear':
                raise ValueError(
                    f'Thermal6+GHI requires NSRDB multiyear weather for {env_name}')'''
    updates[rel] = replace_once(s, old, new, rel + " mode validation")

    # Metadata: avoid hard-coding the six Thermal6 feature names for a 7D run.
    rel = "SAC_workspace/src/training/experiment_protocol.py"
    s = read(root, rel)
    old = (
        'from SB3_workspace.env import policy_bounds, THERMAL6_FEATURES\n'
        '        metadata["policy_observation_mode"] = policy_observation_mode\n'
        '        metadata["policy_state_dim"] = len(policy_bounds(policy_observation_mode)[0])\n'
        '        metadata["policy_observation_features"] = list(THERMAL6_FEATURES)'
    )
    new = (
        'from SB3_workspace.env import policy_bounds, policy_features\n'
        '        metadata["policy_observation_mode"] = policy_observation_mode\n'
        '        metadata["policy_state_dim"] = len(policy_bounds(policy_observation_mode)[0])\n'
        '        metadata["policy_observation_features"] = list(policy_features(policy_observation_mode))'
    )
    updates[rel] = replace_once(s, old, new, rel + " metadata feature names")

    # Existing guards already block all reduced modes from MBPO; wording only.
    message_replacements = (
        ("SB3_workspace/policy.py",
         'raise ValueError("Thermal6 does not support synthetic replay")',
         'raise ValueError("Thermal6-family modes do not support synthetic replay; MBPO remains Geometry10-only")'),
        ("SB3_workspace/workflow.py",
         'raise ValueError("Thermal6 is SAC-only; the current MBPO ensemble cannot predict cell temperature")',
         'raise ValueError("Thermal6-family modes are SAC-only; the current MBPO ensemble does not predict cell temperature")'),
        ("MBPO_workspace/src/trainer.py",
         "raise ValueError('Thermal6 is SAC-only; MBPO requires Geometry10')",
         "raise ValueError('Thermal6-family modes are SAC-only; MBPO requires Geometry10')"),
        ("MBPO_workspace/workflows/08_monte_carlo_train.py",
         'parser.error("Thermal6 is SAC-only; MBPO requires Geometry10")',
         'parser.error("Thermal6-family modes are SAC-only; MBPO requires Geometry10")'),
        ("PV_experiments/train.py",
         "raise ValueError('Thermal6 is SAC-only. Use the native standalone SAC trainer; paired MBPO requires Geometry10.')",
         "raise ValueError('Thermal6-family modes are SAC-only. Use the native standalone SAC trainer; paired MBPO requires Geometry10.')"),
    )
    for rel, old, new in message_replacements:
        s = read(root, rel)
        updates[rel] = replace_once(s, old, new, rel + " MBPO guard wording")

    # The critic daylight filter needs physical zenith separately: policy index 6 is GHI.
    rel = "PV_experiments/single_day.py"
    s = read(root, rel)
    s = replace_once(
        s,
        "from mbpo.geometry10 import hold_action, action_for_target_orientation",
        "from mbpo.geometry10 import hold_action, action_for_target_orientation, IRRADIANCE_NORM",
        rel + " shared irradiance normalization",
    )
    s = replace_once(
        s,
        "states.append((*pair,float(obs[6])) if len(state_for_q)==6 else pair)",
        "if method=='sac' and getattr(agent,'observation_mode','geometry10')!='geometry10':\n"
        "                states.append((*pair,float(obs[6])))\n"
        "            else:\n"
        "                states.append(pair)",
        rel + " critic daylight context",
    )
    s = replace_once(
        s,
        "solar_zenith_deg=float(i['solar_zenith_deg']),solar_azimuth_deg=float(i['solar_azimuth_deg'])))",
        "solar_zenith_deg=float(i['solar_zenith_deg']),solar_azimuth_deg=float(i['solar_azimuth_deg']),\n"
        "              ghi_wm2=float(i['ghi_wm2']),ghi_norm=float(i['ghi_wm2'])/IRRADIANCE_NORM))",
        rel + " GHI trajectory columns",
    )
    updates[rel] = s

    # New regression tests.
    test_rel = "SB3_workspace/tests/test_thermal6_ghi_mode.py"
    if (root / test_rel).exists():
        raise FileExistsError(f"Refusing to overwrite: {test_rel}")
    updates[test_rel] = r'''# Thermal6+GHI: projection, synchronization, native replay and diagnostics.
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from mbpo.geometry10 import IRRADIANCE_NORM, POWER_NORM, build
from SB3_workspace.env import (
    THERMAL6_GHI, THERMAL6_GHI_FEATURES, THERMAL6_GHI_NORM, PVEnv,
    policy_bounds, policy_features, project_policy_observation,
)
from SB3_workspace.policy import NativePolicy
from SB3_workspace.tests.test_native_runtime import Physical


def projection_fixture(ghi=1200.0):
    base = SimpleNamespace(
        power_model="pvwatts_sapm",
        _last_power_result=SimpleNamespace(power_w=100.0, cell_temperature_c=45.0),
        _current_weather=lambda: {"ghi": ghi},
    )
    return SimpleNamespace(unwrapped=base)


def test_projection_uses_current_weather_ghi_and_does_not_clip():
    physical = projection_fixture(1200.0)
    x = build(500, 100, 100, 45, 180, 60, 90, 1.0)
    other_solar_context = build(500, 100, 100, 45, 180, 80, 250, 0.0)
    y = project_policy_observation(physical, x, THERMAL6_GHI)
    np.testing.assert_allclose(y, [0.25, 0.05, 0.05, 0.5, 0.0, 0.2, 0.6], atol=1e-6)
    np.testing.assert_array_equal(y, project_policy_observation(physical, other_solar_context, THERMAL6_GHI))
    assert y.dtype == np.float32 and y.shape == (7,)
    assert THERMAL6_GHI_NORM == IRRADIANCE_NORM
    assert policy_features(THERMAL6_GHI) == THERMAL6_GHI_FEATURES
    low, high = policy_bounds(THERMAL6_GHI)
    assert low.shape == high.shape == (7,) and np.isinf(high[6])
    assert project_policy_observation(projection_fixture(2400.0), x, THERMAL6_GHI)[6] == pytest.approx(1.2)


@pytest.mark.parametrize("ghi", [-1.0, float("nan"), float("inf")])
def test_projection_rejects_invalid_ghi(ghi):
    x = build(500, 100, 100, 45, 180, 60, 90, 1.0)
    with pytest.raises(ValueError, match="GHI"):
        project_policy_observation(projection_fixture(ghi), x, THERMAL6_GHI)


def test_projection_rejects_missing_weather_interface():
    x = build(500, 100, 100, 45, 180, 60, 90, 1.0)
    base = SimpleNamespace(
        power_model="pvwatts_sapm",
        _last_power_result=SimpleNamespace(power_w=100.0, cell_temperature_c=45.0),
    )
    with pytest.raises(ValueError, match="weather row"):
        project_policy_observation(SimpleNamespace(unwrapped=base), x, THERMAL6_GHI)


class PhysicalGHI(Physical):
    power_model = "pvwatts_sapm"

    def reset(self, scenario_id=None, realization_id=None):
        state = super().reset(scenario_id=scenario_id, realization_id=realization_id)
        self.ghi = 800.0
        self._last_power_result = SimpleNamespace(
            power_w=float(state[2]) * POWER_NORM, cell_temperature_c=10.0
        )
        return state

    def _current_weather(self):
        return {"ghi": float(self.ghi)}

    def step(self, action):
        state, reward, done, info = super().step(action)
        self.ghi = 800.0 + 10.0 * self.i
        temp = 10.0 + self.i
        self._last_power_result = SimpleNamespace(
            power_w=float(state[2]) * POWER_NORM, cell_temperature_c=temp
        )
        return state, reward, done, dict(info, cell_temperature_c=temp, ghi_wm2=self.ghi)


def test_native_sac_uses_7d_actor_9d_critics_and_7d_terminal_replay():
    physical = PhysicalGHI()
    env = PVEnv(physical, observation_mode=THERMAL6_GHI)
    initial, _ = env.reset()
    assert initial.shape == (7,) and initial[6] == pytest.approx(0.4)
    assert physical.observation_space.shape == (10,)
    assert env.observation_space.shape == (7,) and env.action_space.shape == (2,)

    agent = NativePolicy(
        env=env, observation_mode=THERMAL6_GHI, hidden_sizes=(8, 8),
        replay_size=32, start_steps=2, batch_size=2, updates_per_step=1,
    )
    assert agent.model.actor.latent_pi[0].in_features == 7
    assert agent.model.critic.q_networks[0][0].in_features == 9
    agent.model.learn(total_timesteps=3, reset_num_timesteps=False)
    rb = agent.model.replay_buffer
    assert rb.size() == 3 and rb.observations.shape[-1] == 7
    assert rb.next_observations.shape[-1] == 7 and rb.actions.shape[-1] == 2
    assert rb.next_observations[2, 0, 6] == pytest.approx(830.0 / 2000.0)
    assert agent.updates == 1

    saved = agent.state_dict()
    restored = NativePolicy(observation_mode=THERMAL6_GHI, hidden_sizes=(8, 8))
    restored.load_state_dict(saved)
    restored.load_replay_state(agent.replay_state())
    assert restored.state_dim == 7
    assert restored.model.replay_buffer.observations.shape[-1] == 7
    with pytest.raises(ValueError, match="synthetic replay"):
        NativePolicy(env=env, observation_mode=THERMAL6_GHI, mbpo_kwargs={})


def test_step_rejects_ghi_info_mismatch():
    class BadGHIPhysical(PhysicalGHI):
        def step(self, action):
            state, reward, done, info = super().step(action)
            info["ghi_wm2"] += 50.0
            return state, reward, done, info

    env = PVEnv(BadGHIPhysical(), observation_mode=THERMAL6_GHI)
    env.reset()
    with pytest.raises(RuntimeError, match="boundary weather GHI"):
        env.step(np.zeros(2, dtype=np.float32))


def test_critic_daylight_filter_uses_physical_zenith_not_policy_index_six():
    from PV_experiments.single_day import critic_grid

    class ZeroCritic:
        def __call__(self, observations, actions):
            q = torch.zeros((len(observations), 1), dtype=torch.float32)
            return q, q

    agent = SimpleNamespace(model=SimpleNamespace(critic=ZeroCritic()), device="cpu")
    state = np.array([0.2, 0.1, 0.3, 0.5, 0.0, 0.2, 0.95], dtype=np.float32)
    action = np.zeros(2, dtype=np.float32)
    assert critic_grid(agent, [(state, action, 0.2)])
    assert critic_grid(agent, [(state, action, 0.8)]) == []
'''

    test_rel = "SAC_workspace/tests/test_thermal6_ghi_config.py"
    if (root / test_rel).exists():
        raise FileExistsError(f"Refusing to overwrite: {test_rel}")
    updates[test_rel] = r'''# The new mode changes the SAC policy observation only.
from mbpo.geometry10 import ACTION_DIM, MODE, STATE_DIM
from SAC_workspace.src.config.config import POLICY_OBSERVATION_MODE, TRAINING_BLOCKS, load_config
from SAC_workspace.src.training.experiment_protocol import validate_block_settings
from SB3_workspace.env import THERMAL6_GHI, THERMAL6_GHI_FEATURES, policy_bounds, policy_features


def test_thermal6_ghi_preserves_geometry10_and_active_schedule():
    cfg = load_config(require_data=False)
    assert POLICY_OBSERVATION_MODE == THERMAL6_GHI
    assert cfg.algo["policy_observation_mode"] == THERMAL6_GHI
    assert STATE_DIM == 10 and ACTION_DIM == 2
    assert cfg.train_env["observation_mode"] == MODE == "geometry10"
    assert cfg.eval_env["observation_mode"] == MODE
    assert cfg.train_env["power_model"] == cfg.eval_env["power_model"] == "pvwatts_sapm"
    assert cfg.train_env["weather_source"] == cfg.eval_env["weather_source"] == "nsrdb_multiyear"

    low, high = policy_bounds(THERMAL6_GHI)
    assert low.shape == high.shape == (7,)
    assert policy_features(THERMAL6_GHI) == THERMAL6_GHI_FEATURES
    assert THERMAL6_GHI_FEATURES == (
        "dni_norm", "dhi_norm", "power_norm", "panel_tilt_norm",
        "panel_azimuth_bounded_norm", "cell_temperature_norm", "ghi_norm",
    )

    # Do not replace or rewrite the branch's active three-day schedule.
    assert cfg.protocol["training_blocks"] == validate_block_settings(TRAINING_BLOCKS)
    assert TRAINING_BLOCKS["focus_episodes"] == 1
    assert TRAINING_BLOCKS["rehearsal_episodes"] == 0
    assert TRAINING_BLOCKS["fixed_draw"] == 0
    assert TRAINING_BLOCKS["fixed_initial_orientation"] is True
    assert len(TRAINING_BLOCKS["focus_ids"]) == 3
'''
    return updates


def git_blob_oid(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()


def make_diff(root: Path, updates: dict[str, str]) -> str:
    chunks = []
    for rel, new_text in updates.items():
        path = root / rel
        exists = path.is_file()
        old_bytes = path.read_bytes() if exists else b""
        new_bytes = new_text.encode("utf-8")
        if old_bytes == new_bytes:
            continue
        chunks.append(f"diff --git a/{rel} b/{rel}\n")
        if exists:
            chunks.append(f"index {git_blob_oid(old_bytes)[:7]}..{git_blob_oid(new_bytes)[:7]}\n")
            old_text, from_name = old_bytes.decode("utf-8"), "a/" + rel
        else:
            chunks.append("new file mode 100644\n")
            chunks.append(f"index 0000000..{git_blob_oid(new_bytes)[:7]}\n")
            old_text, from_name = "", "/dev/null"
        chunks.extend(difflib.unified_diff(
            old_text.splitlines(keepends=True), new_text.splitlines(keepends=True),
            fromfile=from_name, tofile="b/" + rel,
        ))
    return "".join(chunks)


def validate_repository(root: Path) -> None:
    if Path(git("rev-parse", "--show-toplevel")).resolve() != root:
        raise RuntimeError("Run from the mbpo_custom repository root")
    branch, commit = git("branch", "--show-current"), git("rev-parse", "HEAD")
    if branch != EXPECTED_BRANCH or commit != EXPECTED_COMMIT:
        raise RuntimeError(
            f"Wrong source baseline: expected {EXPECTED_BRANCH}@{EXPECTED_COMMIT}; "
            f"found {branch}@{commit}. Do not force this patch onto another revision."
        )
    for rel in TARGET_FILES:
        if (subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=root).returncode
                or subprocess.run(["git", "diff", "--cached", "--quiet", "HEAD", "--", rel], cwd=root).returncode):
            raise RuntimeError(f"Target source has local changes: {rel}; commit or stash them first")
    for rel in NEW_FILES:
        if (root / rel).exists():
            raise FileExistsError(f"Refusing to overwrite existing test path: {rel}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Thermal6+GHI patch for the Thermal6D branch.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="validate anchors and Python syntax only")
    group.add_argument("--diff", action="store_true", help="write a Git-compatible patch without changing sources")
    args = parser.parse_args()
    root = Path.cwd().resolve()
    validate_repository(root)
    patch = root / PATCH_NAME
    if patch.exists():
        raise FileExistsError(f"{PATCH_NAME} already exists; move it before regenerating.")
    updates = build_updates(root)
    for rel, source in updates.items():
        if rel.endswith(".py"):
            compile(source, rel, "exec")
    diff_text = make_diff(root, updates)
    if not diff_text:
        raise RuntimeError("No changes generated; the patch may already be applied.")
    if args.check:
        print(f"CHECK PASS: {len(updates)} files validated; no files written.")
        return 0
    patch.write_text(diff_text, encoding="utf-8")
    check = subprocess.run(["git", "apply", "--check", str(patch)], cwd=root, text=True, capture_output=True)
    if check.returncode:
        patch.unlink(missing_ok=True)
        raise RuntimeError("git apply --check failed: " + (check.stderr.strip() or check.stdout.strip()))
    parsed = subprocess.run(["git", "apply", "--numstat", str(patch)], cwd=root, text=True, capture_output=True)
    if parsed.returncode:
        patch.unlink(missing_ok=True)
        raise RuntimeError("Git could not parse generated patch: " + parsed.stderr.strip())
    print(f"PATCH READY: {patch}")
    print("Source files were not modified. Apply only after reviewing the diff.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
