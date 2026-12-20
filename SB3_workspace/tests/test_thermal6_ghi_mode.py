# Thermal6+GHI: projection, synchronization, native replay and diagnostics.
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
    assert critic_grid(agent, [(state, action, 0.2, 45., 180., 5., 10.)])
    assert critic_grid(agent, [(state, action, 0.8, 45., 180., 5., 10.)]) == []
