"""Finite-history feature extraction for native SAC; no persistent RNN state.

The simulator and the per-frame observation contract are unchanged. Standard
Gymnasium FrameStackObservation supplies causal history to both collection and
physical evaluation. Native SB3 owns replay, losses and all parameter updates.
"""
from copy import deepcopy
import numpy as np
import torch
from torch import nn
import gymnasium as gym
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from .env import (THERMAL6_SOLAR_RELATIVE, PVEnv, policy_bounds, policy_features,
                  check_policy_observation)
from mbpo.env.simulation_clock import CLOCK


WEATHER_NAMES = ('dni_norm', 'dhi_norm', 'ghi_norm')


def normalize_encoder(mode, encoder=None):
    """None is the legacy instantaneous MLP, with unchanged serialized spec."""
    if encoder is None:
        return None
    if (not isinstance(encoder, dict) or set(encoder) !=
            {'type', 'window_size', 'hidden_size', 'padding_type'} or
            encoder['type'] != 'weather_gru' or encoder['padding_type'] != 'reset' or
            type(encoder['window_size']) is not int or not 2 <= encoder['window_size'] <= CLOCK.periods or
            type(encoder['hidden_size']) is not int or encoder['hidden_size'] <= 0):
        raise ValueError('Invalid policy encoder contract')
    if mode != THERMAL6_SOLAR_RELATIVE:
        raise ValueError('Weather GRU requires thermal6_solar_relative standalone SAC')
    return deepcopy(encoder)


def policy_input_bounds(mode, encoder=None):
    encoder = normalize_encoder(mode, encoder)
    low, high = policy_bounds(mode)
    if encoder is not None:
        n = encoder['window_size']
        low, high = np.repeat(low[None, :], n, axis=0), np.repeat(high[None, :], n, axis=0)
    return low, high


def check_policy_input(observation, mode, encoder=None):
    """Validate complete single or batched policy inputs, including all frames."""
    encoder = normalize_encoder(mode, encoder)
    x = check_policy_observation(observation, mode)
    shape = policy_input_bounds(mode, encoder)[0].shape
    if x.ndim not in (len(shape), len(shape)+1) or x.shape[-len(shape):] != shape:
        raise ValueError(f'Policy input must have shape {shape} (optionally batched)')
    return x


def wrap_policy_environment(env, mode, encoder=None):
    encoder = normalize_encoder(mode, encoder)
    if encoder is None:
        return env
    if not isinstance(env, PVEnv) or env.observation_mode != mode:
        raise ValueError('Temporal encoder requires the original PVEnv adapter')
    wrapped = gym.wrappers.FrameStackObservation(
        env, stack_size=encoder['window_size'], padding_type=encoder['padding_type'])
    low, high = policy_input_bounds(mode, encoder)
    if (wrapped.observation_space.shape != low.shape or
            not np.array_equal(wrapped.observation_space.low, low) or
            not np.array_equal(wrapped.observation_space.high, high)):
        raise ValueError('Frame stack observation contract mismatch')
    return wrapped


class TemporalEvaluationEnv:
    """Retain the legacy physical rollout interface and use the exact same
    PVEnv/FrameStackObservation as training. Never step the simulator twice.
    A new instance is constructed per rollout; reset always clears the stack.
    """
    def __init__(self, physical, mode, encoder):
        self.physical = physical
        self.observation_mode = mode
        self.policy_encoder = normalize_encoder(mode, encoder)
        if self.policy_encoder is None:
            raise ValueError('Temporal evaluation requires a temporal encoder')
        self.adapter = PVEnv(physical, observation_mode=mode)
        self.wrapped = wrap_policy_environment(self.adapter, mode, self.policy_encoder)
        self._policy_observation = None

    def __getattr__(self, name):
        return getattr(self.physical, name)

    def _capture(self, observation):
        self._policy_observation = check_policy_input(
            observation, self.observation_mode, self.policy_encoder).copy()
        return self.adapter.last_physical_observation.copy()

    def reset(self, scenario_id=None, realization_id=None):
        self._policy_observation = None
        obs, _ = self.wrapped.reset(options=dict(scenario_id=scenario_id, realization_id=realization_id))
        return self._capture(obs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.wrapped.step(action)
        if truncated:
            raise RuntimeError('Unexpected truncated temporal evaluation')
        return self._capture(obs), reward, terminated, info

    def observation_for(self, policy, physical_observation):
        if (self._policy_observation is None or policy.observation_mode != self.observation_mode or
                policy.policy_encoder != self.policy_encoder or
                getattr(self.physical, 'steps', self.adapter.steps) != self.adapter.steps or
                not np.array_equal(physical_observation, self.adapter.last_physical_observation)):
            raise RuntimeError('Temporal policy and current evaluation boundary disagree')
        return self._policy_observation.copy()


def evaluation_environment(policy, physical):
    encoder = getattr(policy, 'policy_encoder', None)
    if encoder is None:
        return physical
    env = TemporalEvaluationEnv(physical, policy.observation_mode, encoder)
    if getattr(policy, 'critic_architecture', None) == 'dueling':
        policy.check_motion_scales(env.adapter)
    return env


class WeatherGRUExtractor(BaseFeaturesExtractor):
    """Map [batch, history, 10] to [batch, 10 + hidden_size].

    The current 10 features bypass the GRU. Only DNI/DHI/GHI history is encoded.
    No hidden state survives forward(), so arbitrary replay samples are valid.
    """
    def __init__(self, observation_space: gym.spaces.Box, feature_names, hidden_size=8):
        if not isinstance(observation_space, gym.spaces.Box):
            raise ValueError('Weather GRU requires a Box observation space')
        shape = observation_space.shape
        names = tuple(feature_names)
        if (len(shape) != 2 or
                shape[0] < 2 or shape[1] != len(names) or
                names != tuple(policy_features(THERMAL6_SOLAR_RELATIVE)) or
                type(hidden_size) is not int or hidden_size <= 0):
            raise ValueError('Invalid WeatherGRUExtractor observation contract')
        super().__init__(observation_space, features_dim=shape[1]+hidden_size)
        self.register_buffer('weather_indices', torch.tensor(
            [names.index(name) for name in WEATHER_NAMES], dtype=torch.long))
        self.gru = nn.GRU(len(WEATHER_NAMES), hidden_size, num_layers=1,
                          batch_first=True, dropout=0., bidirectional=False)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        current = observations[:, -1, :]
        _, hidden = self.gru(observations.index_select(-1, self.weather_indices))
        return torch.cat((current, hidden[-1]), dim=-1)


def encoder_policy_kwargs(mode, encoder):
    encoder = normalize_encoder(mode, encoder)
    if encoder is None:
        return {}
    return dict(features_extractor_class=WeatherGRUExtractor,
                features_extractor_kwargs=dict(feature_names=list(policy_features(mode)),
                                               hidden_size=encoder['hidden_size']),
                share_features_extractor=False)


def check_model_encoder(model, mode, encoder):
    """Reject archives with different encoders even when input shape matches."""
    encoder = normalize_encoder(mode, encoder)
    if encoder is None:
        return
    extractors = [m.features_extractor for m in (model.actor, model.critic, model.critic_target)]
    expected_indices = [policy_features(mode).index(name) for name in WEATHER_NAMES]
    if (len({id(x) for x in extractors}) != 3 or
            any(type(x) is not WeatherGRUExtractor or
                x.features_dim != len(policy_features(mode))+encoder['hidden_size'] or
                x.gru.hidden_size != encoder['hidden_size'] or
                x.weather_indices.detach().cpu().tolist() != expected_indices
                for x in extractors)):
        raise ValueError('Native archive GRU extractor contract mismatch')
