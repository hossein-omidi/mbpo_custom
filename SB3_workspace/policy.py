# THERMAL6_MODE_V2
"""Native SAC construction, logging and serialization; no SAC equations here."""
from contextlib import contextmanager
from io import BytesIO
import numpy as np
import torch
import gymnasium as gym
import stable_baselines3 as sb3
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.logger import Logger
from stable_baselines3.common.monitor import Monitor
from mbpo.geometry10 import ACTION_SEMANTICS, STATE_DIM, ACTION_DIM, check_batch
from . import BACKEND, SB3_VERSION
from .replay import MixedReplay
from .env import policy_bounds
from .features import (normalize_encoder, policy_input_bounds, check_policy_input,
                       wrap_policy_environment, encoder_policy_kwargs, check_model_encoder)


def require_cpu_runtime(device='cpu'):
    """Require the documented CPU-only runtime; never silently fall back to CUDA."""
    resolved = torch.device(device)
    if resolved.type != 'cpu':
        raise ValueError(
            "This PV experiment workflow is CPU-only. Use --device cpu; CUDA is not supported."
        )
    if (getattr(torch.version, 'cuda', None) is not None
            or getattr(torch.version, 'hip', None) is not None):
        raise RuntimeError(
            "A GPU-enabled PyTorch build is installed. Install the CPU-only wheel "
            "from SAC_workspace/requirements-sac.txt before training."
        )
    if torch.cuda.is_available():
        raise RuntimeError("CUDA is unexpectedly available in the CPU-only PV environment")
    return resolved

class EpisodeLogger(Logger):
    """Collect native SB3 losses and read-only SAC optimization diagnostics."""
    names = {
        'train/critic_loss': 'critic_loss',
        'train/actor_loss': 'actor_loss',
        'train/ent_coef_loss': 'alpha_loss',
        'train/entropy': 'entropy',
        'train/actor_std': 'actor_std',
        'train/q_mean': 'q_mean',
        'train/target_mean': 'target_mean',
        'train/critic_grad_norm': 'critic_grad_norm',
        'train/actor_grad_norm': 'actor_grad_norm',
        'train/q_disagreement': 'q_disagreement',
    }

    def __init__(self):
        super().__init__(folder=None, output_formats=[])
        self.reset_episode()

    def reset_episode(self):
        self.episode = {v: [] for v in self.names.values()}

    def record(self, key, value, exclude=None):
        super().record(key, value, exclude)
        if key in self.names:
            val = float(value)
            if not np.isfinite(val):
                raise FloatingPointError(f'Native SB3 reported nonfinite {key}')
            self.episode[self.names[key]].append(val)

    def means(self):
        return {k: float(np.mean(v)) if v else float('nan') for k,v in self.episode.items()}


@contextmanager
def instrument_sac_training(model):
    """Observe SB3 2.7.1 SAC updates without changing replay contents or sampling."""
    if model is None:
        yield
        return

    def install(instance, name, replacement, restorers):
        had_value = name in instance.__dict__
        old_value = instance.__dict__.get(name)
        setattr(instance, name, replacement)

        def restore():
            if had_value:
                setattr(instance, name, old_value)
            else:
                try:
                    delattr(instance, name)
                except AttributeError:
                    pass
        restorers.append(restore)

    original_train = model.train
    had_train = 'train' in model.__dict__
    old_train = model.__dict__.get('train')

    def instrumented_train(*args, **kwargs):
        replay = model.replay_buffer
        actor, critic, critic_target = model.actor, model.critic, model.critic_target
        traces, active, restorers, hooks = [], [None], [], []
        original_sample = replay.sample

        def sample(*sample_args, **sample_kwargs):
            batch = original_sample(*sample_args, **sample_kwargs)
            log_ent_coef = getattr(model, 'log_ent_coef', None)
            alpha = (float(log_ent_coef.detach().exp().item())
                     if log_ent_coef is not None else float(model.ent_coef_tensor.item()))
            trace = {'batch': batch, 'alpha': alpha, 'log_probs': [], 'q': None,
                     'q_next': None, 'actor_std': None,
                     'critic_grad_norms': [], 'actor_grad_norms': [], 'q_disagreement': None}
            traces.append(trace)
            active[0] = trace
            return batch

        install(replay, 'sample', sample, restorers)

        def minimum_twin_q(output):
            if not isinstance(output, (tuple, list)) or not output:
                raise RuntimeError('Unexpected SB3 twin-critic output contract')
            return torch.cat(tuple(value.detach() for value in output), dim=1).min(
                dim=1, keepdim=True).values

        def observe_critic(_module, _inputs, output):
            trace = active[0]
            if trace is not None and trace['q'] is None:
                trace['q'] = minimum_twin_q(output)
                if not isinstance(output, (tuple, list)) or len(output) != 2:
                    raise RuntimeError('Expected exactly two SB3 critic heads')
                trace['q_disagreement'] = float(
                    (output[0].detach() - output[1].detach()).abs().mean().item())

        def observe_target(_module, _inputs, output):
            trace = active[0]
            if trace is not None and trace['q_next'] is None:
                trace['q_next'] = minimum_twin_q(output)

        original_action_log_prob = actor.action_log_prob

        def action_log_prob(observations):
            actions, log_prob = original_action_log_prob(observations)
            trace = active[0]
            if trace is None:
                raise RuntimeError('SB3 SAC requested an action log-probability without a replay batch')
            trace['log_probs'].append(log_prob.detach())
            if len(trace['log_probs']) == 2:
                with torch.no_grad():
                    _, log_std, _ = actor.get_action_dist_params(observations)
                trace['actor_std'] = float(log_std.exp().mean().item())
            return actions, log_prob

        install(actor, 'action_log_prob', action_log_prob, restorers)
        hooks.append(critic.register_forward_hook(observe_critic))
        hooks.append(critic_target.register_forward_hook(observe_target))

        def instrument_optimizer(optimizer, trace_key):
            original_step = optimizer.step

            def step(*step_args, **step_kwargs):
                trace = active[0]
                if trace is not None:
                    squared = [parameter.grad.detach().float().pow(2).sum()
                               for group in optimizer.param_groups
                               for parameter in group['params']
                               if parameter.grad is not None]
                    norm = (float(torch.sqrt(torch.stack(squared).sum()).item())
                            if squared else 0.0)
                    trace[trace_key].append(norm)
                return original_step(*step_args, **step_kwargs)

            install(optimizer, 'step', step, restorers)

        instrument_optimizer(critic.optimizer, 'critic_grad_norms')
        instrument_optimizer(actor.optimizer, 'actor_grad_norms')
        try:
            result = original_train(*args, **kwargs)
        finally:
            for hook in hooks:
                hook.remove()
            for restore in reversed(restorers):
                restore()

        collected = {key: [] for key in (
            'entropy', 'actor_std', 'q_mean', 'target_mean',
            'critic_grad_norm', 'actor_grad_norm', 'q_disagreement')}
        for trace in traces:
            # SB3 2.7.1 calls next-state action_log_prob first, then current-state
            # action_log_prob for the actor loss. Keep these roles in the right order.
            if (len(trace['log_probs']) != 2 or trace['q'] is None
                    or trace['q_next'] is None or trace['actor_std'] is None
                    or trace['q_disagreement'] is None
                    or not trace['critic_grad_norms'] or not trace['actor_grad_norms']):
                raise RuntimeError('SB3 2.7.1 SAC.train diagnostic call-order contract changed')
            next_log_prob, current_log_prob = trace['log_probs'][:2]
            batch = trace['batch']
            discounts = getattr(batch, 'discounts', None)
            if discounts is None:
                discounts = float(model.gamma)
            with torch.no_grad():
                bellman_target = batch.rewards + (1.0 - batch.dones) * discounts * (
                    trace['q_next'] - trace['alpha'] * next_log_prob.reshape(-1, 1))
            collected['entropy'].append(float(-current_log_prob.mean().item()))
            collected['actor_std'].append(float(trace['actor_std']))
            collected['q_mean'].append(float(trace['q'].mean().item()))
            collected['target_mean'].append(float(bellman_target.mean().item()))
            collected['critic_grad_norm'].append(float(np.mean(trace['critic_grad_norms'])))
            collected['actor_grad_norm'].append(float(np.mean(trace['actor_grad_norms'])))
            collected['q_disagreement'].append(float(trace['q_disagreement']))

        for key, values in collected.items():
            if values:
                value = float(np.mean(values))
                if not np.isfinite(value):
                    raise FloatingPointError(f'Nonfinite SAC diagnostic {key}: {value}')
                model.logger.record(f'train/{key}', value)
        return result

    model.train = instrumented_train
    try:
        yield
    finally:
        if had_train:
            model.train = old_train
        else:
            try:
                delattr(model, 'train')
            except AttributeError:
                pass


class NativePolicy:
    """Thin prediction/checkpoint adapter for the retained PV evaluator.

    Only native SAC.learn() performs training. A loader-only instance creates no
    neural networks until the native SB3 zip is loaded.
    """
    def __init__(self, state_dim=None, action_dim=ACTION_DIM, hidden_sizes=(64,64),
                 lr=3e-4, gamma=1., tau=.005, reward_scale=100., alpha_init=1.,
                 target_entropy=-2., min_alpha=None, device='cpu', env=None,
                 replay_size=50_000, start_steps=8_000, batch_size=256, updates_per_step=2,
                 mbpo_kwargs=None, observation_mode="geometry10", policy_encoder=None):
        if sb3.__version__ != SB3_VERSION:
            raise RuntimeError(f'Expected stable-baselines3=={SB3_VERSION}, found {sb3.__version__}')
        if min_alpha is not None:
            raise ValueError('Native SB3 has no minimum-alpha projection; use a new native configuration')
        self.observation_mode = observation_mode
        low, high = policy_bounds(observation_mode)
        self.state_dim = len(low)
        self.policy_encoder = normalize_encoder(observation_mode, policy_encoder)
        self.observation_shape = policy_input_bounds(observation_mode, self.policy_encoder)[0].shape
        state_dim = self.state_dim if state_dim is None else state_dim
        if observation_mode != "geometry10" and mbpo_kwargs is not None:
            raise ValueError("Thermal6-family modes do not support synthetic replay; MBPO remains Geometry10-only")
        if env is not None and (getattr(env, 'observation_mode', 'geometry10') != observation_mode or
                env.observation_space.shape != (self.state_dim,) or
                not np.array_equal(env.observation_space.low, low) or
                not np.array_equal(env.observation_space.high, high)):
            raise ValueError("Native environment and policy observation contracts differ")
        if ((state_dim,action_dim) != (self.state_dim,ACTION_DIM)
                or not all(np.isfinite([lr,gamma,tau,reward_scale,alpha_init,target_entropy]))
                or not (lr>0 and gamma==1. and 0<tau<=1 and reward_scale>0 and alpha_init>0)
):
            raise ValueError('Invalid native PV SAC configuration')
        self.spec = dict(hidden_sizes=list(hidden_sizes), lr=float(lr), gamma=float(gamma), tau=float(tau), reward_scale=float(reward_scale), alpha_init=float(alpha_init), target_entropy=float(target_entropy), min_alpha=None, log_std_init=None, use_sde=False)
        if observation_mode != "geometry10":
            self.spec["policy_observation_mode"] = observation_mode
        if self.policy_encoder is not None:
            self.spec['policy_encoder'] = self.policy_encoder
            self.spec['policy_observation_shape'] = list(self.observation_shape)
        self.device = require_cpu_runtime(device)
        self.model = None
        self.train_env = None
        self.logger = EpisodeLogger()
        if env is not None:
            wrapped = wrap_policy_environment(env, observation_mode, self.policy_encoder)
            self.train_env = gym.wrappers.TransformReward(Monitor(wrapped), lambda r: float(reward_scale)*r)
            policy_kwargs = {'net_arch':{'pi':list(hidden_sizes),'qf':list(hidden_sizes)},
                             'activation_fn':torch.nn.ReLU, 'n_critics':2}
            policy_kwargs.update(encoder_policy_kwargs(observation_mode, self.policy_encoder))
            self.model = SAC('MlpPolicy', self.train_env, learning_rate=float(lr),
                buffer_size=int(replay_size), learning_starts=int(start_steps), batch_size=int(batch_size),
                tau=float(tau), gamma=float(gamma), train_freq=(1,'step'), gradient_steps=int(updates_per_step),
                target_update_interval=1, ent_coef=f'auto_{alpha_init}', target_entropy=float(target_entropy),
                n_steps=1, use_sde=False, optimize_memory_usage=False,
                replay_buffer_class=MixedReplay if mbpo_kwargs is not None else ReplayBuffer,
                replay_buffer_kwargs=mbpo_kwargs, policy_kwargs=policy_kwargs,
                seed=None, device=device, verbose=0)
            check_model_encoder(self.model, self.observation_mode, self.policy_encoder)
            self.model.set_logger(self.logger)

    @property
    def actor(self):
        return self.model.actor

    @property
    def alpha(self):
        return float(self.model.log_ent_coef.detach().exp().item())

    @property
    def updates(self):
        return int(self.model._n_updates)

    def validate_observation(self, state):
        return check_policy_input(state, self.observation_mode, self.policy_encoder)

    def act(self, state, deterministic=False):
        action, _ = self.model.predict(self.validate_observation(state), deterministic=deterministic)
        return np.asarray(action, dtype=np.float32)

    def state_dict(self):
        archive = BytesIO()
        self.model.save(archive)
        return dict(backend=BACKEND, sb3_version=SB3_VERSION, action_semantics=ACTION_SEMANTICS,
                    state_dim=self.state_dim, spec=self.spec, updates=self.updates,
                    native_zip=archive.getvalue(), actor={k:v.detach().cpu().clone() for k,v in self.actor.state_dict().items()})

    def load_state_dict(self, state):
        if state.get('backend') != BACKEND or state.get('sb3_version') != SB3_VERSION or state.get('spec') != self.spec or state.get('action_semantics') != ACTION_SEMANTICS or state.get('state_dim') != self.state_dim:
            raise ValueError('Incompatible native SAC checkpoint; start a fresh run')
        self.model = SAC.load(BytesIO(state['native_zip']), env=self.train_env, device=self.device, force_reset=True)
        low, high = policy_input_bounds(self.observation_mode, self.policy_encoder)
        if (self.model.observation_space.shape != self.observation_shape or
                not np.array_equal(self.model.observation_space.low, low) or
                not np.array_equal(self.model.observation_space.high, high)):
            raise ValueError("Native archive observation contract mismatch")
        check_model_encoder(self.model, self.observation_mode, self.policy_encoder)
        self.model.set_logger(self.logger)
        actual = self.actor.state_dict()
        if self.updates != state['updates'] or set(actual) != set(state['actor']) or any(not torch.equal(v.detach().cpu(), state['actor'][k].cpu()) for k,v in actual.items()):
            raise ValueError('Native archive and exported actor identity disagree')

    def replay_state(self):
        archive = BytesIO()
        self.model.save_replay_buffer(archive)
        result = {'backend': BACKEND, 'action_semantics': ACTION_SEMANTICS,
                  'native_pickle': archive.getvalue(), 'count': self.model.replay_buffer.size(),
                  'policy_observation_mode': self.observation_mode}
        if self.policy_encoder is not None:
            result.update(policy_encoder=self.policy_encoder, policy_observation_shape=list(self.observation_shape))
        return result

    def load_replay_state(self, state):
        if (state.get('backend') != BACKEND or
                state.get('action_semantics') != ACTION_SEMANTICS or
                state.get('policy_observation_mode', 'geometry10') != self.observation_mode):
            raise ValueError('Incompatible native replay action semantics or policy observation mode')
        if (state.get('policy_encoder') != self.policy_encoder or
                state.get('policy_observation_shape', list(self.observation_shape) if self.policy_encoder is None else None) != list(self.observation_shape)):
            raise ValueError('Incompatible native replay encoder contract')
        self.model.load_replay_buffer(BytesIO(state['native_pickle']), truncate_last_traj=False)
        rb = self.model.replay_buffer
        if rb.observations.shape[2:] != self.observation_shape:
            raise ValueError('Native replay observation dimension mismatch')
        if self.observation_mode != 'geometry10':
            low, high = policy_input_bounds(self.observation_mode, self.policy_encoder)
            if (type(rb) is not ReplayBuffer or rb.optimize_memory_usage or
                    rb.next_observations is None or rb.next_observations.shape != rb.observations.shape or
                    rb.observation_space.shape != self.observation_shape or
                    not np.array_equal(rb.observation_space.low, low) or
                    not np.array_equal(rb.observation_space.high, high)):
                raise ValueError('Thermal6 requires native separate-observation replay with matching space')
        if self.model.replay_buffer.size() != state['count']:
            raise ValueError('Native replay count mismatch')
