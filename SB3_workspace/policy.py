# THERMAL6_MODE_V2
"""Native SAC construction, motion critics, logging and serialization."""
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
from .replay import MixedReplay, PairedReplay
from .variants import ExperimentSAC, variant_settings
from stable_baselines3.sac.policies import SACPolicy
from stable_baselines3.common.policies import ContinuousCritic
from mbpo.geometry10 import (
    TILT_MAX_DEG, TILT_MIN_DEG, AZIMUTH_HALF_RANGE_DEG, requested_delta_from_action,
)
from .env import THERMAL6_SOLAR_RELATIVE, policy_features, policy_bounds
from .features import (normalize_encoder, policy_input_bounds, check_policy_input,
                       wrap_policy_environment, encoder_policy_kwargs, check_model_encoder)


def sac_device(device):
    """Allow explicit CPU or a single visible NVIDIA GPU. Never fall back."""
    resolved = torch.device(device)
    if resolved == torch.device('cpu'):
        return resolved
    if resolved.type != 'cuda' or resolved.index not in (None, 0):
        raise ValueError('Standalone SAC supports cpu or cuda (visible GPU 0)')
    if not torch.version.cuda or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('CUDA requested. Expose one working GPU with CUDA_VISIBLE_DEVICES=0')
    return torch.device('cuda:0')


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
    }

    def __init__(self):
        super().__init__(folder=None, output_formats=[])
        self.reset_episode()

    def reset_episode(self):
        self.pair_metrics = {}
        self.episode = {v: [] for v in self.names.values()}

    def record(self, key, value, exclude=None):
        super().record(key, value, exclude)
        if key in ('train/paired_mse', 'train/paired_zero_mse'):
            self.pair_metrics.setdefault(key.split('/')[-1], []).append(float(value))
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
                     'critic_grad_norms': [], 'actor_grad_norms': []}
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
            if len(trace['log_probs']) == 1:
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
                # Adam leaves gradients intact. Read after paired pre-hooks have run.
                result = original_step(*step_args, **step_kwargs)
                trace = active[0]
                if trace is not None:
                    squared = [parameter.grad.detach().float().pow(2).sum()
                               for group in optimizer.param_groups
                               for parameter in group['params']
                               if parameter.grad is not None]
                    norm = (float(torch.sqrt(torch.stack(squared).sum()).item())
                            if squared else 0.0)
                    trace[trace_key].append(norm)
                return result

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
            'critic_grad_norm', 'actor_grad_norm')}
        for trace in traces:
            # SB3 2.7.1 calls current-state action_log_prob first, then next-state
            # action_log_prob for the target. Keep these roles in the right order.
            if (len(trace['log_probs']) != 2 or trace['q'] is None
                    or trace['q_next'] is None or trace['actor_std'] is None
                    or not trace['critic_grad_norms'] or not trace['actor_grad_norms']):
                raise RuntimeError('SB3 2.7.1 SAC.train diagnostic call-order contract changed')
            current_log_prob, next_log_prob = trace['log_probs'][:2]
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


def _action_scales(env):
    """Resolve the same degrees per unit command used by the physical plant."""
    base = env.physical.unwrapped
    return tuple(map(float, requested_delta_from_action(
        np.ones(ACTION_DIM), max_delta_tilt_deg=getattr(base, 'max_delta_tilt', None),
        max_delta_azimuth_deg=getattr(base, 'max_delta_azimuth', None))))


class ExecutedMotionCritic(ContinuousCritic):
    """Factor both Q functions through the normalized executed increments.

    The command distribution and its log probability stay in the SB3 action space.
    The last observation frame gives the current pose even in replay batches.
    """
    def __init__(self, *, action_scales, **kwargs):
        super().__init__(**kwargs)
        names = policy_features(THERMAL6_SOLAR_RELATIVE)
        self.tilt_index = names.index('panel_tilt_norm')
        self.azimuth_index = names.index('panel_azimuth_bounded_norm')
        self.action_scales = tuple(action_scales)
        tilt_step, az_step = self.action_scales
        self.tilt_units = (TILT_MAX_DEG - TILT_MIN_DEG) / tilt_step
        self.azimuth_units = AZIMUTH_HALF_RANGE_DEG / az_step

    def motion_bounds(self, obs):
        tilt = obs[:, -1, self.tilt_index].clamp(0., 1.)
        az = obs[:, -1, self.azimuth_index].clamp(-1., 1.)
        # Compute distance to each stop in command units. Interior inputs
        # are passed through bit-for-bit, including the exact zero command.
        lower = torch.stack((-tilt*self.tilt_units, (-1.-az)*self.azimuth_units), dim=1)
        upper = torch.stack(((1.-tilt)*self.tilt_units, (1.-az)*self.azimuth_units), dim=1)
        return lower, upper

    def executed(self, obs, actions):
        if obs.ndim != 3 or actions.shape != (obs.shape[0], ACTION_DIM):
            raise ValueError("Expected one two-axis command per temporal observation")
        lower, upper = self.motion_bounds(obs)
        return torch.clamp(actions, min=lower, max=upper)

    def forward(self, obs, actions):
        return super().forward(obs, self.executed(obs, actions))

    def q1_forward(self, obs, actions):
        return super().q1_forward(obs, self.executed(obs, actions))


def validate_critic_architecture(architecture, observation_mode, encoder, *, mbpo=False):
    """Absence selects the original critic and preserves its checkpoint spec."""
    if architecture is None:
        return
    if (architecture != 'dueling' or observation_mode != THERMAL6_SOLAR_RELATIVE
            or encoder is None or mbpo):
        raise ValueError('Dueling requires standalone solar-relative SAC with a weather GRU')


class DuelingQ(torch.nn.Module):
    """One Q network with shared state features and separate value/advantage heads.

    Split the first advantage layer into state and action projections. This is
    equivalent to concatenation followed by a linear layer, but the expensive
    state projection is computed only once for the action and all quadrature
    nodes. Preserve gradients through the reference integral during critic fitting.
    """
    def __init__(self, features_dim, action_dim, net_arch, activation_fn):
        super().__init__()
        if len(net_arch) < 2 or any(type(n) is not int or n <= 0 for n in net_arch):
            raise ValueError('Dueling critic requires at least two positive hidden widths')
        layers = []
        width = features_dim
        for hidden in net_arch[:-1]:
            layers.extend((torch.nn.Linear(width, hidden), activation_fn()))
            width = hidden
        self.state = torch.nn.Sequential(*layers)
        self.value = torch.nn.Sequential(torch.nn.Linear(width, net_arch[-1]),
                                         activation_fn(), torch.nn.Linear(net_arch[-1], 1))
        # A shared constant offset of the advantage output cancels, so omit its bias.
        self.adv_state = torch.nn.Linear(width, net_arch[-1])
        self.adv_action = torch.nn.Linear(action_dim, net_arch[-1], bias=False)
        self.activation = activation_fn()
        self.adv_out = torch.nn.Linear(net_arch[-1], 1, bias=False)

    def difference(self, features, a, b):
        """Q(h,a) - Q(h,b) for executed motions. Value and centering cancel."""
        common = self.adv_state(self.state(features))
        return self.adv_out(self.activation(common + self.adv_action(a))
                            - self.activation(common + self.adv_action(b)))

    def components(self, features, actions, anchors, weights):
        state = self.state(features)
        common = self.adv_state(state)
        raw = self.adv_out(self.activation(common + self.adv_action(actions)))
        samples = self.adv_out(self.activation(
            common[:, None, :] + self.adv_action(anchors)))
        mean = (samples * weights[None, :, None]).sum(dim=1)
        return self.value(state), raw - mean

    def forward(self, features, actions, anchors, weights):
        value, advantage = self.components(features, actions, anchors, weights)
        return value + advantage


class DuelingMotionCritic(ExecutedMotionCritic):
    """Native SB3 twin Q interface with normalized continuous-action advantages.

    The gauge is the weighted mean over a deterministic tensor-product
    three-point Gauss-Legendre rule on the current feasible motion rectangle.
    It approximates a uniform integral; the discrete weighted mean is zero
    exactly up to floating point. It does not constrain the sign or ranking of
    actions and is independent of the policy, reward, and weather realization.
    """
    def __init__(self, *, action_scales, **kwargs):
        super().__init__(action_scales=action_scales, **kwargs)
        # Replace the original registered SB3 Q heads before the optimizer exists.
        self.q_networks = []
        # Keep the CPU sampling stream aligned with the original SB3 model.
        # Reseed the private stream to avoid reusing the next actor noise as weights.
        with torch.random.fork_rng(devices=[]):
            seed = torch.randint(0, 2**62, (), dtype=torch.int64).item()
            torch.random.default_generator.manual_seed(seed)
            for i in range(self.n_critics):
                net = DuelingQ(kwargs['features_dim'], ACTION_DIM, kwargs['net_arch'],
                               kwargs.get('activation_fn', torch.nn.ReLU))
                setattr(self, f'qf{i}', net)
                self.q_networks.append(net)
        points, weights = np.polynomial.legendre.leggauss(3)
        nodes = np.stack(np.meshgrid(points, points, indexing='ij'), axis=-1).reshape(-1, ACTION_DIM)
        mass = np.outer(weights, weights).ravel() / 4.
        # Rebuild this fixed rule on load. Stored weights cannot override it.
        self.register_buffer('quadrature_nodes', torch.as_tensor(nodes, dtype=torch.float32), persistent=False)
        self.register_buffer('quadrature_weights', torch.as_tensor(mass, dtype=torch.float32), persistent=False)

    def anchors(self, obs):
        lower, upper = self.motion_bounds(obs)
        lower, upper = lower.clamp(min=-1.), upper.clamp(max=1.)
        return ((lower + upper)[:, None, :] +
                (upper - lower)[:, None, :] * self.quadrature_nodes[None, :, :]) * .5

    def _inputs(self, obs, actions, *, first=False):
        with torch.set_grad_enabled(torch.is_grad_enabled() and
                                    not first and not self.share_features_extractor):
            features = self.extract_features(obs, self.features_extractor)
        return features, self.executed(obs, actions), self.anchors(obs), self.quadrature_weights

    def components(self, obs, actions):
        """Diagnostic decomposition; same tensors used by forward()."""
        inputs = self._inputs(obs, actions)
        return tuple(net.components(*inputs) for net in self.q_networks)

    def forward(self, obs, actions):
        inputs = self._inputs(obs, actions)
        return tuple(net(*inputs) for net in self.q_networks)

    def q1_forward(self, obs, actions):
        return self.q_networks[0](*self._inputs(obs, actions, first=True))


class MotionSACPolicy(SACPolicy):
    """SB3 creates both online and target critics with this factory."""
    def __init__(self, *args, action_scales, critic_architecture=None, **kwargs):
        if critic_architecture not in (None, 'dueling'):
            raise ValueError('Unknown motion critic architecture')
        self.critic_architecture = critic_architecture
        self.action_scales = tuple(action_scales)
        super().__init__(*args, **kwargs)

    def make_critic(self, features_extractor=None):
        kwargs = self._update_features_extractor(self.critic_kwargs, features_extractor)
        cls = DuelingMotionCritic if self.critic_architecture == 'dueling' else ExecutedMotionCritic
        return cls(action_scales=self.action_scales, **kwargs).to(self.device)

    def _get_constructor_parameters(self):
        data = dict(super()._get_constructor_parameters(), action_scales=self.action_scales)
        if self.critic_architecture is not None:
            data['critic_architecture'] = self.critic_architecture
        return data


class NativePolicy:
    """Thin prediction/checkpoint adapter for the retained PV evaluator.

    Only native SAC.learn() performs training. A loader-only instance creates no
    neural networks until the native SB3 zip is loaded.
    """
    def __init__(self, state_dim=None, action_dim=ACTION_DIM, hidden_sizes=(64,64),
                 lr=3e-4, gamma=1., tau=.005, reward_scale=100., alpha_init=1.,
                 target_entropy=-2., min_alpha=None, device='cpu', env=None,
                 replay_size=50_000, start_steps=8_000, batch_size=256, updates_per_step=2,
                 mbpo_kwargs=None, observation_mode="geometry10", policy_encoder=None,
                 critic_architecture=None, sac_variant=None):
        if sb3.__version__ != SB3_VERSION:
            raise RuntimeError(f'Expected stable-baselines3=={SB3_VERSION}, found {sb3.__version__}')
        if min_alpha is not None:
            raise ValueError('Native SB3 has no minimum-alpha projection; use a new native configuration')
        self.observation_mode = observation_mode
        low, high = policy_bounds(observation_mode)
        self.state_dim = len(low)
        self.policy_encoder = normalize_encoder(observation_mode, policy_encoder)
        validate_critic_architecture(critic_architecture, observation_mode, self.policy_encoder,
                                     mbpo=mbpo_kwargs is not None)
        self.critic_architecture = critic_architecture
        settings = variant_settings(sac_variant, critic_architecture)
        self.sac_variant = sac_variant
        self.paired = sac_variant in ('paired', 'both')
        self.algorithm = ExperimentSAC if sac_variant else SAC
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
        if critic_architecture is not None:
            self.spec['critic_architecture'] = critic_architecture
        if sac_variant:
            self.spec.update(sac_variant=sac_variant, variant_settings=settings)
        self.device = require_cpu_runtime(device) if mbpo_kwargs is not None else sac_device(device)
        self.model = None
        self.train_env = None
        self.logger = EpisodeLogger()
        if env is not None:
            wrapped = wrap_policy_environment(env, observation_mode, self.policy_encoder)
            self.train_env = gym.wrappers.TransformReward(Monitor(wrapped), lambda r: float(reward_scale)*r)
            policy_kwargs = {'net_arch':{'pi':list(hidden_sizes),'qf':list(hidden_sizes)},
                             'activation_fn':torch.nn.ReLU, 'n_critics':2}
            policy_kwargs.update(encoder_policy_kwargs(observation_mode, self.policy_encoder))
            policy_class = 'MlpPolicy'
            if self.policy_encoder is not None:
                policy_class = MotionSACPolicy
                policy_kwargs['action_scales'] = _action_scales(env)
                if critic_architecture is not None:
                    policy_kwargs['critic_architecture'] = critic_architecture
            self.model = self.algorithm(policy_class, self.train_env, learning_rate=float(lr),
                buffer_size=int(replay_size), learning_starts=int(start_steps), batch_size=int(batch_size),
                tau=float(tau), gamma=float(gamma), train_freq=(1,'step'), gradient_steps=int(updates_per_step),
                target_update_interval=1, ent_coef=f'auto_{alpha_init}', target_entropy=float(target_entropy),
                n_steps=1, use_sde=False, optimize_memory_usage=False,
                replay_buffer_class=MixedReplay if mbpo_kwargs is not None else (PairedReplay if self.paired else ReplayBuffer),
                replay_buffer_kwargs=dict(reward_scale=reward_scale) if self.paired else mbpo_kwargs, policy_kwargs=policy_kwargs,
                seed=None, device=self.device, verbose=0)
            if sac_variant:
                self.model.variant = sac_variant
                self.model.settings = settings.copy()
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

    def check_motion_scales(self, env):
        expected = _action_scales(env)
        if any(c.action_scales != expected for c in (self.model.critic, self.model.critic_target)):
            raise ValueError("Checkpoint and environment movement scales differ")

    def state_dict(self):
        archive = BytesIO()
        self.model.save(archive)
        return dict(backend=BACKEND, sb3_version=SB3_VERSION, action_semantics=ACTION_SEMANTICS,
                    state_dim=self.state_dim, spec=self.spec, updates=self.updates,
                    native_zip=archive.getvalue(), actor={k:v.detach().cpu().clone() for k,v in self.actor.state_dict().items()})

    def load_state_dict(self, state):
        if state.get('backend') != BACKEND or state.get('sb3_version') != SB3_VERSION or state.get('spec') != self.spec or state.get('action_semantics') != ACTION_SEMANTICS or state.get('state_dim') != self.state_dim:
            raise ValueError('Incompatible native SAC checkpoint; start a fresh run')
        self.model = self.algorithm.load(BytesIO(state['native_zip']), env=self.train_env, device=self.device, force_reset=True)
        if (getattr(self.model, 'variant', None) != self.sac_variant or
                getattr(self.model, 'settings', None) != self.spec.get('variant_settings') or
                (self.paired and self.model.replay_buffer_class is not PairedReplay)):
            raise ValueError("Checkpoint SAC variant mismatch")
        low, high = policy_input_bounds(self.observation_mode, self.policy_encoder)
        if (self.model.observation_space.shape != self.observation_shape or
                not np.array_equal(self.model.observation_space.low, low) or
                not np.array_equal(self.model.observation_space.high, high)):
            raise ValueError("Native archive observation contract mismatch")
        check_model_encoder(self.model, self.observation_mode, self.policy_encoder)
        if self.policy_encoder is not None:
            for critic in (self.model.critic, self.model.critic_target):
                expected_class = (DuelingMotionCritic if self.critic_architecture == 'dueling'
                                  else ExecutedMotionCritic)
                if type(critic) is not expected_class:
                    raise ValueError("Checkpoint critic architecture differs. Use a fresh experiment.")
                if self.critic_architecture == 'dueling' and (
                        len(critic.q_networks) != 2 or
                        list(self.model.policy.net_arch['qf']) != self.spec['hidden_sizes']):
                    raise ValueError("Checkpoint twin critic layout differs")
            if self.train_env is not None:
                self.check_motion_scales(self.train_env.unwrapped)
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
        if self.sac_variant:
            result['sac_variant'] = self.sac_variant
        return result

    def load_replay_state(self, state):
        if state.get('sac_variant') != self.sac_variant:
            raise ValueError('Replay SAC variant mismatch')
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
            if self.paired:
                if type(rb) is not PairedReplay or rb.reward_scale != self.spec['reward_scale']:
                    raise ValueError('Incomplete paired replay')
                rb.check_pairs(self.model.num_timesteps, self.updates)
            if (type(rb) is not (PairedReplay if self.paired else ReplayBuffer) or rb.optimize_memory_usage or
                    rb.next_observations is None or rb.next_observations.shape != rb.observations.shape or
                    rb.observation_space.shape != self.observation_shape or
                    not np.array_equal(rb.observation_space.low, low) or
                    not np.array_equal(rb.observation_space.high, high)):
                raise ValueError('Thermal6 requires native separate-observation replay with matching space')
        if self.model.replay_buffer.size() != state['count']:
            raise ValueError('Native replay count mismatch')
