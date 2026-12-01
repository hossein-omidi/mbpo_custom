"""Native SAC construction, logging and serialization; no SAC equations here."""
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
    """Consume native train metrics without hooks into actor/critic internals."""
    names = {'train/critic_loss': 'critic_loss', 'train/actor_loss': 'actor_loss', 'train/ent_coef_loss': 'alpha_loss'}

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


class NativePolicy:
    """Thin prediction/checkpoint adapter for the retained PV evaluator.

    Only native SAC.learn() performs training. A loader-only instance creates no
    neural networks until the native SB3 zip is loaded.
    """
    def __init__(self, state_dim=STATE_DIM, action_dim=ACTION_DIM, hidden_sizes=(64,64),
                 lr=3e-4, gamma=1., tau=.005, reward_scale=100., alpha_init=1.,
                 target_entropy=-2., min_alpha=None, device='cpu', env=None,
                 replay_size=50_000, start_steps=8_000, batch_size=256, updates_per_step=2,
                 mbpo_kwargs=None):
        if sb3.__version__ != SB3_VERSION:
            raise RuntimeError(f'Expected stable-baselines3=={SB3_VERSION}, found {sb3.__version__}')
        if min_alpha is not None:
            raise ValueError('Native SB3 has no minimum-alpha projection; use a new native configuration')
        if ((state_dim,action_dim) != (STATE_DIM,ACTION_DIM)
                or not all(np.isfinite([lr,gamma,tau,reward_scale,alpha_init,target_entropy]))
                or not (lr>0 and gamma==1. and 0<tau<=1 and reward_scale>0 and alpha_init>0)
):
            raise ValueError('Invalid native PV SAC configuration')
        self.spec = dict(hidden_sizes=list(hidden_sizes), lr=float(lr), gamma=float(gamma), tau=float(tau), reward_scale=float(reward_scale), alpha_init=float(alpha_init), target_entropy=float(target_entropy), min_alpha=None, log_std_init=None, use_sde=False)
        self.device = require_cpu_runtime(device)
        self.model = None
        self.train_env = None
        self.logger = EpisodeLogger()
        if env is not None:
            self.train_env = gym.wrappers.TransformReward(Monitor(env), lambda r: float(reward_scale)*r)
            self.model = SAC('MlpPolicy', self.train_env, learning_rate=float(lr),
                buffer_size=int(replay_size), learning_starts=int(start_steps), batch_size=int(batch_size),
                tau=float(tau), gamma=float(gamma), train_freq=(1,'step'), gradient_steps=int(updates_per_step),
                target_update_interval=1, ent_coef=f'auto_{alpha_init}', target_entropy=float(target_entropy),
                n_steps=1, use_sde=False, optimize_memory_usage=False,
                replay_buffer_class=MixedReplay if mbpo_kwargs is not None else ReplayBuffer,
                replay_buffer_kwargs=mbpo_kwargs, policy_kwargs={'net_arch':{'pi':list(hidden_sizes),'qf':list(hidden_sizes)}, 'activation_fn':torch.nn.ReLU, 'n_critics':2},
                seed=None, device=device, verbose=0)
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

    def act(self, state, deterministic=False):
        action, _ = self.model.predict(check_batch(state), deterministic=deterministic)
        return np.asarray(action, dtype=np.float32)

    def state_dict(self):
        archive = BytesIO()
        self.model.save(archive)
        return dict(backend=BACKEND, sb3_version=SB3_VERSION, action_semantics=ACTION_SEMANTICS,
                    state_dim=STATE_DIM, spec=self.spec, updates=self.updates,
                    native_zip=archive.getvalue(), actor={k:v.detach().cpu().clone() for k,v in self.actor.state_dict().items()})

    def load_state_dict(self, state):
        if state.get('backend') != BACKEND or state.get('sb3_version') != SB3_VERSION or state.get('spec') != self.spec or state.get('action_semantics') != ACTION_SEMANTICS or state.get('state_dim') != STATE_DIM:
            raise ValueError('Incompatible native SAC checkpoint; start a fresh run')
        self.model = SAC.load(BytesIO(state['native_zip']), env=self.train_env, device=self.device, force_reset=True)
        self.model.set_logger(self.logger)
        actual = self.actor.state_dict()
        if self.updates != state['updates'] or set(actual) != set(state['actor']) or any(not torch.equal(v.detach().cpu(), state['actor'][k].cpu()) for k,v in actual.items()):
            raise ValueError('Native archive and exported actor identity disagree')

    def replay_state(self):
        archive = BytesIO()
        self.model.save_replay_buffer(archive)
        return {'backend': BACKEND, 'native_pickle': archive.getvalue(), 'count': self.model.replay_buffer.size()}

    def load_replay_state(self, state):
        if state.get('backend') != BACKEND:
            raise ValueError('Incompatible native replay checkpoint')
        self.model.load_replay_buffer(BytesIO(state['native_pickle']), truncate_last_traj=False)
        if self.model.replay_buffer.size() != state['count']:
            raise ValueError('Native replay count mismatch')
