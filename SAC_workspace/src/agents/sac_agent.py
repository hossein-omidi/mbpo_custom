# PVWATT_DEV_REPAIR_V3
"""Model-free Soft Actor-Critic (SAC-v2): reparameterized tanh actor, clipped
Double-Q target, automatic entropy adjustment, Polyak-averaged target critics.

Reference task: gamma=1, finite horizon validated from the shared environment config, learned reward scale=100.
No BNN, model pool, fake environment, or imaginary rollouts.
"""
from __future__ import annotations
from mbpo.geometry10 import ACTION_SEMANTICS, STATE_DIM, ACTION_DIM, check_batch
import copy
import math
from typing import Sequence
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LOG_2 = math.log(2.0)


# SAC_GRADIENT_DIAGNOSTICS_V2
def _global_grad_norm(module: nn.Module) -> float:
    """Return the pre-optimizer global L2 gradient norm without modifying grads."""
    total = None
    for parameter in module.parameters():
        if parameter.grad is not None:
            term = parameter.grad.detach().double().square().sum()
            total = term if total is None else total + term
    if total is None:
        return 0.0
    return float(total.sqrt().item())



def mlp(in_dim: int, out_dim: int, sizes: Sequence[int]) -> nn.Sequential:
    dims = (in_dim, *tuple(sizes))
    layers = []
    for a, b in zip(dims[:-1], dims[1:]):
        layers.extend([nn.Linear(a, b), nn.ReLU()])
    layers.append(nn.Linear(dims[-1], out_dim))
    return nn.Sequential(*layers)


class SquashedGaussianActor(nn.Module):
    def __init__(self, state_dim=STATE_DIM, action_dim=ACTION_DIM, hidden_sizes=(64, 64)):
        super().__init__()
        self.net = mlp(state_dim, 2 * action_dim, hidden_sizes)
        self.action_dim = action_dim

    def forward(self, s: torch.Tensor, deterministic: bool = False, with_logprob: bool = True):
        mean, raw_log_std = self.net(s).chunk(2, dim=-1)
        log_std = torch.clamp(raw_log_std, -20., 2.)
        std = torch.exp(log_std)
        # Retain the sampled standard-normal residual: recovering it from
        # z - mean loses precision when std is small in float32.
        noise = torch.zeros_like(mean) if deterministic else torch.randn_like(mean)
        z = mean if deterministic else mean + std * noise
        action = torch.tanh(z)
        if not with_logprob:
            return action, None
        normal_lp = (-0.5 * noise.square() - log_std - 0.5 * math.log(2. * math.pi)).sum(-1, keepdim=True)
        log_det = (2. * (LOG_2 - z - F.softplus(-2. * z))).sum(-1, keepdim=True)
        return action, normal_lp - log_det


class TwinCritic(nn.Module):
    def __init__(self, state_dim=STATE_DIM, action_dim=ACTION_DIM, hidden_sizes=(64, 64)):
        super().__init__()
        self.q1 = mlp(state_dim + action_dim, 1, hidden_sizes)
        self.q2 = mlp(state_dim + action_dim, 1, hidden_sizes)

    def forward(self, s: torch.Tensor, a: torch.Tensor):
        x = torch.cat((s, a), dim=-1)
        return self.q1(x), self.q2(x)


class LegacySACAgent:
    def __init__(self, state_dim=STATE_DIM, action_dim=ACTION_DIM, hidden_sizes=(64,64),
                 lr=3e-4, gamma=1., tau=.005, reward_scale=100.,
                 alpha_init=1., target_entropy=-2., min_alpha=0.001, device='cpu'):
        if (state_dim, action_dim) != (STATE_DIM, ACTION_DIM):
            raise ValueError('Reference contract expects geometry10 state and 2 actions')
        if not 0. < tau <= 1. or not 0. <= gamma <= 1. or reward_scale <= 0. or alpha_init <= 0. or min_alpha <= 0.:
            raise ValueError('Invalid SAC hyperparameters')
        self.state_dim = int(state_dim)
        self.device = torch.device(device)
        self.gamma, self.tau, self.reward_scale = float(gamma), float(tau), float(reward_scale)
        self.target_entropy = float(target_entropy)
        self.min_alpha = float(min_alpha)
        self.actor = SquashedGaussianActor(state_dim, action_dim, hidden_sizes).to(self.device)
        self.critic = TwinCritic(state_dim, action_dim, hidden_sizes).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device).eval()
        for p in self.critic_target.parameters(): p.requires_grad_(False)
        self.log_alpha = torch.tensor([math.log(alpha_init)], device=self.device, requires_grad=True)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)
        self.updates = 0

    @property
    def alpha(self):
        return float(self.log_alpha.detach().exp().clamp_min(self.min_alpha).item())

    def _project_alpha_floor(self):
        """Project log(alpha) onto log(min_alpha), preserving recoverability.

        The effective alpha was already clamped in actor/critic losses, but the
        unconstrained log parameter could drift far below the floor. That made
        automatic entropy tuning slow to recover if entropy later needed to
        increase. Project after updates and after loading old checkpoints.
        """
        minimum = math.log(self.min_alpha)
        with torch.no_grad():
            if not torch.isfinite(self.log_alpha).all():
                raise FloatingPointError('Non-finite SAC log_alpha')
            if float(self.log_alpha.item()) < minimum:
                self.log_alpha.fill_(minimum)
                state = self.alpha_opt.state.get(self.log_alpha, {})
                # Remove only outward first-moment momentum. A subsequent
                # gradient requesting larger alpha can move immediately upward.
                if 'exp_avg' in state:
                    state['exp_avg'].zero_()

    @torch.no_grad()
    def act(self, state, deterministic=False):
        state = check_batch(state)
        if state.shape != (self.state_dim,):
            raise ValueError('Expected a single geometry10 observation')
        s = torch.as_tensor(state, device=self.device).reshape(1,self.state_dim)
        a, _ = self.actor(s, deterministic=deterministic, with_logprob=False)
        # The actor's tanh already enforces the action domain; do not distort it again.
        return a.squeeze(0).cpu().numpy().astype(np.float32)

    def compute_target(self, batch):
        s2, r, done = batch['next_states'], batch['rewards'], batch['dones']
        with torch.no_grad():
            a2, lp2 = self.actor(s2)
            q1, q2 = self.critic_target(s2, a2)
            return self.reward_scale * r + self.gamma * (1. - done) * (torch.minimum(q1, q2) - self.log_alpha.exp().clamp_min(self.min_alpha).detach() * lp2)

    def update(self, batch: dict) -> dict:
        batch = {k: torch.as_tensor(v, dtype=torch.float32, device=self.device) for k, v in batch.items()}
        s, a = batch['states'], batch['actions']
        n = len(s)
        if (s.shape != (n,self.state_dim) or batch['next_states'].shape != s.shape
                or a.shape != (n,ACTION_DIM) or batch['rewards'].shape != (n,1)
                or batch['dones'].shape != (n,1) or n == 0):
            raise ValueError('Incompatible SAC batch dimensions')
        target = self.compute_target(batch)
        q1, q2 = self.critic(s, a)
        critic_loss = 0.5 * (F.mse_loss(q1, target) + F.mse_loss(q2, target))
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_grad_norm = _global_grad_norm(self.critic)
        self.critic_opt.step()

        for p in self.critic.parameters(): p.requires_grad_(False)
        action, logp = self.actor(s)
        qa, qb = self.critic(s, action)
        actor_loss = (self.log_alpha.detach().exp().clamp_min(self.min_alpha) * logp - torch.minimum(qa, qb)).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        actor_grad_norm = _global_grad_norm(self.actor)
        self.actor_opt.step()
        for p in self.critic.parameters(): p.requires_grad_(True)

        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()
        self._project_alpha_floor()
        with torch.no_grad():
            for target_param, param in zip(self.critic_target.parameters(), self.critic.parameters()):
                target_param.lerp_(param, self.tau)
        self.updates += 1
        metrics = {'critic_loss': critic_loss.item(), 'actor_loss': actor_loss.item(),
                   'alpha_loss': alpha_loss.item(), 'alpha': self.alpha,
                   'entropy': -logp.detach().mean().item(),
                   'q_mean': torch.minimum(q1, q2).detach().mean().item(),
                   'target_mean': target.detach().mean().item(),
                   'critic_grad_norm': critic_grad_norm,
                   'actor_grad_norm': actor_grad_norm}
        if not np.isfinite(np.fromiter(metrics.values(), dtype=np.float64)).all():
            raise FloatingPointError(f'Non-finite SAC metrics: {metrics}')
        return metrics

    def state_dict(self):
        return {'action_semantics': ACTION_SEMANTICS, 'state_dim': self.state_dim, 'actor': self.actor.state_dict(), 'critic': self.critic.state_dict(),
                'critic_target': self.critic_target.state_dict(),
                'actor_opt': self.actor_opt.state_dict(), 'critic_opt': self.critic_opt.state_dict(),
                'alpha_opt': self.alpha_opt.state_dict(), 'log_alpha': self.log_alpha.detach().clone(),
                'updates': self.updates, 'gamma': self.gamma,
                'tau': self.tau, 'reward_scale': self.reward_scale, 'target_entropy': self.target_entropy,
                'min_alpha': self.min_alpha}

    def load_state_dict(self, state):
        if state.get('action_semantics') != ACTION_SEMANTICS:
            raise ValueError('Checkpoint uses incompatible PV action semantics')
        if state.get('state_dim') != self.state_dim:
            raise ValueError('Incompatible observation dimension in checkpoint')
        for k in ('gamma', 'tau', 'reward_scale', 'target_entropy', 'min_alpha'):
            if abs(float(state[k]) - getattr(self, k)) > 1e-10:
                raise ValueError(f'Checkpoint {k} differs from current SAC configuration')
        self.actor.load_state_dict(state['actor'])
        self.critic.load_state_dict(state['critic'])
        self.critic_target.load_state_dict(state['critic_target'])
        self.log_alpha.data.copy_(state['log_alpha'].to(self.device))
        self.actor_opt.load_state_dict(state['actor_opt'])
        self.critic_opt.load_state_dict(state['critic_opt'])
        self.alpha_opt.load_state_dict(state['alpha_opt'])
        self._project_alpha_floor()
        self.updates = int(state['updates'])

# PV_SB3_REMASTER_V1: all managed new learning uses native SB3.
from SAC_workspace.src.agents.sb3_backend import SB3SACAgent as SACAgent
