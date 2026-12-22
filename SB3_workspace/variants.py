"""Optional standalone PV experiments on the pinned native SB3 SAC loop."""
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.distributions import SquashedDiagGaussianDistribution


def variant_settings(variant, architecture):
    """Fixed per-arm defaults, persisted with the policy and experiment."""
    if variant is not None and (variant not in ('paired', 'temporal', 'both')
                                or architecture != 'dueling'):
        raise ValueError("SAC variant requires the standalone dueling critic")

    if variant is None:
        return None
    settings = {}
    if variant in ('paired', 'both'):
        settings.update(probability=0.25, weight=0.5)
    if variant in ('temporal', 'both'):
        settings.update(rho=0.8)
    return settings


def branch_step(env, command):
    """Fork a single PV boundary. Episode inputs and year cache are read-only in step()."""
    from copy import copy, deepcopy
    from .env import PVEnv
    if not isinstance(env, PVEnv) or env.terminal:
        raise RuntimeError("Expected a live training PVEnv")
    if env.protocol is not None and env.scenario_id not in env.ids:
        raise RuntimeError("Alternative outside training partition")
    fork = copy(env)
    physical = env.physical
    base = physical.unwrapped
    if base is physical:
        # Self-contained small adapters, including numerical fixtures.
        fork.physical = deepcopy(physical)
    else:
        if getattr(physical, 'env', None) is not base:
            raise TypeError("Unknown physical wrapper")
        fork.physical = copy(physical)
        plant = fork.physical.env = copy(base)
        plant.np_random = deepcopy(base.np_random)
        plant.log_observations = False
    frame, reward, terminal, truncated, info = fork.step(command.copy())
    if truncated or not np.isfinite(reward) or not np.isfinite(frame).all():
        raise ValueError("Invalid counterfactual transition")
    keys = ('scenario_id', 'weather_profile_sha256', 'weather_realization_id',
            'pv_weather_realization_seed', 'timestamp_utc_iso', 'pv_remaining_fraction',
            'dni_wm2', 'dhi_wm2', 'ghi_wm2')
    if getattr(base, 'weather_source', None) == 'nsrdb_multiyear':
        if not info.get('weather_profile_sha256') or not info.get('timestamp_utc_iso'):
            raise RuntimeError("Missing counterfactual weather identity")
    return command, frame.copy(), reward, terminal, {k: info.get(k) for k in keys}


@torch.no_grad()
def paired_target(model, following, reward_gap, done, noise, alpha):
    """Rows 0:B and B:2B use the same standardized next-policy noise."""
    mean, log_std, _ = model.actor.get_action_dist_params(following)
    z = mean + log_std.exp() * noise.repeat(2, 1)
    action = z.tanh()
    dist = SquashedDiagGaussianDistribution(mean.shape[1]).proba_distribution(mean, log_std)
    logp = dist.log_prob(action, z)[:, None]
    soft = torch.minimum(*model.critic_target(following, action)) - alpha * logp
    a, b = soft.chunk(2)
    return reward_gap + (1 - done) * model.gamma * (a - b)


def contrast_loss(model, batch, alpha):
    obs, a, b, following, reward_gap, done, noise = batch
    target = paired_target(model, following, reward_gap, done, noise, alpha)
    # Per-head difference. The same state value and reference cancel analytically.
    critic = model.critic
    h = critic.extract_features(obs, critic.features_extractor)
    ga, gb = critic.executed(obs, a), critic.executed(obs, b)
    errors = [(head.difference(h, ga, gb) - target).square().mean()
              for head in critic.q_networks]
    return 0.5 * sum(errors), target.square().mean()


class ExperimentSAC(SAC):
    """SB3 2.7.1 SAC with optional behavior noise and same-state TD contrasts."""

    @torch.no_grad()
    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        if n_envs != 1 or action_noise is not None or self.use_sde:
            raise ValueError("Expected one SAC stream without external noise or gSDE")
        if self.variant in ('temporal', 'both') and self.num_timesteps >= learning_starts:
            x = self.policy.obs_to_tensor(self._last_obs)[0]
            mu, log_std, _ = self.actor.get_action_dist_params(x)
            innovation = torch.randn_like(mu)
            previous = getattr(self, '_behavior_noise', None)
            if previous is None or self.env.envs[0].unwrapped.steps == 0:
                noise = innovation
            else:
                rho = self.settings['rho']
                noise = rho * torch.as_tensor(previous, device=mu.device) + (1 - rho**2)**0.5 * innovation
            self._behavior_noise = noise.cpu().numpy().copy()
            command = (mu + log_std.exp() * noise).tanh().cpu().numpy()
            result = self.policy.unscale_action(command), command
        else:
            result = super()._sample_action(learning_starts, action_noise, n_envs)
        if self.variant in ('paired', 'both'):
            rb = self.replay_buffer
            if rb.pending is not None:
                raise RuntimeError("Unconsumed paired transition")
            if rb.branch_rng.random() < self.settings['probability']:
                env = self.env.envs[0].unwrapped
                alternative = rb.branch_rng.uniform(-1, 1, size=self.action_space.shape).astype(np.float32)
                rb.pending = branch_step(env, alternative)
        return result

    def train(self, gradient_steps, batch_size=64):
        if self.variant == 'temporal':
            return super().train(gradient_steps, batch_size)
        # Accumulate the auxiliary gradient after native backward, before the
        # same Adam step. No extra actor, target or optimizer updates.
        rb = self.replay_buffer
        alphas, stats = [], []
        calls = 0
        first_update = self._n_updates

        def capture_alpha(*_):
            alphas.append(self.log_ent_coef.detach().exp())

        def accumulate(*_):
            nonlocal calls
            calls += 1
            alpha = alphas.pop()
            batch = rb.pair_batch()
            if batch is None:
                return
            with torch.enable_grad():
                loss, zero_error = contrast_loss(self, batch, alpha)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite paired TD loss")
                (self.settings['weight'] * loss).backward()
            rb.pair_updates += 1
            stats.append(torch.stack((loss.detach(), zero_error)))

        with self.ent_coef_optimizer.register_step_pre_hook(capture_alpha), \
                self.critic.optimizer.register_step_pre_hook(accumulate):
            super().train(gradient_steps, batch_size)
        if (calls != gradient_steps or alphas or rb.indices is not None
                or self._n_updates - first_update != gradient_steps):
            raise RuntimeError("Unexpected SB3 paired optimization order")
        if stats:
            error, baseline = torch.stack(stats).mean(0).tolist()
            self.logger.record("train/paired_mse", error)
            self.logger.record("train/paired_zero_mse", baseline)
