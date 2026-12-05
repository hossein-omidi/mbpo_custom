# THERMAL6_MODE_V2
"""Episode-boundary orchestration, not a second RL collector or optimizer.

Each chunk uses official SAC.learn() for all 195 steps and their optimization.
Only MBPO data generation and PV scientific accounting use callbacks.
"""
import csv
from copy import deepcopy
import time
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.buffers import ReplayBuffer
from mbpo.audit_support import envelope_counts
from .env import PVEnv, validate_reference_grid
from .policy import NativePolicy
from .replay import MixedReplay

def restore_exploration_rng(owner, state):
    """Restore the RNG on the *loaded model's active action space*.

    SB3 reconstructs its model object when loading a checkpoint. Do not rely on
    an earlier owner.exploration_rng reference still pointing at that object.
    """
    space = owner.agent.model.action_space
    rng = space.np_random
    if not isinstance(rng, np.random.Generator):
        raise TypeError("SB3 action-space RNG must be a NumPy Generator")
    saved = deepcopy(state)
    if saved.get("bit_generator") != type(rng.bit_generator).__name__:
        raise ValueError("Checkpoint exploration RNG uses a different bit generator")
    rng.bit_generator.state = saved
    owner.exploration_rng = rng
    return rng

DIAGNOSTICS = ('model_fit_attempted','model_fit_completed','model_skill_pass','envelope_checked','envelope_violations','envelope_irradiance_saturated','raw_weather_outside','raw_power_outside','raw_interval_power_outside','model_support_rejected','model_invalid_prediction_rejected','model_uncertainty_rejected')
MODEL_METRICS = ('model_holdout_mean_reward_rmse_kwh','model_holdout_mean_persistence_rmse_kwh','model_holdout_mean_reward_skill','model_holdout_mean_reward_skill_lcb','model_holdout_fair_crps_kwh','model_holdout_persistence_crps_kwh','model_holdout_crps_skill','model_holdout_crps_skill_lcb','model_holdout_probabilistic_score_days','model_val_nll','model_val_dni_rmse_norm','model_val_dhi_rmse_norm','model_val_power_rmse_norm','model_val_interval_mean_power_rmse_norm','model_persistence_interval_mean_power_rmse_norm','model_skill_interval_mean_power_vs_persistence','model_holdout_stochastic_acceptance','model_holdout_accepted_interval_rmse_norm','model_holdout_stochastic_reward_rmse_kwh','model_holdout_persistence_reward_rmse_kwh','model_holdout_stochastic_reward_skill_vs_persistence','model_holdout_min_acceptance_fraction','model_holdout_acceptance_day_fraction','model_holdout_stochastic_reward_skill_bootstrap_lcb','model_holdout_stochastic_reward_skill_bootstrap_ucb','model_holdout_bootstrap_days','model_holdout_bootstrap_replicates','model_holdout_bootstrap_confidence','model_holdout_bootstrap_role','model_selection_rows','model_selection_scenarios','model_acceptance_rows','model_acceptance_scenarios','model_acceptance_split_enabled','model_acceptance_min_required_days','model_sample_draws_per_pool_item','model_reuse_cap_per_episode','model_holdout_stochastic_draws','model_holdout_stochastic_rows','model_holdout_accepted_draws','model_holdout_accepted_days','model_holdout_min_accepted_draws_per_day','model_selection_rows','model_selection_scenarios','model_holdout_rows','model_mean_epistemic_std_norm','model_persistence_power_rmse_norm','model_skill_power_vs_persistence','model_skill_all_channels_vs_persistence','model_holdout_scenarios','model_train_scenarios','gjs_threshold','gjs_selection_days','gjs_selection_rows','gjs_calibration_days','gjs_calibration_rows','gjs_min_required_days','gjs_calibration_acceptance','gjs_calibration_power_rmse','gjs_calibration_accepted_power_rmse','gjs_calibration_interval_rmse','gjs_calibration_accepted_interval_rmse','gjs_rejected','model_expired_transitions')


def _model_history_fields(metrics):
    """Numeric diagnostics plus the explicitly textual bootstrap role."""
    return {k: (str(metrics.get(k, '')) if k == 'model_holdout_bootstrap_role'
                else float(metrics.get(k, float('nan')))) for k in MODEL_METRICS}


def config(owner, mbpo):
    return owner.cfg.sac.algo if mbpo else owner.cfg.algo


def attach_native(owner, device, mbpo):
    a = config(owner, mbpo)
    validate_reference_grid(owner.env)
    if a.get('training_backend') != 'geometry10_sb3_native_multirate_v1' or a['min_alpha'] is not None:
        raise ValueError('Expected the native SB3 configuration')
    mode = a.get("policy_observation_mode", "geometry10")
    if mbpo and mode != "geometry10":
        raise ValueError("Thermal6 is SAC-only; the current MBPO ensemble cannot predict cell temperature")
    owner.native_env = PVEnv(owner.env, owner.scenario_protocol, owner.scenario_rng,
                             schedule_seed=int(owner.seed), observation_mode=mode)
    schedule = owner.native_env.block_schedule
    if mbpo and schedule is not None and schedule.rehearsal == 0:
        import warnings
        from SAC_workspace.src.training.experiment_protocol import strict_block_max_days, required_model_days
        max_days = strict_block_max_days(schedule, int(a['replay_size']), int(owner.env.horizon))
        required = required_model_days(owner.cfg.model)
        if max_days < required:
            warnings.warn(f'Strict blocks: at most {max_days} active days vs {required} required; MBPO gate remains closed. This is a real-only diagnostic, not model-based sample-efficiency evidence.', RuntimeWarning)
    if mbpo and schedule is not None and schedule.rehearsal > 0:
        import warnings
        if schedule.width*int(owner.env.horizon) > int(a['replay_size']):
            warnings.warn('One focus/rehearsal block exceeds real replay capacity; some preceding diverse days will be evicted during focus. Model admission still requires independent active days.', RuntimeWarning)
    kwargs = None
    if mbpo:
        m = owner.cfg.model
        kwargs = dict(real_ratio=m.real_ratio, model_capacity=min(m.model_pool_capacity, m.model_retain_epochs*m.rollout_batch_size*m.rollout_length), reward_scale=a['reward_scale'], scenario_seed=owner.seed+1, model_seed=owner.seed+2, validation_fraction=m.model_holdout_fraction, max_model_reuse_per_episode=m.model_max_reuse_per_episode, updates_per_episode=int(owner.env.horizon)*int(a['updates_per_step']))
    owner.agent = NativePolicy(hidden_sizes=a['hidden_sizes'], lr=a['lr'], gamma=a['gamma'], tau=a['tau'], reward_scale=a['reward_scale'], alpha_init=a['alpha_init'], target_entropy=a['target_entropy'], min_alpha=a['min_alpha'], device=device, env=owner.native_env, replay_size=a['replay_size'], start_steps=a['start_steps'], batch_size=a['batch_size'], updates_per_step=a['updates_per_step'], mbpo_kwargs=kwargs, observation_mode=mode)
    # Native SB3 warm-up uses action_space.sample(). Preserve the separate,
    # paired exploration generator (the physical scenario stream is independent).
    owner.agent.model.action_space.seed(int(owner.seed)+int((owner.cfg.sac if mbpo else owner.cfg).protocol['split_seed'])+29)
    owner.exploration_rng = owner.agent.model.action_space.np_random
    bind_replay(owner, mbpo)


def bind_replay(owner, mbpo):
    rb = owner.agent.model.replay_buffer
    if mbpo:
        if not isinstance(rb, MixedReplay):
            raise ValueError('Expected the MBPO replay extension')
        owner.real_pool = rb.real_view()
        owner.model_pool = rb.model_pool
    else:
        if type(rb) is not ReplayBuffer:
            raise ValueError('Model-free SAC must use unmodified SB3 ReplayBuffer')
        owner.buffer = rb
    owner.exploration_rng = owner.agent.model.action_space.np_random


class EpisodeCallback(BaseCallback):
    def __init__(self, owner, mbpo):
        super().__init__(verbose=0)
        self.owner, self.mbpo = owner, mbpo
        self.infos = []
        self.real_states = []
        self.saturated = 0
        self.attempted = self.accepted = self.rejected = 0
        self.fit_seconds = self.rollout_seconds = 0.
        self.diagnostic_counts = dict.fromkeys(DIAGNOSTICS, 0)
        self.done = False

    def _on_step(self):
        infos, dones = self.locals['infos'], self.locals['dones']
        if len(infos) != 1 or len(dones) != 1 or self.done:
            raise RuntimeError('Expected a single, complete real PV episode')
        info = dict(infos[0])
        self.done = bool(dones[0])
        if bool(info.get('TimeLimit.truncated', False)):
            raise RuntimeError('Unexpected truncated PV day')
        next_obs = info['terminal_observation'] if self.done else self.locals['new_obs'][0]
        mode = getattr(self.owner.agent, 'observation_mode', 'geometry10')
        if mode == 'geometry10':
            remaining = next_obs[-1]
        else:
            from .env import check_policy_observation
            check_policy_observation(next_obs, mode)
            remaining = info['pv_remaining_fraction']
            expected = (self.owner.env.horizon - len(self.infos) - 1) / self.owner.env.horizon
            if not np.isclose(remaining, expected, atol=1e-6):
                raise RuntimeError('Physical clock differs from episode step')
        if self.done != bool(np.isclose(remaining, 0., atol=1e-7)):
            raise RuntimeError('Terminal next observation was lost by the native collector')
        if self.infos and info['scenario_id'] != self.infos[0]['scenario_id']:
            raise RuntimeError('Episode scenario changed')
        if not np.isclose(info['physical_reward_kwh'] * self.owner.agent.spec['reward_scale'], float(self.locals['rewards'][0]), rtol=2e-6, atol=1e-7):
            raise RuntimeError('Training reward wrapper mismatch')
        if self.done and mode != 'geometry10':
            self.terminal_policy_observation = np.array(next_obs, copy=True)
        self.infos.append(info)
        if self.mbpo:
            if max(float(info['dni_wm2']), float(info['dhi_wm2'])) >= 2000.:
                self.saturated += 1
            else:
                self.real_states.append(np.array(next_obs, copy=True))
        return True

    def _on_rollout_end(self):
        # SB3 2.7.1 has already stored the real transition; it has not yet
        # optimized this step. This is the intended MBPO branching point.
        o = self.owner
        o.env_steps = int(self.model.num_timesteps)
        if not self.mbpo:
            return
        a, m = config(o, True), o.cfg.model
        if o.env_steps > a['start_steps'] and o.env_steps % m.model_train_freq == 0:
            rb = self.model.replay_buffer
            if not self.done or rb.size() != min(o.env_steps, rb.buffer_size):
                raise RuntimeError('Model fitting must follow a committed real day')
            slot = (rb.pos-1) % rb.buffer_size
            if not bool(rb.dones[slot, 0]) or not np.isclose(rb.next_observations[slot, 0, -1], 0., atol=1e-7):
                raise RuntimeError('Model update occurred before terminal replay insertion')
            ac, rj, _ = o._fit_and_rollout()
            # Skill-gate failure may replace the model pool. Synchronize before
            # SAC samples, otherwise stale rejected generations would survive.
            rb.model_pool = o.model_pool
            self.accepted += ac; self.rejected += rj
            self.attempted += int(o.latest_model_metrics.get('model_attempted', 0))
            self.diagnostic_counts['model_fit_attempted'] += 1
            for key in DIAGNOSTICS:
                if key != 'model_fit_attempted':
                    self.diagnostic_counts[key] += int(o.latest_model_metrics.get(key, 0))
            self.fit_seconds += float(o.latest_model_metrics.get('model_fit_seconds', 0.))
            self.rollout_seconds += float(o.latest_model_metrics.get('model_rollout_seconds', 0.))


def thermal6_episode_diagnostics(infos):
    from collections import Counter
    from mbpo.geometry10 import POWER_NORM
    from .env import THERMAL6_TEMP_OFFSET_C, THERMAL6_TEMP_SCALE_C
    def series(key):
        vals = [row.get(key) for row in infos]
        if any(v is None for v in vals):
            return None
        try:
            x = np.asarray(vals, dtype=float)
        except (ValueError, TypeError):
            return None
        return x if np.isfinite(x).all() else None
    labels = Counter(str(row.get('weather_condition') or 'unknown') for row in infos)
    sources = sorted({str(row.get('weather_condition_source') or 'unspecified') for row in infos})
    power, temp = series('power_dc_w'), series('cell_temperature_c')
    pn = None if power is None else power / POWER_NORM
    tn = None if temp is None else (temp-THERMAL6_TEMP_OFFSET_C)/THERMAL6_TEMP_SCALE_C
    out = dict(weather_condition_source=';'.join(sources),
               weather_clear_steps=labels['clear'],
               weather_partly_cloudy_steps=labels['partly_cloudy'],
               weather_overcast_steps=labels['overcast'],
               weather_unknown_steps=len(infos)-sum(labels[k] for k in ('clear','partly_cloudy','overcast')),
               episode_power_norm_mean=None if pn is None else float(np.mean(pn)),
               episode_power_norm_p95=None if pn is None else float(np.quantile(pn,.95)),
               episode_power_norm_max=None if pn is None else float(np.max(pn)),
               episode_temperature_norm_min=None if tn is None else float(np.min(tn)),
               episode_temperature_norm_max=None if tn is None else float(np.max(tn)))
    for k in ('episode_diffuse_fraction','episode_dni_fraction','episode_clearsky_ratio','episode_cloud_type_mode'):
        x = series(k)
        out[k] = float(x[0]) if x is not None and np.allclose(x,x[0],rtol=0.,atol=1e-10) else None
    return out
def run_native_episode(owner, mbpo):
    started = time.perf_counter()
    model = owner.agent.model
    a = config(owner, mbpo)
    horizon = int(owner.env.horizon)
    before_steps, before_updates = int(model.num_timesteps), owner.agent.updates
    if before_steps != owner.env_steps or before_steps != owner.epoch*horizon:
        raise RuntimeError('Native and managed training counters disagree')
    schedule = getattr(owner.native_env, 'block_schedule', None)
    if schedule is not None and owner.native_env.completed_episodes != owner.epoch:
        raise RuntimeError('Block scheduler and committed episode counter disagree')
    owner.agent.logger.reset_episode()
    rb = model.replay_buffer
    expected_updates = max(0, before_steps+horizon-max(before_steps, int(a['start_steps'])))*int(a['updates_per_step'])
    if mbpo:
        rb.begin_episode(expected_updates)
    callback = EpisodeCallback(owner, mbpo)
    # Native collect_rollouts, replay.sample, train, action sampling, and reset.
    # Episode-sized chunks preserve the existing post-update transaction and
    # final-checkpoint protocol. Constant LR: no per-chunk schedule distortion.
    model.learn(total_timesteps=horizon, reset_num_timesteps=False, callback=callback, progress_bar=False)
    owner.env_steps = int(model.num_timesteps)
    update_delta = owner.agent.updates-before_updates
    if owner.env_steps != before_steps+horizon or len(callback.infos) != horizon or not callback.done or update_delta != expected_updates:
        raise RuntimeError('Incorrect native step/update budget or episode termination')
    if rb.size() != min(owner.env_steps, rb.buffer_size):
        raise RuntimeError('Native replay count mismatch')
    if getattr(owner.agent, 'observation_mode', 'geometry10') != 'geometry10':
        slot = (rb.pos-1) % rb.buffer_size
        if (not bool(rb.dones[slot, 0]) or bool(rb.timeouts[slot, 0]) or
                not np.array_equal(rb.next_observations[slot, 0], callback.terminal_policy_observation)):
            raise RuntimeError('Reduced observation terminal replay insertion mismatch')
    if owner.native_env.steps != 0:
        raise RuntimeError('Expected the next day to have been auto-reset')
    if not np.isfinite(owner.agent.alpha) or owner.agent.alpha <= 0:
        raise FloatingPointError('Nonfinite or nonpositive native entropy coefficient')
    for module in (model.actor, model.critic, model.critic_target):
        if not all(torch.isfinite(p).all().item() for p in module.parameters()):
            raise FloatingPointError('Nonfinite native SAC parameters')
    if any(p.grad is not None for p in model.critic_target.parameters()):
        raise RuntimeError('Gradient leaked into target critic')
    metrics = owner.agent.logger.means()
    if update_delta and any(not np.isfinite(v) for v in metrics.values()):
        raise RuntimeError('Native optimization metrics were not captured')
    if any(len(v) != update_delta//int(a['updates_per_step']) for v in owner.agent.logger.episode.values()):
        raise RuntimeError('Native training log count differs from optimizer invocations')
    info = callback.infos[-1]
    if schedule is not None:
        expected_day = schedule.at(int(owner.epoch))[0]
        if (info['scenario_id'] != expected_day or owner.native_env.completed_episodes != owner.epoch+1
                or owner.native_env.scenario_id != schedule.at(int(owner.epoch)+1)[0]):
            raise RuntimeError('Native terminal/auto-reset block schedule mismatch')
    owner.epoch += 1
    row = {'epoch':owner.epoch,'env_steps':owner.env_steps,'updates':owner.agent.updates,
           'scenario_id':info['scenario_id'],'weather_realization_seed':info['pv_weather_realization_seed'],
           'weather_uncertainty_enabled':info['pv_weather_uncertainty_enabled'],
           'return_kwh':float(sum(x['physical_reward_kwh'] for x in callback.infos)),
           'gross_energy_kwh':float(sum(x['energy_kwh'] for x in callback.infos)),
           'movement_cost_kwh':float(sum(x['movement_cost'] for x in callback.infos)),
           'alpha':owner.agent.alpha}
    if getattr(owner.agent, 'observation_mode', 'geometry10') == 'thermal6':
        row.update(thermal6_episode_diagnostics(callback.infos))
    if mbpo:
        counts = rb.batch_counts
        if len(counts) != update_delta or any(nr+nm != a['batch_size'] for nr,nm in counts):
            raise RuntimeError('Native mixed-replay accounting mismatch')
        nr = [x[0] for x in counts]; nm = [x[1] for x in counts]
        if len(rb.sampling_pool_sizes) != update_delta:
            raise RuntimeError('Native mixed-replay pool accounting mismatch')
        # A terminal refit can replace or clear the pool after earlier updates.
        # Use the largest pool actually available at a sampling call, not the
        # end-of-day pool, as the denominator of the aggregate reuse diagnostic.
        peak_pool = max(rb.sampling_pool_sizes, default=0)
        if sum(nm) > int(np.floor(rb.max_model_reuse_per_episode*peak_pool + 1e-9)):
            raise RuntimeError('Native synthetic replay aggregate budget exceeded')
        if callback.attempted != callback.accepted+callback.rejected:
            raise RuntimeError('Synthetic acceptance accounting mismatch')
        e = envelope_counts(np.asarray(callback.real_states), owner.env.unwrapped) if callback.real_states else {'envelope_checked':0,'envelope_violations':0,'envelope_irradiance_saturated':0}
        row.update(real_replay_size=rb.size(),model_replay_size=len(owner.model_pool),model_fits=owner.dynamics.fit_count,
            synthetic_generated=callback.accepted,synthetic_attempted=callback.attempted,synthetic_accepted=callback.accepted,synthetic_rejected=callback.rejected,
            synthetic_samples_used=int(sum(nm)),real_samples_used=int(sum(nr)),
            model_peak_sampling_pool_size=peak_pool,
            model_sample_draws_per_pool_item=float(sum(nm)/max(peak_pool,1)),
            model_reuse_cap_per_episode=(float(rb.max_model_reuse_per_episode) if mbpo else 0.0),
            **callback.diagnostic_counts,
            real_envelope_checked=e['envelope_checked'],real_envelope_violations=e['envelope_violations'],real_irradiance_saturated=callback.saturated+e['envelope_irradiance_saturated'],
            model_train_seconds=callback.fit_seconds,model_fit_seconds=callback.fit_seconds,model_rollout_seconds=callback.rollout_seconds,model_total_seconds=callback.fit_seconds+callback.rollout_seconds,
            mean_real_batch=float(np.mean(nr)) if nr else float('nan'),mean_model_batch=float(np.mean(nm)) if nm else float('nan'))
    row['episode_seconds'] = float(time.perf_counter()-started)
    row.update(metrics)
    # Legacy report columns remain explicit unavailable values; never fabricate
    # statistics or patch SAC internals to collect them.
    for k in ('entropy','q_mean','target_mean','critic_grad_norm','actor_grad_norm'):
        row[k] = float('nan')
    if mbpo:
        for k, value in _model_history_fields(owner.latest_model_metrics).items():
            # Keep direct episode-level reuse counters rather than replacing
            # them with missing fit metrics.
            row.setdefault(k, value)
        rb.batch_counts.clear()
        rb.sampling_pool_sizes.clear()
    path = owner.history_path if mbpo else owner._episode_path
    with path.open('a',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
    return row


def restore_replay(owner, state, mbpo):
    owner.agent.load_replay_state(state)
    bind_replay(owner, mbpo)
    if owner.agent.model.replay_buffer.size() != min(owner.agent.model.num_timesteps, owner.agent.model.replay_buffer.buffer_size):
        raise ValueError('Checkpoint native replay and interaction count disagree')
    adapter = getattr(owner, 'native_env', None)
    if getattr(adapter, 'block_schedule', None) is not None:
        completed, remainder = divmod(int(owner.agent.model.num_timesteps), int(owner.env.horizon))
        if remainder:
            raise ValueError('Block checkpoint is not at a complete episode boundary')
        adapter.restore_schedule_index(completed)
