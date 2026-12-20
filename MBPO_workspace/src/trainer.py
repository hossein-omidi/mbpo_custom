# THERMAL6_MODE_V2
# POSTPROCESSING_TRAJECTORY_UNCERTAINTY_V1
# PVWATT_DEV_REPAIR_V3
"""Modern, Ray-free MBPO runner. Reference MDP + SAME PyTorch SAC optimizer.
Real interactions are chronological; model samples are generated separately and
never inserted in the real replay or used as ground truth for ensemble fitting.
"""
from __future__ import annotations
from mbpo.audit_support import bind_run, episode_commit, recover_history, envelope_counts, sha_file
from mbpo.geometry10 import TAU
import csv
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from SAC_workspace.src.config.config import write_snapshot
from SAC_workspace.src.environment.environment import SACEnvironment
from SB3_workspace.workflow import attach_native, run_native_episode, restore_replay
from SB3_workspace.workflow import restore_exploration_rng
from SB3_workspace.policy import require_cpu_runtime
from SAC_workspace.src.training.replay_buffer import ReplayBuffer
from SAC_workspace.src.training.trainer import seed_all
from MBPO_workspace.src.config import MBPOConfig, config_digest
from MBPO_workspace.src.dynamics import DynamicsEnsemble,StructuredFakeEnv
from MBPO_workspace.src.ensemble_tools import calibration_ready, calibration_counts, model_acceptance_passes
from SAC_workspace.src.training.experiment_protocol import (
    PeriodicEvaluator, build_scenario_protocol, persist_scenario_protocol,
    prepare_run_metadata, start_training_session, finish_run_metadata,
    canonical_json_sha256,
)


def _assert_state_equal(actual, expected, label):
    """Fail closed when duplicated checkpoint replay snapshots disagree."""
    def equal(left, right):
        if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
            if not isinstance(left, np.ndarray) or not isinstance(right, np.ndarray):
                return False
            if left.shape != right.shape or left.dtype != right.dtype:
                return False
            return bool(np.array_equal(left, right, equal_nan=True))
        if isinstance(left, dict) or isinstance(right, dict):
            if not isinstance(left, dict) or not isinstance(right, dict):
                return False
            return (left.keys() == right.keys()
                    and all(equal(left[key], right[key]) for key in left))
        if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
            if not isinstance(left, (list, tuple)) or not isinstance(right, (list, tuple)):
                return False
            return (type(left) is type(right) and len(left) == len(right)
                    and all(equal(a, b) for a, b in zip(left, right)))
        if isinstance(left, (float, np.floating)) and isinstance(right, (float, np.floating)):
            if np.isnan(left) and np.isnan(right):
                return True
        try:
            value = left == right
            return bool(value) if np.ndim(value) == 0 else False
        except Exception:
            return False

    if not equal(actual, expected):
        raise ValueError(f"Restored {label} differs from its independently exported checkpoint snapshot")

def validate_model_fit_frequency(model_train_freq, horizon):
    """Require model refits at complete episode boundaries."""
    frequency = int(model_train_freq)
    steps = int(horizon)
    if frequency <= 0 or steps <= 0 or frequency % steps != 0:
        raise ValueError(
            'model_train_freq must be a positive integer multiple of the '
            'real episode horizon'
        )
    return frequency


class MBPOTrainer:
    def __init__(self, cfg: MBPOConfig, outdir, seed=0, device='cpu', resume=None,
                 env_factory=SACEnvironment):
        require_cpu_runtime(device)
        if cfg.sac.algo.get('policy_observation_mode', 'geometry10') != 'geometry10':
            raise ValueError('Thermal6-family modes are SAC-only; MBPO requires Geometry10')
        seed_all(int(seed), device='cpu')
        self.cfg = cfg
        self.seed = int(seed)
        self.device = device
        self.outdir = Path(outdir).resolve()
        self.outdir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.outdir / 'episodes.csv'
        self.cfg_path = self.outdir / 'config.json'
        self.resolved_path = self.outdir / 'resolved_mdp.json'

        if resume is None:
            existing = [
                self.history_path, self.cfg_path, self.resolved_path,
                self.outdir / 'scenario_split.json', self.outdir / 'run_metadata.json',
                self.outdir / 'periodic_evaluation', *self.outdir.glob('*.pt'),
            ]
            if any(path.exists() for path in existing):
                raise FileExistsError(
                    'Run data already exists in {}; choose a fresh run or --resume'.format(self.outdir))
        else:
            if not self.cfg_path.is_file():
                raise FileNotFoundError('Run config.json is missing')
            saved_cfg = json.loads(self.cfg_path.read_text(encoding='utf-8'))
            requested_cfg = json.loads(json.dumps(cfg.to_dict()))
            if saved_cfg != requested_cfg:
                raise ValueError('The requested configuration differs from the original run')

        self.env = env_factory(cfg.sac.train_env)
        self.eval_env = None
        try:
            self.env.seed(seed)
            self.eval_env = env_factory(cfg.sac.eval_env)
            self.eval_env.seed(seed)
            if self.eval_env.resolved_mdp != self.env.resolved_mdp:
                raise ValueError('Training and periodic-evaluation environments have different physical MDP fingerprints')
            horizon = int(self.env.horizon)
            if horizon <= 0:
                raise ValueError('The real PV environment has an invalid episode horizon')
            validate_model_fit_frequency(cfg.model.model_train_freq, horizon)

            a = cfg.sac.algo
            self.agent = None  # constructed after the scenario protocol
            m = cfg.model
            self.dynamics = DynamicsEnsemble(
                num_models=m.num_models, num_elites=m.num_elites,
                hidden_dim=m.hidden_dim, lr=m.model_lr, device=device, seed=seed + 100,
            )
            self.dynamics.gjs_quantile = m.gjs_quantile
            self.dynamics.gjs_min_days = int(m.min_holdout_scenarios)
            self.dynamics.require_independent_acceptance = bool(m.require_model_skill)
            self.fake_env = StructuredFakeEnv(self.dynamics, self.env)
            self.real_pool = None  # bound to native SB3 replay
            self.model_pool = None  # bound to native SB3 replay
            self.rng = np.random.default_rng(seed + 3)
            self.scenario_protocol = build_scenario_protocol(cfg.sac.manifest, cfg.sac.protocol)
            persist_scenario_protocol(self.outdir, self.scenario_protocol, resume=resume is not None)
            self.scenario_rng = np.random.default_rng(
                int(seed) + int(cfg.sac.protocol['split_seed']) + 17)
            # Match SAC's initial exploration stream for paired-seed comparisons.
            self.exploration_rng = np.random.default_rng(
                int(seed) + int(cfg.sac.protocol['split_seed']) + 29)
            self.evaluator = PeriodicEvaluator(
                self.eval_env, self.scenario_protocol, self.outdir, algorithm='mbpo',
                seed=seed, config_sha256=config_digest(cfg), resolved_mdp=self.env.resolved_mdp)
            prepare_run_metadata(
                self.outdir, algorithm='mbpo', seed=seed,
                config_sha256=config_digest(cfg),
                shared_sac_config_sha256=canonical_json_sha256(cfg.sac.to_dict()),
                resolved_mdp=self.env.resolved_mdp, protocol=self.scenario_protocol,
                horizon=horizon, resume=resume is not None)
            self.epoch = 0
            self.env_steps = 0
            self.latest_model_metrics = {}
            self.last_model_step = 0
            attach_native(self, device, mbpo=True)
            bind_run(self.outdir, resume is not None, self.env.resolved_mdp)

            if resume is None:
                cfg_tmp = self.cfg_path.with_name(self.cfg_path.name + '.tmp')
                mdp_tmp = self.resolved_path.with_name(self.resolved_path.name + '.tmp')
                cfg_tmp.write_text(json.dumps(cfg.to_dict(), indent=2, sort_keys=True), encoding='utf-8')
                mdp_tmp.write_text(json.dumps(self.env.resolved_mdp, indent=2, sort_keys=True), encoding='utf-8')
                os.replace(cfg_tmp, self.cfg_path)
                os.replace(mdp_tmp, self.resolved_path)
            else:
                if (not self.resolved_path.is_file()
                        or json.loads(self.resolved_path.read_text(encoding='utf-8')) != self.env.resolved_mdp):
                    raise ValueError('The physical simulator differs from the checkpoint run')
                self.load(resume)
            if resume is None:
                self.save()  # recoverable epoch-zero boundary
        except Exception:
            try:
                self.env.close()
            except Exception:
                pass
            if self.eval_env is not None:
                try:
                    self.eval_env.close()
                except Exception:
                    pass
            raise

    def _fit_and_rollout(self):
        m = self.cfg.model
        holdout_scenarios = int(self.real_pool.active_holdout_scenario_count)
        train_scenarios = int(self.real_pool.active_train_scenario_count)
        gjs_counts = dict(gjs_selection_days=0,gjs_selection_rows=0,
                          gjs_calibration_days=0,gjs_calibration_rows=0)
        gjs_ready=True
        gjs_counts=dict(gjs_selection_days=0,gjs_calibration_days=0,gjs_selection_rows=0,gjs_calibration_rows=0)
        if m.require_model_skill or m.gjs_quantile is not None:
            gjs_counts=calibration_counts(self.real_pool,m.model_holdout_fraction)
            gjs_ready=calibration_ready(self.real_pool,m.model_holdout_fraction,
                                        min_days=m.min_holdout_scenarios)
        if (holdout_scenarios < m.min_holdout_scenarios
                or train_scenarios < m.min_holdout_scenarios or not gjs_ready):
            self.model_pool = ReplayBuffer(capacity=self.model_pool.capacity,
                                           seed=self.seed + 2 + self.dynamics.fit_count)
            self.latest_model_metrics = {
                'model_skipped': (
                    f'Insufficient independent-day split: train={train_scenarios}, '
                    f'holdout={holdout_scenarios}, model selection={gjs_counts["gjs_selection_days"]}, '
                    f'model acceptance={gjs_counts["gjs_calibration_days"]}, '
                    f'required_each={m.min_holdout_scenarios if (m.require_model_skill or m.gjs_quantile is not None) else 0}'),
                'model_train_scenarios': train_scenarios,
                'model_holdout_scenarios': holdout_scenarios,
                **(gjs_counts if m.gjs_quantile is not None else dict.fromkeys(gjs_counts, 0)),
                'model_selection_scenarios': gjs_counts['gjs_selection_days'],
                'model_selection_rows': gjs_counts['gjs_selection_rows'],
                'model_acceptance_scenarios': gjs_counts['gjs_calibration_days'] if m.require_model_skill else 0,
                'model_acceptance_rows': gjs_counts['gjs_calibration_rows'] if m.require_model_skill else 0,
                'model_acceptance_split_enabled': 0,  # no fit performed
                'gjs_min_required_days': int(m.min_holdout_scenarios) if m.gjs_quantile is not None else 0,
                'model_acceptance_min_required_days': int(m.min_holdout_scenarios) if m.require_model_skill else 0,
                'model_fit_seconds': 0.0, 'model_rollout_seconds': 0.0,
                'model_attempted': 0, 'model_accepted': 0, 'model_rejected': 0,
            }
            return 0, 0, float('nan')

        fit_started = time.perf_counter()
        stats = self.dynamics.fit(
            self.real_pool, holdout_fraction=m.model_holdout_fraction,
            max_samples=m.model_max_train_samples, epochs=m.model_epochs,
            patience=m.model_patience, batch_size=m.model_batch_size,
            min_acceptance_fraction=m.model_min_acceptance_fraction,
            acceptance_bootstrap_replicates=m.model_acceptance_bootstrap_replicates,
            acceptance_confidence=m.model_acceptance_confidence,
            acceptance_max_std=m.uncertainty_max_std)
        fit_seconds = time.perf_counter() - fit_started
        self.latest_model_metrics = {**stats, 'model_fit_seconds': fit_seconds,
                                     'model_fit_completed': 1, 'model_skill_pass': 0,
                                     'model_holdout_scenarios': holdout_scenarios,
                                     'model_train_scenarios': train_scenarios}
        if m.require_model_skill and not model_acceptance_passes(
                stats, m.min_holdout_scenarios, m.model_min_acceptance_fraction):
            self.model_pool = ReplayBuffer(capacity=self.model_pool.capacity,
                                           seed=self.seed + 2 + self.dynamics.fit_count)
            self.latest_model_metrics.update({
                'model_skipped': 'Model-selection gate failed: selection skill, independent-day forecast mean/CRPS skill bounds, acceptance fraction, or physical support failed',
                'model_rollout_seconds': 0.0, 'model_attempted': 0,
                'model_accepted': 0, 'model_rejected': 0,
            })
            self.last_model_step = self.env_steps
            return 0, 0, float('nan')

        self.latest_model_metrics['model_skill_pass'] = 1
        self.latest_model_metrics['model_expired_transitions'] = self.model_pool.prune_before_generation(
            self.dynamics.fit_count - m.model_retain_epochs + 1)
        states, scenario_ids = self.real_pool.rollout_states(m.rollout_batch_size, with_scenarios=True)
        if not len(states):
            self.latest_model_metrics.update({
                'model_skipped': 'No nonterminal real states available for rollout',
                'model_rollout_seconds': 0.0, 'model_attempted': 0,
                'model_accepted': 0, 'model_rejected': 0,
            })
            return 0, 0, float('nan')
        rollout_started = time.perf_counter()
        actions = self.agent.act(states, deterministic=False)
        ns, rew, dones, uncertainty, mask = self.fake_env.step(
            states, actions, max_std=m.uncertainty_max_std, stochastic=True,
            scenario_ids=scenario_ids, project_to_bounds=False)
        accepted = 0
        for j in np.flatnonzero(mask):
            self.model_pool.add(states[j], actions[j], float(rew[j]), ns[j], bool(dones[j]), generation=self.dynamics.fit_count)
            accepted += 1
        if accepted and not np.isfinite(uncertainty[mask]).all():
            raise FloatingPointError('Nonfinite model ensemble uncertainty')
        rollout_seconds = time.perf_counter() - rollout_started
        self.latest_model_metrics.update({
            **self.fake_env.last_feasibility,
            'model_attempted': int(len(states)), 'model_accepted': int(accepted),
            'model_rejected': int(len(states) - accepted),
            'model_rollout_seconds': float(rollout_seconds),
            'model_mean_epistemic_std_norm': float(np.mean(uncertainty[mask])) if accepted else float('nan'),
        })
        self.last_model_step = self.env_steps
        return int(accepted), int(len(states) - accepted), (
            float(np.mean(uncertainty[mask])) if accepted else float('nan'))

    def train_episode(self):
        return run_native_episode(self, mbpo=True)

    def save(self, name='latest.pt'):
        rng = self.env.unwrapped.np_random
        ck = {
            'schema': 2, 'config': self.cfg.to_dict(), 'config_hash': config_digest(self.cfg),
            'resolved_mdp': self.env.resolved_mdp, 'seed': self.seed,
            'epoch': self.epoch, 'env_steps': self.env_steps,
            'algorithm': 'mbpo',
            'episode_commit': episode_commit(self.history_path, self.epoch, self.env_steps, self.env.horizon, updates=self.agent.updates),
            'training_identity_sha256': sha_file(self.outdir / 'training_identity.json'),
            'scenario_protocol_sha256': self.scenario_protocol['protocol_sha256'],
            'scenario_rng': self.native_env.checkpoint_rng()[0],
            'exploration_rng': self.exploration_rng.bit_generator.state,
            'agent': self.agent.state_dict(), 'dynamics': self.dynamics.state_dict(),
            'sb3_replay': self.agent.replay_state(),
            'real_pool': self.real_pool.state_dict(), 'model_pool': self.model_pool.state_dict(),
            'latest_model_metrics': self.latest_model_metrics, 'last_model_step': self.last_model_step,
            'torch_rng': torch.get_rng_state(),
            'torch_cuda_rng': torch.cuda.get_rng_state_all() if self.agent.device.type == 'cuda' else None,
            'numpy_rng': np.random.get_state(), 'python_rng': random.getstate(),
            'env_rng': self.native_env.checkpoint_rng()[1],
            'mbpo_rng': self.rng.bit_generator.state,
        }
        path = self.outdir / name
        tmp = path.with_suffix('.tmp')
        with tmp.open('wb') as f:
            torch.save(ck,f); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
        return path

    def load(self, path):
        ck = torch.load(path, map_location='cpu', weights_only=False)
        if (ck.get('schema') != 2 or ck.get('config_hash') != config_digest(self.cfg)
                or ck.get('seed') != self.seed):
            raise ValueError('Unrecognized MBPO checkpoint/config/seed; old checkpoints require a fresh run')
        if ck.get('resolved_mdp') != self.env.resolved_mdp:
            raise ValueError('Physical simulator parameters changed since training')
        if ck.get('scenario_protocol_sha256') != self.scenario_protocol['protocol_sha256']:
            raise ValueError('Checkpoint scenario split differs from current protocol')
        if ck.get('training_identity_sha256') != sha_file(self.outdir / 'training_identity.json'):
            raise ValueError('Checkpoint training identity mismatch')
        from mbpo.audit_release import checkpoint_identity
        checkpoint_identity(ck,'mbpo',self.seed,ck['epoch'],ck['env_steps'])
        if ck['env_steps']!=ck['epoch']*self.env.horizon: raise ValueError('Checkpoint episode/interaction mismatch')
        self.agent.load_state_dict(ck['agent'])
        self.dynamics.load_state_dict(ck['dynamics'])
        restore_replay(self, ck['sb3_replay'], True)
        _assert_state_equal(self.real_pool.state_dict(), ck['real_pool'], 'real replay')
        _assert_state_equal(self.model_pool.state_dict(), ck['model_pool'], 'synthetic replay')
        self.epoch = int(ck['epoch'])
        self.env_steps = int(ck['env_steps'])
        self.latest_model_metrics = dict(ck['latest_model_metrics'])
        self.last_model_step = int(ck['last_model_step'])
        self.rng.bit_generator.state = ck['mbpo_rng']
        self.scenario_rng.bit_generator.state = ck['scenario_rng']
        restore_exploration_rng(self, ck['exploration_rng'])
        torch.set_rng_state(ck['torch_rng'])
        if self.agent.device.type == 'cuda' and ck['torch_cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(ck['torch_cuda_rng'])
        np.random.set_state(ck['numpy_rng'])
        random.setstate(ck['python_rng'])
        rg = self.env.unwrapped.np_random
        if hasattr(rg, 'set_state'):
            rg.set_state(ck['env_rng'])
        else:
            rg.bit_generator.state = ck['env_rng']
        recover_history(self.history_path, ck.get('episode_commit'), self.epoch,
                        self.env_steps, self.env.horizon, updates=self.agent.updates)
        self.evaluator.reconcile(self.epoch, self.env.horizon)

    def train(self, epochs=None, *, pause_after=None):
        target = self.cfg.sac.algo['epochs'] if epochs is None else int(epochs)
        if target < self.epoch:
            raise ValueError('Cannot train backwards')
        completed = False
        eval_interval = int(self.cfg.sac.protocol['evaluation_interval_episodes'])
        checkpoint_interval = int(self.cfg.sac.algo['checkpoint_interval'])
        if pause_after is not None:
            if not self.epoch < pause_after < target or pause_after % eval_interval or pause_after % checkpoint_interval:
                raise ValueError('Pause must be a future scheduled checkpoint and evaluation boundary before the final epoch')
        paused = False
        start_training_session(self.outdir, starting_epoch=self.epoch)
        started = time.perf_counter()
        try:
            if (self.epoch > 0 and (self.epoch % eval_interval == 0 or self.epoch == target)
                    and not self.evaluator.has_evaluation(epoch=self.epoch, env_steps=self.env_steps)):
                self.evaluator.evaluate(self.agent, epoch=self.epoch,
                                        env_steps=self.env_steps, updates=self.agent.updates)
            while self.epoch < target:
                r = self.train_episode()
                print('epoch={:5d} real_steps={:7d} day={} net={:.5f}kWh alpha={:.4g} model={} synthetic={} ratio={:.3g}'.format(
                    r['epoch'], r['env_steps'], r['scenario_id'], r['return_kwh'], r['alpha'], r['model_fits'],
                    r['synthetic_accepted'],
                    r['mean_model_batch'] / self.cfg.sac.algo['batch_size']
                    if np.isfinite(r['mean_model_batch']) else 0), flush=True)
                final_epoch = self.epoch == target
                if self.epoch % checkpoint_interval == 0 or final_epoch:
                    self.save()
                if self.epoch % eval_interval == 0 or final_epoch:
                    ev = self.evaluator.evaluate(self.agent, epoch=self.epoch,
                                                 env_steps=self.env_steps, updates=self.agent.updates)
                    print('  validation: mean_net={:.6f} kWh ({} fixed days; {:.1f}s)'.format(
                        ev['mean_net_energy_kwh'], ev['n_scenarios'], ev['evaluation_seconds']), flush=True)
                if pause_after is not None and self.epoch == pause_after:
                    break
            self.save()
            paused = pause_after is not None and self.epoch == pause_after
            completed = not paused
        finally:
            try:
                finish_run_metadata(self.outdir, final_epoch=self.epoch, env_steps=self.env_steps,
                                    training_seconds=time.perf_counter() - started,
                                    status='completed' if completed else ('paused' if paused else 'failed'))
            finally:
                self.env.close()
                if self.eval_env is not None:
                    self.eval_env.close()

