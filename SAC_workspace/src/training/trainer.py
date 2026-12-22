# THERMAL6_MODE_V2
# POSTPROCESSING_TRAJECTORY_UNCERTAINTY_V1
# PVWATT_DEV_REPAIR_V3
"""Standalone finite-horizon SAC trainer; never calls a learned dynamics model."""
from __future__ import annotations
from mbpo.audit_support import bind_run, episode_commit, recover_history, envelope_counts, sha_file
import csv
import hashlib
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from SAC_workspace.src.config.config import SACConfig, write_snapshot
from SAC_workspace.src.environment.environment import SACEnvironment
from SB3_workspace.workflow import attach_native, run_native_episode, restore_replay
from SB3_workspace.workflow import restore_exploration_rng
from SB3_workspace.policy import sac_device
from SAC_workspace.src.training.experiment_protocol import (
    PeriodicEvaluator, build_scenario_protocol, persist_scenario_protocol,
    prepare_run_metadata, start_training_session, finish_run_metadata,
    canonical_json_sha256,
)


def seed_all(seed, device='cpu'):
    sac_device(device)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def config_hash(cfg):
    return hashlib.sha256(json.dumps(cfg.to_dict(), sort_keys=True).encode()).hexdigest()


class SACTrainer:
    def __init__(self, cfg: SACConfig, outdir, seed=0, device='cpu', resume=None):
        seed_all(seed, device=device)
        self.cfg, self.seed = cfg, int(seed)
        self.outdir = Path(outdir).resolve()
        self.outdir.mkdir(parents=True, exist_ok=True)
        self._episode_path = self.outdir / 'episodes.csv'
        snapshot_path = self.outdir / 'config.json'
        self._resolved_path = self.outdir / 'resolved_mdp.json'
        if resume is None and any(p.exists() for p in (
                self._episode_path, snapshot_path, self._resolved_path,
                self.outdir / 'scenario_split.json', self.outdir / 'run_metadata.json',
                self.outdir / 'periodic_evaluation')):
            raise FileExistsError(f'Run data already exists in {self.outdir}; choose a fresh run or --resume')
        if resume is not None:
            if not snapshot_path.is_file():
                raise FileNotFoundError('Resume requires the matching original config.json')
            old_snapshot = json.loads(snapshot_path.read_text(encoding='utf-8'))
            if old_snapshot != json.loads(json.dumps(cfg.to_dict())):
                raise ValueError('Run snapshot differs from current reference configuration; start a fresh run')
        else:
            write_snapshot(cfg, snapshot_path)

        self.env = SACEnvironment(cfg.train_env)
        self.eval_env = None
        try:
            self.env.seed(seed)
            if resume is None:
                self._resolved_path.write_text(
                    json.dumps(self.env.resolved_mdp, indent=2, sort_keys=True), encoding='utf-8')
            elif not self._resolved_path.is_file():
                raise FileNotFoundError('Cannot resume: resolved_mdp.json is missing')
            elif json.loads(self._resolved_path.read_text(encoding='utf-8')) != self.env.resolved_mdp:
                raise ValueError('Effective PVTrackingEnv physics changed since checkpoint')

            self.agent = None  # constructed after the scenario protocol
            self.buffer = None  # bound to native SB3 replay
            self.scenario_protocol = build_scenario_protocol(cfg.manifest, cfg.protocol)
            persist_scenario_protocol(self.outdir, self.scenario_protocol, resume=resume is not None)
            self.scenario_rng = np.random.default_rng(
                int(seed) + int(cfg.protocol['split_seed']) + 17)
            # Separate exploration RNG gives paired SAC/MBPO seeds identical initial random actions.
            self.exploration_rng = np.random.default_rng(
                int(seed) + int(cfg.protocol['split_seed']) + 29)
            self.eval_env = SACEnvironment(cfg.eval_env)
            self.eval_env.seed(seed)
            if self.eval_env.resolved_mdp != self.env.resolved_mdp:
                raise ValueError('Training and periodic-evaluation environments have different physical MDP fingerprints')
            self.evaluator = PeriodicEvaluator(
                self.eval_env, self.scenario_protocol, self.outdir, algorithm='sac',
                seed=seed, config_sha256=config_hash(cfg), resolved_mdp=self.env.resolved_mdp)
            prepare_run_metadata(
                self.outdir, algorithm='sac', seed=seed,
                config_sha256=config_hash(cfg),
                shared_sac_config_sha256=canonical_json_sha256(cfg.to_dict()),
                resolved_mdp=self.env.resolved_mdp, protocol=self.scenario_protocol,
                horizon=self.env.horizon, resume=resume is not None,
                policy_observation_mode=cfg.algo.get("policy_observation_mode", "geometry10"),
                policy_encoder=cfg.algo.get('policy_encoder'))
            self.epoch, self.env_steps = 0, 0
            attach_native(self, device, mbpo=False)
            bind_run(self.outdir, resume is not None, self.env.resolved_mdp)
            if resume is not None:
                self.load(resume)
            if resume is None:
                self.save()  # recoverable epoch-zero boundary
        except Exception:
            self.env.close()
            if self.eval_env is not None:
                self.eval_env.close()
            raise

    def train_episode(self):
        return run_native_episode(self, mbpo=False)

    def save(self, name='latest.pt'):
        # Checkpoints are saved only at full episode boundaries.
        data = {
            'schema': 2, 'hash': config_hash(self.cfg), 'seed': self.seed,
            'epoch': self.epoch, 'env_steps': self.env_steps,
            'algorithm': 'sac',
            'episode_commit': episode_commit(self._episode_path, self.epoch, self.env_steps, self.env.horizon, updates=self.agent.updates),
            'training_identity_sha256': sha_file(self.outdir / 'training_identity.json'),
            'scenario_protocol_sha256': self.scenario_protocol['protocol_sha256'],
            'scenario_rng': self.native_env.checkpoint_rng()[0],
            'exploration_rng': self.exploration_rng.bit_generator.state,
            'agent': self.agent.state_dict(), 'replay': self.agent.replay_state(),
            'resolved_mdp': self.env.resolved_mdp,
            'torch_rng': torch.get_rng_state(),
            'torch_cuda_rng': torch.cuda.get_rng_state_all() if self.agent.device.type == 'cuda' else None,
            'numpy_rng': np.random.get_state(), 'python_rng': random.getstate(),
            'environment_rng': self.native_env.checkpoint_rng()[1],
        }
        dest = self.outdir / name
        tmp = dest.with_suffix('.tmp')
        with tmp.open('wb') as f:
            torch.save(data,f); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,dest)
        return dest

    def load(self, path):
        # Trusted, locally generated checkpoint only; never load untrusted .pt files.
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        if (ckpt.get('schema') != 2 or ckpt.get('hash') != config_hash(self.cfg)
                or ckpt.get('seed') != self.seed):
            raise ValueError('Checkpoint schema/configuration/seed mismatch; old checkpoints require a fresh run')
        if ckpt.get('resolved_mdp') != self.env.resolved_mdp:
            raise ValueError('Saved MDP simulator defaults differ from current environment')
        if ckpt.get('scenario_protocol_sha256') != self.scenario_protocol['protocol_sha256']:
            raise ValueError('Checkpoint scenario split differs from current protocol')
        if ckpt.get('training_identity_sha256') != sha_file(self.outdir / 'training_identity.json'):
            raise ValueError('Checkpoint training identity mismatch')
        from mbpo.audit_release import checkpoint_identity
        checkpoint_identity(ckpt,'sac',self.seed,ckpt['epoch'],ckpt['env_steps'])
        if ckpt['env_steps']!=ckpt['epoch']*self.env.horizon: raise ValueError('Checkpoint episode/interaction mismatch')
        self.agent.load_state_dict(ckpt['agent'])
        restore_replay(self, ckpt['replay'], False)
        self.epoch, self.env_steps = int(ckpt['epoch']), int(ckpt['env_steps'])
        self.scenario_rng.bit_generator.state = ckpt['scenario_rng']
        restore_exploration_rng(self, ckpt['exploration_rng'])
        torch.set_rng_state(ckpt['torch_rng'])
        if self.agent.model.num_timesteps != self.env_steps:
            raise ValueError('Native SAC timestep count differs from checkpoint')
        if self.agent.device.type == 'cuda':
            if not isinstance(ckpt.get('torch_cuda_rng'), list) or len(ckpt['torch_cuda_rng']) != 1:
                raise ValueError('CUDA resume needs a CUDA checkpoint. Stage a CPU migration first.')
            torch.cuda.set_rng_state_all(ckpt['torch_cuda_rng'])
        elif ckpt.get('torch_cuda_rng') is not None:
            raise ValueError('Cannot silently switch a CUDA training run to CPU')
        np.random.set_state(ckpt['numpy_rng'])
        random.setstate(ckpt['python_rng'])
        rng = self.env.unwrapped.np_random
        if hasattr(rng, 'set_state'):
            rng.set_state(ckpt['environment_rng'])
        else:
            rng.bit_generator.state = ckpt['environment_rng']
        recover_history(self._episode_path, ckpt.get('episode_commit'), self.epoch,
                        self.env_steps, self.env.horizon, updates=self.agent.updates)
        self.evaluator.reconcile(self.epoch, self.env.horizon)
        print(f'Restored SAC on {self.agent.device}: epoch={self.epoch} steps={self.env_steps} '
              f'updates={self.agent.updates} replay={self.buffer.size()}', flush=True)

    def _archive_inherited_evaluations(self, until, interval):
        """Retain authenticated former finals outside the active reporting grid."""
        import io
        import tempfile
        from mbpo.audit_support import atomic_bytes
        directory = self.evaluator.eval_dir
        tables = {}
        for name in ('evaluations.csv', 'evaluation_days.csv'):
            path = directory / name
            if not path.exists():
                return  # completion checks will reject a missing table
            original = path.read_bytes()
            reader = csv.DictReader(io.StringIO(original.decode('utf-8'), newline=''))
            tables[path] = (original, reader.fieldnames, list(reader))
        extra = {int(r['epoch']) for _, _, rows in tables.values() for r in rows
                 if 0 < int(r['epoch']) < until and int(r['epoch']) % interval}
        if not extra:
            return
        meta = json.loads((self.outdir / "run_metadata.json").read_text(encoding="utf-8"))
        if not extra.issubset(set(meta.get("former_final_epochs", []))):
            raise ValueError("Unexpected off-schedule evaluation without completed parent")
        with self._episode_path.open(newline='', encoding='utf-8') as stream:
            history = {int(r['epoch']): int(r['updates']) for r in csv.DictReader(stream)}
        for epoch in sorted(extra):
            if not self.evaluator.has_evaluation(epoch=epoch, env_steps=epoch*self.env.horizon):
                raise ValueError(f'Invalid inherited evaluation at {epoch}')
        for row in tables[directory / 'evaluations.csv'][2]:
            epoch = int(row['epoch'])
            if epoch in extra and int(row['updates']) != history[epoch]:
                raise ValueError('Inherited evaluation update mismatch')
        backup = Path(tempfile.mkdtemp(prefix='former_finals_', dir=directory))
        replacements = {}
        for path, (original, fields, rows) in tables.items():
            atomic_bytes(backup / path.name, original)
            output = io.StringIO(newline='')
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(r for r in rows if int(r['epoch']) not in extra)
            replacements[path] = output.getvalue().encode()
        # Preserve actor files and markers in place. The active grid is CSV-based.
        atomic_bytes(backup / 'epochs.json', json.dumps(sorted(extra)).encode())
        try:
            for path, data in replacements.items():
                atomic_bytes(path, data)
        except BaseException:
            for path, (original, _, _) in tables.items():
                atomic_bytes(path, original)
            raise

    def train(self, epochs=None, *, pause_after=None):
        until = self.cfg.algo['epochs'] if epochs is None else int(epochs)
        if until < self.epoch:
            raise ValueError('Requested final epoch precedes current epoch')
        completed = False
        eval_interval = int(self.cfg.protocol['evaluation_interval_episodes'])
        checkpoint_interval = int(self.cfg.algo['checkpoint_interval'])
        if pause_after is not None:
            if not self.epoch < pause_after < until or pause_after % eval_interval or pause_after % checkpoint_interval:
                raise ValueError('Pause must be a future scheduled checkpoint and evaluation boundary before the final epoch')
        paused = False
        start_training_session(self.outdir, starting_epoch=self.epoch)
        started = time.perf_counter()
        try:
            if (self.epoch > 0 and (self.epoch % eval_interval == 0 or self.epoch == until)
                    and not self.evaluator.has_evaluation(epoch=self.epoch, env_steps=self.env_steps)):
                self.evaluator.evaluate(self.agent, epoch=self.epoch,
                                        env_steps=self.env_steps, updates=self.agent.updates)
            while self.epoch < until:
                result = self.train_episode()
                print(f"episode={result['epoch']:5d} steps={result['env_steps']:7d} "
                      f"day={result['scenario_id']} "
                      f"net={result['return_kwh']:.5f} kWh alpha={result['alpha']:.4g}", flush=True)
                final_epoch = self.epoch == until
                if self.epoch % checkpoint_interval == 0 or final_epoch:
                    self.save()
                if self.epoch % eval_interval == 0 or final_epoch:
                    ev = self.evaluator.evaluate(self.agent, epoch=self.epoch,
                                                 env_steps=self.env_steps, updates=self.agent.updates)
                    print(f"  validation: mean_net={ev['mean_net_energy_kwh']:.6f} kWh "
                          f"({ev['n_scenarios']} fixed days; {ev['evaluation_seconds']:.1f}s)", flush=True)
                if pause_after is not None and self.epoch == pause_after:
                    break
            self.save()
            if pause_after is None:
                self._archive_inherited_evaluations(until, eval_interval)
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

