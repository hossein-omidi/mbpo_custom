#!/usr/bin/env python3
"""Install the optional block schedule on the managed Geometry10 SB3 workflow."""
from pathlib import Path
import argparse, difflib, hashlib, os, subprocess, sys, tempfile

HERE = Path(__file__).resolve().parent
# Exact production blobs from the reviewed SB3-probabilistic-gate-v1 commit.
EXPECTED = {
    'SAC_workspace/src/config/config.py': 'c6b03fb54c7d5a88018317b57f68210eaeaf6ad3',
    'SAC_workspace/src/training/experiment_protocol.py': 'cf86f1c44138cde6713f7d701e10247962005d0d',
    'SB3_workspace/env.py': 'aa94f1262e737b72efea929d78916207eb2d8931',
    'SB3_workspace/workflow.py': '48b5bcb65f6d401ec16c27d060e6d49df149c9c9',
    'PV_experiments/readiness.py': 'cc10871e100e0decfd46ed2d48f8adde0ef3d36a',
    'PV_experiments/core.py': '37a86f296fd9596d4db47a885228d8b9cae9f979',
    'PV_experiments/representation/motion_diagnostics.py': 'c69a9ebe6d89d4f9e06af50021df2c30d064a1f5',
}


def git_blob(data):
    return hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()


def build(root):
    changes = {}
    def edit(path, replacements):
        original = (root/path).read_bytes()
        if git_blob(original) != EXPECTED[path]:
            raise ValueError(f'{path}: differs from reviewed source; do not force or stack V1/V2')
        s = original.decode('utf-8')
        for old, new in replacements:
            if s.count(old) != 1:
                raise ValueError(f'{path}: expected one anchor, found {s.count(old)}: {old[:120]!r}')
            s = s.replace(old, new, 1)
        compile(s, path, 'exec')
        changes[path] = original, s.encode('utf-8')
    edit('SAC_workspace/src/config/config.py', [
        ('@dataclass(frozen=True)\nclass SACConfig:', '''# Optional experimental collection schedule; None preserves original IID training.
# Recommended paired experiment: dict(focus_episodes=100, rehearsal_episodes=150,
#                                     fixed_draw=0, fixed_initial_orientation=True)
TRAINING_BLOCKS = None


@dataclass(frozen=True)
class SACConfig:'''),
        ("    if protocol['evaluation_interval_episodes'] != algo['eval_interval']:", '''    if TRAINING_BLOCKS is not None:
        from SAC_workspace.src.training.experiment_protocol import validate_block_settings
        protocol['training_blocks'] = validate_block_settings(TRAINING_BLOCKS)
        nsrdb['randomize_initial_orientation'] = not protocol['training_blocks']['fixed_initial_orientation']
    if protocol['evaluation_interval_episodes'] != algo['eval_interval']:''')])
    p = 'SAC_workspace/src/training/experiment_protocol.py'
    edit(p, [
        ('def build_scenario_protocol(manifest_path:', (HERE/'protocol.inc').read_text() + 'def build_scenario_protocol(manifest_path:'),
        ('    return build_scenario_protocol_from_rows(\n        manifest["scenarios"],', '    body = build_scenario_protocol_from_rows(\n        manifest["scenarios"],'),
        ('        bootstrap_replicates=int(protocol_config.get("bootstrap_replicates", 2000)),\n    )\n', '        bootstrap_replicates=int(protocol_config.get("bootstrap_replicates", 2000)),\n    )\n    return configure_training_blocks(body, protocol_config.get("training_blocks"))\n')])
    edit('SB3_workspace/env.py', [
        ('    def __init__(self, physical, protocol=None, scenario_rng=None):', '    def __init__(self, physical, protocol=None, scenario_rng=None, *, schedule_seed=None):'),
        ('        self.before_reset = None\n        self.scenario_id = None', '''        self.block_schedule = None
        self.completed_episodes = 0
        if protocol is not None and protocol.get('training_blocks') is not None:
            from SAC_workspace.src.training.experiment_protocol import DayBlockSchedule
            if schedule_seed is None:
                raise ValueError('Block scheduling requires the frozen training seed')
            self.block_schedule = DayBlockSchedule(protocol, schedule_seed)
            if bool(physical.unwrapped.randomize_initial_orientation) == self.block_schedule.spec['fixed_initial_orientation']:
                raise ValueError('Physical initial-pose policy differs from frozen block schedule')
        self.before_reset = None
        self.scenario_id = None'''),
        ("            self.before_reset = (rng_state(self.scenario_rng), rng_state(self.physical.unwrapped.np_random))", '''            if self.block_schedule is not None and self.steps and not self.terminal:
                raise RuntimeError('Cannot reset an incomplete managed block episode')
            self.before_reset = (rng_state(self.scenario_rng), rng_state(self.physical.unwrapped.np_random))'''),
        ("            self.scenario_id = self.ids[int(self.scenario_rng.choice(len(self.ids), p=self.probabilities))]\n            options = {'scenario_id': self.scenario_id}", '''            if self.block_schedule is None:
                self.scenario_id = self.ids[int(self.scenario_rng.choice(len(self.ids), p=self.probabilities))]
                options = {'scenario_id': self.scenario_id}
            else:
                self.scenario_id = self.block_schedule.at(self.completed_episodes)[0]
                options = {'scenario_id': self.scenario_id, 'realization_id': self.block_schedule.spec['fixed_draw']}'''),
        ("        self.steps, self.terminal = 0, False\n        return obs, {'scenario_id': self.scenario_id}", '''        if self.block_schedule is not None:
            draw = self.block_schedule.spec['fixed_draw']
            base = self.physical.unwrapped
            if draw is not None and base.weather_uncertainty['enabled'] and base._weather_realization_id != draw:
                raise RuntimeError('Physical reset did not honor the frozen weather draw')
        self.steps, self.terminal = 0, False
        return obs, {'scenario_id': self.scenario_id}'''),
        ("        return obs, float(reward), self.terminal, False, info", '''        if self.block_schedule is not None and self.terminal:
            self.completed_episodes += 1
        return obs, float(reward), self.terminal, False, info'''),
        ('    def checkpoint_rng(self):', '''    def restore_schedule_index(self, completed_episodes):
        if self.block_schedule is not None:
            if self.steps != 0 or self.before_reset is not None:
                raise RuntimeError('Block schedule recovery requires a fresh native adapter')
            self.block_schedule.at(completed_episodes)  # validate index
            self.completed_episodes = completed_episodes

    def checkpoint_rng(self):''')])
    edit('SB3_workspace/workflow.py', [
        ('    owner.native_env = PVEnv(owner.env, owner.scenario_protocol, owner.scenario_rng)', '''    owner.native_env = PVEnv(owner.env, owner.scenario_protocol, owner.scenario_rng,
                             schedule_seed=int(owner.seed))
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
            warnings.warn('One focus/rehearsal block exceeds real replay capacity; some preceding diverse days will be evicted during focus. Model admission still requires independent active days.', RuntimeWarning)'''),
        ("    if before_steps != owner.env_steps or before_steps != owner.epoch*horizon:\n        raise RuntimeError('Native and managed training counters disagree')", '''    if before_steps != owner.env_steps or before_steps != owner.epoch*horizon:
        raise RuntimeError('Native and managed training counters disagree')
    schedule = getattr(owner.native_env, 'block_schedule', None)
    if schedule is not None and owner.native_env.completed_episodes != owner.epoch:
        raise RuntimeError('Block scheduler and committed episode counter disagree')'''),
        ("    info = callback.infos[-1]\n    owner.epoch += 1", '''    info = callback.infos[-1]
    if schedule is not None:
        expected_day = schedule.at(int(owner.epoch))[0]
        if (info['scenario_id'] != expected_day or owner.native_env.completed_episodes != owner.epoch+1
                or owner.native_env.scenario_id != schedule.at(int(owner.epoch)+1)[0]):
            raise RuntimeError('Native terminal/auto-reset block schedule mismatch')
    owner.epoch += 1'''),
        ("        raise ValueError('Checkpoint native replay and interaction count disagree')", '''        raise ValueError('Checkpoint native replay and interaction count disagree')
    adapter = getattr(owner, 'native_env', None)
    if getattr(adapter, 'block_schedule', None) is not None:
        completed, remainder = divmod(int(owner.agent.model.num_timesteps), int(owner.env.horizon))
        if remainder:
            raise ValueError('Block checkpoint is not at a complete episode boundary')
        adapter.restore_schedule_index(completed)''')])
    edit('PV_experiments/readiness.py', [
        ('def audit_history(rows, algorithm, sac, model, protocol, epochs, horizon):', 'def audit_history(rows, algorithm, sac, model, protocol, epochs, horizon, *, seed=None):'),
        ("    train_ids = set(protocol['train_ids'])\n    prior_updates = 0", """    train_ids = set(protocol['train_ids'])
    if protocol.get('training_blocks') is not None:
        from SAC_workspace.src.training.experiment_protocol import audit_block_history
        if seed is None:
            raise ValueError('Block audit requires the actual training seed')
        audit_block_history(protocol, seed, rows, horizon, expected_epochs=epochs)
    prior_updates = 0"""),
        ("stats=audit_history(rows,algorithm,sac['algo'],model,split,cfg['epochs'],CLOCK.horizon)", "stats=audit_history(rows,algorithm,sac['algo'],model,split,cfg['epochs'],CLOCK.horizon,seed=seed)")])
    edit('PV_experiments/core.py', [
        ('    return sp\n\n\ndef job_output', """    if sp.get('training_blocks') is not None:
        import csv
        from SAC_workspace.src.training.experiment_protocol import audit_block_history
        fixed = []
        for algorithm in ('sac','mbpo'):
            with (run_path(cfg,algorithm,seed,root)/'episodes.csv').open(newline='',encoding='utf-8') as stream:
                fixed.append(audit_block_history(sp, seed, csv.DictReader(stream), int(sac['horizon']), expected_epochs=cfg['epochs']))
        if fixed[0] != fixed[1]:
            raise ValueError('Paired fixed weather seeds differ')
    return sp


def job_output""")])
    edit('PV_experiments/representation/motion_diagnostics.py', [
        ("    for ax,label in zip(axes,('Forecast-mean RMSE skill','Fair CRPS skill')):", """    if all(t.empty for t in tables):
        plt.close(fig)
        write_json(out/'probabilistic_gate_status.json',dict(status='unavailable_no_completed_fits',note='No ensemble fit completed; no forecast skill inferred.'))
        return
    for ax,label in zip(axes,('Forecast-mean RMSE skill','Fair CRPS skill')):""")])
    path = 'SB3_workspace/tests/test_day_block_schedule_v2.py'
    if (root/path).exists():
        raise ValueError(f'Refusing to overwrite {path}')
    src = (HERE/'test_day_block_schedule_v2.py').read_bytes()
    compile(src, path, 'exec'); changes[path] = None, src
    return changes


def atomic(path, content):
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix='.block-schedule-')
    try:
        with os.fdopen(fd, 'wb') as f:
            os.fchmod(f.fileno(), mode); f.write(content); f.flush(); os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp): os.unlink(temp)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', default='.')
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--check', action='store_true'); g.add_argument('--apply', action='store_true')
    p.add_argument('--verify', action='store_true'); p.add_argument('--write-patch')
    a = p.parse_args(); root = Path(a.root).resolve()
    if a.verify and not a.apply: p.error('--verify requires --apply')
    changes = build(root)
    if a.write_patch:
        diff = []
        for path, (old, new) in changes.items():
            diff.extend(difflib.unified_diff((old or b'').decode().splitlines(True), new.decode().splitlines(True),
                         fromfile='a/'+path if old is not None else '/dev/null', tofile='b/'+path))
        Path(a.write_patch).write_text(''.join(diff), encoding='utf-8')
    print('Source anchors and syntax: PASS', flush=True)
    for path in changes: print(path, flush=True)
    if not a.apply: return
    done = []
    try:
        for path, (old, new) in changes.items():
            target = root/path
            if (target.read_bytes() if target.exists() else None) != old:
                raise RuntimeError('Source changed during installation: '+path)
            atomic(target, new); done.append(path)
        if a.verify:
            subprocess.run([sys.executable, '-m', 'pytest', '-q', '-ra', 'SAC_workspace/tests', 'SB3_workspace/tests',
                            'MBPO_workspace/tests', 'geometry10_tests/test_scientific_representation.py'], cwd=root, check=True)
            subprocess.run(['git', 'diff', '--check'], cwd=root, check=True)
    except BaseException:
        for path in reversed(done):
            old, _ = changes[path]
            if old is None: (root/path).unlink()
            else: atomic(root/path, old)
        print('Rollback completed; original source bytes restored.', file=sys.stderr)
        raise
    print('Installed; enable TRAINING_BLOCKS in SAC_workspace/src/config/config.py. Use a fresh experiment name.')


if __name__ == '__main__': main()
