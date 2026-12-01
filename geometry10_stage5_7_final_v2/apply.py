#!/usr/bin/env python3
"""Final incremental Stage 5–7 correction; no Git HEAD dependency."""
from __future__ import annotations
import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
STATE = '.geometry10_stage5_7_final_state.json'
TESTS = ['SAC_workspace/tests', 'SB3_workspace/tests', 'MBPO_workspace/tests']


def replace(source, old, new, label):
    if new and source.count(new) == 1:
        return source
    if source.count(old) != 1:
        raise ValueError(f'{label}: incompatible or ambiguous source; no files changed')
    return source.replace(old, new, 1)


def replay(s):
    s = replace(s, '        self.batch_counts = []\n', '''        self.batch_counts = []
        self.sampling_pool_sizes = []

    def begin_episode(self, expected_updates):
        """Use the actual native update budget, including partial warm-up days."""
        updates = int(expected_updates)
        if updates < 0 or updates != expected_updates:
            raise ValueError('Invalid native episode update budget')
        self.updates_per_episode = updates
        self.batch_counts.clear()
        self.sampling_pool_sizes.clear()
''', 'replay episode lifecycle')
    s = replace(s, '''        nmodel = min(desired, len(self.model_pool))
''', '''        pool_size = len(self.model_pool)
        nmodel = min(desired, pool_size)
''', 'replay sampling pool size')
    s = replace(s, '''                desired, len(self.model_pool), draws_used, updates_remaining,
''', '''                desired, pool_size, draws_used, updates_remaining,
''', 'replay sampling budget')
    s = replace(s, '''        self.batch_counts.append((nreal, nmodel))
        if not nmodel:
            return real
''', '''        if not nmodel:
            self.batch_counts.append((nreal, 0))
            self.sampling_pool_sizes.append(pool_size)
            return real
''', 'real-only sample accounting')
    s = replace(s, '''        return ReplayBufferSamples(*fields)
''', '''        batch = ReplayBufferSamples(*fields)
        self.batch_counts.append((nreal, nmodel))
        self.sampling_pool_sizes.append(pool_size)
        return batch
''', 'completed mixed sample accounting')
    return s


def workflow(s):
    s = replace(s, '''    if mbpo:
        rb.batch_counts.clear()
    callback = EpisodeCallback(owner, mbpo)
''', '''    expected_updates = max(0, before_steps+horizon-max(before_steps, int(a['start_steps'])))*int(a['updates_per_step'])
    if mbpo:
        rb.begin_episode(expected_updates)
    callback = EpisodeCallback(owner, mbpo)
''', 'actual native updates before learning')
    s = replace(s, '''    expected_updates = max(0, owner.env_steps-max(before_steps, int(a['start_steps'])))*int(a['updates_per_step'])
''', '', 'remove duplicate schedule calculation') if '    expected_updates = max(0, owner.env_steps-max(before_steps, int(a[\'start_steps\'])))*int(a[\'updates_per_step\'])\n' in s else s
    s = replace(s, '''        nr = [x[0] for x in counts]; nm = [x[1] for x in counts]
''', '''        nr = [x[0] for x in counts]; nm = [x[1] for x in counts]
        if len(rb.sampling_pool_sizes) != update_delta:
            raise RuntimeError('Native mixed-replay pool accounting mismatch')
        # A terminal refit can replace or clear the pool after earlier updates.
        # Use the largest pool actually available at a sampling call, not the
        # end-of-day pool, as the denominator of the aggregate reuse diagnostic.
        peak_pool = max(rb.sampling_pool_sizes, default=0)
        if sum(nm) > int(np.floor(rb.max_model_reuse_per_episode*peak_pool + 1e-9)):
            raise RuntimeError('Native synthetic replay aggregate budget exceeded')
''', 'audited synthetic consumption')
    s = replace(s, '''            model_sample_draws_per_pool_item=(float(sum(nm)/max(len(owner.model_pool),1)) if mbpo else 0.0),
''', '''            model_peak_sampling_pool_size=peak_pool,
            model_sample_draws_per_pool_item=float(sum(nm)/max(peak_pool,1)),
''', 'reuse denominator')
    s = replace(s, '''        rb.batch_counts.clear()
    path = owner.history_path if mbpo else owner._episode_path
''', '''        rb.batch_counts.clear()
        rb.sampling_pool_sizes.clear()
    path = owner.history_path if mbpo else owner._episode_path
''', 'reset per-episode diagnostics')
    return s


def readiness(s):
    s = replace(s, '''            if n['model_fit_completed'] and not n['model_skill_pass'] and count('model_replay_size') != 0:
                raise ValueError('Rejected model retained synthetic replay')
''', '''            if n['model_fit_attempted'] and not n['model_skill_pass'] and count('model_replay_size') != 0:
                raise ValueError('Skipped or rejected model retained synthetic replay')
            if count('model_fits') != totals['model_fit_completed'] + n['model_fit_completed']:
                raise ValueError('Cumulative fitted-ensemble count mismatch')
            if count('synthetic_generated') != n['synthetic_accepted']:
                raise ValueError('Generated synthetic count differs from accepted count')
            if n['synthetic_attempted'] not in (0, int(model['rollout_batch_size'])) or (n['synthetic_attempted'] and not n['model_skill_pass']):
                raise ValueError('Synthetic rollout count or acceptance gate mismatch')
            peak = count('model_peak_sampling_pool_size')
            generated_to_date = totals['synthetic_accepted'] + n['synthetic_accepted']
            if max(peak, count('model_replay_size')) > generated_to_date:
                raise ValueError('Synthetic pool contains more rows than have been generated')
            if n['synthetic_samples_used'] and not generated_to_date:
                raise ValueError('Synthetic samples used before any accepted generation')
            effective_capacity = min(int(model['model_pool_capacity']),
                int(model['model_retain_epochs'])*int(model['rollout_batch_size'])*int(model['rollout_length']))
            if peak > effective_capacity or count('model_replay_size') > effective_capacity:
                raise ValueError('Synthetic replay capacity exceeded')
            if not delta and peak:
                raise ValueError('Synthetic sampling pool recorded without optimizer updates')
            cap = number('model_reuse_cap_per_episode')
            if cap <= 0 or not math.isclose(cap, float(model['model_max_reuse_per_episode']), rel_tol=0, abs_tol=1e-12):
                raise ValueError('Synthetic replay cap differs from frozen configuration')
            if n['synthetic_samples_used'] > math.floor(cap*peak + 1e-9):
                raise ValueError('Synthetic replay aggregate budget exceeded')
            if not math.isclose(number('model_sample_draws_per_pool_item'), n['synthetic_samples_used']/max(peak,1), rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError('Synthetic reuse diagnostic differs from actual sample counts')
''', 'readiness replay accounting')
    s = replace(s, '''    totals['updates']=prior_updates
''', '''    totals['updates']=prior_updates
    # Report realized utilization, not merely configured real_ratio or model fitting.
    if algorithm == 'mbpo':
        draws = totals['real_samples_used'] + totals['synthetic_samples_used']
        totals['synthetic_draw_fraction'] = totals['synthetic_samples_used']/max(draws, 1)
        totals['accepted_fit_fraction'] = totals['model_skill_pass']/max(totals['model_fit_completed'], 1)
''', 'pilot utilization reporting')
    return s


def stage6_fixture(s):
    s = replace(s, '''               min_holdout_scenarios=8, model_min_acceptance_fraction=.25)
''', '''               min_holdout_scenarios=8, model_min_acceptance_fraction=.25,
               model_pool_capacity=10, model_retain_epochs=2, rollout_batch_size=4,
               rollout_length=1, model_max_reuse_per_episode=8.)
''', 'readiness fixture configuration')
    s = replace(s, '''                       model_replay_size=0)
''', '''                       model_replay_size=0, model_fits=0, synthetic_generated=0,
                       model_peak_sampling_pool_size=0, model_reuse_cap_per_episode=8.,
                       model_sample_draws_per_pool_item=0.)
''', 'readiness fixture sampling fields')
    return s



def stage5_fixture(s):
    # The checkpoint recovery test must retain the configured number of
    # unique elites. Three members with two elites tests actual subset choice.
    s = replace(s, '        num_models=2, num_elites=2, hidden_dim=8, lr=1e-3, device="cpu", seed=19\n',
                '        num_models=3, num_elites=2, hidden_dim=8, lr=1e-3, device="cpu", seed=19\n',
                'Stage 5 valid checkpoint source model')
    s = replace(s, '        num_models=2, num_elites=2, hidden_dim=8, lr=1e-3, device="cpu", seed=999\n',
                '        num_models=3, num_elites=2, hidden_dim=8, lr=1e-3, device="cpu", seed=999\n',
                'Stage 5 valid checkpoint restored model')
    s = replace(s, '    model.weather_elites = [1]\n    model.power_elites = [0]\n',
                '    model.weather_elites = [2, 0]\n    model.power_elites = [1, 2]\n',
                'Stage 5 valid elite subsets')
    s = replace(s, '    assert restored.weather_elites == [1] and restored.power_elites == [0]\n',
                '    assert restored.weather_elites == [2, 0] and restored.power_elites == [1, 2]\n',
                'Stage 5 exact restored elite subsets')
    return s


def dynamics(s):
    return replace(s, '''        if (not self.weather_elites or not self.power_elites
                or any(k<0 or k>=self.num_models for k in self.weather_elites+self.power_elites)):
''', '''        if (len(self.weather_elites) != self.num_elites or len(self.power_elites) != self.num_elites
                or len(set(self.weather_elites)) != self.num_elites
                or len(set(self.power_elites)) != self.num_elites
                or any(k<0 or k>=self.num_models for k in self.weather_elites+self.power_elites)):
''', 'ensemble checkpoint elite cardinality')


TRANSFORMS = {'SB3_workspace/replay.py': replay, 'SB3_workspace/workflow.py': workflow,
              'PV_experiments/readiness.py': readiness,
              'MBPO_workspace/tests/test_stage6_readiness.py': stage6_fixture,
              'MBPO_workspace/tests/test_stage5_training_recovery.py': stage5_fixture,
              'MBPO_workspace/src/dynamics.py': dynamics}
ADDITIONS = {'MBPO_workspace/tests/test_stage7_native_model_connection.py': 'test_stage7_native_model_connection.py'}


def sha(data): return hashlib.sha256(data).hexdigest()


def plan(root):
    changes = {}
    for name, transform in TRANSFORMS.items():
        path = root/name
        old = path.read_bytes()
        new = transform(old.decode('utf-8')).encode('utf-8')
        compile(new, name, 'exec')
        if new != old: changes[name] = (old, new)
    for name, payload in ADDITIONS.items():
        path = root/name
        new = (HERE/'payload'/payload).read_bytes()
        compile(new, name, 'exec')
        if path.exists():
            if path.read_bytes() != new: raise ValueError(f'Local file differs: {name}')
        else: changes[name] = (None, new)
    return changes


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix='.stage7-')
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(temp,path)
    finally:
        if os.path.exists(temp): os.unlink(temp)


def restore(root, state):
    # Check every target before changing any of them.
    for name, digest in state['installed'].items():
        if not (root/name).is_file() or sha((root/name).read_bytes()) != digest:
            raise ValueError(f'Rollback refused; file changed after installation: {name}')
    originals = {}
    for name, digest in state['original'].items():
        data = None if digest is None else (root/state['backup']/name).read_bytes()
        if data is not None and sha(data) != digest: raise ValueError(f'Backup corrupt: {name}')
        originals[name] = data
    for name,data in originals.items():
        if data is None: (root/name).unlink(missing_ok=True)
        else: atomic(root/name,data)
    (root/STATE).unlink(missing_ok=True)
    print('Rollback completed; original bytes restored.')


def verify(root):
    return subprocess.run([sys.executable,'-m','pytest','-q','-ra',*TESTS],cwd=root).returncode


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='.')
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--check',action='store_true'); g.add_argument('--apply',action='store_true'); g.add_argument('--rollback',action='store_true')
    p.add_argument('--diff',action='store_true'); p.add_argument('--verify',action='store_true')
    a=p.parse_args(argv); root=Path(a.root).resolve()
    if a.verify and not a.apply: p.error('--verify requires --apply')
    if a.rollback:
        restore(root,json.loads((root/STATE).read_text())); return 0
    changes=plan(root)
    print(f'Source contract: PASS; {len(changes)} files require changes')
    for name,(old,new) in changes.items():
        print(('ADD ' if old is None else 'UPDATE ')+name)
        if a.diff:
            sys.stdout.writelines(difflib.unified_diff((old or b'').decode().splitlines(True),new.decode().splitlines(True),fromfile='a/'+name,tofile='b/'+name))
    if a.check: return 0
    if not changes: return verify(root) if a.verify else 0
    if (root/STATE).exists(): raise ValueError('Previous installation ledger exists; inspect before reinstalling')
    backup = Path('geometry10_stage5_7_final_backups')/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    state={'backup':str(backup),'original':{},'installed':{}}
    for name,(old,new) in changes.items():
        state['original'][name]=None if old is None else sha(old)
        state['installed'][name]=sha(new)
        if old is not None: atomic(root/backup/name,old)
    written=[]
    try:
        for name,(old,new) in changes.items():
            atomic(root/name,new); written.append(name)
        if plan(root): raise RuntimeError('Idempotence check failed')
        atomic(root/STATE,json.dumps(state,indent=2).encode())
        if a.verify:
            rc=verify(root)
            if rc:
                restore(root,state); return rc
    except BaseException:
        for name in written:
            old=changes[name][0]
            if old is None: (root/name).unlink(missing_ok=True)
            else: atomic(root/name,old)
        (root/STATE).unlink(missing_ok=True)
        raise
    print('Applied. Source and idempotence checks passed.')
    return 0

if __name__=='__main__': raise SystemExit(main())
