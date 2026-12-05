#!/usr/bin/env python3
"""Minimal Thermal6 correction for reviewed commit 3a6642fd8b06315f83a812f3d08b8748c9c6e2c1.

From the repository root, with the original CPU environment active:
  python /path/to/thermal6_minimal_fix.py --check --diff
  python /path/to/thermal6_minimal_fix.py --apply

Apply verifies source hashes, compiles all edits, runs targeted native tests,
and restores original bytes on ordinary verification failure. No dependencies,
physics files, SAC optimizer files, or output/checkpoint files are modified.
Stop active jobs first; use a fresh branch and fresh run after applying.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile


# Exact Git blob identities of the five reviewed files. Fail closed on drift.
EXPECTED = {
    'SB3_workspace/env.py': '61e58f923d8699b837cca6adcb2ce4d04868193c',
    'SAC_workspace/src/training/experiment_protocol.py': 'f244a4c0a00619bdc19f7be94dec30677f533854',
    'SAC_workspace/src/config/config.py': '6fd97f70ba64b7f2bffd1b0fd1d4541ae886005b',
    'SB3_workspace/tests/test_thermal6_mode.py': 'f4e8419bcc463cdc0ba866752b791a3421a24f27',
    'SB3_workspace/tests/test_day_block_schedule_v2.py': 'de635046004f497765a9141b8549d8596969ebb9',
}


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'Expected exactly one source anchor: {old[:120]!r}')
    return source.replace(old, new, 1)


def env_patch(s):
    s = replace_once(s,
        "THERMAL6_FEATURES = ('dni_norm', 'dhi_norm', 'power_norm', 'panel_tilt_norm',",
        "THERMAL6_FEATURES = ('dni_norm', 'dhi_norm', 'power_pu', 'panel_tilt_norm',")
    s = replace_once(s,
        'THERMAL6_HIGH = np.array([1., 1., 1., 1., 1., np.inf], dtype=np.float32)',
        '# Rated DC power is a reference, not a physical saturation limit.\n'
        'THERMAL6_HIGH = np.array([1., 1., np.inf, 1., 1., np.inf], dtype=np.float32)')
    return replace_once(s,
        '    y = np.array([*x[:4], az, (float(temp)-THERMAL6_TEMP_OFFSET_C)/THERMAL6_TEMP_SCALE_C], dtype=np.float32)',
        '''    # Same rated DC power as the existing PVWatts backend; no feature clipping.
    area = float(base.area)
    efficiency = float(base.efficiency)
    rated_dc_w = 1000.0 * area * efficiency
    if (not np.isfinite([area, efficiency, rated_dc_w]).all()
            or area <= 0. or not 0. < efficiency <= 1. or rated_dc_w <= 0.):
        raise ValueError('Invalid Thermal6 rated DC power')
    power_pu = float(result.power_w) / rated_dc_w
    y = np.array([x[0], x[1], power_pu, x[3], az,
                  (float(temp)-THERMAL6_TEMP_OFFSET_C)/THERMAL6_TEMP_SCALE_C], dtype=np.float32)''')


def protocol_patch(s):
    s = replace_once(s, "BLOCK_SCHEDULE_MODE = 'focused_day_blocks_v2'",
        "# Version the ordering so historical v2 schedule audits remain reproducible.\n"
        "BLOCK_SCHEDULE_MODE = 'focused_day_blocks_v3'\n"
        "LEGACY_BLOCK_SCHEDULE_MODE = 'focused_day_blocks_v2'")
    s = replace_once(s,
        "        if raw.pop('mode', None) != BLOCK_SCHEDULE_MODE:\n"
        "            raise ValueError('Unknown training block mode')",
        "        self.mode = raw.pop('mode', None)\n"
        "        if self.mode not in (BLOCK_SCHEDULE_MODE, LEGACY_BLOCK_SCHEDULE_MODE):\n"
        "            raise ValueError('Unknown training block mode')")
    s = replace_once(s,
        '    plan is mutable; any index can be reconstructed without replaying RNG calls.',
        '    plan is mutable; any index can be reconstructed without replaying physical episodes.')
    s = replace_once(s,
        '        self._cycle = -1\n        self._block = None',
        '        self._cycle = -1\n'
        '        self._cycle_ends = []  # O(cycles) cached final indices; not RNG state.\n'
        '        self._block = None')
    s = replace_once(s,
        '''    def _raw_order(self, cycle):
        return np.random.default_rng(np.random.SeedSequence(
            [self.seed, self.split_seed, 0, cycle])).permutation(len(self.anchor_ids))

    def _anchor_order(self, cycle):
        if cycle != self._cycle:
            n = len(self.anchor_ids)
            # With exactly two days, alternating is the only order that
            # avoids merging blocks at every pass boundary. For n>=3 the
            # swap never changes the last entry, enabling random access.
            order = self._raw_order(0 if n <= 2 else cycle)
            if n >= 3 and cycle and order[0] == self._raw_order(cycle-1)[-1]:
                order[0], order[1] = order[1], order[0]
            self.order, self._cycle = order, cycle
        return self.order''',
        '''    def _raw_order(self, cycle, forbidden_first=None):
        rng = np.random.default_rng(np.random.SeedSequence(
            [self.seed, self.split_seed, 0, cycle]))
        order = rng.permutation(len(self.anchor_ids))
        # Uniform over permutations satisfying the boundary constraint.
        while forbidden_first is not None and order[0] == forbidden_first:
            order = rng.permutation(len(self.anchor_ids))
        return order

    def _anchor_order(self, cycle):
        if cycle != self._cycle:
            n = len(self.anchor_ids)
            if n <= 2:
                # One day repeats; with two days only alternating is feasible.
                order = self._raw_order(0)
            elif self.mode == LEGACY_BLOCK_SCHEDULE_MODE:
                # Preserve the exact old order for read-only historical audits.
                order = self._raw_order(cycle)
                if cycle and order[0] == self._raw_order(cycle-1)[-1]:
                    order[0], order[1] = order[1], order[0]
            else:
                # Reconstruct missing cycle ends deterministically. Sequential
                # training draws only one new permutation per pass (plus rare
                # rejections); random-access recovery needs no saved RNG state.
                for c in range(len(self._cycle_ends), cycle):
                    previous = self._cycle_ends[c-1] if c else None
                    self._cycle_ends.append(int(self._raw_order(c, previous)[-1]))
                previous = self._cycle_ends[cycle-1] if cycle else None
                order = self._raw_order(cycle, previous)
                if len(self._cycle_ends) == cycle:
                    self._cycle_ends.append(int(order[-1]))
            self.order, self._cycle = order, cycle
        return self.order''')
    s = replace_once(s, '    fixed = {}\n    count = 0\n',
        '    fixed = {}\n    uncertainty_enabled = None\n    count = 0\n')
    return replace_once(s,
        '''            # Managed runs require enabled uncertainty. CSV stores exact decimal seeds.
            v = row['weather_realization_seed']
            if v is None or int(v)<0 or str(v)!=str(int(v)):
                raise ValueError('Missing or invalid fixed weather seed')
            if sid in fixed and fixed[sid] != int(v):
                raise ValueError('Fixed weather draw changed for a repeated historical day')
            fixed[sid] = int(v)''',
        '''            # CSV encodes booleans as True/False; older rows without the
            # flag retain the original strict seed requirement.
            flag = row.get('weather_uncertainty_enabled', True)
            if flag is True or flag == 'True':
                enabled = True
            elif flag is False or flag == 'False':
                enabled = False
            else:
                raise ValueError('Invalid weather uncertainty flag')
            if uncertainty_enabled is not None and enabled != uncertainty_enabled:
                raise ValueError('Weather uncertainty setting changed within run')
            uncertainty_enabled = enabled
            v = row.get('weather_realization_seed')
            if not enabled:
                if v not in (None, ''):
                    raise ValueError('Disabled uncertainty must not report a weather seed')
                continue
            # Never round-trip large integer seeds through floating point.
            try:
                valid = v is not None and int(v) >= 0 and str(v) == str(int(v))
            except (TypeError, ValueError, OverflowError):
                valid = False
            if not valid:
                raise ValueError('Missing or invalid fixed weather seed')
            if sid in fixed and fixed[sid] != int(v):
                raise ValueError('Fixed weather draw changed for a repeated historical day')
            fixed[sid] = int(v)''')


def config_patch(s):
    s = replace_once(s,
        "POLICY_OBSERVATION_MODE = 'thermal6'  # or 'thermal6' (native SAC only)",
        "POLICY_OBSERVATION_MODE = 'thermal6'  # or 'geometry10' (Thermal6 is SAC-only)")
    s = replace_once(s,
        "    focus_ids=[\n        '2023-04-02',\n        '2020-02-14',\n        '2020-09-03',\n    ],",
        "    focus_ids=None,  # Every eligible TRAIN day; validation/test stay excluded.")
    return replace_once(s,
        "        nsrdb['randomize_initial_orientation'] = not protocol['training_blocks']['fixed_initial_orientation']\n",
        "        nsrdb['randomize_initial_orientation'] = not protocol['training_blocks']['fixed_initial_orientation']\n"
        "        blocks = protocol['training_blocks']\n"
        "        if (POLICY_OBSERVATION_MODE == 'thermal6' and blocks['focus_ids'] is None\n"
        "                and blocks['focus_episodes'] == 1 and blocks['rehearsal_episodes'] == 0):\n"
        "            # Confirmed catalogue: 2520 TRAIN days x 2 x 195 = 982800 steps.\n"
        "            # Keep both complete passes; do not change Geometry10/MBPO defaults.\n"
        "            algo.update(epochs=5040, replay_size=1_000_000)\n")


def thermal_tests_patch(s):
    s = replace_once(s,
        "    env=SimpleNamespace(unwrapped=SimpleNamespace(power_model='pvwatts_sapm',\n",
        "    env=SimpleNamespace(unwrapped=SimpleNamespace(power_model='pvwatts_sapm',\n"
        "        area=1., efficiency=.18,\n")
    s = replace_once(s,
        '    np.testing.assert_allclose(x,[.25,.05,.05,.5,0.,.2],atol=1e-6)',
        '    np.testing.assert_allclose(x,[.25,.05,100./180.,.5,0.,.2],atol=1e-6)')
    s = replace_once(s,
        "class ThermalPhysical(Physical):\n    power_model='pvwatts_sapm'\n",
        "class ThermalPhysical(Physical):\n    power_model='pvwatts_sapm'\n    area=1.\n    efficiency=.18\n")
    return s + '''


def test_thermal6_rated_power_unclipped_and_configuration_specific():
    from SB3_workspace.env import policy_bounds
    physical = SimpleNamespace(power_model='pvwatts_sapm', area=1., efficiency=.18,
        _last_power_result=SimpleNamespace(power_w=225., cell_temperature_c=45.))
    env = SimpleNamespace(unwrapped=physical)
    state = build(1000, 100, 225, 45, 180, 60, 90, 1.)
    obs = project_policy_observation(env, state, THERMAL6)
    assert obs[2] == pytest.approx(1.25)
    assert np.isposinf(policy_bounds(THERMAL6)[1][2])
    # The internal simulator retains its original normalized power contract.
    np.testing.assert_array_equal(project_policy_observation(env, state, 'geometry10'), state)
    assert state[2] == pytest.approx(225./POWER_NORM)
    physical.area = 2.
    assert project_policy_observation(env, state, THERMAL6)[2] == pytest.approx(.625)
    physical.area = 0.
    with pytest.raises(ValueError, match='rated DC power'):
        project_policy_observation(env, state, THERMAL6)


def test_full_catalogue_replay_override_is_thermal6_only(monkeypatch):
    from SAC_workspace.src.config import config as reference
    monkeypatch.setattr(reference, 'TRAINING_BLOCKS', settings(focus=1, rehearsal=0))
    monkeypatch.setattr(reference, 'POLICY_OBSERVATION_MODE', 'thermal6')
    full = reference.load_config(require_data=False)
    assert full.algo['epochs'] == 5040
    assert full.algo['replay_size'] == 1_000_000
    assert full.algo['replay_size'] >= 5040 * 195
    assert full.algo['hidden_sizes'] == (64, 64)
    assert full.algo['start_steps'] == 8000 and full.algo['updates_per_step'] == 2
    monkeypatch.setattr(reference, 'TRAINING_BLOCKS', settings(focus=1, rehearsal=0,
                        focus_ids=['2023-04-02']))
    compact = reference.load_config(require_data=False)
    assert compact.algo['replay_size'] == 200000 and compact.algo['epochs'] == 2000
    monkeypatch.setattr(reference, 'TRAINING_BLOCKS', settings(focus=1, rehearsal=0))
    monkeypatch.setattr(reference, 'POLICY_OBSERVATION_MODE', 'geometry10')
    geometry = reference.load_config(require_data=False)
    assert geometry.algo['replay_size'] == 200000 and geometry.algo['epochs'] == 2000
    assert 'policy_observation_mode' not in geometry.algo
'''


def schedule_tests_patch(s):
    return s + '''


def test_v3_permutations_match_seeded_conditional_rejection_and_legacy():
    from SAC_workspace.src.training.experiment_protocol import (
        BLOCK_SCHEDULE_MODE, LEGACY_BLOCK_SCHEDULE_MODE)
    p = configure_training_blocks(base(3), settings(focus=1, rehearsal=0))
    assert p['training_blocks']['mode'] == BLOCK_SCHEDULE_MODE
    s = DayBlockSchedule(p, 31)
    expected = []
    previous = None
    rejected = 0
    for c in range(60):
        rng = np.random.default_rng(np.random.SeedSequence([31, 2026, 0, c]))
        order = rng.permutation(3)
        while previous is not None and order[0] == previous:
            rejected += 1
            order = rng.permutation(3)
        expected.extend(p['train_ids'][i] for i in order)
        previous = int(order[-1])
    assert rejected > 0
    assert [s.at(i)[0] for i in range(len(expected))] == expected
    restored = DayBlockSchedule(p, 31)
    for i in [179, 2, 170, 3, 0, 90, 178]:
        assert restored.at(i)[0] == expected[i]
    old = deepcopy(p)
    old['training_blocks']['mode'] = LEGACY_BLOCK_SCHEDULE_MODE
    old.pop('protocol_sha256')
    old['protocol_sha256'] = canonical_json_sha256(old)
    legacy = DayBlockSchedule(old, 31)
    raw = lambda c: np.random.default_rng(np.random.SeedSequence([31, 2026, 0, c])).permutation(3)
    for c in range(60):
        order = raw(c)
        if c and order[0] == raw(c-1)[-1]:
            order[0], order[1] = order[1], order[0]
        assert [legacy.at(3*c+i)[0] for i in range(3)] == [p['train_ids'][j] for j in order]


def test_full_catalogue_two_complete_passes():
    p = configure_training_blocks(base(2520), settings(focus=1, rehearsal=0))
    s = DayBlockSchedule(p, 0)
    days = [s.at(i)[0] for i in range(5040)]
    from collections import Counter
    assert Counter(days) == dict.fromkeys(p['train_ids'], 2)
    assert set(days[:2520]) == set(days[2520:]) == set(p['train_ids'])
    assert all(a != b for a, b in zip(days, days[1:]))
    assert DayBlockSchedule(p, 0).at(5039)[0] == days[-1]


def test_fixed_draw_history_with_disabled_and_enabled_uncertainty():
    from SAC_workspace.src.training.experiment_protocol import audit_block_history
    p = configure_training_blocks(base(3), settings(focus=1, rehearsal=0))
    s = DayBlockSchedule(p, 0)
    rows = [dict(epoch=i+1, env_steps=(i+1)*195, scenario_id=s.at(i)[0],
                 weather_uncertainty_enabled='False', weather_realization_seed='')
            for i in range(6)]
    assert audit_block_history(p, 0, rows, 195, expected_epochs=6) == {}
    bad = deepcopy(rows); bad[0]['weather_realization_seed'] = '12'
    with pytest.raises(ValueError, match='Disabled uncertainty'):
        audit_block_history(p, 0, bad, 195)
    bad = deepcopy(rows); bad[0]['weather_uncertainty_enabled'] = 'invalid'
    with pytest.raises(ValueError, match='uncertainty flag'):
        audit_block_history(p, 0, bad, 195)
    bad = deepcopy(rows); bad[1]['weather_uncertainty_enabled'] = 'True'
    with pytest.raises(ValueError, match='setting changed'):
        audit_block_history(p, 0, bad, 195)
    enabled = [dict(r, weather_uncertainty_enabled='True',
                   weather_realization_seed=str(2**63 + p['train_ids'].index(r['scenario_id'])))
               for r in rows]
    assert len(audit_block_history(p, 0, enabled, 195)) == 3
    bad = deepcopy(enabled); bad[-1]['weather_realization_seed'] = ''
    with pytest.raises(ValueError, match='invalid fixed weather seed'):
        audit_block_history(p, 0, bad, 195)
    bad = deepcopy(enabled); bad[-1]['weather_realization_seed'] = '123'
    with pytest.raises(ValueError, match='weather draw changed'):
        audit_block_history(p, 0, bad, 195)
'''


TRANSFORMS = dict(zip(EXPECTED, (env_patch, protocol_patch, config_patch,
                                thermal_tests_patch, schedule_tests_patch)))
TESTS = [
    'SB3_workspace/tests/test_thermal6_mode.py',
    'SB3_workspace/tests/test_native_runtime.py',
    'SB3_workspace/tests/test_day_block_schedule_v2.py',
    'SAC_workspace/tests/test_sac_math.py',
    'SAC_workspace/tests/test_scenario_sampling.py',
    'SAC_workspace/tests/test_reference_config_resolution.py',
]


def git_blob_sha(data):
    return hashlib.sha1(f'blob {len(data)}\0'.encode('ascii') + data).hexdigest()


def atomic_write(path, data, mode):
    fd, name = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(name, mode)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--check', action='store_true', help='Read-only exact-source/syntax preflight')
    group.add_argument('--apply', action='store_true', help='Apply and run regression tests; rollback on failure')
    parser.add_argument('--diff', action='store_true', help='Print unified diff')
    args = parser.parse_args()
    root = args.root.resolve()
    changes = {}
    for rel, transform in TRANSFORMS.items():
        path = root / rel
        if path.is_symlink() or not path.is_file():
            raise SystemExit(f'Expected regular source file: {path}')
        old = path.read_bytes()
        actual = git_blob_sha(old)
        if actual != EXPECTED[rel]:
            raise SystemExit(f'Source mismatch in {rel}: expected {EXPECTED[rel]}, got {actual}. '
                             'No changes made. Use the reviewed branch bytes; do not force.')
        source = old.decode('utf-8')
        new = transform(source)
        compile(new, str(path), 'exec')
        changes[path] = (old, new.encode('utf-8'), stat.S_IMODE(path.stat().st_mode))
        if args.diff:
            print(''.join(difflib.unified_diff(source.splitlines(True), new.splitlines(True),
                  fromfile='a/' + rel, tofile='b/' + rel)), end='')
    print(f'Preflight passed: {len(changes)} exact reviewed files; all transformed files compile.', flush=True)
    if args.check:
        return
    # Recheck source immediately before writing. Do not edit while jobs run.
    if any(p.read_bytes() != old for p, (old, _, _) in changes.items()):
        raise SystemExit('Source changed during preflight; no changes made.')
    written = []
    try:
        for path, (old, new, mode) in changes.items():
            atomic_write(path, new, mode)
            written.append(path)
        subprocess.run([sys.executable, '-m', 'pytest', '-q', *TESTS], cwd=root, check=True)
    except BaseException:
        for path in reversed(written):
            old, _, mode = changes[path]
            atomic_write(path, old, mode)
        print('Verification/install failed; original source bytes restored.', file=sys.stderr, flush=True)
        raise
    print('Patch applied; targeted native regressions passed. Re-certify physics and start fresh runs.', flush=True)


if __name__ == '__main__':
    main()
