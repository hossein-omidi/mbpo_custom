#!/usr/bin/env python3
"""Thermal6 final semantic installer. Run from repository root.
python install_thermal6_final.py --check
python install_thermal6_final.py --apply
No Git or source hashes. Stop training before applying. Fresh runs only.
"""
from __future__ import annotations
import argparse
import ast
import difflib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap

CONFIG = 'SAC_workspace/src/config/config.py'
PROTOCOL = 'SAC_workspace/src/training/experiment_protocol.py'
WORKFLOW = 'SB3_workspace/workflow.py'
INSPECT = 'geometry10_block_schedule_v2/inspect_schedule.py'
TEST = 'SB3_workspace/tests/test_day_block_schedule_v2.py'
TESTS = [
    'SAC_workspace/tests/test_reference_config_resolution.py',
    'SB3_workspace/tests/test_thermal6_mode.py', TEST,
    'SB3_workspace/tests/test_native_runtime.py',
    'SAC_workspace/tests/test_sac_math.py',
    'SAC_workspace/tests/test_scenario_sampling.py',
]
MODE = 'uniform_day_cycles_v3'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def key(n):
    return ast.dump(n, include_attributes=False)


def one(items, name):
    items = list(items)
    require(len(items) == 1, f'Expected one {name}; found {len(items)}. No automatic replacement is safe.')
    return items[0]


def fn(s, name, cls=None):
    tree = ast.parse(s)
    body = tree.body if cls is None else one((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls), cls).body
    return one((n for n in body if isinstance(n, ast.FunctionDef) and n.name == name), name)


def assignments(s, name):
    """Return all top-level assignments to name, preserving duplicate evidence."""
    return [n for n in ast.parse(s).body
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]


def assignment(s, name):
    return one(assignments(s, name), name)


def rewrite_lines(s, node, replacement):
    # Only complete source statements are replaced; preserve all other lines.
    lines = s.splitlines(keepends=True)
    indent = ' ' * node.col_offset
    replacement = textwrap.indent(textwrap.dedent(replacement).strip('\n'), indent) + '\n'
    lines[node.lineno-1:node.end_lineno] = [replacement]
    return ''.join(lines)


def insert_before(s, node, content):
    lines = s.splitlines(keepends=True)
    lines.insert(node.lineno-1, textwrap.indent(textwrap.dedent(content).strip('\n'), ' ' * node.col_offset) + '\n')
    return ''.join(lines)


def find_stmt(scope, snippet, label):
    target = ast.parse(textwrap.dedent(snippet)).body[0]
    return one((n for n in ast.walk(scope) if isinstance(n, ast.stmt) and key(n) == key(target)), label)


def has_top_fn(s, name):
    return any(isinstance(n, ast.FunctionDef) and n.name == name for n in ast.parse(s).body)


BUDGET = '''
# Full-catalogue Thermal6 only. Reuse the existing partition builder.
if (require_data and POLICY_OBSERVATION_MODE == 'thermal6'
        and protocol.get('training_blocks') is not None):
    blocks = protocol['training_blocks']
    if (blocks['focus_ids'] is None and blocks['focus_episodes'] == 1
            and blocks['rehearsal_episodes'] == 0):
        from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol
        split = build_scenario_protocol(manifest, protocol)
        n_days = len(split['train_ids'])
        if n_days < 1:
            raise ValueError('Empty TRAIN catalogue')
        # Two complete passes, or round a larger requested default up to a full pass.
        passes = max(2, (algo['epochs'] + n_days - 1) // n_days)
        algo['epochs'] = passes * n_days
        algo['replay_size'] = max(algo['replay_size'], algo['epochs'] * CLOCK.horizon)
'''


def config_edit(s):
    # This branch contains two identical top-level declarations. Accept duplicates
    # only when every declaration resolves to the same literal Thermal6 mode.
    mode_nodes = assignments(s, 'POLICY_OBSERVATION_MODE')
    require(bool(mode_nodes), 'POLICY_OBSERVATION_MODE is missing')
    try:
        mode_values = [ast.literal_eval(node.value) for node in mode_nodes]
    except (ValueError, TypeError) as exc:
        raise ValueError('POLICY_OBSERVATION_MODE must use literal values') from exc
    require(all(value == 'thermal6' for value in mode_values),
            f'Conflicting or unsupported POLICY_OBSERVATION_MODE declarations: {mode_values!r}')
    a = assignment(s, 'TRAINING_BLOCKS')
    # Accept a literal dict(), dict literal, or None; never erase arbitrary executable code.
    if isinstance(a.value, ast.Call):
        require(isinstance(a.value.func, ast.Name) and a.value.func.id == 'dict' and not a.value.args and all(k.arg is not None for k in a.value.keywords), 'Unexpected TRAINING_BLOCKS expression')
        old = {k.arg: ast.literal_eval(k.value) for k in a.value.keywords}
    else:
        old = ast.literal_eval(a.value)
    require(old is None or isinstance(old, dict), 'Unexpected TRAINING_BLOCKS type')
    require(old is None or set(old) <= {'focus_episodes','rehearsal_episodes','fixed_draw','fixed_initial_orientation','focus_ids'}, 'Unknown custom schedule fields; refusing to discard them')
    s = rewrite_lines(s, a, '''TRAINING_BLOCKS = dict(
        focus_episodes=1,
        rehearsal_episodes=0,
        fixed_draw=0,
        fixed_initial_orientation=True,
        focus_ids=None,
    )''')
    # The return location is stable even if the user's config/comments differ.
    f = fn(s, 'load_config')
    require({'require_data','power_model'} <= {a.arg for a in f.args.args+f.args.kwonlyargs}, 'Unexpected load_config interface')
    r = one((n for n in ast.walk(f) if isinstance(n, ast.Return) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name) and n.value.func.id == 'SACConfig'), 'SACConfig return')
    require(key(r.value) == key(ast.parse('SACConfig(nsrdb, eval_env, algo, manifest, (_BASE, _REFERENCE, _SKELETON), protocol)',mode='eval').body), 'Unexpected SACConfig return contract')
    if 'passes = max(2, (algo[' not in s:
        require(not has_top_fn(s, '_thermal6_full_pass_budget') and 'algo.update(epochs=5040' not in s, 'Different budget patch is already present; refusing to stack budget implementations')
        s = insert_before(s, r, BUDGET)
    return s


OLD_ORDER = '''def _anchor_order(self, cycle):
    if cycle != self._cycle:
        n = len(self.anchor_ids)
        order = self._raw_order(0 if n <= 2 else cycle)
        if n >= 3 and cycle and order[0] == self._raw_order(cycle-1)[-1]:
            order[0], order[1] = order[1], order[0]
        self.order, self._cycle = order, cycle
    return self.order
'''
NEW_ORDER = '''def _anchor_order(self, cycle):
    if cycle != self._cycle:
        if self.mode == 'uniform_day_cycles_v3':
            # Independent uniform permutations; a repeat across a pass boundary is valid.
            order = self._raw_order(cycle)
        else:
            # Historical V2 behavior for explicit cohorts and longer/hybrid blocks.
            n = len(self.anchor_ids)
            order = self._raw_order(0 if n <= 2 else cycle)
            if n >= 3 and cycle and order[0] == self._raw_order(cycle-1)[-1]:
                order[0], order[1] = order[1], order[0]
        self.order, self._cycle = order, cycle
    return self.order
'''
OLD_MODE = '''if raw.pop('mode', None) != BLOCK_SCHEDULE_MODE:
    raise ValueError('Unknown training block mode')'''
NEW_MODE = '''self.mode = raw.pop('mode', None)
if self.mode not in (BLOCK_SCHEDULE_MODE, 'uniform_day_cycles_v3'):
    raise ValueError('Unknown training block mode')'''
OLD_BUILD = "body['training_blocks'] = dict(mode=BLOCK_SCHEDULE_MODE, **spec)"
NEW_BUILD = '''mode = ('uniform_day_cycles_v3' if spec['focus_ids'] is None
        and spec['focus_episodes'] == 1 and spec['rehearsal_episodes'] == 0
        else BLOCK_SCHEDULE_MODE)
body['training_blocks'] = dict(mode=mode, **spec)'''
OLD_AUDIT = '''if schedule.spec['fixed_draw'] is not None:
    v = row['weather_realization_seed']
    if v is None or int(v)<0 or str(v)!=str(int(v)):
        raise ValueError('Missing or invalid fixed weather seed')
    if sid in fixed and fixed[sid] != int(v):
        raise ValueError('Fixed weather draw changed for a repeated historical day')
    fixed[sid] = int(v)'''
NEW_AUDIT = '''if schedule.spec['fixed_draw'] is not None:
    # Legacy histories without this flag keep strict seed validation.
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
    try:
        valid = v is not None and int(v) >= 0 and str(v) == str(int(v))
    except (ValueError, TypeError, OverflowError):
        valid = False
    if not valid:
        raise ValueError('Missing or invalid fixed weather seed')
    if sid in fixed and fixed[sid] != int(v):
        raise ValueError('Fixed weather draw changed for a repeated historical day')
    fixed[sid] = int(v)'''


def protocol_edit(s):
    require(ast.literal_eval(assignment(s,'BLOCK_SCHEDULE_MODE').value) == 'focused_day_blocks_v2', 'Unknown scheduler base mode')
    f = fn(s,'_anchor_order','DayBlockSchedule')
    if key(f) != key(ast.parse(NEW_ORDER).body[0]):
        require(key(f) == key(ast.parse(OLD_ORDER).body[0]), 'Unknown _anchor_order implementation; refusing to replace different scheduler logic')
        s = rewrite_lines(s,f,NEW_ORDER)
    f=fn(s,'__init__','DayBlockSchedule')
    if not any(isinstance(n,ast.Assign) and any(isinstance(t,ast.Attribute) and t.attr=='mode' and isinstance(t.value,ast.Name) and t.value.id=='self' for t in n.targets) for n in ast.walk(f)):
        s=rewrite_lines(s,find_stmt(f,OLD_MODE,'scheduler mode validation'),NEW_MODE)
    else:
        find_stmt(f,NEW_MODE.split('\n',1)[0],'scheduler mode assignment')
        find_stmt(f,NEW_MODE.split('\n',1)[1],'scheduler mode validation')
    f=fn(s,'configure_training_blocks')
    if 'uniform_day_cycles_v3' not in ast.get_source_segment(s,f):
        s=rewrite_lines(s,find_stmt(f,OLD_BUILD,'schedule mode construction'),NEW_BUILD)
    else:
        for statement in ast.parse(NEW_BUILD).body:
            require(any(key(n)==key(statement) for n in ast.walk(f)), 'Unexpected full-cycle mode construction')
    f=fn(s,'audit_block_history')
    if 'uncertainty_enabled' not in ast.get_source_segment(s,f):
        s=rewrite_lines(s,find_stmt(f,OLD_AUDIT,'fixed-draw history audit'),NEW_AUDIT)
        f=fn(s,'audit_block_history')
        s=insert_before(s,find_stmt(f,'count = 0','audit counter'),'uncertainty_enabled = None')
    else:
        find_stmt(f,NEW_AUDIT,'conditional fixed-draw audit')
    return s


# Diagnostics are optional measurements, not optimizer inputs. Missing fixture/legacy
# data stay blank. Do not reinterpret original NSRDB labels as perturbed weather labels.
DIAGNOSTICS = '''def thermal6_episode_diagnostics(infos):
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
'''


def workflow_edit(s):
    if has_top_fn(s,'thermal6_episode_diagnostics'):
        require(key(fn(s,'thermal6_episode_diagnostics'))==key(ast.parse(DIAGNOSTICS).body[0]), 'Unknown Thermal6 diagnostic implementation')
        return s
    require(not has_top_fn(s,'episode_diagnostics'), 'A different episode diagnostics patch already exists; refusing to duplicate CSV fields')
    f=fn(s,'run_native_episode')
    row=one((n for n in f.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='row' for t in n.targets)), 'native episode row')
    require(isinstance(row.value,ast.Dict) and {'epoch','scenario_id','alpha','return_kwh'} <= {k.value for k in row.value.keys if isinstance(k,ast.Constant)}, 'Unknown native history row schema')
    # Insert after the existing row construction; no changes to collection or losses.
    lines=s.splitlines(keepends=True)
    lines.insert(row.end_lineno, "    if getattr(owner.agent, 'observation_mode', 'geometry10') == 'thermal6':\n        row.update(thermal6_episode_diagnostics(callback.infos))\n")
    s=''.join(lines)
    return insert_before(s,fn(s,'run_native_episode'),DIAGNOSTICS+'\n\n')


PREVIEW = '''if a.seed is None or a.seed < 0:
    p.error('Preview needs --seed >= 0')
if a.algorithm == 'sac':
    from SAC_workspace.src.config.config import load_config
    cfg = load_config()
    sac = cfg
else:
    from MBPO_workspace.src.config import load_config
    cfg = load_config()
    sac = cfg.sac
protocol = build_scenario_protocol(sac.manifest, sac.protocol)
replay_size = int(sac.algo['replay_size'])
n = int(sac.algo['epochs']) if a.preview_config else a.epochs
if n is None or n < 1:
    p.error('Preview needs positive epochs')
seed, actual = a.seed, None'''


def inspector_edit(s):
    f=fn(s,'main')
    if '--preview-config' not in ast.get_source_segment(s,f):
        node=one((n for n in f.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and len(n.value.args) and isinstance(n.value.args[0],ast.Constant) and n.value.args[0].value=='--run'), 'inspector --run argument')
        s=insert_before(s,node,"group.add_argument('--preview-config', action='store_true', help='Preview configured default budget')\np.add_argument('--algorithm', choices=('sac','mbpo'), default='mbpo')")
        f=fn(s,'main')
        branch=one((n for n in f.body if isinstance(n,ast.If) and key(n.test)==key(ast.parse('a.run',mode='eval').body) and n.orelse), 'inspector run/preview branch')
        require(any(isinstance(n,ast.ImportFrom) and n.module=='MBPO_workspace.src.config' for n in branch.orelse), 'Unknown preview configuration branch')
        lines=s.splitlines(keepends=True)
        start,end=branch.orelse[0].lineno-1,branch.orelse[-1].end_lineno
        lines[start:end]=[textwrap.indent(PREVIEW,'        ')+'\n']
        s=''.join(lines)
        # Existing model-day checks are only meaningful for MBPO preview.
        f=fn(s,'main')
        strict=one((n for n in f.body if isinstance(n,ast.If) and key(n.test)==key(ast.parse('schedule is not None and schedule.rehearsal==0',mode='eval').body)), 'strict replay bound')
        model=one((n for n in strict.body if isinstance(n,ast.If) and key(n.test)==key(ast.parse('actual is None',mode='eval').body)), 'MBPO strict preview check')
        src=ast.get_source_segment(s,model)
        # AST source starts after indentation on the first line; change only the header.
        lines=s.splitlines(keepends=True); lines[model.lineno-1] = '        if actual is None and a.algorithm == "mbpo":\n'; s=''.join(lines)
        f=fn(s,'main')
        hybrid=one((n for n in f.body if isinstance(n,ast.If) and key(n.test)==key(ast.parse('actual is None and schedule is not None and schedule.rehearsal',mode='eval').body)), 'MBPO hybrid preview check')
        lines=s.splitlines(keepends=True); lines[hybrid.lineno-1]='    if actual is None and schedule is not None and schedule.rehearsal and a.algorithm == "mbpo":\n';s=''.join(lines)
    if "result['catalogue_coverage']" not in s:
        f=fn(s,'main')
        node=one((n for n in f.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='print' and n.lineno>f.lineno+20), 'final inspector print')
        s=insert_before(s,node,'''eligible = set(protocol['train_ids'])
seen = {r['scenario_id'] for r in out}
result['catalogue_coverage'] = dict(train_days=len(eligible), visited=len(seen & eligible), missing=len(eligible-seen))
result['replay_retains_entire_plan'] = replay_size >= n * CLOCK.horizon
if schedule is not None:
    result['cycle_episodes'] = len(schedule.anchor_ids)*schedule.width
    result['complete_cycles'] = n // result['cycle_episodes']
if actual is not None:
    weather_keys = ('weather_clear_steps','weather_partly_cloudy_steps','weather_overcast_steps','weather_unknown_steps')
    if all(k in actual[0] for k in weather_keys):
        result['weather_step_counts'] = {k:sum(int(r[k]) for r in actual if r.get(k) not in (None,'')) for k in weather_keys}
        ranges = {}
        for k in ('episode_diffuse_fraction','episode_dni_fraction','episode_power_norm_mean','episode_power_norm_p95','episode_power_norm_max','episode_temperature_norm_min','episode_temperature_norm_max'):
            import math
            vals = [float(r[k]) for r in actual if r.get(k) not in (None,'')]
            vals = [v for v in vals if math.isfinite(v)]
            if vals:
                ranges[k] = dict(min=min(vals),mean=sum(vals)/len(vals),max=max(vals))
        result['recorded_episode_feature_ranges'] = ranges
''')
    return s


NEW_TESTS = '''
def test_thermal6_final_full_catalogue_permutation_and_audit():
    from SAC_workspace.src.training.experiment_protocol import audit_block_history
    p = configure_training_blocks(base(17), settings(focus=1, rehearsal=0))
    assert p['training_blocks']['mode'] == 'uniform_day_cycles_v3'
    s = DayBlockSchedule(p, 31)
    plan = [s.at(i)[0] for i in range(17*4)]
    for c in range(4):
        assert plan[c*17:(c+1)*17] == [s.anchor_ids[int(j)] for j in s._raw_order(c)]
    fresh = DayBlockSchedule(p, 31)
    assert all(fresh.at(i)[0] == plan[i] for i in reversed(range(len(plan))))
    rows = [dict(epoch=i+1,env_steps=(i+1)*195,scenario_id=day,
                 weather_uncertainty_enabled='False',weather_realization_seed='') for i,day in enumerate(plan)]
    assert audit_block_history(p,31,rows,195,expected_epochs=len(rows)) == {}
    for row in rows:
        row.update(weather_uncertainty_enabled='True',weather_realization_seed=str(p['train_ids'].index(row['scenario_id'])))
    assert len(audit_block_history(p,31,rows,195)) == 17
    rows[-1]['weather_realization_seed'] = '99999'
    with pytest.raises(ValueError,match='weather draw'):
        audit_block_history(p,31,rows,195)
    # Historical V2 protocol still reconstructs its old ordering.
    old = deepcopy(p); old['training_blocks']['mode'] = 'focused_day_blocks_v2'
    legacy = DayBlockSchedule(old,31)
    for c in range(4):
        expected = legacy._raw_order(c)
        if c and expected[0] == legacy._raw_order(c-1)[-1]:
            expected[0],expected[1] = expected[1],expected[0]
        assert [legacy.at(c*17+i)[0] for i in range(17)] == [legacy.anchor_ids[int(j)] for j in expected]
'''


def tests_edit(s):
    for name in ('base','settings'):
        fn(s,name)
    if has_top_fn(s,'test_thermal6_final_full_catalogue_permutation_and_audit'):
        require(key(fn(s,'test_thermal6_final_full_catalogue_permutation_and_audit'))==key(ast.parse(NEW_TESTS).body[0]), 'Unknown new regression test')
        return s
    return s.rstrip()+'\n\n'+NEW_TESTS.lstrip('\n')+'\n'


EDITORS = {CONFIG:config_edit, PROTOCOL:protocol_edit, WORKFLOW:workflow_edit, INSPECT:inspector_edit, TEST:tests_edit}


def plan(root):
    # The final experiment deliberately keeps P/2000. Refuse an incompatible observation contract.
    env=(root/'SB3_workspace/env.py').read_text(encoding='utf-8')
    features=ast.literal_eval(assignment(env,'THERMAL6_FEATURES').value)
    require(len(features)==6 and features[2]=='power_norm','Expected unchanged six-feature Thermal6 power_norm contract')
    project=fn(env,'project_policy_observation')
    find_stmt(project,'y = np.array([*x[:4], az, (float(temp)-THERMAL6_TEMP_OFFSET_C)/THERMAL6_TEMP_SCALE_C], dtype=np.float32)','Thermal6 projection')
    changes={}
    for name,edit in EDITORS.items():
        path=root/name
        require(path.is_file() and not path.is_symlink(),f'Missing or nonregular source: {name}')
        raw=path.read_bytes(); old=raw.decode('utf-8'); normalized=old.replace('\r\n','\n')
        try:
            new=edit(normalized)
            compile(new,str(path),'exec')
        except Exception as exc:
            raise ValueError(f'{name}: {exc}') from exc
        if '\r\n' in old and '\n' not in old.replace('\r\n',''):
            new=new.replace('\n','\r\n')
        if new.encode('utf-8')!=raw:
            changes[path]=(raw,new.encode('utf-8'))
    return changes


def atomic_write(path,data):
    mode=path.stat().st_mode & 0o777
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.chmod(tmp,mode);os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


VERIFY = '''from SAC_workspace.src.config.config import load_config
from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol, DayBlockSchedule
from mbpo.env.simulation_clock import CLOCK
from collections import Counter
c=load_config(); p=build_scenario_protocol(c.manifest,c.protocol)
n=len(p['train_ids']); e=c.algo['epochs']; r=c.algo['replay_size']
assert p['training_blocks']['mode']=='uniform_day_cycles_v3'
assert e>=2*n and e%n==0 and r>=e*CLOCK.horizon
s=DayBlockSchedule(p,0)
assert Counter(s.at(i)[0] for i in range(e))==dict.fromkeys(p['train_ids'],e//n)
print('VERIFIED:', n, 'TRAIN days;',e,'episodes;',r,'replay capacity;',e//n,'complete passes')
'''


def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group();g.add_argument('--check',action='store_true');g.add_argument('--apply',action='store_true')
    p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--diff',action='store_true')
    a=p.parse_args();root=a.root.resolve()
    try:
        changes=plan(root)
        for path,(old,new) in changes.items():
            print('Will update:',path.relative_to(root))
            if a.diff:
                print(''.join(difflib.unified_diff(old.decode().splitlines(True),new.decode().splitlines(True),fromfile=str(path),tofile=str(path))))
        if not a.apply:
            print(f'CHECK PASS: {len(changes)} files to update; no changes made.')
            return 0
        for name in TESTS: require((root/name).is_file(),f'Required regression test missing: {name}')
        if changes:
            backup=Path(tempfile.mkdtemp(prefix='thermal6_final_backup_',dir=root.parent))
            for path,(old,_) in changes.items():
                target=backup/path.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(old)
            print('Backup:',backup,flush=True)
        written=[]
        try:
            for path,(old,new) in changes.items():
                require(path.read_bytes()==old,f'File changed during installation: {path}')
                atomic_write(path,new);written.append(path)
            subprocess.run([sys.executable,'-m','pytest','-q',*TESTS],cwd=root,check=True)
            subprocess.run([sys.executable,'-c',VERIFY],cwd=root,check=True)
        except BaseException:
            for path in reversed(written): atomic_write(path,changes[path][0])
            print('Verification failed. Installer changes restored.',file=sys.stderr)
            raise
        print('INSTALLATION VERIFIED. Use a fresh run and regenerate the physical certificate.')
        return 0
    except (Exception,KeyboardInterrupt) as exc:
        print(f'INSTALLER STOPPED: {exc}',file=sys.stderr);return 1


if __name__=='__main__':
    sys.exit(main())
