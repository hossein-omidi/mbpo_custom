#!/usr/bin/env python3
"""Geometry10 Stage 2: source-contract-based, commit-independent acceptance repair."""
from __future__ import annotations
import argparse
import ast
import difflib
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

ENSEMBLE = 'MBPO_workspace/src/ensemble_tools.py'
DYNAMICS = 'MBPO_workspace/src/dynamics.py'
TRAINER = 'MBPO_workspace/src/trainer.py'
WORKFLOW = 'SB3_workspace/workflow.py'
VALIDATION = 'MBPO_workspace/workflows/06_model_validation.py'
TEST = 'MBPO_workspace/tests/test_stage2_acceptance.py'
HERE = Path(__file__).resolve().parent


def replace(src, old, new, label):
    n_old, n_new = src.count(old), src.count(new)
    if n_new == 1 and (old in new or n_old == 0):
        return src
    if n_old != 1 or (n_new and new not in old):
        raise ValueError(f'{label}: incompatible or ambiguous source; no files changed')
    changed = src.replace(old, new, 1)
    if changed.count(new) != 1:
        raise ValueError(f'{label}: replacement is ambiguous')
    return changed


def function_source(src, name):
    matches = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one top-level function {name}')
    n = matches[0]
    return ''.join(src.splitlines(keepends=True)[n.lineno-1:n.end_lineno])



OLD_CALIBRATION = '''def calibration_indices(replay, fraction):
    """Deterministic, balanced, whole-day split inside the model holdout.

    Days are assigned within calendar seasons, then alternated after a stable
    hash ordering. This avoids the imbalance of independent hash-parity labels.
    """
    import hashlib
    train, holdout = replay.scenario_split(fraction, seed=0)
    by_season = {}
    by_sid = {}
    for idx in holdout:
        sid = int(replay.scenario_ids[int(idx)])
        by_sid.setdefault(sid, []).append(int(idx))
    for sid, rows in by_sid.items():
        name = str(replay.scenario_names[sid])
        try:
            month = int(name[5:7])
            if month in (12, 1, 2):
                season_id = 0
            elif month in (3, 4, 5):
                season_id = 1
            elif month in (6, 7, 8):
                season_id = 2
            else:
                season_id = 3
        except Exception:
            season_id = 0
        key = hashlib.sha256(("pv-model-split-v2|" + name).encode()).digest()
        by_season.setdefault(season_id, []).append((key, sid, rows))

    selection, acceptance = [], []
    for season_id in sorted(by_season):
        ordered = sorted(by_season[season_id], key=lambda item: item[0])
        for j, (_, _, rows) in enumerate(ordered):
            (selection if j % 2 == 0 else acceptance).extend(rows)
    return (np.asarray(train, dtype=np.int64),
            np.asarray(selection, dtype=np.int64),
            np.asarray(acceptance, dtype=np.int64))
'''
NEW_CALIBRATION = '''def calibration_indices(replay, fraction):
    """Persistent inner holdout roles, derived from append-only scenario history.

    Global historical balance is primary; season balance is a secondary tie
    breaker. Never reassign a previously encountered day, even after eviction.
    Actual active counts may be unequal; readiness uses those actual counts.
    """
    import hashlib
    from datetime import date

    train, holdout = replay.scenario_split(fraction, seed=0)
    train = np.asarray(train, dtype=np.int64)
    holdout = np.asarray(holdout, dtype=np.int64)
    ids = np.asarray(replay.scenario_ids)
    names = list(replay.scenario_names)
    if len(set(names)) != len(names):
        raise RuntimeError('Duplicate scenario names in model replay history')
    for rows in (train, holdout):
        if (rows.ndim != 1 or np.any(rows < 0) or np.any(rows >= len(ids))
                or len(np.unique(rows)) != len(rows)):
            raise RuntimeError('Invalid model replay split indices')
    train_ids = set(map(int, ids[train]))
    holdout_ids = set(map(int, ids[holdout]))
    if train_ids & holdout_ids or not (train_ids | holdout_ids) <= set(range(len(names))):
        raise RuntimeError('Invalid or overlapping outer scenario roles')

    # Native ScenarioView and exported ScenarioReplayBuffer already retain
    # the complete first-encounter order and sticky outer roles in checkpoints.
    roles = getattr(replay, '_validation_roles', None)
    if roles is None:
        # Generic complete-history numerical fixtures can implement just the
        # split API. Never infer roles for missing/evicted historical days.
        if train_ids | holdout_ids != set(range(len(names))):
            raise RuntimeError('Persistent scenario roles required for incomplete replay history')
        roles = {name: ('holdout' if i in holdout_ids else 'train')
                 for i, name in enumerate(names)}
    if (set(roles) != set(names) or not set(roles.values()) <= {'train', 'holdout'}
            or any(roles[names[i]] != 'train' for i in train_ids)
            or any(roles[names[i]] != 'holdout' for i in holdout_ids)):
        raise RuntimeError('Inconsistent persisted scenario roles')

    totals = [0, 0]  # 0 = selection; 1 = acceptance
    seasons = {}
    role_by_id = np.full(len(names), -1, dtype=np.int8)
    for sid, name in enumerate(names):
        if roles[name] != 'holdout':
            continue
        try:
            month = date.fromisoformat(str(name)).month
            season_id = (month % 12) // 3
        except ValueError:
            # Non-calendar IDs are allowed by the generic replay API; treat
            # them as unstratified rather than misreading arbitrary substrings.
            season_id = 4
        local = seasons.setdefault(season_id, [0, 0])
        if totals[0] != totals[1]:
            role = int(totals[1] < totals[0])
        elif local[0] != local[1]:
            role = int(local[1] < local[0])
        else:
            role = hashlib.sha256(('pv-model-inner-v3|' + str(name)).encode()).digest()[0] & 1
        role_by_id[sid] = role
        totals[role] += 1
        local[role] += 1
    active_roles = role_by_id[ids[holdout].astype(np.int64)]
    if np.any(active_roles < 0):
        raise RuntimeError('Unassigned inner holdout role')
    return train, holdout[active_roles == 0], holdout[active_roles == 1]
'''

GATE = '''def model_acceptance_passes(stats, min_days, min_acceptance_fraction):
    """Fail closed: only a complete, finite, independently scored fit passes."""
    positive = (
        'model_skill_power_vs_persistence',
        'model_skill_interval_mean_power_vs_persistence',
        'model_skill_all_channels_vs_persistence',
        'model_holdout_stochastic_reward_skill_vs_persistence',
        'model_holdout_stochastic_reward_skill_bootstrap_lcb',
    )
    try:
        if not all(np.isfinite(float(stats[k])) and float(stats[k]) > 0 for k in positive):
            return False
        selection, acceptance, accepted, boot, minimum_draws = (
            float(stats[k]) for k in ('model_selection_scenarios', 'model_acceptance_scenarios',
                'model_holdout_accepted_days', 'model_holdout_bootstrap_days',
                'model_holdout_min_accepted_draws_per_day'))
        counts = (selection, acceptance, accepted, boot, minimum_draws)
        if not all(np.isfinite(x) and x >= 0 and x.is_integer() for x in counts):
            return False
        fractions = tuple(float(stats[k]) for k in (
            'model_holdout_stochastic_acceptance', 'model_holdout_min_acceptance_fraction',
            'model_holdout_acceptance_day_fraction'))
        if not all(np.isfinite(x) and 0 <= x <= 1 for x in fractions):
            return False
        required = max(8, int(min_days))
        threshold = float(min_acceptance_fraction)
        return bool(
            stats.get('model_acceptance_split_enabled') == 1
            and np.isfinite(threshold) and 0 < threshold <= 1
            and selection >= required and acceptance >= required
            and accepted == acceptance == boot and minimum_draws >= 8
            and fractions[0] >= threshold and fractions[1] >= threshold
            and fractions[2] == 1.0)
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
'''


def ensemble(src):
    # Compare executable ASTs (ignoring the optional original docstring).
    existing = function_source(src, 'calibration_indices')
    if ast.dump(ast.parse(existing), include_attributes=False) != ast.dump(ast.parse(NEW_CALIBRATION), include_attributes=False):
        def without_doc(s):
            node = ast.parse(s).body[0]
            if ast.get_docstring(node) is not None: node.body.pop(0)
            return ast.dump(node, include_attributes=False)
        if without_doc(existing) != without_doc(OLD_CALIBRATION):
            raise ValueError('calibration_indices: unrecognized existing implementation')
        src = replace(src, existing, NEW_CALIBRATION, 'persistent inner role assignment')
    if 'def model_acceptance_passes(' not in src:
        src = replace(src, '\ndef calibration_indices(replay, fraction):', '\n'+GATE+'\n\ndef calibration_indices(replay, fraction):', 'finite acceptance gate')
    elif ast.dump(ast.parse(function_source(src,'model_acceptance_passes')),include_attributes=False) != ast.dump(ast.parse(GATE),include_attributes=False):
        raise ValueError('Existing model_acceptance_passes differs from Stage 2 contract')
    src = replace(src, '        rows=np.sort(idx[ids==sid])\n', '''        rows=np.sort(idx[ids==sid])
        # In a full circular replay, the oldest active row is at head.
        if getattr(replay, 'count', 0) == getattr(replay, 'capacity', -1):
            rows=rows[np.argsort((rows-int(replay.head)) % int(replay.capacity), kind='stable')]
''', 'chronological day-balanced sampling')
    src = replace(src, '''    if (pred.ndim != 2 or pred.shape[1] != len(s) or mask.shape != pred.shape
            or not np.isfinite(y).all()):
        raise ValueError("Invalid stochastic draw/support arrays")''', '''    if (pred.ndim != 2 or pred.shape[1] != len(s) or mask.shape != pred.shape
            or not len(s) or not len(pred) or not np.isfinite(y).all()
            or np.any((y < 0) | (y > 1)) or not np.isfinite(s[:, 2]).all()
            or np.any((s[:, 2] < 0) | (s[:, 2] > 1))
            or not np.isfinite(pred[mask]).all()
            or np.any((pred[mask] < 0) | (pred[mask] > 1))):
        raise ValueError("Invalid stochastic draw/support arrays")''', 'stochastic metric input integrity')
    # Do not replace actual post-subsampling selection counts with raw partition sizes.
    src = replace(src, '''            model_selection_rows=0, model_selection_scenarios=0,
            model_acceptance_rows=0''', '''            model_acceptance_rows=0''', 'ungated actual selection counts')
    src = replace(src, '''            model_selection_rows=int(len(selection)),
            model_selection_scenarios=selection_days,
            model_acceptance_rows=int(len(acceptance)),''', '''            model_acceptance_rows=int(len(acceptance)),''', 'independent actual selection counts')
    # Preserve the optional, separate GJS-only diagnostic path, too.
    src = replace(src, '''\n    stats.update(
        model_selection_rows=int(len(selection)),
        model_selection_scenarios=int(len(np.unique(replay.scenario_ids[selection]))),
        model_holdout_rows=int(len(selection) + len(acceptance)),''', '''\n    stats.update(
        model_holdout_rows=int(len(selection) + len(acceptance)),''', 'GJS actual selection counts')
    src = replace(src, '''        selection_days = int(len(np.unique(replay.scenario_ids[selection])))
        acceptance_days''', '''        acceptance_days''', 'remove unused selection count')
    return src


def dynamics(src):
    # Stage 1 is a prerequisite. Do not silently duplicate its runtime patch.
    tree=ast.parse(src)
    for module, name in [('mbpo.geometry10','POWER_NORM'),('mbpo.env.simulation_clock','CLOCK')]:
        if not any(isinstance(n,ast.ImportFrom) and n.module==module and any(a.name==name and a.asname in (None,name) for a in n.names) for n in tree.body):
            raise ValueError(f'Stage 1 prerequisite missing: from {module} import {name}; apply Stage 1 first')
    src = replace(src, '''            acceptance_bootstrap_replicates=1000, acceptance_confidence=0.95):
        if len(replay) < 2*int(batch_size):''', '''            acceptance_bootstrap_replicates=1000, acceptance_confidence=0.95,
            acceptance_max_std=None):
        if acceptance_max_std is not None and (not math.isfinite(float(acceptance_max_std))
                                               or float(acceptance_max_std) <= 0):
            raise ValueError('Invalid acceptance epistemic cutoff')
        if len(replay) < 2*int(batch_size):''', 'acceptance uses rollout uncertainty cutoff')
    src = replace(src, '''        if len(holdout) > max_samples:
            holdout = self.rng.choice(holdout, int(max_samples), replace=False)''', '''        if len(holdout) > max_samples:
            # Keep every selected day represented in early stopping/elite selection.
            n_days = len(np.unique(replay.scenario_ids[holdout]))
            if int(max_samples) < n_days:
                raise ValueError('Model selection sample cap cannot represent every day')
            holdout = day_balanced_indices(replay, holdout, max_per_day=int(max_samples)//n_days)''', 'day-preserving selection subsample')
    src = replace(src, '''            'model_metrics_role': 'selection_diagnostics_plus_independent_acceptance_gate',''', '''            'model_metrics_role': ('selection_diagnostics_plus_independent_acceptance_gate'
                if stochastic_validation_indices is not None else 'selection_diagnostics_only'),''', 'accurate diagnostic role')
    src = replace(src, '''            outcome,_=self.predict_outcome(stoch_states,stoch_actions,stochastic=True,
                rng=np.random.default_rng(12801+self.fit_count*100+draw_id),
                record=False,clip_to_bounds=False)
            raw=np.column_stack((stoch_states[:,:3]+outcome[:,:3],outcome[:,3]))
            sampled.append(outcome[:,3])
            support.append(np.isfinite(raw).all(1)&((raw>=0.)&(raw<=1.)).all(1))''', '''            outcome,uncertainty=self.predict_outcome(stoch_states,stoch_actions,stochastic=True,
                rng=np.random.default_rng(12801+self.fit_count*100+draw_id),
                record=False,clip_to_bounds=False)
            raw=np.column_stack((stoch_states[:,:3]+outcome[:,:3],outcome[:,3]))
            # Same learned-output support and epistemic filter as StructuredFakeEnv.
            # Geometry, clock and analytic actuator reward remain in that environment.
            valid=(np.isfinite(outcome).all(1)&np.isfinite(raw).all(1)
                   &((raw>=0.)&(raw<=1.)).all(1)
                   &np.isfinite(uncertainty)&(uncertainty>=0))
            if acceptance_max_std is not None:
                valid &= uncertainty <= float(acceptance_max_std)
            sampled.append(outcome[:,3])
            support.append(valid)''', 'stochastic acceptance matches rollout support')
    src = replace(src, '''            seed=12801+self.fit_count*1009))
        return dict(self.last_metrics)''', '''            seed=12801+self.fit_count*1009))
        if stochastic_validation_indices is None:
            self.last_metrics['model_holdout_bootstrap_role'] = 'selection_only; stability diagnostic only'
        return dict(self.last_metrics)''', 'do not label selection as independent')
    return src


OLD_GATE = '''        if m.require_model_skill and (
                stats['model_skill_power_vs_persistence'] <= 0
                or stats['model_skill_interval_mean_power_vs_persistence'] <= 0
                or stats['model_holdout_stochastic_acceptance'] <= 0
                or stats['model_skill_all_channels_vs_persistence'] <= 0
                or not np.isfinite(stats.get('model_holdout_stochastic_reward_skill_vs_persistence',np.nan))
                or stats['model_holdout_stochastic_reward_skill_vs_persistence'] <= 0
                or not np.isfinite(stats.get('model_holdout_stochastic_reward_skill_bootstrap_lcb',np.nan))
                or stats.get('model_holdout_stochastic_reward_skill_bootstrap_lcb',-np.inf) <= 0
                or float(stats.get('model_holdout_min_acceptance_fraction',0.0)) < m.model_min_acceptance_fraction
                or int(stats.get('model_holdout_accepted_days',0)) < int(stats.get('model_acceptance_scenarios',0))
                or int(stats.get('model_holdout_min_accepted_draws_per_day',0)) < 8):'''
NEW_GATE = '''        if m.require_model_skill and not model_acceptance_passes(
                stats, m.min_holdout_scenarios, m.model_min_acceptance_fraction):'''


def trainer(src):
    src = replace(src, 'from MBPO_workspace.src.ensemble_tools import calibration_ready, calibration_counts\n', 'from MBPO_workspace.src.ensemble_tools import calibration_ready, calibration_counts, model_acceptance_passes\n', 'trainer gate import')
    src = replace(src, '''            acceptance_confidence=m.model_acceptance_confidence)''', '''            acceptance_confidence=m.model_acceptance_confidence,
            acceptance_max_std=m.uncertainty_max_std)''', 'pass configured uncertainty cutoff')
    src = replace(src, OLD_GATE, NEW_GATE, 'fail-closed production model gate')
    src = replace(src, '''                **gjs_counts,
                'gjs_min_required_days': int(m.min_holdout_scenarios) if m.gjs_quantile is not None else 0,''', '''                **(gjs_counts if m.gjs_quantile is not None else dict.fromkeys(gjs_counts, 0)),
                'model_selection_scenarios': gjs_counts['gjs_selection_days'],
                'model_selection_rows': gjs_counts['gjs_selection_rows'],
                'model_acceptance_scenarios': gjs_counts['gjs_calibration_days'] if m.require_model_skill else 0,
                'model_acceptance_rows': gjs_counts['gjs_calibration_rows'] if m.require_model_skill else 0,
                'model_acceptance_split_enabled': 0,  # no fit performed
                'gjs_min_required_days': int(m.min_holdout_scenarios) if m.gjs_quantile is not None else 0,''', 'readiness diagnostics distinguish GJS from production acceptance')
    return src


HISTORY_HELPER = '''def _model_history_fields(metrics):
    """Numeric diagnostics plus the explicitly textual bootstrap role."""
    return {k: (str(metrics.get(k, '')) if k == 'model_holdout_bootstrap_role'
                else float(metrics.get(k, float('nan')))) for k in MODEL_METRICS}
'''


def workflow(src):
    src = replace(src, '\n\ndef config(owner, mbpo):', '\n\n'+HISTORY_HELPER+'\n\ndef config(owner, mbpo):', 'history metric serializer')
    src = replace(src, '''        for k in MODEL_METRICS:
            row[k] = float(owner.latest_model_metrics.get(k,float('nan')))''', '''        for k, value in _model_history_fields(owner.latest_model_metrics).items():
            # Keep direct episode-level reuse counters rather than replacing
            # them with missing fit metrics.
            row.setdefault(k, value)''', 'native episode CSV serialization')
    return src


def validation(src):
    return replace(src,
        'Internal whole-day holdout rows are used for early stopping and elite selection (and optional GJS calibration); they are model-selection/calibration data, not an untouched final test.',
        'Internal whole-day holdout combines model-selection and reward-acceptance (or optional GJS calibration) days; it is an adaptive development diagnostic, not an untouched final test.',
        'model validation interpretation')


TRANSFORMS = {ENSEMBLE:ensemble, DYNAMICS:dynamics, TRAINER:trainer, WORKFLOW:workflow, VALIDATION:validation}


def build_plan(root):
    plan={}
    for rel, transform in TRANSFORMS.items():
        path=root/rel
        old=path.read_text(encoding='utf-8')
        compile(old,rel,'exec')
        new=transform(old)
        compile(new,rel,'exec')
        if transform(new)!=new:
            raise RuntimeError(f'Non-idempotent transform: {rel}')
        if old!=new: plan[rel]=(old,new)
    payload=(HERE/'test_stage2_acceptance.py').read_text(encoding='utf-8')
    compile(payload,TEST,'exec')
    p=root/TEST
    if p.exists():
        old=p.read_text(encoding='utf-8')
        if old!=payload:
            raise ValueError(f'{TEST}: existing test differs; refusing overwrite')
    else:
        plan[TEST]=(None,payload)
    return plan


def digest(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest() if s is not None else None


def write_atomic(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.stage2-',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8',newline='') as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        if path.exists(): shutil.copymode(path,tmp)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def apply(root, plan):
    if not plan: return
    # Recheck source immediately before writing and create a recoverable backup.
    for rel,(old,new) in plan.items():
        p=root/rel
        current=p.read_text(encoding='utf-8') if p.exists() else None
        if current!=old: raise RuntimeError(f'{rel}: changed since preflight')
    backup=root/'geometry10_patch2_acceptance'/'backups'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    backup.mkdir(parents=True,exist_ok=False)
    manifest={}
    for rel,(old,new) in plan.items():
        if old is not None:
            dest=backup/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/rel,dest)
        manifest[rel]={'before':digest(old),'after':digest(new)}
    (backup/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    written=[]
    try:
        for rel,(old,new) in plan.items():
            write_atomic(root/rel,new); written.append(rel)
    except BaseException:
        for rel in reversed(written):
            old=plan[rel][0]
            if old is None: (root/rel).unlink()
            else: shutil.copy2(backup/rel,root/rel)
        raise
    print(f'Applied {len(plan)} files. Backups: {backup}')


def rollback(root):
    folder=root/'geometry10_patch2_acceptance'/'backups'
    backups=sorted(p for p in folder.iterdir() if (p/'manifest.json').is_file()) if folder.exists() else []
    if not backups: raise ValueError('No Stage 2 backup found')
    backup=backups[-1]; manifest=json.loads((backup/'manifest.json').read_text())
    for rel, hashes in manifest.items():
        p=root/rel
        if not p.is_file() or digest(p.read_text(encoding='utf-8'))!=hashes['after']:
            raise ValueError(f'{rel}: changed since Stage 2; refusing rollback')
        if hashes['before'] is not None and digest((backup/rel).read_text(encoding='utf-8'))!=hashes['before']:
            raise ValueError(f'{rel}: backup integrity mismatch')
    for rel, hashes in manifest.items():
        if hashes['before'] is None: (root/rel).unlink()
        else: shutil.copy2(backup/rel,root/rel)
    print(f'Restored {len(manifest)} files from {backup}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='.')
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true');mode.add_argument('--apply',action='store_true');mode.add_argument('--rollback',action='store_true')
    parser.add_argument('--diff',action='store_true');parser.add_argument('--verify',action='store_true')
    args=parser.parse_args();root=Path(args.root).resolve()
    if args.verify and not args.apply: parser.error('--verify requires --apply')
    if args.rollback: rollback(root);return 0
    plan=build_plan(root)
    print(f'Source and generated Python syntax preflight: PASS; {len(plan)} files require changes')
    if args.diff:
        for rel,(old,new) in plan.items():
            print(''.join(difflib.unified_diff((old or '').splitlines(True),new.splitlines(True),fromfile='a/'+rel,tofile='b/'+rel)),end='')
    if args.check: return 0
    apply(root,plan)
    if build_plan(root): raise RuntimeError('Post-install idempotence check failed')
    print('Post-install source preflight: PASS')
    if args.verify:
        return subprocess.call([sys.executable,'-m','pytest','-q',TEST,'MBPO_workspace/tests/test_corrective_revision.py','MBPO_workspace/tests/test_multirate_validation.py'],cwd=root)
    return 0


if __name__=='__main__':
    try: raise SystemExit(main())
    except (OSError,ValueError,RuntimeError,SyntaxError) as exc:
        print(f'Stage 2 error: {exc}',file=sys.stderr);raise SystemExit(1)
