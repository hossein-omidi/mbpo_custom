#!/usr/bin/env python3
"""Guarded migration: independent-day probabilistic gate + isolated SAC diagnostic."""
from pathlib import Path
import argparse, difflib, subprocess, sys, os, tempfile
HERE=Path(__file__).resolve().parent
P=HERE/'payload'
NEW_KEYS=('model_holdout_mean_reward_rmse_kwh','model_holdout_mean_persistence_rmse_kwh',
          'model_holdout_mean_reward_skill','model_holdout_mean_reward_skill_lcb',
          'model_holdout_fair_crps_kwh','model_holdout_persistence_crps_kwh',
          'model_holdout_crps_skill','model_holdout_crps_skill_lcb','model_holdout_probabilistic_score_days')


def migrate(root):
    before={};after={}
    def get(path):
        if path not in before:
            before[path]=(root/path).read_bytes();after[path]=before[path].decode('utf-8')
        return after[path]
    def replace(path,old,new,n=1):
        s=get(path)
        if s.count(old)!=n:raise RuntimeError(f'{path}: expected {n} anchors, found {s.count(old)} for {old[:120]!r}')
        after[path]=s.replace(old,new)
    def add(path,src):
        if (root/path).exists():raise RuntimeError(f'Refusing to overwrite {path}')
        before[path]=None;after[path]=(P/src).read_text()
    if "ACTION_SEMANTICS = 'geometry10_bounded_absolute_tilt_0_90_azimuth_45_315_v1'" not in (root/'mbpo/geometry10.py').read_text():
        raise ValueError('This migration requires the bounded absolute Geometry10 MDP')
    e='MBPO_workspace/src/ensemble_tools.py'
    replace(e,'def model_acceptance_passes(stats, min_days, min_acceptance_fraction):', (P/'proper_scores.inc').read_text()+'def model_acceptance_passes(stats, min_days, min_acceptance_fraction):')
    replace(e,"        'model_holdout_stochastic_reward_skill_vs_persistence',\n        'model_holdout_stochastic_reward_skill_bootstrap_lcb',", "        'model_holdout_mean_reward_skill',\n        'model_holdout_mean_reward_skill_lcb',\n        'model_holdout_crps_skill',\n        'model_holdout_crps_skill_lcb',")
    replace(e,'        counts = (selection, acceptance, accepted, boot, minimum_draws)',"        scored = float(stats['model_holdout_probabilistic_score_days'])\n        draws = float(stats['model_holdout_stochastic_draws'])\n        counts = (selection, acceptance, accepted, boot, minimum_draws, scored, draws)")
    replace(e,'            and accepted == acceptance == boot and minimum_draws >= 8','            and accepted == acceptance == boot == scored and minimum_draws >= 8\n            and draws >= 16')
    d='MBPO_workspace/src/dynamics.py'
    replace(d,'day_balanced_indices, stochastic_reward_metrics)','day_balanced_indices, stochastic_reward_metrics, probabilistic_acceptance_metrics)')
    replace(d,'# draw over all rows is too noisy; use four draws on <=32 chronological','# draw over all rows is too noisy; use 16 iid draws on <=32 chronological')
    replace(d,'        for draw_id in range(4):','        for draw_id in range(16):')
    replace(d,'        if stochastic_validation_indices is None:\n            self.last_metrics[\'model_holdout_bootstrap_role\']', '''        self.last_metrics.update(probabilistic_acceptance_metrics(
            stoch_states, np.asarray(replay.interval_mean_power_norm[stoch_idx],float),
            np.asarray(replay.scenario_ids[stoch_idx]), np.stack(sampled),
            power_norm=POWER_NORM, kwh_per_w=CLOCK.kwh_per_w,
            bootstrap_replicates=acceptance_bootstrap_replicates,
            confidence=acceptance_confidence, seed=12801+self.fit_count*1009))
        if stochastic_validation_indices is None:
            self.last_metrics['model_holdout_bootstrap_role']''')
    w='SB3_workspace/workflow.py'
    replace(w,"MODEL_METRICS = (", "MODEL_METRICS = ("+','.join(repr(k) for k in NEW_KEYS)+',')
    t='MBPO_workspace/src/trainer.py'
    replace(t,'deterministic skill, independent-day stochastic reward bootstrap bound, acceptance fraction, or physical support failed','selection skill, independent-day forecast mean/CRPS skill bounds, acceptance fraction, or physical support failed')
    s='MBPO_workspace/tests/test_stage2_acceptance.py'
    replace(s,'                model_holdout_stochastic_reward_skill_bootstrap_lcb=.05,','''                model_holdout_stochastic_reward_skill_bootstrap_lcb=.05,
                model_holdout_mean_reward_skill=.20,
                model_holdout_mean_reward_skill_lcb=.05,
                model_holdout_crps_skill=.20,
                model_holdout_crps_skill_lcb=.05,
                model_holdout_probabilistic_score_days=8,
                model_holdout_stochastic_draws=16,''')
    replace(s,"    ('model_holdout_stochastic_reward_skill_vs_persistence', -.01),\n    ('model_holdout_stochastic_reward_skill_bootstrap_lcb', 0.),", "    ('model_holdout_mean_reward_skill', -.01),\n    ('model_holdout_mean_reward_skill_lcb', 0.),\n    ('model_holdout_crps_skill', -.01),\n    ('model_holdout_crps_skill_lcb', 0.),\n    ('model_holdout_probabilistic_score_days', 7),\n    ('model_holdout_stochastic_draws', 15),")
    replace(s,'assert len(scored) == 4 and set(scored) == {128}','assert len(scored) == 16 and set(scored) == {128}')
    v='MBPO_workspace/workflows/06_model_validation.py'
    replace(v, '    for key in ("model_train_scenarios",', '    for key in ('+','.join(repr(k) for k in NEW_KEYS)+',"model_train_scenarios",')
    # Add an extra report without relabeling historical metrics or requiring new
    # fields on archived runs. Use same Figures interface, fit-event masks.
    m='PV_experiments/representation/motion_diagnostics.py'
    replace(m,"    figs.save(fig,'T03_ensemble_fit_lifecycle'", "    figs.save(fig,'T03_ensemble_fit_lifecycle'") # anchor guard
    replace(m,"'Independent acceptance reward skill'", "'Sampled-draw RMSE skill (legacy diagnostic)'")
    a=get(m)
    after[m]=a.rstrip()+"\n\n"+(P/'probabilistic_figures.inc').read_text()
    t='PV_experiments/representation/training.py'
    replace(t,'from .motion_diagnostics import render_fit_history','from .motion_diagnostics import render_fit_history, render_probabilistic_gate')
    replace(t,'    render_fit_history(frames,seeds,figs,out)','    render_fit_history(frames,seeds,figs,out)\n    render_probabilistic_gate(frames,seeds,figs,out)')
    add('PV_experiments/single_day.py','single_day.py')
    add('MBPO_workspace/tests/test_probabilistic_gate_v1.py','test_probabilistic_gate_v1.py')
    for path,src in after.items():compile(src,path,'exec')
    return before,after


def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(data)
        if path.exists():os.chmod(tmp,path.stat().st_mode & 0o777)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='.');g=p.add_mutually_exclusive_group(required=True);g.add_argument('--check',action='store_true');g.add_argument('--apply',action='store_true');p.add_argument('--verify',action='store_true');p.add_argument('--write-patch');a=p.parse_args();root=Path(a.root).resolve()
    if a.verify and not a.apply:p.error('--verify requires --apply')
    before,after=migrate(root)
    if a.write_patch:
        diff=[]
        for path,src in after.items():
            old=before[path];diff.extend(difflib.unified_diff([] if old is None else old.decode().splitlines(True),src.splitlines(True),fromfile='/dev/null' if old is None else 'a/'+path,tofile='b/'+path))
        Path(a.write_patch).write_text(''.join(diff))
    print(f'Validated {len(after)} source files; syntax passed',flush=True)
    if not a.apply:return
    changed=[]
    try:
        for path,src in after.items():
            if before[path] is not None and (root/path).read_bytes()!=before[path]:raise RuntimeError('Source changed during installation: '+path)
            if before[path] is None and (root/path).exists():raise RuntimeError('File appeared during installation: '+path)
            atomic(root/path,src.encode());changed.append(path)
        if a.verify:
            subprocess.run([sys.executable,'-m','pytest','-q','-ra','SAC_workspace/tests','SB3_workspace/tests','MBPO_workspace/tests','geometry10_tests/test_scientific_representation.py'],cwd=root,check=True)
    except BaseException:
        for path in reversed(changed):
            if before[path] is None:(root/path).unlink()
            else:atomic(root/path,before[path])
        print('Rollback completed; original files restored.',file=sys.stderr);raise
    print('Installed. Use fresh experiment names; no physics or previous outputs modified.')

if __name__=='__main__':main()
