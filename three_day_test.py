"""Controlled three-day native SAC diagnostic, extending PV_experiments.single_day.
Install only this file at PV_experiments/multi_day.py. Run from repository root.
No production changes, no new dependencies, no resume/promotion path.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np

REGIMES = ('clear', 'overcast', 'variable')
REFERENCE_DAYS = ('2023-04-02', '2020-02-14', '2020-09-03')
METHODS = ('sac', 'astronomical', 'fixed', 'horizontal')
# Verified from the three uploaded successful single-day run metadata files.
REFERENCE = dict(hidden_sizes=(64, 64), replay_size=50_000, start_steps=8_000,
                 updates_per_step=2, lr=3e-4, gamma=1.0, tau=.005,
                 reward_scale=100., alpha_init=1., target_entropy=-2.,
                 min_alpha=None, batch_size=256)


def make_schedule(days, repetitions, seed, order='shuffled'):
    """One shared policy; exact quotas. Schedule RNG is separate from SAC RNG."""
    days = tuple(days)
    if len(days) != 3 or len(set(days)) != 3 or repetitions < 1 or seed < 0:
        raise ValueError('Require three distinct days, positive repetitions, nonnegative seed')
    if order == 'blocked':
        return tuple(d for d in days for _ in range(repetitions))
    if order != 'shuffled':
        raise ValueError('Unknown schedule order')
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2026, 301]))
    return tuple(days[int(i)] for _ in range(repetitions) for i in rng.permutation(3))


def check_partitions(train, validation, split):
    if len(train) != 3 or len(set(train)) != 3:
        raise ValueError('Exactly three unique TRAIN days required')
    if len(validation) != 3 or len(set(validation)) != 3:
        raise ValueError('Exactly three unique VALIDATION days required')
    if not set(train).issubset(split['train_ids']):
        raise ValueError('Training day outside frozen TRAIN partition')
    if not set(validation).issubset(split['validation_ids']):
        raise ValueError('Evaluation day outside frozen VALIDATION partition')
    if set(train) & set(validation) or (set(train) | set(validation)) & set(split['test_ids']):
        raise ValueError('Overlapping partitions or reserved TEST access')


def characterize(env, sid):
    """Same weather characterization as single_day.py, on draw 0."""
    env.reset(scenario_id=sid, realization_id=0)
    u = env.unwrapped
    g, d, n = [np.asarray(u.weather_profile[k], float) for k in ('ghi', 'dhi', 'dni')]
    if not np.isfinite(np.r_[g, d, n]).all() or g.sum() <= 0:
        raise ValueError(f'Invalid weather for {sid}')
    integrate = getattr(np, 'trapezoid', None) or np.trapz
    ghi = float(integrate(g, dx=1/12))
    if ghi <= 0:
        raise ValueError(f'Zero irradiation for {sid}')
    mask = (g[:-1] > 20) & (g[1:] > 20)
    return dict(scenario_id=sid, diffuse_fraction=float(integrate(d, dx=1/12)/ghi),
                ghi_wh_m2=ghi,
                dni_ramp_w_m2=float(np.mean(np.abs(np.diff(n)[mask]))) if mask.any() else 0.,
                weather_sha256=str(u._weather_profile_sha256),
                initial_tilt_deg=float(u.tilt), initial_azimuth_deg=float(u.azimuth))


def choose_validation(rows):
    """Freeze selection using only weather, never learned controller performance."""
    if len(rows) < 3:
        raise ValueError('Insufficient validation candidates')
    clear = min(rows, key=lambda r: (r['diffuse_fraction'], r['scenario_id']))
    overcast = max(rows, key=lambda r: (r['diffuse_fraction'], r['scenario_id']))
    if clear['scenario_id'] == overcast['scenario_id']:
        raise ValueError('Cannot distinguish clear/overcast candidates')
    mixed = [r for r in rows if .2 <= r['diffuse_fraction'] <= .8 and
             r['scenario_id'] not in (clear['scenario_id'], overcast['scenario_id'])]
    if not mixed:
        raise ValueError('No distinct mixed candidate; explicitly specify --eval-days')
    variable = max(mixed, key=lambda r: (r['dni_ramp_w_m2'], r['scenario_id']))
    return tuple(r['scenario_id'] for r in (clear, overcast, variable))


def scheduled_environment(base, kwargs, schedule, expected):
    """Reset index follows completed physical episodes, not number of reset calls.
    SB3 automatically resets after every terminal transition, including the last.
    That pending reset must not be counted as a completed training episode.
    """
    class ScheduledDays(base):
        def __init__(self):
            self.completed = []
            self.active = None
            super().__init__(kwargs)

        def reset(self, scenario_id=None, realization_id=None):
            # After the final terminal transition, the native VecEnv needs one
            # pending reset. Use the first day; any subsequent step is rejected.
            idx = len(self.completed)
            if idx > len(schedule):
                raise RuntimeError('Schedule overrun')
            sid = schedule[idx] if idx < len(schedule) else schedule[0]
            if scenario_id not in (None, sid) or realization_id not in (None, 0):
                raise ValueError('Diagnostic scenario/draw override forbidden')
            obs = super().reset(scenario_id=sid, realization_id=0)
            u = self.unwrapped
            exp = expected[sid]
            if (str(u._weather_profile_sha256) != exp['weather_sha256'] or
                not np.allclose([u.tilt, u.azimuth], [exp['initial_tilt_deg'], exp['initial_azimuth_deg']],
                                rtol=0, atol=1e-8)):
                raise RuntimeError('Frozen training weather or pose changed')
            self.active = sid
            return obs

        def step(self, action):
            idx = len(self.completed)
            if idx >= len(schedule) or self.active != schedule[idx]:
                raise RuntimeError('Training episode outside prescribed schedule')
            obs, reward, done, info = super().step(action)
            if (str(info['scenario_id']) != self.active or
                str(info['weather_profile_sha256']) != expected[self.active]['weather_sha256'] or
                int(info['weather_realization_id']) != 0):
                raise RuntimeError('Training scenario or weather changed within episode')
            if done:
                self.completed.append(self.active)
            return obs, reward, done, info
    return ScheduledDays()


def summarize(final):
    rows = []
    for key in dict.fromkeys((r['partition'], r['regime'], r['scenario_id']) for r in final):
        group = [r for r in final if (r['partition'], r['regime'], r['scenario_id']) == key]
        ref = {r['draw']: r['net_kwh'] for r in group if r['method'] == 'astronomical'}
        for method in METHODS:
            rr = [r for r in group if r['method'] == method]
            delta = np.asarray([r['net_kwh']-ref[r['draw']] for r in rr])
            astro = np.mean([ref[r['draw']] for r in rr])
            rows.append(dict(partition=key[0], regime=key[1], scenario_id=key[2], method=method,
                n_draws=len(rr), net_kwh=float(np.mean([r['net_kwh'] for r in rr])),
                gross_kwh=float(np.mean([r['gross_kwh'] for r in rr])),
                movement_kwh=float(np.mean([r['movement_kwh'] for r in rr])),
                tilt_travel_deg=float(np.mean([r['tilt_travel_deg'] for r in rr])),
                azimuth_travel_deg=float(np.mean([r['azimuth_travel_deg'] for r in rr])),
                delta_vs_astronomical_kwh=float(delta.mean()),
                gain_vs_astronomical_pct=float(100*delta.mean()/astro) if astro > 0 else None,
                draw_win_fraction=float(np.mean(delta>0))))
    return rows


def figures(out, history, learning, summary, trajectories):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def save(fig, name):
        fig.tight_layout(); fig.savefig(out/name, dpi=150); plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, key in zip(axes.flat, ('training_net_kwh', 'actor_loss', 'critic_loss', 'alpha')):
        for regime in REGIMES:
            rr = [r for r in history if r['regime'] == regime]
            ax.plot([r['env_steps'] for r in rr], [r[key] for r in rr], label=regime, alpha=.7)
        ax.set(xlabel='Real simulator transitions', ylabel=key); ax.grid(alpha=.2)
    axes[0,0].legend(); save(fig, 'training.png')
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), squeeze=False)
    for ax, regime in zip(axes[0], REGIMES):
        for method in METHODS:
            rr = [r for r in learning if r['regime']==regime and r['method']==method]
            ax.plot([r['epoch'] for r in rr], [1000*r['net_kwh'] for r in rr], label=method)
        ax.set(title=regime, xlabel='Total training episodes', ylabel='Net energy (Wh/day)'); ax.grid(alpha=.2)
    axes[0,0].legend(); save(fig, 'learning.png')
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), squeeze=False)
    for i, part in enumerate(('train','validation')):
        for j, regime in enumerate(REGIMES):
            ax = axes[i,j]; rr = [r for r in summary if r['partition']==part and r['regime']==regime]
            ax.bar([r['method'] for r in rr], [1000*r['net_kwh'] for r in rr]); ax.tick_params(axis='x',rotation=25)
            ax.set(title=f'{part}: {regime}\n{rr[0]["scenario_id"]}', ylabel='Mean net Wh/day'); ax.grid(axis='y',alpha=.2)
    save(fig,'final_comparison.png')
    # Four physics traces, each with a panel for each of the six days.
    for key in ('tilt_deg','azimuth_deg','interval_mean_power_w','cumulative_net_kwh'):
        fig, axes = plt.subplots(2,3,figsize=(14,7),squeeze=False)
        for i, part in enumerate(('train','validation')):
            for j, regime in enumerate(REGIMES):
                ax=axes[i,j]
                for method in METHODS:
                    rr=[r for r in trajectories if r['partition']==part and r['regime']==regime and r['method']==method]
                    ax.plot([r['step'] for r in rr],[r[key] for r in rr],label=method)
                ax.set(title=f'{part}: {regime}',xlabel='Control step',ylabel=key); ax.grid(alpha=.2)
        axes[0,0].legend(); save(fig, f'trajectories_{key}.png')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name', required=True)
    p.add_argument('--epochs-per-day', type=int, default=300)
    p.add_argument('--train-days', nargs=3, metavar=('CLEAR','OVERCAST','VARIABLE'), default=REFERENCE_DAYS)
    p.add_argument('--eval-days', nargs=3, metavar=('CLEAR','OVERCAST','VARIABLE'), help='Explicit frozen validation days; default weather-only selection')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--eval-every', type=int, default=25)
    p.add_argument('--extra-draws', type=int, default=3, help='Additional final draws beyond draw 0')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--order', choices=('shuffled','blocked'), default='shuffled')
    p.add_argument('--settings', choices=('reference','current'), default='reference', help='reference = original successful 64x64/50k settings; current = loaded repo config')
    p.add_argument('--uncertainty-spec', required=True)
    p.add_argument('--preflight', help='Reuse exact matching successful physical audit')
    p.add_argument('--plan-only', action='store_true', help='Read-only selection and budget check; no training/output/audit')
    p.add_argument('--no-figures', action='store_true')
    a = p.parse_args(argv)
    if min(a.epochs_per_day,a.eval_every,a.threads)<1 or min(a.seed,a.extra_draws)<0:
        p.error('Invalid diagnostic settings')
    from PV_experiments.core import validate_name, canonical, sha256
    from PV_experiments.single_day import evaluate, assert_pair, critic_grid, write_csv
    from mbpo.audit_support import ROOT, runtime_identity, physical_preflight_identity, atomic_json, sha_file
    from mbpo.env.trajectory_uncertainty import normalized_spec
    from SAC_workspace.src.config.config import load_config
    from SAC_workspace.src.environment.environment import SACEnvironment
    from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol
    from SB3_workspace.env import PVEnv, validate_reference_grid
    from SB3_workspace.policy import NativePolicy
    from mbpo.geometry10 import ACTION_SEMANTICS
    from mbpo.env.simulation_clock import CLOCK
    import torch
    if Path.cwd().resolve() != ROOT.resolve():
        raise ValueError('Run from repository root')
    validate_name(a.name)
    raw_spec = json.loads(Path(a.uncertainty_spec).read_text()); spec = normalized_spec(raw_spec)
    if not spec['enabled']:
        raise ValueError('Use the certified enabled uncertainty specification')
    cfg = load_config(weather_uncertainty=spec)
    split = build_scenario_protocol(cfg.manifest, cfg.protocol)
    train = tuple(a.train_days)
    if len(set(train)) != 3 or not set(train).issubset(split['train_ids']):
        raise ValueError('Require three distinct frozen TRAIN days')
    if set(train) & set(split['test_ids']):
        raise ValueError('Reserved test access')
    opts = dict(cfg.algo)
    if a.settings == 'reference':
        opts.update(REFERENCE)
    schedule = make_schedule(train, a.epochs_per_day, a.seed, a.order)
    epochs = len(schedule); opts['epochs'] = epochs
    transitions = epochs*CLOCK.horizon
    expected_updates = max(0,transitions-opts['start_steps'])*opts['updates_per_step']
    if transitions <= opts['start_steps']:
        p.error('Budget must exceed reference warm-up')
    kwargs = dict(cfg.eval_env); kwargs.update(randomize_initial_orientation=False, randomize_scenario=False)
    torch.set_num_threads(a.threads)
    ev = SACEnvironment(kwargs); physical = None
    try:
        validate_reference_grid(ev)
        # Explicit days are validated BEFORE loading their weather profiles.
        if a.eval_days:
            check_partitions(train, tuple(a.eval_days), split)
        validation_candidates = [characterize(ev, sid) for sid in (tuple(a.eval_days) if a.eval_days else sorted(split['validation_ids']))]
        validation = tuple(a.eval_days) if a.eval_days else choose_validation(validation_candidates)
        check_partitions(train, validation, split)
        train_weather = {sid:characterize(ev,sid) for sid in train}
        eval_weather = {r['scenario_id']:r for r in validation_candidates}
        selected = [dict(partition=part, regime=regime, **weather[sid])
                    for part, days, weather in (('train',train,train_weather),('validation',validation,eval_weather))
                    for regime,sid in zip(REGIMES,days)]
        # Weather regimes are heuristics, not true cloud classifications.
        for r in selected:
            print(f"{r['partition']:10s} {r['regime']:9s} {r['scenario_id']} diffuse={r['diffuse_fraction']:.3f} ramp={r['dni_ramp_w_m2']:.2f}")
        print(f'{epochs} episodes, {transitions} real transitions, {expected_updates} optimizer iterations')
        print(f"settings={a.settings}; hidden={opts['hidden_sizes']}; replay={opts['replay_size']}; seed={a.seed}; order={a.order}")
        if a.plan_only:
            return
        out = ROOT/'outputs'/'multi_day_diagnostics'/a.name
        out.mkdir(parents=True,exist_ok=False)
        specfile = out/'uncertainty_spec.json'; atomic_json(specfile,raw_spec)
        identity = physical_preflight_identity(ROOT,sha256(canonical(raw_spec)),ROOT/'multirate_convergence.json')
        audit = Path(a.preflight) if a.preflight else out/'physical_audit.json'
        if not a.preflight:
            subprocess.run([sys.executable,'-m','PostProcessing_MC_patch.tools.verify_mc_environment','--uncertainty-spec',str(specfile),'--out',str(audit)],check=True)
        report = json.loads(audit.read_text())
        if report.get('status')!='passed' or report.get('fixed_draw_replay') is not True or report.get('audit_identity')!=identity:
            raise ValueError('Physical preflight does not certify current sources/data/spec')
        write_csv(out/'selected_days.csv',selected)
        write_csv(out/'validation_candidates.csv',validation_candidates)
        by_regime = dict(zip(train,REGIMES))
        write_csv(out/'schedule.csv',[dict(epoch=i,scenario_id=sid,regime=by_regime[sid]) for i,sid in enumerate(schedule,1)])
        physical = scheduled_environment(SACEnvironment,kwargs,schedule,train_weather)
        validate_reference_grid(physical); physical.seed(a.seed)
        random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
        native = PVEnv(physical)
        agent = NativePolicy(env=native,device='cpu',**{k:opts[k] for k in REFERENCE})
        agent.model.action_space.seed(a.seed+cfg.protocol['split_seed']+29)
        import PV_experiments.single_day as original
        meta = dict(status='running',scope='controlled three-day SAC; separate validation; reserved test untouched',
                    train_days=dict(zip(REGIMES,train)),validation_days=dict(zip(REGIMES,validation)),
                    seed=a.seed,epochs=epochs,epochs_per_day=a.epochs_per_day,order=a.order,training_draw=0,
                    settings=a.settings,algo=opts,threads=a.threads,action_semantics=ACTION_SEMANTICS,
                    protocol_sha256=split['protocol_sha256'],runtime=runtime_identity(ROOT,'training'),
                    diagnostic_sha256=sha_file(Path(__file__)),single_day_helper_sha256=sha_file(Path(original.__file__)),
                    resolved_mdp=physical.resolved_mdp,preflight_sha256=sha_file(audit),
                    schedule_sha256=sha_file(out/'schedule.csv'),final_draw_ids=list(range(a.extra_draws+1)))
        atomic_json(out/'diagnostic_metadata.json',meta)
        # Same-day monitoring only, as in single_day.py. No policy-based holdout selection.
        refs = {sid:[evaluate(ev,agent,sid,0,m)[0] for m in METHODS if m!='sac'] for sid in train}
        for rr in refs.values(): assert_pair(rr)
        history=[]; learning=[]; visits=Counter()
        def checkpoint(epoch):
            for sid in train:
                r=evaluate(ev,agent,sid,0,'sac')[0]; assert_pair([r,*refs[sid]])
                learning.extend(dict(epoch=epoch,env_steps=epoch*ev.horizon,partition='train',
                    regime=by_regime[sid],scenario_id=sid,visits=visits[sid],**z) for z in [r,*refs[sid]])
            write_csv(out/'learning.csv',learning)
        checkpoint(0)
        for epoch,sid in enumerate(schedule,1):
            agent.logger.reset_episode(); start=time.perf_counter()
            agent.model.learn(total_timesteps=ev.horizon,reset_num_timesteps=False,progress_bar=False)
            n=epoch*ev.horizon; updates=max(0,n-opts['start_steps'])*opts['updates_per_step']
            if (agent.model.num_timesteps!=n or agent.updates!=updates or native.steps!=0 or
                len(physical.completed)!=epoch or physical.completed[-1]!=sid):
                raise RuntimeError('Native optimizer/episode/schedule accounting mismatch')
            ep=agent.model.ep_info_buffer[-1]
            if int(ep['l'])!=ev.horizon: raise RuntimeError('Incomplete training episode')
            visits[sid]+=1
            history.append(dict(epoch=epoch,scenario_id=sid,regime=by_regime[sid],day_visits=visits[sid],
                env_steps=n,updates=agent.updates,training_net_kwh=float(ep['r']),alpha=agent.alpha,
                episode_seconds=time.perf_counter()-start,**agent.logger.means()))
            if epoch%a.eval_every==0 or epoch==epochs:
                write_csv(out/'episodes.csv',history); checkpoint(epoch)
                latest=[r for r in learning if r['epoch']==epoch and r['method']=='sac']
                print(f"epoch {epoch}/{epochs}: visits={dict(visits)}; " + ', '.join(f"{r['regime']}={r['net_kwh']:.6f} kWh" for r in latest),flush=True)
        if tuple(physical.completed)!=schedule or any(visits[sid]!=a.epochs_per_day for sid in train):
            raise RuntimeError('Final training quotas not met')
        # Save policy before evaluation; evaluation never calls learn() or touches replay.
        agent.model.save(str(out/'native_sac_diagnostic.zip'))
        final=[]; trajectories=[]; qrows=[]
        for part,days in (('train',train),('validation',validation)):
            for regime,sid in zip(REGIMES,days):
                tag=dict(partition=part,regime=regime,scenario_id=sid)
                for draw in range(a.extra_draws+1):
                    paired=[]
                    for method in METHODS:
                        result,rows,states=evaluate(ev,agent,sid,draw,method,trace=draw==0)
                        paired.append(result); trajectories.extend(dict(**tag,draw=draw,**r) for r in rows)
                        if draw==0 and method=='sac':
                            qrows.extend(dict(**tag,draw=draw,**r) for r in critic_grid(agent,states))
                    assert_pair(paired); final.extend(dict(**tag,**r) for r in paired)
        if agent.model.num_timesteps != transitions or agent.updates != expected_updates:
            raise RuntimeError('Evaluation altered training counters')
        summary=summarize(final)
        for name,rows in [('final_by_draw.csv',final),('summary_by_day.csv',summary),('trajectories_draw0.csv',trajectories),('critic_grid.csv',qrows)]:
            write_csv(out/name,rows)
        if not a.no_figures: figures(out,history,learning,summary,trajectories)
        meta.update(status='completed',actual_visits=dict(visits),final_updates=agent.updates,final_real_transitions=agent.model.num_timesteps)
        atomic_json(out/'diagnostic_metadata.json',meta)
        for r in summary:
            if r['method']=='sac':
                print(f"{r['partition']} {r['regime']} {r['scenario_id']}: SAC {r['net_kwh']:.6f} kWh, delta vs astro {r['delta_vs_astronomical_kwh']*1000:+.2f} Wh/day")
        print(out)
    finally:
        ev.close()
        if physical is not None: physical.close()


if __name__ == '__main__':
    main()
