"""Read-only diagnostics for signed physical motion and actual learning stages."""
from __future__ import annotations
import numpy as np


def signed_azimuth_path(wrapped, travel, initial):
    """Lift verified endpoint angles using signed executed travel, not shortest arcs.

    Return response-boundary angles on the real line. Preserve both signs of
    180-degree commands and count complete revolutions. Never change actions.
    """
    w = np.asarray(wrapped, dtype=float)
    d = np.asarray(travel, dtype=float)
    if (w.ndim != 1 or not w.size or w.shape != d.shape
            or not np.isfinite(w).all() or not np.isfinite(d).all()
            or not np.isfinite(initial) or not 0 <= initial < 360
            or (w < 0).any() or (w >= 360).any()
            or (np.abs(d) > 180 + 1e-8).any()):
        raise ValueError('Invalid signed azimuth trajectory')
    path = float(initial) + np.cumsum(d, dtype=float)
    residual = (path - w + 180.) % 360. - 180.
    if not np.allclose(residual, 0., rtol=0., atol=1e-5):
        raise ValueError('Signed azimuth travel disagrees with recorded endpoints')
    return path


def lift_midpoint_azimuth(wrapped_nodes, endpoints, initial):
    """Lift canonical midpoint pose grid; verify against signed endpoint path.

    Reference actuator completes travel by 150s, before the final 15s
    quadrature midpoint. Adjacent midpoint travel is <180 degrees.
    """
    w = np.asarray(wrapped_nodes, dtype=float)
    e = np.asarray(endpoints, dtype=float)
    if (w.ndim != 2 or not w.size or e.shape != (w.shape[0],)
            or not np.isfinite(w).all() or not np.isfinite(e).all()
            or not np.isfinite(initial) or not 0 <= initial < 360
            or (w < 0).any() or (w >= 360).any()):
        raise ValueError('Invalid midpoint azimuth grid')
    lifted = np.unwrap(np.r_[float(initial), w.ravel()], period=360.)[1:].reshape(w.shape)
    if not np.allclose(lifted[:, -1], e, rtol=0., atol=1e-5):
        raise ValueError('Midpoint winding disagrees with signed endpoint travel')
    return lifted



def bounded_azimuth_path(position, travel, initial):
    """Verify direct mechanical angles; no unwrapping or modulo correction."""
    from mbpo.geometry10 import AZIMUTH_MIN_DEG as lo, AZIMUTH_MAX_DEG as hi
    p, d = np.asarray(position,float), np.asarray(travel,float)
    if (p.ndim!=1 or not p.size or p.shape!=d.shape or not np.isfinite(p).all()
            or not np.isfinite(d).all() or not np.isfinite(initial)
            or not lo<=initial<=hi or (p<lo).any() or (p>hi).any()):
        raise ValueError('Invalid bounded azimuth trajectory')
    if not np.allclose(np.diff(np.r_[initial,p]),d,rtol=0.,atol=1e-7):
        raise ValueError('Signed travel disagrees with direct mechanical positions')
    return p.copy()


COUNTERS = ('model_fit_attempted', 'model_fit_completed', 'model_skill_pass')


def fit_events(attempted, completed, passed):
    """Mutually exclusive per-episode model decision events, not fit quality."""
    a, c, p = (np.asarray(x, dtype=float) for x in (attempted, completed, passed))
    if (a.ndim != 1 or not a.size or a.shape != c.shape or a.shape != p.shape
            or any(not np.isfinite(x).all() or not np.isin(x, (0, 1)).all() for x in (a,c,p))
            or (c > a).any() or (p > c).any()):
        raise ValueError('Invalid per-episode model fit accounting')
    return np.select([p == 1, c == 1, a == 1],
                     ['gate_passed', 'fit_rejected', 'fit_deferred'],
                     default='no_fit_request')


def render_fit_history(frames, seeds, figs, out):
    """Plot actual fit events, held-out day counts and fit-only diagnostics."""
    import pandas as pd
    from .common import plt, style, save_csv, write_json
    fields = (*COUNTERS, 'model_selection_scenarios', 'model_acceptance_scenarios',
              'model_acceptance_min_required_days', 'model_val_interval_mean_power_rmse_norm',
              'model_persistence_interval_mean_power_rmse_norm',
              'model_holdout_stochastic_reward_skill_vs_persistence',
              'model_holdout_stochastic_reward_skill_bootstrap_lcb')
    missing = {str(s): [k for k in fields if k not in frames['mbpo',s]] for s in seeds}
    if any(missing.values()):
        # Do not silently interpret older logs as zero fits.
        write_json(out/'model_fit_diagnostics_status.json', dict(status='unavailable_missing_columns', missing=missing))
        return
    records = []; summary = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for seed in seeds:
        f = frames['mbpo',seed]
        a, c, p = (f[k].to_numpy(dtype=float) for k in COUNTERS)
        status = fit_events(a,c,p)
        x = f.env_steps.to_numpy()
        for k, v in zip(('requested','fitted','gate passed'), (a,c,p)):
            axes[0,0].plot(x, np.cumsum(v), label=f'{seed}: {k}')
        for k, label, ls in [('model_selection_scenarios','selection','-'),
                             ('model_acceptance_scenarios','acceptance','--'),
                             ('model_acceptance_min_required_days','required',':')]:
            v = f[k].to_numpy(dtype=float); mask = (a == 1) & np.isfinite(v)
            axes[0,1].plot(x[mask], v[mask], ls=ls, label=f'{seed}: {label}')
        for ax, pairs in [(axes[1,0], [('model_val_interval_mean_power_rmse_norm','ensemble'),
                                      ('model_persistence_interval_mean_power_rmse_norm','persistence')]),
                          (axes[1,1], [('model_holdout_stochastic_reward_skill_vs_persistence','skill'),
                                      ('model_holdout_stochastic_reward_skill_bootstrap_lcb','lower bound')])]:
            for k,label in pairs:
                v = f[k].to_numpy(dtype=float); mask = (c == 1) & np.isfinite(v)
                ax.plot(x[mask], v[mask], 'o-', ms=2, label=f'{seed}: {label}')
        tab = f[['env_steps','updates',*fields,'synthetic_attempted','synthetic_accepted','synthetic_rejected','synthetic_samples_used','real_samples_used']].copy()
        tab.insert(0,'seed',seed); tab['fit_event'] = status
        # Repeated or unavailable fit metrics on non-fit episodes must not appear as new measurements.
        for k in fields[6:]: tab.loc[c == 0,k] = np.nan
        records.append(tab)
        summary.append(dict(seed=int(seed), fit_requests=int(a.sum()), completed_fits=int(c.sum()),
                            deferred_requests=int((a-c).sum()), rejected_fits=int((c-p).sum()),
                            gate_passed=int(p.sum()), synthetic_draws_used=int(f.synthetic_samples_used.sum())))
    for ax, title, ylabel in zip(axes.flat,
            ('Model fitting lifecycle','Independent-day coverage','Selection interval-power RMSE','Sampled-draw RMSE skill (legacy diagnostic)'),
            ('Cumulative events','Historical days','Normalized power RMSE','Skill relative to persistence')):
        ax.set(title=title,ylabel=ylabel); style(ax)
        if any(len(l.get_xdata()) for l in ax.lines): ax.legend(fontsize=7,ncol=2)
        else: ax.text(.5,.5,'Not measured at this budget',transform=ax.transAxes,ha='center',va='center')
    axes[1,1].axhline(0,color='black',lw=.8)
    for ax in axes[1]: ax.set_xlabel('Committed real training transitions')
    save_csv(out,'model_fit_history.csv',pd.concat(records,ignore_index=True))
    write_json(out/'model_fit_diagnostics_status.json',dict(status='available',seeds=summary))
    figs.save(fig,'T03_ensemble_fit_lifecycle','Did fitting occur, and why was synthetic experience unavailable?',
              'Requests, completed fits and gate passes are distinct events. Day counts only on requests; RMSE and skill only on completed fits. Selection and acceptance are different scopes; no missing metric is replaced by zero. Gate pass is not equivalent to synthetic use.', 'MBPO episodes.csv')

def render_probabilistic_gate(frames,seeds,figs,out):
    """New score history; keep legacy stochastic discrepancy diagnostics intact."""
    import pandas as pd
    from .common import plt, style, save_csv, write_json
    fields=('model_holdout_mean_reward_skill','model_holdout_mean_reward_skill_lcb',
            'model_holdout_crps_skill','model_holdout_crps_skill_lcb',
            'model_holdout_mean_reward_rmse_kwh','model_holdout_mean_persistence_rmse_kwh',
            'model_holdout_fair_crps_kwh','model_holdout_persistence_crps_kwh',
            'model_holdout_probabilistic_score_days')
    present=[all(k in frames['mbpo',s] for k in fields) for s in seeds]
    if not all(present):
        write_json(out/'probabilistic_gate_status.json',dict(status='unavailable_old_schema',note='No new scores invented for old runs'));return
    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True);tables=[]
    for seed in seeds:
        f=frames['mbpo',seed];t=f.loc[f.model_fit_completed==1,['env_steps','model_skill_pass',*fields]].copy();t.insert(0,'seed',seed);tables.append(t)
        for ax,keys in zip(axes,(fields[:2],fields[2:4])):
            for k,ls in zip(keys,('-', '--')):
                x=t.env_steps.to_numpy();y=t[k].to_numpy(dtype=float);mask=np.isfinite(y);ax.plot(x[mask],y[mask],ls=ls,label=f'{seed}: '+('LCB' if k.endswith('lcb') else 'skill'))
    if all(t.empty for t in tables):
        plt.close(fig)
        write_json(out/'probabilistic_gate_status.json',dict(status='unavailable_no_completed_fits',note='No ensemble fit completed; no forecast skill inferred.'))
        return
    for ax,label in zip(axes,('Forecast-mean RMSE skill','Fair CRPS skill')):
        ax.axhline(0,color='k',lw=.8);ax.set_ylabel(label);style(ax);ax.legend(fontsize=7,ncol=2)
    axes[-1].set_xlabel('Real simulator transitions');save_csv(out,'probabilistic_gate_history.csv',pd.concat(tables,ignore_index=True))
    write_json(out/'probabilistic_gate_status.json',dict(status='available',note='Raw forecasts, all acceptance rows, equal historical-day weighting; day bootstrap is a repeated-fit stability screen, not a simultaneous confidence guarantee.'))
    figs.save(fig,'T04_probabilistic_gate','Do the raw forecast mean and distribution outperform persistence?','Solid: skill, dashed: one-sided day-bootstrap lower bound. No filtering by accepted draws. Physical feasibility remains a separate gate.','probabilistic_gate_history.csv')
