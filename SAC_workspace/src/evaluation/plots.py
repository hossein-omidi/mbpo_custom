# PVWATT_DEV_REPAIR_V3
"""Publication-ready figures; no imports from TensorFlow/MBPO training."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from SAC_workspace.src.evaluation.evaluation import METHODS
from SAC_workspace.src.evaluation.time_axis import unwrapped_utc_hours

LABELS = {'sac':'Standalone SAC', 'dual_axis_slew_limited':'Dual-axis (slew-limited)',
          'fixed_no_motion':'Fixed (no motion)', 'dual_axis_instant_ideal':'Dual-axis (instantaneous)', 'horizontal':'Horizontal target'}



def _daily_mean(paths, field):
    from collections import defaultdict
    grouped = defaultdict(list)
    for record in paths:
        v=record.get(field)
        if v is not None:
            grouped[str(record['scenario_id'])].append(float(v))
    if not grouped:
        return float('nan'), float('nan')
    day_means = np.asarray([np.mean(day_values) for day_values in grouped.values()], dtype=float)
    return (float(day_means.mean()),
            float(day_means.std(ddof=1)) if day_means.size > 1 else float('nan'))


def plot_results(paths, outdir, training_csv=None, *, methods=METHODS, power_label='Boundary power (W)', sample_label='seed'):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    method_paths = {m: [p for p in paths if p['method']==m] for m in methods}
    available = tuple(m for m in methods if method_paths[m])
    if not available:
        raise ValueError('No supported SAC evaluation methods were provided')
    fig, ax = plt.subplots(figsize=(9.2, 5))
    labels = [f"{LABELS[m]}\n(n={len({p['scenario_id'] for p in method_paths[m]})})" for m in available]
    gross_stats = [_daily_mean(method_paths[m], 'gross_energy_kwh') for m in available]
    values = [v[0] for v in gross_stats]
    errors = np.asarray([v[1] for v in gross_stats], dtype=float)
    ax.bar(labels, values, yerr=errors, capsize=3)
    ax.set_ylabel('Mean gross PV DC energy (kWh / episode)')
    gross_title = 'Matched NSRDB scenarios — gross PV DC energy before actuator movement cost'
    if 'dual_axis_instant_ideal' in available:
        gross_title += ' (instantaneous ideal is actuator-unconstrained)'
    ax.set_title(gross_title + '\nWhiskers: ±1 sample SD across selected day means; omitted when n=1')
    ax.tick_params(axis='x', labelrotation=15)
    ax.grid(axis='y', alpha=.22)
    fig.tight_layout()
    fig.savefig(outdir/'gross_energy_comparison.png', dpi=220)
    plt.close(fig)

    feasible_methods = tuple(m for m in available if m != 'dual_axis_instant_ideal')
    net_stats = [_daily_mean(method_paths[m], 'net_energy_kwh') for m in feasible_methods]
    vals = [v[0] for v in net_stats]
    errors = np.asarray([v[1] for v in net_stats], dtype=float)
    net_labels = [f"{LABELS[m]}\n(n={len({p['scenario_id'] for p in method_paths[m]})})"
                  for m in feasible_methods]
    fig, ax = plt.subplots(figsize=(9.2, 5))
    ax.bar(net_labels, vals, yerr=errors, capsize=3)
    ax.set_ylabel('Mean net energy (kWh / episode)')
    ax.set_title('Feasible controllers — mean ±1 sample SD across selected day means (not a CI; no SD for n=1)')
    ax.tick_params(axis='x', labelrotation=15)
    ax.grid(axis='y', alpha=.22)
    fig.tight_layout()
    fig.savefig(outdir/'net_energy_comparison.png', dpi=220)
    plt.close(fig)


    # Preserve paired scenario variability, rather than showing only mean bars.
    fig, ax = plt.subplots(figsize=(10, 5))
    fixed = {(p['scenario_id'], p['seed']):p for p in method_paths['sac']} if 'sac' in available else {}
    references = tuple(m for m in ('dual_axis_slew_limited', 'fixed_no_motion','horizontal') if m in available and fixed)
    for j, method in enumerate(references):
        paired = [(p, fixed[(p['scenario_id'],p['seed'])]) for p in method_paths[method]]
        deltas = np.array([learned['net_energy_kwh']-ref['net_energy_kwh'] for ref, learned in paired])
        values_by_day = {}
        for (ref,learned) in paired:
            values_by_day.setdefault(str(ref['scenario_id']), []).append(
                float(learned['net_energy_kwh'])-float(ref['net_energy_kwh']))
        deltas = np.asarray([np.mean(v) for v in values_by_day.values()],dtype=float)
        x = np.full(len(deltas), j, dtype=float)
        ax.scatter(x, deltas, alpha=.55, s=26, label=LABELS[method])
        ax.plot([j-.15,j+.15],[float(np.mean(deltas))]*2,linewidth=3)
    ax.axhline(0.,linestyle='--',linewidth=1)
    day_count = len({p['scenario_id'] for p in method_paths['sac']}) if 'sac' in available else 0
    ax.set_xticks(range(len(references)))
    ax.set_xticklabels([f"SAC minus {LABELS[m]}\n(n={day_count})" for m in references])
    ax.set_ylabel('Paired net-energy difference (kWh / episode)')
    ax.set_title('Same NSRDB scenarios — each dot is one day mean over matched repetitions')
    ax.grid(axis='y',alpha=.25)
    fig.tight_layout()
    fig.savefig(outdir/'paired_net_energy_differences.png',dpi=220)
    plt.close(fig)

    first_scenario = paths[0]['scenario_id']
    first_seed = paths[0]['seed']
    same = [p for p in paths if p['scenario_id']==first_scenario and p['seed']==first_seed]
    # Draw the actual recorded post-step UTC clock, unwrapped across midnight.
    time = unwrapped_utc_hours(same[0]['infos'])
    fig, axes = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
    for p in same:
        name = LABELS[p['method']]
        axes[0].plot(time, p['power'], label=name)
        axes[1].plot(time, np.cumsum(p['energy']), label=name)
        axes[2].plot(time, p['tilt'], label=name)
        axes[3].plot(time, p['azimuth'], label=name)
    for ax, ylab in zip(axes, (power_label,'Cumulative gross energy (kWh)','Panel tilt (degrees)','Panel azimuth (degrees)')):
        ax.set_ylabel(ylab)
        ax.grid(alpha=.23)
    axes[0].legend(loc='best', fontsize=8)
    axes[-1].set_xlabel('Unwrapped UTC hour (24+ means next UTC date)')
    fig.suptitle(f'Paired trajectory — {first_scenario}, {sample_label}={first_seed}')
    fig.tight_layout()
    fig.savefig(outdir/'matched_trajectory.png', dpi=220)
    plt.close(fig)

    # Seasonal mean net energy from paired scenarios; skip missing ideal net cost.
    season_groups = {}
    for method in methods:
        for p in method_paths[method]:
            if p['net_energy_kwh'] is None: continue
            season = p['infos'][0].get('season') or 'unknown'
            season_groups.setdefault(season, {}).setdefault(method, {}).setdefault(
                str(p['scenario_id']), []).append(float(p['net_energy_kwh']))
    seasons = [season for season in ('winter','spring','summer','fall','unknown') if season in season_groups]
    if seasons:
        fig, ax = plt.subplots(figsize=(9.8,5))
        x = np.arange(len(seasons)); width = .18
        for i, method in enumerate(feasible_methods):
            means, sds = [], []
            for season in seasons:
                day_values = np.asarray(
                    [np.mean(v) for v in season_groups.get(season,{}).get(method,{}).values()],
                    dtype=float)
                means.append(float(day_values.mean()) if day_values.size else float('nan'))
                sds.append(float(day_values.std(ddof=1)) if day_values.size > 1 else float('nan'))
            offset = (i-(len(feasible_methods)-1)/2)*width
            ax.bar(x+offset, means, width, yerr=np.asarray(sds), capsize=2, label=LABELS[method])
        ax.set_xticks(x)
        ax.set_xticklabels([
            f"{season}\n(n={len(season_groups.get(season,{}).get('sac',{}))})"
            for season in seasons])
        ax.set_ylabel('Mean net energy (kWh / episode)')
        ax.set_title('Seasonal mean ±1 sample SD across selected day means (not a CI; no SD for n=1)')
        ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=.22)
        fig.tight_layout()
        fig.savefig(outdir/'seasonal_net_energy.png',dpi=220)
        plt.close(fig)

    if training_csv:
        with Path(training_csv).open(newline='', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        if rows:
            steps = np.array([int(r['env_steps']) for r in rows])
            net = np.array([float(r['return_kwh']) for r in rows])
            fig, ax = plt.subplots(figsize=(9.2,4.8))
            ax.plot(steps, net, alpha=.25, label='Episode net energy')
            window = min(30, len(net))
            if window > 1:
                x = np.convolve(net, np.ones(window)/window, mode='valid')
                ax.plot(steps[window-1:], x, label=f'{window}-episode moving average')
            ax.set_xlabel('Real simulator transitions')
            ax.set_ylabel('Training net reward (kWh / episode)')
            ax.set_title('Standalone SAC training progression')
            ax.legend()
            ax.grid(alpha=.23)
            fig.tight_layout()
            fig.savefig(outdir/'training_learning_curve.png', dpi=220)
            plt.close(fig)
            # Diagnostics after warm-up; the pretraining section has NaN losses.
            panels = [('critic_loss','Twin critic loss'),('actor_loss','Actor loss'),
                      ('alpha','Entropy temperature'),('updates','Optimizer iterations')]
            fig, axes = plt.subplots(2,2,figsize=(11,7))
            for ax,(key,title) in zip(axes.flat,panels):
                values=np.array([float(r[key]) for r in rows], dtype=float)
                mask=np.isfinite(values)
                ax.plot(steps[mask],values[mask])
                ax.set_title(title)
                ax.set_xlabel('Real simulator transitions')
                ax.grid(alpha=.22)
            fig.tight_layout()
            fig.savefig(outdir/'training_diagnostics.png',dpi=220)
            plt.close(fig)

    if {'sac', 'dual_axis_slew_limited', 'fixed_no_motion'}.issubset(available):
        plot_scientific_scenario_panels(paths, outdir, sample_label=sample_label)


def plot_scientific_scenario_panels(paths, outdir, *, sample_label='seed'):
    """Scenario-matched plots using recorded pvlib/NSRDB trajectories only.

    Weather draws (or policy seeds) are averaged within each historical day
    before day-level summaries. Error bars are descriptive sample SDs across
    selected day means, never confidence intervals for the NSRDB population.
    """
    outdir = Path(outdir)
    grouped = {}
    for p in paths:
        grouped.setdefault((p['scenario_id'], p['seed']), {})[p['method']] = p
    available = {p['method'] for p in paths}
    methods = tuple(m for m in ('dual_axis_slew_limited', 'fixed_no_motion', 'horizontal')
                    if m in available)
    if 'sac' not in available or not methods:
        raise ValueError('Scientific paired panels require SAC and at least one feasible reference')
    colors = tuple(f'C{i+1}' for i in range(len(methods)))

    # Each point is one paired scenario × sample-label episode (weather draw
    # for standalone SAC; policy seed for the older multi-seed evaluator).
    fig, axes = plt.subplots(1, len(methods), figsize=(6.0*len(methods), 5.0), squeeze=False)
    for ax, method, color in zip(axes.flat, methods, colors):
        reference = np.asarray([g[method]['net_energy_kwh'] for g in grouped.values()], dtype=float)
        learned = np.asarray([g['sac']['net_energy_kwh'] for g in grouped.values()], dtype=float)
        low = min(float(np.min(reference)), float(np.min(learned)), 0.)
        high = max(float(np.max(reference)), float(np.max(learned)))
        pad = max((high-low)*.035, .005)
        ax.scatter(reference, learned, s=14,
                   alpha=min(.6, max(.04, 65./len(reference))), color=color)
        ax.plot([low-pad, high+pad], [low-pad, high+pad],
                linestyle='--', color='gray', label='Equal net energy')
        fraction = float(np.mean(learned > reference))
        delta = float(np.mean(learned-reference))
        ax.set(
            title=(f'SAC vs {LABELS[method]}\nMean Δ {delta:+.4f} kWh; '
                   f'better in {fraction:.1%} of paired day–{sample_label} episodes '
                   f'(n={len(reference)})'),
            xlabel=f'{LABELS[method]} net energy (kWh / episode)',
            ylabel='SAC net energy (kWh / episode)',
            xlim=(low-pad, high+pad), ylim=(low-pad, high+pad))
        ax.set_aspect('equal', adjustable='box')
        ax.grid(alpha=.20)
    fig.tight_layout()
    fig.savefig(outdir/'paired_scenario_net_energy_scatter.png', dpi=220)
    plt.close(fig)

    def draw_stratified_gain(kind, outfile):
        labels = ('winter', 'spring', 'summer', 'fall') if kind == 'season' else tuple(range(1, 13))
        month_names = ('Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                       'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec')
        counts = {}
        for label in labels:
            scenario_ids = set()
            for (sid, _sample), g in grouped.items():
                info = g['sac']['infos'][0]
                value = info['season'] if kind == 'season' else int(info['date'][5:7])
                if value == label:
                    scenario_ids.add(str(sid))
            counts[label] = len(scenario_ids)

        fig, ax = plt.subplots(figsize=(11, 5.2))
        offsets = np.linspace(-.15, .15, len(methods)) if len(methods) > 1 else [0.]
        for offset, method, color in zip(offsets, methods, colors):
            xx, yy, sd = [], [], []
            for i, label in enumerate(labels):
                day_groups = {}
                for (sid, _sample), g in grouped.items():
                    info = g['sac']['infos'][0]
                    value = info['season'] if kind == 'season' else int(info['date'][5:7])
                    if value == label:
                        day_groups.setdefault(str(sid), []).append(
                            float(g['sac']['net_energy_kwh']) -
                            float(g[method]['net_energy_kwh']))
                if not day_groups:
                    continue
                day_means = np.asarray(
                    [np.mean(v) for _, v in sorted(day_groups.items())], dtype=float)
                xx.append(i+offset)
                yy.append(float(day_means.mean()))
                sd.append(float(day_means.std(ddof=1)) if len(day_means) > 1 else float('nan'))
            if xx:
                ax.errorbar(xx, yy, yerr=np.asarray(sd), fmt='o-', capsize=3,
                            label=f'SAC − {LABELS[method]} (±1 day SD)', color=color)
        ax.axhline(0., color='gray', linestyle='--')
        ax.set_xticks(np.arange(len(labels)))
        tick_labels = labels if kind == 'season' else month_names
        ax.set_xticklabels([f'{label}\n(n={counts[key]})'
                            for label, key in zip(tick_labels, labels)])
        ax.set_ylabel('Paired net-energy difference (kWh / 195-step episode)')
        ax.set_title(
            f'SAC energy gain by {kind}: mean ±1 sample SD across selected day means\n'
            f'{sample_label.capitalize()}s averaged within day; SD is descriptive, not a CI (omitted for n=1)')
        ax.legend(fontsize=9)
        ax.grid(axis='y', alpha=.25)
        fig.tight_layout()
        fig.savefig(outdir/outfile, dpi=220)
        plt.close(fig)

    draw_stratified_gain('season', 'seasonal_paired_net_gain.png')
    draw_stratified_gain('month', 'monthly_paired_net_gain.png')

    # Select the median chronological date in each season, then use sample 0.
    # This is an outcome-blind illustration, not a weather-population mean.
    season_days = {}
    for (sid, _sample), g in grouped.items():
        season = g['sac']['infos'][0]['season']
        season_days.setdefault(season, set()).add(str(sid))
    representative = {}
    for season, scenario_ids in season_days.items():
        sid = sorted(scenario_ids)[(len(scenario_ids)-1)//2]
        sample_ids = sorted(sample for day, sample in grouped if str(day) == sid)
        sample_id = 0 if 0 in sample_ids else sample_ids[0]
        representative[season] = (sid, sample_id, grouped[(sid, sample_id)])
    scenario_dir = outdir/'representative_days'
    scenario_dir.mkdir(parents=True, exist_ok=True)
    representative_methods = ('sac',) + methods
    for season, (sid, sample_id, group) in sorted(representative.items()):
        fig, axes = plt.subplots(4, 1, sharex=True, figsize=(11, 10))
        for method in representative_methods:
            p = group[method]
            time = unwrapped_utc_hours(p['infos'])
            axes[0].plot(time, p['power'], label=LABELS[method])
            axes[1].plot(time, np.cumsum(p['energy']), label=LABELS[method])
            axes[2].plot(time, p['tilt'], label=LABELS[method])
            axes[3].plot(time, p['azimuth'], label=LABELS[method])
        for ax, label in zip(axes, ('Interval-mean power (W)', 'Cumulative gross energy (kWh)',
                                    'Tilt (degrees)', 'Azimuth (degrees)')):
            ax.set_ylabel(label)
            ax.grid(alpha=.2)
        axes[0].legend(fontsize=8)
        axes[-1].set_xlabel('Unwrapped UTC hour (24+ means next UTC date)')
        fig.suptitle(
            f'{season.title()} — median-date example {sid} / {sample_label} {sample_id}; '
            'illustrative, not a weather-population mean')
        fig.tight_layout()
        fig.savefig(scenario_dir/f'{season}_{sid}.png', dpi=220)
        plt.close(fig)
