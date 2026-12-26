# Cross-training-seed statistics for standalone SAC.
# Seed SD is computed over independently trained policies, not weather draws.
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .common import Figures, save_csv, style, write_json

METHODS = ("sac", "astronomical", "fixed", "horizontal")
BASELINES = ("astronomical", "fixed", "horizontal")
LABELS = {"sac": "SAC", "astronomical": "Astronomical",
          "fixed": "Fixed", "horizontal": "Horizontal"}


def _sample_sd(values):
    values = np.asarray(values, dtype=float)
    return float(values.std(ddof=1)) if values.size > 1 else None


def _validate_pairing(frames, seeds, draws):
    """Check all methods before reducing to a single weather profile per pair."""
    if len(frames) != len(seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Expected one daily table per distinct training seed")
    if draws != list(range(len(draws))):
        raise ValueError("Expected consecutive draws starting at zero")
    shared = ["weather_sha256", "initial_tilt_deg", "initial_azimuth_deg"]
    reference = None
    for seed, frame in zip(seeds, frames):
        groups = frame.groupby(["scenario_id", "draw"])[shared]
        if (frame[shared].isna().any().any()
                or not np.isfinite(frame[shared[1:]].to_numpy(float)).all()
                or frame.weather_sha256.astype(str).str.strip().eq("").any()
                or not groups.nunique().eq(1).all().all()):
            raise ValueError(f"Unmatched weather or initial pose within seed {seed}")
        pairs = groups.first()
        if reference is None:
            reference = pairs
        elif not reference.equals(pairs):
            raise ValueError(f"Seed {seed}: weather or initial pose differs across seeds")
        if not np.allclose(frame.gross_kwh - frame.movement_kwh, frame.net_kwh,
                           rtol=0, atol=1e-9):
            raise ValueError("Daily energy identity failed")


def _matrices(frame, days, draws, field):
    idx = frame.set_index(["scenario_id", "draw", "method"], verify_integrity=True)
    expected = pd.MultiIndex.from_product(
        [days, draws, METHODS], names=["scenario_id", "draw", "method"])
    if len(idx) != len(expected) or not idx.index.isin(expected).all():
        raise ValueError("Incomplete standalone day/draw/method grid")
    idx = idx.reindex(expected)
    result = {}
    for method in METHODS:
        block = idx.xs(method, level="method")
        a = block[field].unstack("draw").reindex(index=days, columns=draws).to_numpy(float)
        if a.shape != (len(days), len(draws)) or not np.isfinite(a).all():
            raise ValueError(f"Invalid {method}/{field} matrix")
        result[method] = a
    return result


def _compare_trace(reference, candidate, method, seed):
    a = reference[reference.method == method].sort_values(
        ["scenario_id", "step"]).reset_index(drop=True)
    b = candidate[candidate.method == method].sort_values(
        ["scenario_id", "step"]).reset_index(drop=True)
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        raise ValueError(f"Seed {seed}: {method} trace coverage differs")
    for col in a.columns:
        if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
            if not np.allclose(a[col].to_numpy(float), b[col].to_numpy(float),
                               rtol=1e-9, atol=1e-10, equal_nan=True):
                raise ValueError(f"Seed {seed}: deterministic {method} trace differs in {col}")
        elif not a[col].astype(str).equals(b[col].astype(str)):
            raise ValueError(f"Seed {seed}: deterministic {method} trace differs in {col}")


def render_multiseed_evaluation(daily_frames, trace_frames, seeds, stage, out):
    if len(daily_frames) != len(seeds) or len(trace_frames) != len(seeds) or len(seeds) < 2:
        raise ValueError("Multi-seed inputs do not match selected seeds")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    days = sorted(daily_frames[0].scenario_id.astype(str).unique())
    draws = sorted(int(x) for x in daily_frames[0].draw.unique())
    if len(days) < 2 or not draws or len(set(seeds)) != len(seeds):
        raise ValueError("Need distinct seeds, at least two days and a sealed rollout grid")

    per_seed, paired_rows = [], []
    _validate_pairing(daily_frames, seeds, draws)
    reference_baselines = {}
    reference_trace = trace_frames[0]
    for seed, daily, trace in zip(seeds, daily_frames, trace_frames):
        if sorted(daily.scenario_id.astype(str).unique()) != days:
            raise ValueError(f"Seed {seed}: historical-day grid differs")
        if sorted(int(x) for x in daily.draw.unique()) != draws:
            raise ValueError(f"Seed {seed}: draw grid differs")
        net = _matrices(daily, days, draws, "net_kwh")
        gross = _matrices(daily, days, draws, "gross_kwh")
        movement = _matrices(daily, days, draws, "movement_kwh")

        for method in BASELINES:
            base = (daily[daily.method == method].set_index(["scenario_id", "draw"])
                    .sort_index()[["weather_sha256", "gross_kwh", "movement_kwh", "net_kwh",
                                   "initial_tilt_deg", "initial_azimuth_deg"]])
            if method not in reference_baselines:
                reference_baselines[method] = base
            else:
                ref = reference_baselines[method]
                if not ref.index.equals(base.index) or not ref.weather_sha256.equals(base.weather_sha256):
                    raise ValueError(f"Seed {seed}: {method} baseline grid/weather differs")
                for field in ("gross_kwh", "movement_kwh", "net_kwh",
                              "initial_tilt_deg", "initial_azimuth_deg"):
                    if not np.allclose(ref[field].to_numpy(float), base[field].to_numpy(float),
                                       rtol=0.0, atol=1e-10):
                        raise ValueError(f"Seed {seed}: deterministic {method} baseline differs in {field}")
            _compare_trace(reference_trace, trace, method, seed)

        for method in METHODS:
            a = net[method]
            day_means = a.mean(axis=1)
            per_seed.append(dict(seed=int(seed), method=method,
                mean_gross_kwh=float(gross[method].mean()),
                mean_movement_kwh=float(movement[method].mean()),
                mean_net_kwh=float(a.mean()),
                between_day_sd_kwh=float(day_means.std(ddof=1)) if len(days) > 1 else None,
                within_day_rms_weather_sd_kwh=float(np.sqrt(a.var(axis=1, ddof=1).mean())) if len(draws)>1 else None,
                n_historical_days=len(days), draws_per_day=len(draws)))
        for baseline in BASELINES:
            delta = net["sac"] - net[baseline]
            day_means = delta.mean(axis=1)
            per_seed.append(dict(seed=int(seed), method=f"sac_minus_{baseline}",
                mean_gross_kwh=None, mean_movement_kwh=None, mean_net_kwh=float(delta.mean()),
                between_day_sd_kwh=float(day_means.std(ddof=1)) if len(days) > 1 else None,
                within_day_rms_weather_sd_kwh=float(np.sqrt(delta.var(axis=1, ddof=1).mean())) if len(draws)>1 else None,
                n_historical_days=len(days), draws_per_day=len(draws)))
            for di, sid in enumerate(days):
                for ri, draw in enumerate(draws):
                    paired_rows.append(dict(seed=int(seed), scenario_id=sid, draw=int(draw),
                        baseline=baseline, sac_net_kwh=float(net["sac"][di, ri]),
                        baseline_net_kwh=float(net[baseline][di, ri]),
                        paired_difference_kwh=float(delta[di, ri])))

    seed_table = pd.DataFrame(per_seed)
    save_csv(out, "multi_seed_by_seed.csv", seed_table)
    save_csv(out, "paired_day_draw_differences.csv", pd.DataFrame(paired_rows))
    summary_rows = []
    for method, block in seed_table.groupby("method", sort=False):
        for metric in ("mean_gross_kwh", "mean_movement_kwh", "mean_net_kwh",
                       "between_day_sd_kwh", "within_day_rms_weather_sd_kwh"):
            values = pd.to_numeric(block[metric], errors="raise").to_numpy(float)
            if np.isnan(values).all():
                continue  # explicitly unavailable metric
            if not np.isfinite(values).all():
                raise ValueError(f"Incomplete or nonfinite {method}/{metric} statistics")
            if values.size:
                summary_rows.append(dict(stage=stage, method=method, metric=metric,
                    mean_across_training_seeds=float(values.mean()),
                    sample_sd_across_training_seeds=None if method in BASELINES else _sample_sd(values),
                    n_training_seeds=0 if method in BASELINES else int(values.size), n_historical_days=len(days),
                    draws_per_day=len(draws)))
    save_csv(out, "multi_seed_summary.csv", pd.DataFrame(summary_rows))

    figs = Figures(out)
    order = list(METHODS)
    means, sds = [], []
    for method in order:
        values = seed_table.loc[seed_table.method == method, "mean_net_kwh"].to_numpy(float)
        means.append(float(values.mean()))
        sds.append(np.nan if method in BASELINES else _sample_sd(values))
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(x, means, width=.62, alpha=.8)
    if len(seeds) > 1:
        ax.errorbar(x, means, yerr=np.asarray(sds, float), fmt="none",
                    color="black", capsize=4)
    ax.set(xticks=x, xticklabels=[LABELS[m] for m in order],
           ylabel="Mean net energy (kWh / historical day)")
    style(ax)
    figs.save(fig, "MS01_net_energy_across_training_seeds",
        "How does final net energy vary across independently trained SAC policies?",
        "Mean of seed-level equal-day/equal-draw means; error bars are sample SD across training seeds, not confidence intervals.",
        "multi_seed_by_seed.csv")

    gain_methods = [f"sac_minus_{m}" for m in BASELINES]
    gain_means, gain_sds = [], []
    for method in gain_methods:
        values = seed_table.loc[seed_table.method == method, "mean_net_kwh"].to_numpy(float)
        gain_means.append(float(values.mean()))
        gain_sds.append(np.nan if method in BASELINES else _sample_sd(values))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(len(gain_methods))
    ax.axhline(0., color="black", linewidth=.8)
    ax.bar(x, gain_means, width=.62, alpha=.8)
    if len(seeds) > 1:
        ax.errorbar(x, gain_means, yerr=np.asarray(gain_sds, float), fmt="none",
                    color="black", capsize=4)
    ax.set(xticks=x, xticklabels=[f"SAC − {LABELS[m]}" for m in BASELINES],
           ylabel="Paired net-energy difference (kWh / day)")
    style(ax)
    figs.save(fig, "MS02_paired_gains_across_training_seeds",
        "Does SAC improve net energy against each paired baseline across seeds?",
        "Matched day/draw differences are formed before averaging within each seed; error bars are sample SD across seed-level means.",
        "paired_day_draw_differences.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, metric, title, ylabel in (
        (axes[0], "within_day_rms_weather_sd_kwh", "Within-day weather uncertainty",
         "RMS sample SD across weather draws (kWh/day)"),
        (axes[1], "between_day_sd_kwh", "Between-day variability",
         "Sample SD across historical-day means (kWh/day)")):
        if len(draws)==1 and metric=="within_day_rms_weather_sd_kwh":
            ax.text(.5,.5,"Not applicable: historical weather",ha="center",va="center",transform=ax.transAxes)
            ax.set_axis_off()
            continue
        values, errors = [], []
        for method in order:
            block = seed_table[seed_table.method == method][metric].dropna().to_numpy(float)
            values.append(float(block.mean()))
            errors.append(np.nan if method in BASELINES else _sample_sd(block))
        x = np.arange(len(order))
        ax.bar(x, values, width=.62, alpha=.8)
        if len(seeds) > 1:
            ax.errorbar(x, values, yerr=np.asarray(errors, float), fmt="none",
                        color="black", capsize=4)
        ax.set(xticks=x, xticklabels=[LABELS[m] for m in order],
               title=title, ylabel=ylabel)
        style(ax)
    figs.save(fig, "MS03_weather_uncertainty_vs_day_variability",
        "Are weather-realization uncertainty and historical-day variability kept separate?",
        ("Historical weather has one rollout per day. Within-day weather SD is unavailable. "
         if len(draws) == 1 else "Within-day RMS sample SD uses weather draws within each seed and day. ")
        + "Between-day sample SD uses day means. SAC error bars show sample SD across training seeds.",
        "multi_seed_by_seed.csv")
    figs.finish()
    write_json(out / "multi_seed_report_notes.json", dict(
        stage=stage, seeds=[int(x) for x in seeds], days=days, draws_per_day=len(draws),
        baseline_consistency_verified=True, weather_fingerprint_consistency_verified=True,
        paired_differences_preserved=True,
        note="Seed SD is descriptive, not a confidence interval. Within-day weather SD is not applicable for historical weather; otherwise it is separate from between-day SD. Baselines have no training-seed SD. No annual extrapolation."))
    return dict(n_seeds=len(seeds), n_days=len(days), draws_per_day=len(draws))
