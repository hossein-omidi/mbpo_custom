"""Matched intraday and calendar summaries for geographic evaluation."""
import numpy as np
import pandas as pd
from PV_experiments.representation.common import plt, style
from .frozen import require

FIELDS = ["interval_mean_power_w", "tilt_deg", "azimuth_deg", "net_kwh"]
KEYS = ["site", "seed", "method", "step"]


def check_trace(t):
    """Use interval averages, never instantaneous endpoint power, for energy."""
    require(
        len(t) == 195
        and np.allclose(t.interval_mean_power_w / 12000, t.gross_kwh, atol=1e-10, rtol=0)
        and np.allclose(t.gross_kwh - t.movement_kwh, t.net_kwh, atol=1e-10, rtol=0)
        and np.allclose(t.net_kwh.cumsum(), t.cumulative_net_kwh, atol=1e-10, rtol=0),
        "Interval power, cost or cumulative energy mismatch",
    )


def save_profiles(out, site, sums, count):
    frames = []
    for (seed, method), values in sums.items():
        frame = pd.DataFrame(values / count, columns=FIELDS)
        frames.append(frame.assign(site=site, seed=seed, method=method,
                                   step=np.arange(1, 196), days=count))
    pd.concat(frames).to_csv(out / "profiles.csv", index=False)


def combine(parts):
    # Weight monthly means by actual date count, including leap years.
    rows = pd.concat(parts, ignore_index=True)
    weighted = rows[FIELDS].mul(rows.days, axis=0)
    totals = rows.assign(**weighted).groupby(KEYS)[FIELDS + ["days"]].sum()
    totals[FIELDS] = totals[FIELDS].div(totals.days, axis=0)
    return totals.reset_index()


def checked_profiles(frame, paired, sites, seeds, days):
    idx = pd.MultiIndex.from_product(
        [sites, seeds, ["astronomical", "sac"], range(1, 196)], names=KEYS
    )
    f = frame.set_index(KEYS, verify_integrity=True)
    require(len(f) == len(idx) and f.index.isin(idx).all(), "Incomplete intraday grid")
    f = f.reindex(idx)
    require((f.days == len(days)).all() and np.isfinite(f[FIELDS]).all().all()
            and f.tilt_deg.between(-1e-8, 90.00000001).all()
            and f.azimuth_deg.between(44.99999999, 315.00000001).all()
            and (f.interval_mean_power_w >= 0).all(), "Invalid profile")
    for method in ("astronomical", "sac"):
        series = f.xs(method, level="method")
        total = series.net_kwh.groupby(level=["site", "seed"]).sum()
        target = paired.groupby(["site", "seed"])[method].mean().reindex(total.index)
        require(np.allclose(total, target, atol=1e-9, rtol=0), "Intraday total differs from daily")
        if method == "astronomical":
            g = series.groupby(level=["site", "step"])[FIELDS]
            require(((g.max() - g.min()).abs() <= 1e-10).all().all(), "Reference profile drift")
    return f


def curves(ax, x, values, label="SAC", color="#136b84"):
    # rows are complete policies. Never accumulate interval SDs.
    mean = values.mean(axis=0)
    ax.plot(x, mean, label=label, color=color, lw=1.6)
    if len(values) > 1:
        sd = values.std(axis=0, ddof=1)
        ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=.18)


def extra(figs, paired, sites, days, seeds, out, scope, profiles):
    dates = sorted(days)
    calendar = paired.sort_values(["site", "seed", "scenario_id"]).copy()
    calendar["cumulative_delta_kwh"] = calendar.groupby(["site", "seed"]).delta.cumsum()
    calendar[["site", "seed", "scenario_id", "delta", "cumulative_delta_kwh"]].to_csv(
        out / "calendar_gain.csv", index=False)
    fig, axes = plt.subplots(len(sites), 1, figsize=(10, 2.6 * len(sites) + 1), squeeze=False)
    for site, ax in zip(sites, axes[:, 0]):
        v = calendar[calendar.site == site].pivot(
            index="seed", columns="scenario_id", values="cumulative_delta_kwh"
        ).loc[seeds, dates].to_numpy()
        x = np.arange(1, len(dates) + 1)
        for seed, row in zip(seeds, v):
            ax.plot(x, row, lw=.9, alpha=.75, marker="." if len(x) == 1 else None,
                    label=f"Seed {seed}")
        curves(ax, x, v, "Mean", "#15212a")
        ax.axhline(0, color="gray", lw=.8)
        ax.set(title=site, ylabel="Net difference (kWh)")
        style(ax)
    axes[0, 0].legend(ncol=min(5, len(seeds)+1), fontsize=8)
    axes[-1, 0].set_xlabel("Evaluated date number in chronological order")
    fig.suptitle(scope + "\nCumulative SAC minus astronomical • " + spread(seeds))
    figs.save(fig, "G05_calendar", "When do deficits accumulate?",
              "Daily resets. Sum paired dates within each seed before computing spread.",
              "calendar_gain.csv")
    seasonal(figs, paired, sites, seeds, out, scope)
    if profiles is None:
        return  # legacy daily-only reports
    f = checked_profiles(profiles, paired, sites, seeds, days)
    f.to_csv(out / "profiles.csv")
    end = np.arange(1, 196) / 12
    fig, axes = plt.subplots(len(sites), 4, figsize=(16, 3 * len(sites) + 1), squeeze=False,
                             sharex=True, sharey="col")
    for site, row in zip(sites, axes):
        def matrix(method, field):
            return f.loc[site].xs(method, level="method")[field].unstack().loc[seeds].to_numpy()

        for ax, field, title in zip(row, FIELDS, [
            "Mean gross power (W)", "End tilt (°)", "End azimuth (°)", "Cumulative net gap (Wh)"
        ]):
            sac, ref = matrix("sac", field), matrix("astronomical", field)
            if field == "net_kwh":
                gap = 1000 * np.cumsum(sac - ref, axis=1)
                curves(ax, np.r_[0, end], np.column_stack([np.zeros(len(seeds)), gap]), "SAC − astro")
                ax.axhline(0, color="gray", lw=.8)
            else:
                x = end - 1/24 if field == FIELDS[0] else end
                curves(ax, x, sac)
                ax.plot(x, ref[0], "--", color="#bf571b", label="Astronomical")
            ax.set(title=title, xticks=[0, 4, 8, 12, 16])
            style(ax)
        row[0].set_ylabel(site)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(scope + "\nMean day over all evaluated dates • " + spread(seeds))
    fig.supxlabel("Hours since each site's UTC episode start (power at interval midpoint)")
    figs.save(fig, "G06_intraday", "Where in the episode does the paired gap arise?",
              "Equal date means per policy. End poses are descriptive, not simulated mean actions.",
              "profiles.csv")


def spread(seeds):
    return "shading = ±1 sample SD across policies" if len(seeds) > 1 else "one policy, SD unavailable"


def seasonal(figs, paired, sites, seeds, out, scope):
    methods = ["fixed", "horizontal", "astronomical", "sac"]
    means = paired.groupby(["site", "season", "seed"])[methods].mean()
    means.to_csv(out / "season_policy_kwh_day.csv")
    fig, panels = plt.subplots(len(sites), 1, squeeze=False, sharey=True,
                               figsize=(10, 2.8 * len(sites) + 1))
    for site, ax in zip(sites, panels[:, 0]):
        counts = paired[paired.site == site].groupby("season").scenario_id.nunique()
        labels = [s for s in ("DJF", "MAM", "JJA", "SON") if s in counts]
        for i, method in enumerate(methods):
            v = means.xs(site)[method].unstack().loc[labels, seeds].to_numpy()
            sd = v.std(axis=1, ddof=1) if method == "sac" and len(seeds) > 1 else None
            ax.bar(np.arange(len(labels)) + .2 * (i - 1.5), v.mean(axis=1), .19,
                   label=method, yerr=sd, capsize=3)
        ax.set(xticks=range(len(labels)), xticklabels=[f"{s} (n={counts[s]})" for s in labels],
               title=site, ylabel="Net kWh/day")
        style(ax)
    panels[0, 0].legend(ncol=4, fontsize=8, loc="lower center", bbox_to_anchor=(.5, 1.14))
    fig.suptitle(scope + "\nSeasonal daily means • " +
                 ("SAC bars show ±1 seed SD" if len(seeds) > 1 else "one policy, SD unavailable"))
    figs.save(fig, "G07_seasons", "How much net energy does each controller deliver?",
              "Equal dates within calendar season and policy. n counts dates, not seeds.",
              "season_policy_kwh_day.csv")


ZONES = {"phoenix_az": "America/Phoenix", "seattle_wa": "America/Los_Angeles",
         "miami_fl": "America/New_York", "denver_co": "America/Denver",
         "New York": "America/New_York"}


def site_calendar(site, start, days):
    """Convert only for display. Season follows the local day of the episode."""
    utc = pd.to_datetime([f"{d} {start}" for d in days], utc=True)
    stop = utc + pd.Timedelta(minutes=195 * 5)
    local = utc.tz_convert(ZONES[site])
    require(list(local.strftime("%Y-%m-%d")) == list(days), "Site calendar date mismatch")
    return pd.DataFrame(dict(site=site, scenario_id=days, zone=ZONES[site],
                             start_utc=utc, end_utc=stop,
                             start_local=local.astype(str),
                             end_local=stop.tz_convert(ZONES[site]).astype(str)))
