"""Descriptive statistics over a fixed set of sites, dates and frozen policies."""

import numpy as np
import pandas as pd
from PV_experiments.representation.common import Figures, plt, style
from .frozen import require
from .profiles import extra
from .rollout import ENERGY, METHODS

KEY = ["site", "scenario_id", "seed"]
WEATHER = [
    "ghi_kwh_m2",
    "dhi_kwh_m2",
    "dni_kwh_m2",
    "temperature_c",
    "albedo_mean",
    "daylight_hours",
]
TIE = 1e-6  # kWh, one milliwatt-hour


def pairs(data, sites, days, seeds):
    keys = KEY + ["method"]
    expected = pd.MultiIndex.from_product([sites, days, seeds, METHODS], names=keys)
    require(len(expected) and expected.is_unique, "Empty or duplicate protocol labels")
    grid = data.set_index(keys, verify_integrity=True)
    require(
        len(grid) == len(expected) and grid.index.isin(expected).all(),
        "Missing or extra site-day-seed pair",
    )
    grid = grid.reindex(expected)
    metrics = ENERGY + ["tilt_travel_deg", "azimuth_travel_deg"]
    require(
        np.isfinite(grid[metrics + WEATHER]).all().all()
        and (grid.draw == 0).all()
        and (grid.initial_tilt_deg == 30).all()
        and (grid.initial_azimuth_deg == 180).all()
        and grid.weather_sha256.str.fullmatch("[a-f0-9]{64}").fillna(False).all()
        and (grid[metrics[:2] + metrics[3:]] >= 0).all().all()
        and np.allclose(grid.gross_kwh - grid.movement_kwh, grid.net_kwh, atol=1e-10, rtol=0),
        "Invalid energy, weather, pose or draw",
    )
    by_day = grid.groupby(level=KEY[:2])
    require((by_day[WEATHER + ["weather_sha256"]].nunique() == 1).all().all(), "Weather mismatch")
    for m in METHODS[:-1]:
        b = grid.xs(m, level="method").groupby(level=KEY[:2])[metrics]
        require(((b.max() - b.min()).abs() <= 1e-10).all().all(), "Baseline differs across seeds")
    sac = grid.xs("sac", level="method")
    astro = grid.xs("astronomical", level="method")
    p = sac[WEATHER].copy()
    for m in METHODS:
        p[m] = grid.xs(m, level="method").net_kwh
    p["gross_gain"] = sac.gross_kwh - astro.gross_kwh
    p["motor_saving"] = astro.movement_kwh - sac.movement_kwh
    p["delta"] = p.sac - p.astronomical
    require(
        np.allclose(p.delta, p.gross_gain + p.motor_saving, atol=2e-10, rtol=0),
        "Decomposition failed",
    )
    p["diffuse_fraction"] = p.dhi_kwh_m2 / p.ghi_kwh_m2.where(p.ghi_kwh_m2 > 0)
    p["regime"] = np.select(
        [p.diffuse_fraction.isna(), p.diffuse_fraction <= 0.2, p.diffuse_fraction >= 0.8],
        ["undefined", "low", "high"],
        default="mixed",
    )
    p = p.reset_index()
    p["month"] = p.scenario_id.str[5:7].astype(int)
    p["season"] = np.array(["DJF", "MAM", "JJA", "SON"])[(p.month % 12) // 3]
    return p


def summarize(p, dimensions):
    results = []
    for key, g in p.groupby(dimensions, sort=True):
        totals = g.groupby("seed")[list(METHODS) + ["gross_gain", "motor_saving", "delta"]].sum()
        means = totals.mean()
        daily = g.groupby("scenario_id").delta.mean()
        gains = 100 * totals.delta / totals.astronomical.where(totals.astronomical > 0)
        results.append(
            dict(
                zip(dimensions, key if isinstance(key, tuple) else (key,)),
                **{k + "_kwh": v for k, v in means.items()},
                days=len(daily),
                seeds=len(totals),
                gain_pct=gains.mean(),
                seed_sd_pp=gains.std(ddof=1),
                mean_day_kwh=daily.mean(),
                median_day_kwh=daily.median(),
                p05_day_kwh=daily.quantile(0.05),
                worst_day_kwh=daily.min(),
                seed_day_win_fraction=(g.delta > TIE).mean(),
                win_fraction=(daily > TIE).mean(),
                loss_fraction=(daily < -TIE).mean(),
                tie_fraction=(daily.abs() <= TIE).mean(),
            )
        )
    return pd.DataFrame(results)


def render(data, sites, days, seeds, out, scope, profiles=None):
    p = pairs(data, sites, days, seeds)
    p.to_csv(out / "paired.csv", index=False)
    daily = p.groupby(KEY[:2], as_index=False)[
        ["sac", "astronomical", "delta", "gross_gain", "motor_saving", *WEATHER]
    ].mean()
    daily.to_csv(out / "day_means.csv", index=False)
    daily.groupby("site")[WEATHER].agg(["min", "mean", "max"]).to_csv(out / "climate.csv")
    tables = {}
    for key in ("site", "seed", "month", "season", "regime"):
        table = summarize(p, ["site"] if key == "site" else ["site", key])
        table.to_csv(out / f"{key}.csv", index=False)
        tables[key] = table
    a = tables["site"].set_index("site").loc[sites]
    require(a.gain_pct.notna().all(), "Nonpositive overall astronomical denominator")
    pd.DataFrame(
        [
            dict(
                scope=scope,
                sites=len(a),
                equal_site_pct=a.gain_pct.mean(),
                pooled_pct=100 * a.delta_kwh.sum() / a.astronomical_kwh.sum(),
                worst_site_pct=a.gain_pct.min(),
                positive_sites=int((a.delta_kwh > 0).sum()),
            )
        ]
    ).to_csv(out / "aggregate.csv", index=False)
    figs = Figures(out)
    y = np.arange(len(sites))
    fig, ax = plt.subplots(figsize=(9, 3 + len(sites) * 0.55))
    for j, s in enumerate(seeds):
        points = tables["seed"].query("seed == @s").set_index("site").loc[sites]
        ax.scatter(
            points.gain_pct,
            y + (j - (len(seeds) - 1) / 2) * 0.40 / len(seeds),
            label=f"Seed {s}",
            s=45,
        )
    ax.scatter(a.gain_pct, y, marker="D", c="#142433", label="Seed mean", s=52)
    ax.axvline(0, color="#68727a", lw=1)
    ax.set(
        yticks=y,
        yticklabels=sites,
        xlabel="Net energy gain over astronomical (%)",
        title=f"{scope}  |  {len(days)} dates per site",
    )
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, frameon=False)
    style(ax)
    figs.save(
        fig,
        "G01_gain",
        "Which policies outperform astronomical?",
        "Ratio of paired energy sums per seed. Diamonds show equal seed means.",
        "seed.csv, site.csv",
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 2.7 + len(sites) * 0.65), sharey=True)
    for ax, field, title, color in zip(
        axes,
        ["gross_gain", "motor_saving", "delta"],
        ["Gross generation gain", "Motor energy saved", "Net change"],
        ["#157973", "#c76b20", "#223f5b"],
    ):
        values = a[field + "_kwh"] * 1000 / len(days)
        bars = ax.barh(y, values, 0.48, color=color)
        ax.bar_label(bars, fmt="%+.2f", padding=3, fontsize=9)
        ax.set(yticks=y, yticklabels=sites, xlabel="Wh per evaluated day", title=title)
        ax.axvline(0, color="#68727a", lw=1)
        ax.margins(x=0.36)
        style(ax)
    axes[0].invert_yaxis()
    fig.suptitle(scope + "  |  Independent horizontal scales")
    figs.save(
        fig,
        "G02_components",
        "What explains the gain?",
        "Net change = SAC gross gain + astronomical motor cost saved.",
        "site.csv",
    )
    fig, ax = plt.subplots(figsize=(9, 4.7))
    for label in sites:
        changes = np.sort(daily.loc[daily.site == label, "delta"].values * 1000)
        ax.step(
            np.r_[changes[0], changes],
            np.arange(len(changes) + 1) / len(changes),
            where="post",
            label=label,
        )
    ax.axvline(0, color="#454e58", ls="--", lw=1)
    ax.set(
        title=scope,
        xlabel="Daily SAC minus astronomical (Wh), averaged over seeds",
        ylabel="Fraction of dates at or below threshold",
        ylim=(-0.02, 1.02),
    )
    ax.legend(frameon=False)
    style(ax)
    figs.save(
        fig,
        "G04_distribution",
        "How frequent and large are daily losses?",
        "Empirical distribution of paired daily differences, each date counted once.",
        "day_means.csv",
    )
    fig, axes = plt.subplots(2, 1, figsize=(14, 4 + len(sites) * 1.05), layout="constrained")
    fig._pv_layout_done = True
    bound = max(0.01, *[float(tables[k].gain_pct.abs().max()) for k in ("month", "regime")])
    for ax, k, cols in zip(
        axes, ("month", "regime"), (range(1, 13), ["low", "mixed", "high", "undefined"])
    ):

        def matrix(field):
            return (
                tables[k]
                .pivot(index="site", columns=k, values=field)
                .reindex(index=sites, columns=cols)
                .values
            )

        gain, n = matrix("gain_pct"), matrix("days")
        im = ax.imshow(gain, aspect="auto", cmap="RdBu", vmin=-bound, vmax=bound)
        for (i, j), val in np.ndenumerate(gain):
            label = (
                f"{val:+.2f}\nn={int(n[i,j])}"
                if np.isfinite(val)
                else ("N/A" if np.isfinite(n[i, j]) else "—")
            )
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(val) > 0.6 * bound else "#15212a",
            )
        ax.set(
            yticks=y,
            yticklabels=sites,
            xticks=range(len(cols)),
            xticklabels=list(cols),
            title=(
                "Calendar month"
                if k == "month"
                else "Daily diffuse fraction  |  low ≤ 0.2   •   high ≥ 0.8"
            ),
        )
    fig.colorbar(im, ax=axes, label="Net gain (%)")
    fig.suptitle(scope + "  |  n counts dates, independent of seed count")
    figs.save(
        fig,
        "G03_conditions",
        "How do season and diffuse radiation affect transfer?",
        "Ratio of energy sums, symmetric scale. Dash means absent. N/A means nonpositive reference.",
        "month.csv, regime.csv",
    )
    extra(figs, p, sites, days, seeds, out, scope, profiles)
    figs.finish()
