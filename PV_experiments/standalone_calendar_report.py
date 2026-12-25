#!/usr/bin/env python3
"""Role-aware seasonal weather and standalone RNN-SAC calendar report.

Consumes only sealed outputs from PV_experiments.evaluate and the original
NSRDB catalogue. It never simulates a policy, edits a checkpoint, interpolates
missing dates, or treats Monte-Carlo draws as independent training seeds.

Examples (run from repository root):
  python -m PV_experiments.standalone_calendar_report --name EXP --stage validation --tag val_v1
  python -m PV_experiments.standalone_calendar_report --name EXP --stage test --confirm-test --tag test_v1
  python -m PV_experiments.standalone_calendar_report --self-test
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import json
import os
import sys

import numpy as np
import pandas as pd

METHODS = ("sac", "astronomical", "fixed", "horizontal")
BASELINES = ("astronomical", "fixed", "horizontal")
ENERGY_FIELDS = ("gross_kwh", "movement_kwh", "net_kwh")
WEATHER_FIELDS = (
    "ghi_kwh_m2", "dni_kwh_m2", "dhi_kwh_m2",
    "temperature_c", "wind_m_s", "diffuse_fraction",
    "clearsky_ghi_ratio", "albedo_min", "albedo_max",
)
AUDIT_FIELDS = (
    "ghi_closure_rmse_wm2", "ghi_closure_max_abs_wm2",
    "dni_above_norm_count", "dhi_above_norm_count", "ghi_above_norm_count",
)
SEASONS = ("DJF", "MAM", "JJA", "SON")
SEASON_ROLES_VALIDATION = ("train", "validation")
SEASON_ROLES_TEST = ("train", "validation", "test")


def _finite(values):
    a = np.asarray(values, dtype=float)
    return a[np.isfinite(a)]


def _sample_sd(values):
    a = _finite(values)
    return float(np.std(a, ddof=1)) if a.size > 1 else float("nan")


def _seasonal_weather_table(frame: pd.DataFrame, roles):
    rows = []
    subset = frame[frame["role"].astype(str).isin(roles)].copy()
    for role in roles:
        for season in SEASONS:
            block = subset[
                (subset["role"].astype(str) == role)
                & (subset["season"].astype(str) == season)
            ]
            for field in WEATHER_FIELDS:
                values = _finite(pd.to_numeric(block[field], errors="coerce"))
                rows.append({
                    "role": role,
                    "season": season,
                    "quantity": field,
                    "unit": (
                        "kWh/m2 per 195-step episode window"
                        if field.endswith("_kwh_m2")
                        else "degC" if field == "temperature_c"
                        else "m/s" if field == "wind_m_s"
                        else "dimensionless"
                    ),
                    "n_historical_days": int(values.size),
                    "n_source_years": int(block.loc[
                        pd.to_numeric(block[field], errors="coerce").notna(),
                        "source_year"
                    ].nunique()),
                    "mean": float(values.mean()) if values.size else float("nan"),
                    "sample_sd": _sample_sd(values),
                    "median": float(np.median(values)) if values.size else float("nan"),
                    "q05": float(np.quantile(values, .05)) if values.size else float("nan"),
                    "q95": float(np.quantile(values, .95)) if values.size else float("nan"),
                })
    return pd.DataFrame(rows)


def _plot_seasonal_weather(table: pd.DataFrame, roles, out):
    import matplotlib.pyplot as plt

    x = np.arange(len(SEASONS))
    for field in WEATHER_FIELDS:
        fig, ax = plt.subplots(figsize=(8.5, 5))
        plotted = False
        for role in roles:
            block = table[
                (table["role"] == role) & (table["quantity"] == field)
            ].set_index("season").reindex(SEASONS)
            means = pd.to_numeric(block["mean"], errors="coerce").to_numpy(float)
            sds = pd.to_numeric(block["sample_sd"], errors="coerce").to_numpy(float)
            if not np.isfinite(means).any():
                continue
            if np.isfinite(sds).all():
                ax.errorbar(x, means, yerr=sds, marker="o", capsize=3, label=role)
            else:
                ax.plot(x, means, marker="o", label=role)
            plotted = True
        if plotted:
            unit = table.loc[table["quantity"] == field, "unit"].iloc[0]
            ax.set(
                title=f"Seasonal weather specification: {field}",
                xlabel="Meteorological season",
                ylabel=f"Mean {field} ({unit})",
                xticks=x,
                xticklabels=SEASONS,
            )
            ax.grid(alpha=.2)
            ax.legend()
            fig.tight_layout()
            fig.savefig(out / f"seasonal_weather_{field}.png", dpi=180)
        plt.close(fig)


def _monthly_weather_table(frame: pd.DataFrame, roles):
    rows = []
    subset = frame[frame["role"].astype(str).isin(roles)].copy()
    for role in roles:
        for month in range(1, 13):
            block = subset[
                (subset["role"].astype(str) == role)
                & (pd.to_numeric(subset["month"], errors="coerce") == month)
            ]
            for field in WEATHER_FIELDS:
                values = _finite(pd.to_numeric(block[field], errors="coerce"))
                rows.append({
                    "role": role,
                    "month": month,
                    "quantity": field,
                    "unit": (
                        "kWh/m2 per 195-step episode window"
                        if field.endswith("_kwh_m2")
                        else "degC" if field == "temperature_c"
                        else "m/s" if field == "wind_m_s"
                        else "dimensionless"
                    ),
                    "n_historical_days": int(values.size),
                    "n_source_years": int(block["source_year"].nunique()),
                    "mean": float(values.mean()) if values.size else float("nan"),
                    "sample_sd": _sample_sd(values),
                    "median": float(np.median(values)) if values.size else float("nan"),
                    "q05": float(np.quantile(values, .05)) if values.size else float("nan"),
                    "q95": float(np.quantile(values, .95)) if values.size else float("nan"),
                })
    return pd.DataFrame(rows)


def _weather_input_integrity_table(frame: pd.DataFrame, roles):
    rows = []
    subset = frame[frame["role"].astype(str).isin(roles)].copy()
    for role in roles:
        for season in SEASONS:
            block = subset[
                (subset["role"].astype(str) == role)
                & (subset["season"].astype(str) == season)
            ]
            for field in AUDIT_FIELDS:
                values = _finite(pd.to_numeric(block[field], errors="coerce"))
                rows.append({
                    "role": role, "season": season, "quantity": field,
                    "unit": "W/m2" if field.endswith("_wm2") else "count per episode window",
                    "n_historical_days": int(values.size),
                    "mean": float(values.mean()) if values.size else float("nan"),
                    "sample_sd": _sample_sd(values),
                    "maximum": float(values.max()) if values.size else float("nan"),
                    "total": float(values.sum()) if values.size else float("nan"),
                })
        for month in range(1, 13):
            block = subset[
                (subset["role"].astype(str) == role)
                & (pd.to_numeric(subset["month"], errors="coerce") == month)
            ]
            for field in AUDIT_FIELDS:
                values = _finite(pd.to_numeric(block[field], errors="coerce"))
                rows.append({
                    "role": role, "month": month, "quantity": field,
                    "unit": "W/m2" if field.endswith("_wm2") else "count per episode window",
                    "n_historical_days": int(values.size),
                    "mean": float(values.mean()) if values.size else float("nan"),
                    "sample_sd": _sample_sd(values),
                    "maximum": float(values.max()) if values.size else float("nan"),
                    "total": float(values.sum()) if values.size else float("nan"),
                })
    return pd.DataFrame(rows)


def _month_day_groups(days):
    dates = pd.to_datetime(pd.Series(days), errors="raise")
    groups = defaultdict(list)
    for i, date in enumerate(dates):
        groups[(int(date.month), int(date.day))].append(i)
    return dict(groups)


def _year_month_groups(days):
    dates = pd.to_datetime(pd.Series(days), errors="raise")
    groups = defaultdict(list)
    for i, date in enumerate(dates):
        groups[(int(date.year), int(date.month))].append(i)
    return dict(groups)


def _calendar_rows(values, days, seeds, draws, *, metric, method, calendar):
    """Equal-weight seed/day/draw calendar estimates; no missing-cell fill.

    values has shape (training_seed, historical_day, common_weather_draw).
    Pairing is already performed at the seed/day/draw level before this call.
    """
    a = np.asarray(values, dtype=float)
    if a.ndim != 3 or a.shape != (len(seeds), len(days), len(draws)):
        raise ValueError("Calendar values must be seed × day × draw")
    if not np.isfinite(a).all():
        raise ValueError("Calendar input contains nonfinite or missing energy values")
    groups = _month_day_groups(days) if calendar == "month_day" else _year_month_groups(days)
    rows = []
    for key, indices in sorted(groups.items()):
        cell = a[:, indices, :]
        seed_means = cell.mean(axis=(1, 2))
        day_means_by_seed = cell.mean(axis=2)
        within_seed_day_sds = [
            np.std(row, ddof=1) for row in day_means_by_seed if len(row) > 1
        ]
        draw_variances = np.var(cell, axis=2, ddof=1) if len(draws) > 1 else np.full(
            (len(seeds), len(indices)), np.nan
        )
        row = {
            "calendar": calendar,
            "metric": metric,
            "method": method,
            "mean": float(seed_means.mean()),
            "sample_sd_across_training_seeds": float("nan") if method in BASELINES else _sample_sd(seed_means),
            "mean_within_seed_sd_across_historical_days": (
                float(np.mean(within_seed_day_sds)) if within_seed_day_sds else float("nan")
            ),
            "rms_within_day_weather_draw_sd": (
                float(np.sqrt(np.nanmean(draw_variances))) if np.isfinite(draw_variances).any()
                else float("nan")
            ),
            "n_training_seeds": 0 if method in BASELINES else int(len(seeds)),
            "n_historical_days": int(len(indices)),
            "draws_per_day": int(len(draws)),
        }
        if calendar == "month_day":
            row.update(month=int(key[0]), day_of_month=int(key[1]))
        else:
            row.update(source_year=int(key[0]), month=int(key[1]))
        rows.append(row)
    return rows


def _inference_rows(seed_values, seeds, *, stage, estimand, unit,
                    test_against_zero=True, descriptive_only=False):
    """Inference uses the independent training seed as the replication unit."""
    from scipy.stats import t as student_t, ttest_1samp

    values = np.asarray(seed_values, dtype=float)
    if values.ndim != 1 or len(values) != len(seeds) or not np.isfinite(values).all():
        raise ValueError("Seed-level inference requires one finite estimate per training seed")
    n = len(values)
    mean = float(values.mean())
    sd = _sample_sd(values)
    if n >= 2 and not descriptive_only and sd > 0:
        se = sd / np.sqrt(n)
        critical = float(student_t.ppf(.975, df=n - 1))
        lo, hi = mean - critical * se, mean + critical * se
        if test_against_zero:
            t_stat, p_value = ttest_1samp(values, popmean=0.0)
        else:
            t_stat = p_value = float("nan")
    else:
        se = lo = hi = t_stat = p_value = float("nan")
    return {
        "stage": stage,
        "estimand": estimand,
        "unit": unit,
        "mean_across_training_seeds": mean,
        "sample_sd_across_training_seeds": sd,
        "standard_error_across_training_seeds": float(se),
        "t_95_ci_lower": float(lo),
        "t_95_ci_upper": float(hi),
        "one_sample_t_statistic_vs_zero": float(t_stat),
        "one_sample_t_p_value_vs_zero": float(p_value),
        "n_independent_training_seeds": n,
        "independent_unit": "training seed",
        "draws_and_days_are_not_counted_as_independent_seeds": True,
    }


def _validate_daily_frames(daily_frames, seeds):
    if len(daily_frames) != len(seeds) or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Need one sealed daily evaluation table per selected seed.")
    first = daily_frames[0]
    days = sorted(first["scenario_id"].astype(str).unique())
    draws = sorted(int(x) for x in first["draw"].unique())
    if not days or not draws:
        raise ValueError("Need fixed historical days and a sealed rollout grid.")
    expected = pd.MultiIndex.from_product(
        [days, draws, METHODS], names=["scenario_id", "draw", "method"]
    )
    reference_weather = None
    baseline_reference = {}
    arrays = {field: {method: [] for method in METHODS} for field in ENERGY_FIELDS}
    for seed, frame in zip(seeds, daily_frames):
        f = frame.copy()
        f["scenario_id"] = f["scenario_id"].astype(str)
        draw_values = pd.to_numeric(f["draw"], errors="raise").to_numpy(float)
        if not np.isfinite(draw_values).all() or np.any(draw_values < 0) or np.any(draw_values != np.floor(draw_values)):
            raise ValueError(f"Seed {seed}: invalid rollout identifiers.")
        f["draw"] = draw_values.astype(int)
        if f[["weather_sha256", "initial_tilt_deg", "initial_azimuth_deg"]].isna().any().any():
            raise ValueError(f"Seed {seed}: missing weather or initial pose.")
        if not np.isfinite(f[["initial_tilt_deg", "initial_azimuth_deg"]].to_numpy(float)).all():
            raise ValueError(f"Seed {seed}: nonfinite initial pose.")
        f["method"] = f["method"].astype(str)
        indexed = f.set_index(["scenario_id", "draw", "method"], verify_integrity=True)
        if len(indexed) != len(expected) or not indexed.index.isin(expected).all():
            raise ValueError(f"Seed {seed}: incomplete or unexpected day/draw/method grid.")
        indexed = indexed.reindex(expected)

        weather_nunique = f.groupby(["scenario_id", "draw"])["weather_sha256"].nunique()
        if not (weather_nunique == 1).all():
            raise ValueError(f"Seed {seed}: methods were not evaluated on identical weather per day/draw.")
        pose_nunique = f.groupby(["scenario_id", "draw"])[
            ["initial_tilt_deg", "initial_azimuth_deg"]
        ].nunique()
        if not (pose_nunique <= 1).all().all():
            raise ValueError(f"Seed {seed}: methods did not share the same initial panel pose.")
        if not np.allclose(
            pd.to_numeric(f["gross_kwh"]).to_numpy(float)
            - pd.to_numeric(f["movement_kwh"]).to_numpy(float),
            pd.to_numeric(f["net_kwh"]).to_numpy(float),
            rtol=0.0, atol=1e-10,
        ):
            raise ValueError(f"Seed {seed}: daily gross − movement != net energy.")
        weather = (
            f.drop_duplicates(["scenario_id", "draw"])
             .set_index(["scenario_id", "draw"])["weather_sha256"].sort_index()
        )
        if len(weather) != len(days) * len(draws):
            raise ValueError(f"Seed {seed}: missing or duplicate weather fingerprints.")
        if reference_weather is None:
            reference_weather = weather
        elif not reference_weather.equals(weather):
            raise ValueError(f"Seed {seed}: weather realizations differ across training seeds.")

        for baseline in BASELINES:
            b = (
                f[f.method == baseline]
                .set_index(["scenario_id", "draw"]).sort_index()
            )
            cols = ["weather_sha256", "gross_kwh", "movement_kwh", "net_kwh",
                    "initial_tilt_deg", "initial_azimuth_deg"]
            b = b[cols]
            if baseline not in baseline_reference:
                baseline_reference[baseline] = b
            else:
                ref = baseline_reference[baseline]
                if not ref.index.equals(b.index) or not ref.weather_sha256.equals(b.weather_sha256):
                    raise ValueError(f"Seed {seed}: {baseline} baseline pairing changed.")
                for field in cols[1:]:
                    if not np.allclose(
                        pd.to_numeric(ref[field]).to_numpy(float),
                        pd.to_numeric(b[field]).to_numpy(float),
                        rtol=0.0, atol=1e-10,
                    ):
                        raise ValueError(f"Seed {seed}: deterministic {baseline} baseline changed in {field}.")

        for field in ENERGY_FIELDS:
            for method in METHODS:
                block = indexed.xs(method, level="method")
                matrix = block[field].unstack("draw").reindex(
                    index=days, columns=draws
                ).to_numpy(float)
                if matrix.shape != (len(days), len(draws)) or not np.isfinite(matrix).all():
                    raise ValueError(f"Seed {seed}: invalid {field} matrix for {method}.")
                arrays[field][method].append(matrix)

    stacked = {
        field: {method: np.stack(seed_values, axis=0)
                for method, seed_values in methods.items()}
        for field, methods in arrays.items()
    }
    return days, draws, stacked


def _write_heatmap(matrix, title, xlabel, ylabel, colorbar, path, *, xticks=None, yticks=None):
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    data = np.ma.masked_invalid(np.asarray(matrix, dtype=float))
    fig, ax = plt.subplots(figsize=(10, 5.2))
    finite = data.compressed()
    if finite.size == 0:
        raise ValueError(f"No finite cells available for {title}")
    if title.startswith("SAC − "):
        bound = max(float(np.max(np.abs(finite))), 1e-12)
        im = ax.imshow(data, aspect="auto", interpolation="nearest", origin="upper", cmap="RdBu_r", vmin=-bound, vmax=bound)
    elif finite.min() < 0 < finite.max():
        norm = TwoSlopeNorm(vmin=float(finite.min()), vcenter=0.0, vmax=float(finite.max()))
        im = ax.imshow(data, aspect="auto", interpolation="nearest", origin="upper", norm=norm)
    else:
        im = ax.imshow(data, aspect="auto", interpolation="nearest", origin="upper")
    fig.colorbar(im, ax=ax, label=colorbar)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    if xticks is not None:
        ax.set_xticks(np.arange(len(xticks)))
        ax.set_xticklabels(xticks)
    if yticks is not None:
        ax.set_yticks(np.arange(len(yticks)))
        ax.set_yticklabels(yticks)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _calendar_matrix(rows, *, metric, method, calendar, field="mean"):
    block = [r for r in rows if r["metric"] == metric and r["method"] == method
             and r["calendar"] == calendar]
    if calendar == "month_day":
        mat = np.full((12, 31), np.nan)
        for row in block:
            mat[int(row["month"]) - 1, int(row["day_of_month"]) - 1] = float(row[field])
        return mat
    years = sorted({int(r["source_year"]) for r in block})
    mat = np.full((len(years), 12), np.nan)
    yi = {year: i for i, year in enumerate(years)}
    for row in block:
        mat[yi[int(row["source_year"])], int(row["month"]) - 1] = float(row[field])
    return mat, years


def _weather_calendar(frame, roles, out):
    import matplotlib.pyplot as plt

    rows = []
    for role in roles:
        block = frame[frame["role"].astype(str) == role].copy()
        if block.empty:
            continue
        block["scenario_id"] = block["scenario_id"].astype(str)
        for field in WEATHER_FIELDS:
            for (month, day), indices in _month_day_groups(block["scenario_id"]).items():
                values = _finite(pd.to_numeric(block.iloc[indices][field], errors="coerce"))
                rows.append({
                    "role": role, "calendar": "month_day", "month": month,
                    "day_of_month": day, "quantity": field,
                    "unit": (
                        "kWh/m2 per 195-step episode window"
                        if field.endswith("_kwh_m2")
                        else "degC" if field == "temperature_c"
                        else "m/s" if field == "wind_m_s"
                        else "dimensionless"
                    ),
                    "mean": float(values.mean()) if values.size else float("nan"),
                    "sample_sd_across_historical_days": _sample_sd(values),
                    "n_historical_days": int(values.size),
                })
            for (year, month), indices in _year_month_groups(block["scenario_id"]).items():
                values = _finite(pd.to_numeric(block.iloc[indices][field], errors="coerce"))
                rows.append({
                    "role": role, "calendar": "year_month", "source_year": year,
                    "month": month, "quantity": field,
                    "unit": (
                        "kWh/m2 per 195-step episode window"
                        if field.endswith("_kwh_m2")
                        else "degC" if field == "temperature_c"
                        else "m/s" if field == "wind_m_s"
                        else "dimensionless"
                    ),
                    "mean": float(values.mean()) if values.size else float("nan"),
                    "sample_sd_across_historical_days": _sample_sd(values),
                    "n_historical_days": int(values.size),
                })
    table = pd.DataFrame(rows)
    table.to_csv(out / "weather_calendar_cells.csv", index=False)

    for role in roles:
        role_rows = table[table.role == role]
        if role_rows.empty:
            continue
        for field in WEATHER_FIELDS:
            sub = role_rows[(role_rows.quantity == field) & (role_rows.calendar == "month_day")]
            mat = np.full((12, 31), np.nan)
            coverage = np.zeros((12, 31), dtype=int)
            for row in sub.to_dict("records"):
                i, j = int(row["month"]) - 1, int(row["day_of_month"]) - 1
                mat[i, j] = float(row["mean"])
                coverage[i, j] = int(row["n_historical_days"])
            if not np.isfinite(mat).any():
                continue
            _write_heatmap(
                mat,
                f"{role.title()} historical-day calendar: {field}",
                "Day of month", "Calendar month",
                f"Mean {field}", out / f"weather_{role}_{field}_month_day.png",
                xticks=list(range(1, 32)), yticks=list(range(1, 13)),
            )
            pd.DataFrame(coverage, index=range(1, 13), columns=range(1, 32)).to_csv(
                out / f"weather_{role}_{field}_month_day_coverage.csv"
            )


def _seasonal_ghi_profiles(frame, profiles, roles, out, clock):
    import matplotlib.pyplot as plt

    x = np.asarray(profiles, dtype=float)
    if x.ndim != 2 or x.shape != (len(frame), int(clock.horizon)):
        raise ValueError("GHI profiles are not aligned to the frozen 195-step catalogue grid.")
    start = pd.Timestamp(
        f"2000-01-01 {str(clock.episode_start_utc)}", tz="UTC"
    )
    times = start + pd.to_timedelta(
        np.arange(1, int(clock.horizon) + 1) * int(clock.control_dt_s),
        unit="s",
    )
    rows = []
    step_axis = np.arange(1, int(clock.horizon) + 1)
    for season in SEASONS:
        fig, ax = plt.subplots(figsize=(9, 5))
        plotted = False
        for role in roles:
            indices = np.flatnonzero(
                (frame["role"].astype(str).to_numpy() == role)
                & (frame["season"].astype(str).to_numpy() == season)
            )
            if not len(indices):
                continue
            block = x[indices]
            mean = np.mean(block, axis=0)
            sd = np.std(block, axis=0, ddof=1) if len(indices) > 1 else np.full(
                block.shape[1], np.nan
            )
            ax.plot(step_axis, mean, label=f"{role} (n={len(indices)})")
            if np.isfinite(sd).any():
                ax.fill_between(step_axis, mean - sd, mean + sd, alpha=.12)
            plotted = True
            for step, timestamp, m, value_sd in zip(
                step_axis, times, mean, sd
            ):
                rows.append({
                    "role": role, "season": season, "step": int(step),
                    "timestamp_utc": timestamp.isoformat(),
                    "mean_ghi_w_m2": float(m),
                    "sample_sd_across_historical_days_w_m2": float(value_sd),
                    "n_historical_days": int(len(indices)),
                })
        if plotted:
            ax.set(
                title=f"{season} mean GHI episode-window profile",
                xlabel="Five-minute post-action response step (195 steps)",
                ylabel="GHI (W/m²)",
            )
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(out / f"seasonal_mean_ghi_profile_{season}.png", dpi=180)
        plt.close(fig)

    pd.DataFrame(rows).to_csv(out / "seasonal_mean_ghi_profiles.csv", index=False)

    month_rows = []
    for role in roles:
        mat = np.full((12, int(clock.horizon)), np.nan)
        coverage = np.zeros(12, dtype=int)
        for month in range(1, 13):
            indices = np.flatnonzero(
                (frame["role"].astype(str).to_numpy() == role)
                & (pd.to_numeric(frame["month"], errors="coerce").to_numpy() == month)
            )
            if not len(indices):
                continue
            mat[month - 1] = x[indices].mean(axis=0)
            coverage[month - 1] = len(indices)
            for step, value in enumerate(mat[month - 1], start=1):
                month_rows.append({
                    "role": role, "month": month, "step": step,
                    "mean_ghi_w_m2": float(value),
                    "n_historical_days": int(len(indices)),
                })
        _write_heatmap(
            mat,
            f"{role.title()} mean GHI by month and five-minute window",
            "Five-minute post-action response step", "Calendar month",
            "Mean GHI (W/m²)", out / f"monthly_ghi_window_{role}.png",
            xticks=None, yticks=list(range(1, 13)),
        )
        pd.DataFrame({"month": range(1, 13), "n_historical_days": coverage}).to_csv(
            out / f"monthly_ghi_window_{role}_coverage.csv", index=False
        )
    pd.DataFrame(month_rows).to_csv(out / "monthly_ghi_window_profiles.csv", index=False)


def _energy_calendar(daily_frames, seeds, days, draws, out, *, stage):
    rows = []
    seed_level = []
    inference = []
    arrays = _validate_daily_frames(daily_frames, seeds)[2]

    for field in ENERGY_FIELDS:
        for method in METHODS:
            values = arrays[field][method]
            seed_means = values.mean(axis=(1, 2))
            mc_ses = []
            for si, seed in enumerate(seeds):
                variances = np.var(values[si], axis=1, ddof=1) if len(draws)>1 else np.full(len(days),np.nan)
                mc_ses.append(float(np.sqrt(variances.sum() / (len(days) ** 2 * len(draws)))))
                seed_level.append({
                    "seed": int(seed), "method": method, "metric": field,
                    "mean_over_fixed_days_and_draws": float(seed_means[si]),
                    "mc_standard_error_fixed_days": mc_ses[-1],
                    "n_historical_days": len(days), "draws_per_day": len(draws),
                })
            if method not in BASELINES:
                inference.append(_inference_rows(
                    seed_means, seeds, stage=stage, estimand=f"{method}:{field}",
                    unit="kWh per 195-step episode window",
                    test_against_zero=False, descriptive_only=len(draws)==1,
                ))
            for calendar in ("month_day", "year_month"):
                rows.extend(_calendar_rows(
                    values, days, seeds, draws, metric=field, method=method,
                    calendar=calendar,
                ))

        for baseline in BASELINES:
            delta = arrays[field]["sac"] - arrays[field][baseline]
            seed_means = delta.mean(axis=(1, 2))
            for si, seed in enumerate(seeds):
                variances = np.var(delta[si], axis=1, ddof=1) if len(draws)>1 else np.full(len(days),np.nan)
                mc_se = float(np.sqrt(variances.sum() / (len(days) ** 2 * len(draws))))
                seed_level.append({
                    "seed": int(seed), "method": f"sac_minus_{baseline}",
                    "metric": field,
                    "mean_over_fixed_days_and_draws": float(seed_means[si]),
                    "mc_standard_error_fixed_days": mc_se,
                    "n_historical_days": len(days), "draws_per_day": len(draws),
                })
            inference.append(_inference_rows(
                seed_means, seeds, stage=stage,
                estimand=f"sac_minus_{baseline}:{field}",
                unit="paired kWh per 195-step episode window", descriptive_only=len(draws)==1,
            ))
            for calendar in ("month_day", "year_month"):
                rows.extend(_calendar_rows(
                    delta, days, seeds, draws, metric=field,
                    method=f"sac_minus_{baseline}", calendar=calendar,
                ))

    table = pd.DataFrame(rows)
    seed_table = pd.DataFrame(seed_level)
    inf = pd.DataFrame(inference)
    table.to_csv(out / "energy_calendar_cells.csv", index=False)
    seed_table.to_csv(out / "seed_level_energy_estimates.csv", index=False)
    inf.to_csv(out / "training_seed_inference.csv", index=False)

    # The independent replication unit is the training seed. The Monte-Carlo
    # standard error is reported separately for the fixed set of days.
    for calendar in ("month_day", "year_month"):
        for metric in ENERGY_FIELDS:
            for method in METHODS:
                block = table[
                    (table.calendar == calendar)
                    & (table.metric == metric)
                    & (table.method == method)
                ]
                if calendar == "month_day":
                    mat = np.full((12, 31), np.nan)
                    for row in block.to_dict("records"):
                        mat[int(row["month"]) - 1, int(row["day_of_month"]) - 1] = row["mean"]
                    _write_heatmap(
                        mat, f"{method}: {metric} by calendar month/day",
                        "Day of month", "Calendar month",
                        f"Mean {metric} (kWh / episode window)",
                        out / f"energy_{method}_{metric}_month_day.png",
                        xticks=list(range(1, 32)), yticks=list(range(1, 13)),
                    )
                else:
                    years = sorted(block.source_year.unique().astype(int))
                    mat = np.full((len(years), 12), np.nan)
                    yi = {year: i for i, year in enumerate(years)}
                    for row in block.to_dict("records"):
                        mat[yi[int(row["source_year"])], int(row["month"]) - 1] = row["mean"]
                    _write_heatmap(
                        mat, f"{method}: {metric} by source year/month",
                        "Calendar month", "NSRDB source year",
                        f"Mean {metric} (kWh / episode window)",
                        out / f"energy_{method}_{metric}_year_month.png",
                        xticks=list(range(1, 13)), yticks=years,
                    )

        for baseline in BASELINES:
            method = f"sac_minus_{baseline}"
            block = table[
                (table.calendar == calendar)
                & (table.metric == "net_kwh")
                & (table.method == method)
            ]
            if calendar == "month_day":
                mat = np.full((12, 31), np.nan)
                for row in block.to_dict("records"):
                    mat[int(row["month"]) - 1, int(row["day_of_month"]) - 1] = row["mean"]
                _write_heatmap(
                    mat, f"SAC − {baseline}: paired net energy by month/day",
                    "Day of month", "Calendar month",
                    "Paired difference (kWh / episode window)",
                    out / f"paired_net_sac_minus_{baseline}_month_day.png",
                    xticks=list(range(1, 32)), yticks=list(range(1, 13)),
                )
            else:
                years = sorted(block.source_year.unique().astype(int))
                mat = np.full((len(years), 12), np.nan)
                yi = {year: i for i, year in enumerate(years)}
                for row in block.to_dict("records"):
                    mat[yi[int(row["source_year"])], int(row["month"]) - 1] = row["mean"]
                _write_heatmap(
                    mat, f"SAC − {baseline}: paired net energy by source year/month",
                    "Calendar month", "NSRDB source year",
                    "Paired difference (kWh / episode window)",
                    out / f"paired_net_sac_minus_{baseline}_year_month.png",
                    xticks=list(range(1, 13)), yticks=years,
                )


def _self_test():
    values = np.array([
        [[1.0, 3.0], [10.0, 14.0]],
        [[3.0, 5.0], [12.0, 16.0]],
    ])
    days = ["2024-01-01", "2025-01-01"]
    rows = _calendar_rows(
        values, days, [0, 1], [0, 1], metric="net_kwh",
        method="sac", calendar="month_day",
    )
    jan1 = rows[0]
    assert jan1["month"] == 1 and jan1["day_of_month"] == 1
    assert np.isclose(jan1["mean"], 8.0)
    assert np.isclose(jan1["sample_sd_across_training_seeds"], np.sqrt(2.0))
    assert np.isclose(jan1["mean_within_seed_sd_across_historical_days"], np.sqrt(50.0))
    assert np.isclose(jan1["rms_within_day_weather_draw_sd"], np.sqrt(5.0))
    assert jan1["n_historical_days"] == 2
    assert len(rows) == 1  # no unobserved calendar cells are fabricated

    sac = values
    base = np.ones_like(values)
    paired = sac - base
    paired_rows = _calendar_rows(
        paired, days, [0, 1], [0, 1], metric="net_kwh",
        method="sac_minus_fixed", calendar="month_day",
    )
    assert np.isclose(paired_rows[0]["mean"], 7.0)

    # Paired method/day/draw grid: baselines are invariant across training
    # seeds, SAC may vary by seed, and all methods share weather and initial pose.
    frames = []
    for seed in (0, 1):
        records = []
        for di, day in enumerate(days):
            for draw in (0, 1):
                weather_hash = f"weather-{di}-{draw}"
                base_gross = 1.0 + di + 0.1 * draw
                specs = {
                    "sac": (base_gross + 0.2 + 0.1 * seed, 0.05),
                    "astronomical": (base_gross + 0.1, 0.03),
                    "fixed": (base_gross, 0.0),
                    "horizontal": (base_gross + 0.05, 0.02),
                }
                for method, (gross, movement) in specs.items():
                    records.append({
                        "scenario_id": day, "draw": draw, "method": method,
                        "weather_sha256": weather_hash,
                        "initial_tilt_deg": 30.0, "initial_azimuth_deg": 180.0,
                        "gross_kwh": gross, "movement_kwh": movement,
                        "net_kwh": gross - movement,
                    })
        frames.append(pd.DataFrame(records))
    checked_days, checked_draws, checked = _validate_daily_frames(frames, [0, 1])
    assert checked_days == days and checked_draws == [0, 1]
    gain = checked["net_kwh"]["sac"] - checked["net_kwh"]["fixed"]
    np.testing.assert_allclose(gain, np.array([[[0.15, 0.15], [0.15, 0.15]],
                                               [[0.25, 0.25], [0.25, 0.25]]]))
    inf = _inference_rows([1.0, 2.0, 3.0], [0, 1, 2],
                          stage="validation", estimand="test", unit="kWh")
    assert np.isclose(inf["mean_across_training_seeds"], 2.0)
    assert np.isclose(inf["sample_sd_across_training_seeds"], 1.0)
    assert inf["n_independent_training_seeds"] == 3
    print("Standalone calendar aggregation, pairing and seed-inference self-tests: PASS")


def main(argv=None, *, root=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", help="Frozen standalone SAC experiment name")
    parser.add_argument("--stage", choices=("validation", "test"), default="validation")
    parser.add_argument("--seeds", default=None, help="Seed selection, e.g. 0:4")
    parser.add_argument("--tag", default="calendar_v1")
    parser.add_argument("--confirm-test", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        _self_test()
        return 0
    if not args.name:
        parser.error("--name is required unless --self-test is used")
    if args.stage == "test" and not args.confirm_test:
        parser.error("Held-out test reporting requires --confirm-test after design freeze.")

    root = Path.cwd().resolve() if root is None else Path(root).resolve()
    exp_dir = root / "outputs" / "paper_experiments" / args.name
    exp = json.loads((exp_dir / "experiment.json").read_text(encoding="utf-8"))
    os.environ["PV_POLICY_OBSERVATION_MODE"] = str(exp["policy_observation_mode"])
    encoder = exp.get("policy_encoder")
    if encoder is None:
        encoder_name = "mlp"
    elif isinstance(encoder, dict):
        encoder_name = str(encoder.get("type", "weather_gru"))
    else:
        encoder_name = str(encoder)
    os.environ["PV_POLICY_ENCODER"] = encoder_name

    import matplotlib
    matplotlib.use("Agg", force=True)

    from PV_experiments.core import (
        load_experiment, selected_seeds, parse_seeds, experiment_dir, read_json, validate_name,
    )
    from PV_experiments.standalone_sac import verify_seed, sealed_data, evaluation_dir
    from PV_experiments.representation.trajectories import load_physics_config
    from PV_experiments.representation.dataset import read_dataset
    from mbpo.audit_support import sha_file
    from mbpo.env.simulation_clock import CLOCK

    cfg = load_experiment(args.name, root)
    validate_name(args.tag)
    seeds = selected_seeds(cfg, parse_seeds(args.seeds))
    if not seeds:
        raise ValueError("No training seeds selected.")
    verified = {seed: verify_seed(cfg, seed, root) for seed in seeds}
    if args.stage == "test":
        # A complete, sealed validation evaluation is mandatory before test.
        for seed in seeds:
            sealed_data(cfg, seed, "validation", root, verified[seed])

    daily_frames = []
    for seed in seeds:
        daily, _trace = sealed_data(cfg, seed, args.stage, root, verified[seed])
        daily_frames.append(daily)

    days, draws, _arrays = _validate_daily_frames(daily_frames, seeds)
    split = verified[seeds[0]][2]
    phys = load_physics_config(cfg, root)
    weather_frame, profiles, fingerprint = read_dataset(phys, split)
    for seed in seeds:
        run, meta, _ = verified[seed]
        resolved = read_json(run / "resolved_mdp.json")
        for key, value in fingerprint.items():
            if resolved.get(key) != value:
                raise ValueError(
                    f"Seed {seed}: NSRDB dataset fingerprint differs from the frozen run ({key})."
                )

    roles = SEASON_ROLES_VALIDATION if args.stage == "validation" else SEASON_ROLES_TEST
    seasonal = _seasonal_weather_table(weather_frame, roles)
    monthly = _monthly_weather_table(weather_frame, roles)
    input_integrity = _weather_input_integrity_table(weather_frame, roles)

    target = experiment_dir(cfg, root) / "standalone_calendar" / args.stage / args.tag
    from PV_experiments.representation.common import new_output
    with new_output(target) as out:
        seasonal.to_csv(out / "seasonal_weather_specification.csv", index=False)
        monthly.to_csv(out / "monthly_weather_specification.csv", index=False)
        input_integrity.to_csv(out / "weather_input_integrity.csv", index=False)
        _plot_seasonal_weather(seasonal, roles, out)
        _weather_calendar(weather_frame, roles, out)
        _seasonal_ghi_profiles(weather_frame, profiles, roles, out, CLOCK)
        _energy_calendar(daily_frames, seeds, days, draws, out, stage=args.stage)

        manifest = {
            "schema": 1,
            "experiment": args.name,
            "algorithm": "standalone_sac",
            "policy_observation_mode": cfg["policy_observation_mode"],
            "policy_encoder": cfg.get("policy_encoder"),
            "uncertainty_sha256": cfg.get("uncertainty_sha256"),
            "uncertainty_interpretation": cfg.get("uncertainty_interpretation"),
            "weather_uncertainty_spec": (
                read_json(exp_dir / "uncertainty_spec.json")
                if (exp_dir / "uncertainty_spec.json").is_file() else None
            ),
            "stage": args.stage,
            "seeds": [int(seed) for seed in seeds],
            "n_independent_training_seeds": len(seeds),
            "historical_evaluation_days": days,
            "common_weather_draws": draws,
            "weather_roles_included": list(roles),
            "nsrdb_dataset_fingerprint": fingerprint,
            "clock_contract": CLOCK.contract(),
            "aggregation_contract": {
                "weather": "original NSRDB catalogue; equal historical-day weighting within role/season/month",
                "weather_window": "195 post-action five-minute response samples; daily irradiation integrated on 196 native boundaries",
                "energy": "sealed day × common-weather-draw × method outputs; paired differences formed before aggregation",
                "calendar": "month/day-of-month and source-year/month; no interpolation or extrapolation",
                "training_seed_inference": "descriptive seed statistics only; no t inference" if len(draws)==1 else "independent unit is training seed; t intervals and unadjusted p-values are exploratory with small seed counts",
                "weather_uncertainty": "not applicable: original historical weather" if len(draws)==1 else "within-day sample SD across weather draws; kept separate from between-seed SD",
            },
            "source_files": {
                "calendar_report_script_sha256": sha_file(Path(__file__)),
                "standalone_sac_adapter_sha256": sha_file(root / "PV_experiments" / "standalone_sac.py"),
                "dataset_reader_sha256": sha_file(root / "PV_experiments" / "representation" / "dataset.py"),
                "physics_reader_sha256": sha_file(root / "PV_experiments" / "representation" / "trajectories.py"),
                "single_day_evaluator_sha256": sha_file(root / "PV_experiments" / "single_day.py"),
                "monte_carlo_evaluator_sha256": sha_file(root / "MBPO_workspace" / "workflows" / "09_monte_carlo_evaluate.py"),
                "daily_evaluation": {
                    str(seed): {
                        "run_metadata_sha256": sha_file(verified[seed][0] / "run_metadata.json"),
                        "latest_checkpoint_sha256": sha_file(verified[seed][0] / "latest.pt"),
                        "training_identity_sha256": sha_file(verified[seed][0] / "training_identity.json"),
                        "scenario_split_sha256": sha_file(verified[seed][0] / "scenario_split.json"),
                        "resolved_mdp_sha256": sha_file(verified[seed][0] / "resolved_mdp.json"),
                        **{
                            filename: sha_file(evaluation_dir(cfg, args.stage, seed, root) / filename)
                            for filename in (
                                "manager_provenance.json", "summary.json",
                                "daily_by_draw.csv", "trajectories_draw0.csv",
                            )
                        },
                    } for seed in seeds
                }
            },
        }
        manifest["output_sha256"] = {
            path.relative_to(out).as_posix(): sha_file(path)
            for path in sorted(out.rglob("*"))
            if path.is_file() and path.name != "calendar_report_manifest.json"
        }
        (out / "calendar_report_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(f"Calendar and seasonal-weather report written: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
