#!/usr/bin/env python3
"""Focused corrective patch for SB3-multirate-v1.

Usage:
  python geometry10_corrective_v1_3/apply.py --root . --check
  python geometry10_corrective_v1_3/apply.py --root . --apply
  python geometry10_corrective_v1_3/apply.py --root . --apply --verify
  python geometry10_corrective_v1_3/apply.py --root . --rollback
"""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile
from datetime import datetime, timezone
from pathlib import Path

BASE_COMMIT = "a5c5140e297132946c71885c80417ec244e797e4"
PATCH_VERSION = "geometry10_corrective_v1_3"


def fail(message):
    raise RuntimeError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_text(root, rel):
    path = root / rel
    if not path.is_file():
        fail(f"Required source file is missing: {rel}")
    return path.read_text(encoding="utf-8")


def replace_once(source, old, new, label):
    if old not in source:
        if new in source:
            return source
        fail(f"Patch anchor not found in {label}; source differs from the audited base.")
    if source.count(old) != 1:
        fail(f"Expected one patch anchor in {label}, found {source.count(old)}.")
    return source.replace(old, new, 1)


def replace_region(source, start, end, replacement, already_marker, label):
    if already_marker in source:
        return source
    a = source.find(start)
    b = source.find(end, a + len(start)) if a >= 0 else -1
    if a < 0 or b < 0:
        fail(f"Patch region anchors not found in {label}.")
    return source[:a] + replacement.rstrip() + source[b:]


ENSEMBLE_METRICS = """def stochastic_reward_metrics(
        states, true_interval, scenario_ids, sampled_interval, accepted, *,
        power_norm, kwh_per_w, min_acceptance_fraction=0.25,
        bootstrap_replicates=1000, confidence=0.95, seed=0):
    # Equal weight per independent historical day. Draws/time points within a
    # day are not treated as independent bootstrap units.
    # The lower percentile is a model-acceptance stability diagnostic, not a
    # final policy-generalization confidence interval.
    s = np.asarray(states, dtype=float)
    y = np.asarray(true_interval, dtype=float)
    ids = np.asarray(scenario_ids)
    pred = np.asarray(sampled_interval, dtype=float)
    mask = np.asarray(accepted, dtype=bool)

    if (s.ndim != 2 or s.shape[1] < 3 or y.shape != (len(s),)
            or ids.shape != (len(s),)):
        raise ValueError("Invalid stochastic reward validation inputs")
    if (pred.ndim != 2 or pred.shape[1] != len(s) or mask.shape != pred.shape
            or not np.isfinite(y).all()):
        raise ValueError("Invalid stochastic draw/support arrays")
    factor = float(power_norm) * float(kwh_per_w)
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("Invalid reward energy conversion")
    if (not np.isfinite(min_acceptance_fraction)
            or not 0 < float(min_acceptance_fraction) <= 1):
        raise ValueError("min_acceptance_fraction must be in (0, 1]")
    if int(bootstrap_replicates) < 1:
        raise ValueError("bootstrap_replicates must be positive")
    if not 0.5 < float(confidence) < 1:
        raise ValueError("confidence must be in (0.5, 1)")

    model_mse, persist_mse, interval_mse = [], [], []
    accepted_per_day, acceptance_fractions = [], []
    day_ids = np.unique(ids)

    for sid in day_ids:
        cols = (ids == sid)
        local = mask[:, cols]
        possible = int(local.size)
        accepted_count = int(local.sum())
        fraction = accepted_count / max(possible, 1)
        accepted_per_day.append(accepted_count)
        acceptance_fractions.append(fraction)
        if accepted_count < 8 or fraction < float(min_acceptance_fraction):
            continue

        truth = np.broadcast_to(y[cols], pred[:, cols].shape)
        persistence = np.broadcast_to(s[cols, 2], pred[:, cols].shape)
        model_error = (pred[:, cols] - truth)[local]
        persistence_error = (persistence - truth)[local]
        model_mse.append(float(np.mean((model_error * factor) ** 2)))
        persist_mse.append(float(np.mean((persistence_error * factor) ** 2)))
        interval_mse.append(float(np.mean(model_error ** 2)))

    if model_mse:
        model_mse_a = np.asarray(model_mse, dtype=float)
        persist_mse_a = np.asarray(persist_mse, dtype=float)
        model_rmse = float(np.sqrt(model_mse_a.mean()))
        persist_rmse = float(np.sqrt(persist_mse_a.mean()))
        interval_rmse = float(np.sqrt(np.mean(interval_mse)))
        skill = (persist_rmse - model_rmse) / max(persist_rmse, 1e-12)
    else:
        model_mse_a = np.asarray([], dtype=float)
        persist_mse_a = np.asarray([], dtype=float)
        model_rmse = persist_rmse = interval_rmse = skill = float("nan")

    bootstrap_lcb = float("nan")
    bootstrap_ucb = float("nan")
    n_boot_days = int(len(model_mse_a))
    if n_boot_days >= 8:
        rng = np.random.default_rng(int(seed))
        draw = rng.integers(0, n_boot_days,
                            size=(int(bootstrap_replicates), n_boot_days))
        boot_model = np.sqrt(model_mse_a[draw].mean(axis=1))
        boot_persist = np.sqrt(persist_mse_a[draw].mean(axis=1))
        boot_skill = (boot_persist - boot_model) / np.maximum(boot_persist, 1e-12)
        bootstrap_lcb = float(np.quantile(boot_skill, 1.0 - float(confidence)))
        bootstrap_ucb = float(np.quantile(boot_skill, float(confidence)))

    return {
        "model_holdout_stochastic_acceptance": float(mask.mean()),
        "model_holdout_min_acceptance_fraction": (
            float(min(acceptance_fractions)) if acceptance_fractions else 0.0),
        "model_holdout_acceptance_day_fraction": (
            float(len(model_mse) / len(day_ids)) if len(day_ids) else 0.0),
        "model_holdout_accepted_interval_rmse_norm": interval_rmse,
        "model_holdout_stochastic_reward_rmse_kwh": model_rmse,
        "model_holdout_persistence_reward_rmse_kwh": persist_rmse,
        "model_holdout_stochastic_reward_skill_vs_persistence": float(skill),
        "model_holdout_stochastic_reward_skill_bootstrap_lcb": bootstrap_lcb,
        "model_holdout_stochastic_reward_skill_bootstrap_ucb": bootstrap_ucb,
        "model_holdout_bootstrap_days": n_boot_days,
        "model_holdout_bootstrap_replicates": int(bootstrap_replicates),
        "model_holdout_bootstrap_confidence": float(confidence),
        "model_holdout_bootstrap_role": (
            "independent_model_acceptance_days; stability diagnostic only"),
        "model_holdout_stochastic_draws": int(pred.shape[0]),
        "model_holdout_stochastic_rows": int(len(s)),
        "model_holdout_accepted_draws": int(mask.sum()),
        "model_holdout_accepted_days": int(len(model_mse)),
        "model_holdout_min_accepted_draws_per_day": (
            int(min(accepted_per_day)) if accepted_per_day else 0),
    }
"""


DATASET_FUNCTIONS = """def integrate_boundary_samples(values, dt_hours):
    # Integrate point-sampled W/m² values over native interval boundaries.
    x = finite(values)
    dt = float(dt_hours)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(dt) or dt <= 0:
        raise ValueError("Expected finite 1-D boundary samples and positive dt_hours")
    integrator = getattr(np, 'trapezoid', None)
    if integrator is None:
        integrator = np.trapz
    return float(integrator(x, dx=dt) / 1000.0)


def read_dataset(cfg, split):
    from mbpo.env.nsrdb_weather import (
        load_scenario_manifest, NsrdbYearCache,
        resample_weather_to_episode_times, scenario_episode_date)
    from mbpo.env.stage_a_data_contract import nsrdb_dataset_fingerprint
    from mbpo.env.simulation_clock import CLOCK
    from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol

    if build_scenario_protocol(cfg.sac.manifest, cfg.sac.protocol) != split:
        raise ValueError("Catalogue differs from frozen split")
    manifest = load_scenario_manifest(cfg.sac.manifest)
    cache = NsrdbYearCache(manifest)
    lookup = {sid: role for role in ("train", "validation", "test")
              for sid in split[f"{role}_ids"]}
    rows, profiles = [], []
    columns = ["ghi", "dni", "dhi", "temperature", "wind_speed"]

    for row in sorted(manifest["scenarios"], key=lambda x: x["scenario_id"]):
        sid = row["scenario_id"]
        date = scenario_episode_date(row)
        year_id = int(date.year)
        response_grid = clock_grid(
            str(date.date()), cfg.sac.eval_env["start_time"],
            int(cfg.sac.eval_env["periods"]) - 1)
        if len(response_grid) != CLOCK.horizon:
            raise ValueError(f'Expected {CLOCK.horizon} post-action samples, got {len(response_grid)} for {sid}')
        if ("timestamps" in row
                and not pd.DatetimeIndex(pd.to_datetime(row["timestamps"][1:], utc=True)).equals(response_grid)):
            raise ValueError(f"Manifest timestamp mismatch: {sid}")

        # Include the initial decision boundary; 195 response samples alone
        # are not sufficient for a 195-interval energy integral.
        boundary_grid = response_grid.insert(
            0, response_grid[0] - pd.Timedelta(seconds=CLOCK.control_dt_s))
        if len(boundary_grid) != CLOCK.periods:
            raise ValueError(f'Expected {CLOCK.periods} interval boundaries, got {len(boundary_grid)} for {sid}')
        source_year = cache.get_year(year_id)
        if boundary_grid[-1].year != year_id:
            source_year = pd.concat(
                [source_year, cache.get_year(boundary_grid[-1].year)]
            ).sort_index()
            source_year = source_year[~source_year.index.duplicated(keep="last")]

        aligned_boundary = resample_weather_to_episode_times(source_year, boundary_grid)
        if not aligned_boundary.index.equals(boundary_grid):
            raise ValueError(f"Native UTC boundary grid mismatch: {sid}")
        aligned_response = aligned_boundary.loc[response_grid]
        if not aligned_response.index.equals(response_grid):
            raise ValueError(f"Native UTC response grid mismatch: {sid}")

        boundary_values = finite(aligned_boundary[columns])
        response_values = finite(aligned_response[columns])
        ghi, dni, dhi, temp, wind = response_values.T
        ghi_b, dni_b, dhi_b, temp_b, wind_b = boundary_values.T
        if (boundary_values[:, [0, 1, 2, 4]] < 0).any():
            raise ValueError(f"Negative weather input {sid}")

        dt_h = CLOCK.control_dt_h
        episode_hours = CLOCK.horizon * dt_h
        ghi_kwh = integrate_boundary_samples(ghi_b, dt_h)
        dni_kwh = integrate_boundary_samples(dni_b, dt_h)
        dhi_kwh = integrate_boundary_samples(dhi_b, dt_h)
        integrator = getattr(np, 'trapezoid', None)
        if integrator is None:
            integrator = np.trapz
        temperature_mean = float(integrator(temp_b, dx=dt_h) / episode_hours)
        wind_mean = float(integrator(wind_b, dx=dt_h) / episode_hours)

        clear_sky_ratio = np.nan
        if "clearsky_ghi" in aligned_boundary:
            clear_sky = finite(aligned_boundary["clearsky_ghi"])
            clear_sky_kwh = integrate_boundary_samples(clear_sky, dt_h)
            clear_sky_ratio = ghi_kwh / clear_sky_kwh if clear_sky_kwh > 0 else np.nan

        rows.append(dict(
            scenario_id=sid, source_year=year_id, month=date.month, day=date.day,
            season=season(date.month), role=lookup[sid],
            ghi_kwh_m2=ghi_kwh, dni_kwh_m2=dni_kwh, dhi_kwh_m2=dhi_kwh,
            temperature_c=temperature_mean, wind_m_s=wind_mean,
            diffuse_fraction=dhi_kwh / ghi_kwh if ghi_kwh > 0 else np.nan,
            clearsky_ghi_ratio=clear_sky_ratio,
        ))
        # Preserve the existing 195 post-action profile for the heatmap.
        profiles.append(ghi)

    df = pd.DataFrame(rows)
    if df.scenario_id.duplicated().any() or set(df.scenario_id) != set(lookup):
        raise ValueError("Catalogue coverage mismatch")
    return df, np.asarray(profiles), nsrdb_dataset_fingerprint(cfg.sac.manifest)
"""


NEW_TEST = """# Focused tests for geometry10_corrective_v1_3.
import numpy as np

from mbpo.env.simulation_clock import CLOCK, SimulationClock
from MBPO_workspace.src.ensemble_tools import (
    stochastic_reward_metrics, calibration_indices, calibration_ready)
from SB3_workspace.replay import _bounded_model_batch
from PV_experiments.representation.dataset import integrate_boundary_samples


def test_shared_clock_contract_preserves_five_minute_decisions():
    assert CLOCK.weather_dt_s == 300
    assert CLOCK.control_dt_s == 300
    assert CLOCK.control_dt_s % CLOCK.integration_dt_s == 0
    assert CLOCK.substeps * CLOCK.integration_dt_s == CLOCK.control_dt_s
    assert CLOCK.horizon == 195
    assert CLOCK.periods == 196
    assert SimulationClock(integration_dt_s=30).substeps == 10
    assert SimulationClock(integration_dt_s=15).substeps == 20
    assert CLOCK.contract()["weather_reconstruction"]


def test_boundary_weather_integration_covers_a_complete_interval():
    value = integrate_boundary_samples([0.0, 300.0], 1.0 / 12.0)
    assert np.isclose(value, 0.0125, rtol=0, atol=1e-12)


def test_reward_gate_bootstraps_independent_days_not_rows():
    n_days, rows_per_day, draws = 12, 16, 4
    n = n_days * rows_per_day
    states = np.zeros((n, 10), dtype=float)
    states[:, 2] = 0.10
    truth = np.full(n, 0.50)
    scenario_ids = np.repeat(np.arange(n_days), rows_per_day)
    sampled = np.tile((truth + 0.01)[None, :], (draws, 1))
    accepted = np.ones_like(sampled, dtype=bool)

    metrics = stochastic_reward_metrics(
        states, truth, scenario_ids, sampled, accepted,
        power_norm=2000.0, kwh_per_w=300.0 / 3_600_000.0,
        min_acceptance_fraction=0.25, bootstrap_replicates=500,
        confidence=0.95, seed=17)

    assert metrics["model_holdout_accepted_days"] == n_days
    assert metrics["model_holdout_bootstrap_days"] == n_days
    assert metrics["model_holdout_min_acceptance_fraction"] == 1.0
    assert metrics["model_holdout_stochastic_reward_skill_bootstrap_lcb"] > 0.0

    sparse = np.zeros_like(accepted)
    for day in range(n_days):
        cols = np.flatnonzero(scenario_ids == day)
        sparse[0, cols[:8]] = True
    sparse_metrics = stochastic_reward_metrics(
        states, truth, scenario_ids, sampled, sparse,
        power_norm=2000.0, kwh_per_w=300.0 / 3_600_000.0,
        min_acceptance_fraction=0.25, bootstrap_replicates=500,
        confidence=0.95, seed=17)
    assert sparse_metrics["model_holdout_accepted_days"] == 0
    assert sparse_metrics["model_holdout_min_acceptance_fraction"] < 0.25
    assert np.isnan(sparse_metrics["model_holdout_stochastic_reward_skill_bootstrap_lcb"])


def test_synthetic_replay_budget_is_capped_by_pool_reuse():
    used = 0
    batches = []
    for remaining_updates in (4, 3, 2, 1):
        n = _bounded_model_batch(
            desired=100, pool_size=100, draws_used=used,
            updates_remaining=remaining_updates, max_reuse=2.0)
        batches.append(n)
        used += n
    assert batches == [50, 50, 50, 50]
    assert used == 200


class _SplitReplay:
    def __init__(self, n_days):
        self.scenario_names = [f"day-{i}" for i in range(n_days)]
        self.scenario_ids = np.repeat(np.arange(n_days), 16)

    def scenario_split(self, fraction, seed=0):
        return np.array([], dtype=int), np.arange(len(self.scenario_ids), dtype=int)


def test_independent_day_gate_is_balanced_and_disjoint():
    replay = _SplitReplay(16)
    train, selection, acceptance = calibration_indices(replay, 0.2)
    assert len(train) == 0
    assert len(np.unique(replay.scenario_ids[selection])) == 8
    assert len(np.unique(replay.scenario_ids[acceptance])) == 8
    assert set(np.unique(replay.scenario_ids[selection])).isdisjoint(
        set(np.unique(replay.scenario_ids[acceptance])))
    assert not calibration_ready(_SplitReplay(8), 0.2, min_days=8)
    assert calibration_ready(_SplitReplay(16), 0.2, min_days=8)
"""



def transform_ensemble_tools(src):
    src = replace_region(
        src, "def stochastic_reward_metrics(", "\n\ndef calibration_indices",
        ENSEMBLE_METRICS,
        "model_holdout_stochastic_reward_skill_bootstrap_lcb",
        "MBPO_workspace/src/ensemble_tools.py stochastic reward metrics")

    balanced_split = """def calibration_indices(replay, fraction):
    # Deterministic, balanced, whole-day split inside the model holdout.
    # Days are assigned within meteorological seasons, then alternated
    # after stable hashing to avoid accidental hash-parity imbalance.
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
"""
    src = replace_region(
        src, "def calibration_indices(", "\n\ndef calibration_counts",
        balanced_split, "pv-model-split-v2|",
        "MBPO_workspace/src/ensemble_tools.py balanced whole-day split")

    fit_code = """def fit_with_calibration(owner, replay, **kwargs):
    q = getattr(owner, "gjs_quantile", None)
    independent_gate = bool(getattr(owner, "require_independent_acceptance", False))
    owner.gjs_threshold = None
    min_days = int(getattr(owner, "gjs_min_days", 8))
    fraction = kwargs.get("holdout_fraction", 0.2)

    # GJS threshold calibration and the independent reward-acceptance set
    # must not reuse the same days. Keep GJS out of the production gate until
    # a separate third calibration partition is configured.
    if q is not None and independent_gate:
        raise ValueError(
            "GJS cannot share the independent MBPO reward-acceptance days; "
            "set gjs_quantile=None for production training")

    if q is None and not independent_gate:
        stats = owner._fit_base(replay, **kwargs)
        stats.update(
            model_acceptance_split_enabled=0,
            model_selection_rows=0, model_selection_scenarios=0,
            model_acceptance_rows=0, model_acceptance_scenarios=0,
            model_acceptance_min_required_days=0,
            gjs_selection_days=0, gjs_selection_rows=0,
            gjs_calibration_days=0, gjs_calibration_rows=0,
            gjs_min_required_days=0,
        )
        owner.last_metrics.update(stats)
        return stats

    counts = calibration_counts(replay, fraction)
    if not calibration_ready(replay, fraction, min_days=min_days):
        raise ValueError(
            "Insufficient independent whole-day model-selection/acceptance split: "
            f"selection={counts['gjs_selection_days']}, "
            f"acceptance={counts['gjs_calibration_days']}, required_each={min_days}")

    train, selection, acceptance = calibration_indices(replay, fraction)
    selection_replay = SelectionReplay(replay, train, selection)

    if independent_gate:
        stats = owner._fit_base(
            selection_replay,
            stochastic_validation_indices=acceptance,
            **kwargs)
        selection_days = int(len(np.unique(replay.scenario_ids[selection])))
        acceptance_days = int(len(np.unique(replay.scenario_ids[acceptance])))
        holdout_days = int(len(np.unique(
            replay.scenario_ids[np.concatenate((selection, acceptance))])))
        stats.update(
            model_selection_rows=int(len(selection)),
            model_selection_scenarios=selection_days,
            model_acceptance_rows=int(len(acceptance)),
            model_acceptance_scenarios=acceptance_days,
            model_holdout_rows=int(len(selection) + len(acceptance)),
            model_holdout_scenarios=holdout_days,
            model_acceptance_split_enabled=1,
            model_acceptance_min_required_days=min_days,
            # GJS is disabled; do not report its partition as active.
            gjs_selection_days=0, gjs_selection_rows=0,
            gjs_calibration_days=0, gjs_calibration_rows=0,
            gjs_min_required_days=0,
        )
        owner.last_metrics.update(stats)
        return stats

    # Existing optional GJS-only diagnostic path. It is not the production
    # reward-acceptance gate and is intentionally kept separate.
    stats = owner._fit_base(selection_replay, **kwargs)
    scores, pred = score_and_mean(owner, replay.states[acceptance],
                                  replay.actions[acceptance])
    ids = replay.scenario_ids[acceptance]
    owner.gjs_threshold = weighted_day_quantile(scores, ids, q)
    accepted = scores <= owner.gjs_threshold
    error = pred[:, 2] - replay.next_states[acceptance, 2]
    interval_error = pred[:, 3] - replay.interval_mean_power_norm[acceptance]
    stats.update(
        model_selection_rows=int(len(selection)),
        model_selection_scenarios=int(len(np.unique(replay.scenario_ids[selection]))),
        model_holdout_rows=int(len(selection) + len(acceptance)),
        model_holdout_scenarios=int(len(np.unique(
            replay.scenario_ids[np.concatenate((selection, acceptance))]))),
        **counts,
        gjs_min_required_days=min_days,
        gjs_threshold=owner.gjs_threshold,
        gjs_calibration_acceptance=float(accepted.mean()),
        gjs_calibration_power_rmse=float(np.sqrt(np.mean(error ** 2))),
        gjs_calibration_accepted_power_rmse=float(np.sqrt(np.mean(error[accepted] ** 2))),
        gjs_calibration_interval_rmse=float(np.sqrt(np.mean(interval_error ** 2))),
        gjs_calibration_accepted_interval_rmse=float(np.sqrt(np.mean(interval_error[accepted] ** 2))),
    )
    owner.last_metrics.update(stats)
    return stats
"""
    src = replace_region(
        src, "def fit_with_calibration(", "\n\ndef apply_gjs_gate",
        fit_code, "independent whole-day model-selection/acceptance split",
        "MBPO_workspace/src/ensemble_tools.py independent acceptance fit")
    return src

def transform_dynamics(src):
    src = replace_once(
        src,
        "def _fit_base(self, replay, *, holdout_fraction=0.2, max_samples=6000,\n"
        "            epochs=12, patience=4, batch_size=256):",
        "def _fit_base(self, replay, *, holdout_fraction=0.2, max_samples=6000,\n"
        "            epochs=12, patience=4, batch_size=256,\n"
        "            stochastic_validation_indices=None, min_acceptance_fraction=0.25,\n"
        "            acceptance_bootstrap_replicates=1000, acceptance_confidence=0.95):",
        "MBPO_workspace/src/dynamics.py signature")
    src = replace_once(
        src,
        "        stoch_idx=day_balanced_indices(replay,holdout,max_per_day=32)",
        "        stochastic_indices = (holdout if stochastic_validation_indices is None\n"
        "                              else np.asarray(stochastic_validation_indices, dtype=np.int64))\n"
        "        if stochastic_indices.ndim != 1 or not len(stochastic_indices):\n"
        "            raise ValueError('Independent stochastic acceptance split is empty')\n"
        "        stoch_idx=day_balanced_indices(replay,stochastic_indices,max_per_day=32)",
        "MBPO_workspace/src/dynamics.py validation indices")
    old = ("            np.stack(sampled),np.stack(support),\n"
           "            power_norm=POWER_NORM,kwh_per_w=CLOCK.kwh_per_w))")
    new = ("            np.stack(sampled),np.stack(support),\n"
           "            power_norm=POWER_NORM,kwh_per_w=CLOCK.kwh_per_w,\n"
           "            min_acceptance_fraction=min_acceptance_fraction,\n"
           "            bootstrap_replicates=acceptance_bootstrap_replicates,\n"
           "            confidence=acceptance_confidence,\n"
           "            seed=12801+self.fit_count*1009))")
    src = replace_once(src, old, new, "MBPO_workspace/src/dynamics.py stochastic metrics")
    old_comment = (
        "        # Evaluate the exact stochastic distribution used by MBPO. A single\n"
        "        # draw over all rows is too noisy; use four draws on <=32 chronological\n"
        "        # rows per independent selection day. This is a model-selection gate,\n"
        "        # not an independent generalization estimate.\n")
    new_comment = (
        "        # Evaluate the exact stochastic distribution used by MBPO. A single\n"
        "        # draw over all rows is too noisy; use four draws on <=32 chronological\n"
        "        # rows per independent acceptance day. This gate is disjoint from\n"
        "        # model fitting/early stopping; final policy test days remain separate.\n")
    src = replace_once(src, old_comment, new_comment,
                       "MBPO_workspace/src/dynamics.py acceptance comments")
    src = replace_once(
        src, "'model_metrics_role': 'model_selection_only',",
        "'model_metrics_role': 'selection_diagnostics_plus_independent_acceptance_gate',",
        "MBPO_workspace/src/dynamics.py metric role")
    return src


def transform_config(src):
    src = replace_once(src, "    model_patience:int=5", "    model_patience:int=3",
                       "MBPO_workspace/src/config.py model patience")
    src = replace_once(
        src, "    gjs_quantile:float|None=None\n",
        "    gjs_quantile:float|None=None\n"
        "    model_min_acceptance_fraction:float=0.25\n"
        "    model_acceptance_bootstrap_replicates:int=1000\n"
        "    model_acceptance_confidence:float=0.95\n"
        "    model_max_reuse_per_episode:float=8.0\n",
        "MBPO_workspace/src/config.py acceptance fields")
    old = ("        if self.uncertainty_max_std is not None and (not math.isfinite(float(self.uncertainty_max_std)) or self.uncertainty_max_std<=0):\n"
           "            raise ValueError('uncertainty_max_std must be finite and positive')\n")
    new = old + (
        "        if self.require_model_skill and self.gjs_quantile is not None:\n"
        "            raise ValueError('GJS calibration needs a third independent partition; disable gjs_quantile for the two-partition production acceptance gate')\n"
        "        if self.require_model_skill and self.min_holdout_scenarios < 8:\n"
        "            raise ValueError('Model skill gating requires at least eight independent days per selection/acceptance split')\n"
        "        if (not math.isfinite(float(self.model_min_acceptance_fraction))\n"
        "                or not 0 < self.model_min_acceptance_fraction <= 1):\n"
        "            raise ValueError('model_min_acceptance_fraction must be in (0, 1]')\n"
        "        if (isinstance(self.model_acceptance_bootstrap_replicates, bool)\n"
        "                or int(self.model_acceptance_bootstrap_replicates) < 200):\n"
        "            raise ValueError('At least 200 day-bootstrap replicates are required')\n"
        "        if (not math.isfinite(float(self.model_acceptance_confidence))\n"
        "                or not 0.5 < self.model_acceptance_confidence < 1):\n"
        "            raise ValueError('model_acceptance_confidence must be in (0.5, 1)')\n"
        "        if (not math.isfinite(float(self.model_max_reuse_per_episode))\n"
        "                or self.model_max_reuse_per_episode <= 0):\n"
        "            raise ValueError('model_max_reuse_per_episode must be positive and finite')\n")
    src = replace_once(src, old, new, "MBPO_workspace/src/config.py validation")
    return replace_once(
        src, "'schema':'mbpo-torch-separated-exogenous-geometry10-v4'",
        "'schema':'mbpo-torch-separated-exogenous-geometry10-v5'",
        "MBPO_workspace/src/config.py schema")


def transform_trainer(src):
    src = replace_once(
        src, "            self.dynamics.gjs_min_days = int(m.min_holdout_scenarios)\n",
        "            self.dynamics.gjs_min_days = int(m.min_holdout_scenarios)\n"
        "            self.dynamics.require_independent_acceptance = bool(m.require_model_skill)\n",
        "MBPO_workspace/src/trainer.py gate mode")
    old = ("        gjs_ready=True\n"
           "        if m.gjs_quantile is not None:\n"
           "            gjs_counts=calibration_counts(self.real_pool,m.model_holdout_fraction)\n"
           "            gjs_ready=calibration_ready(self.real_pool,m.model_holdout_fraction,\n"
           "                                        min_days=m.min_holdout_scenarios)\n")
    new = ("        gjs_ready=True\n"
           "        gjs_counts=dict(gjs_selection_days=0,gjs_calibration_days=0,gjs_selection_rows=0,gjs_calibration_rows=0)\n"
           "        if m.require_model_skill or m.gjs_quantile is not None:\n"
           "            gjs_counts=calibration_counts(self.real_pool,m.model_holdout_fraction)\n"
           "            gjs_ready=calibration_ready(self.real_pool,m.model_holdout_fraction,\n"
           "                                        min_days=m.min_holdout_scenarios)\n")
    src = replace_once(src, old, new, "MBPO_workspace/src/trainer.py independent split precheck")
    src = replace_once(
        src,
        "                    f'holdout={holdout_scenarios}, GJS selection={gjs_counts[\"gjs_selection_days\"]}, '\n"
        "                    f'calibration={gjs_counts[\"gjs_calibration_days\"]}, '\n"
        "                    f'required_each={m.min_holdout_scenarios if m.gjs_quantile is not None else 0}'),",
        "                    f'holdout={holdout_scenarios}, model selection={gjs_counts[\"gjs_selection_days\"]}, '\n"
        "                    f'model acceptance={gjs_counts[\"gjs_calibration_days\"]}, '\n"
        "                    f'required_each={m.min_holdout_scenarios if (m.require_model_skill or m.gjs_quantile is not None) else 0}'),",
        "MBPO_workspace/src/trainer.py skip diagnostics")
    src = replace_once(
        src,
        "                'gjs_min_required_days': int(m.min_holdout_scenarios) if m.gjs_quantile is not None else 0,",
        "                'gjs_min_required_days': int(m.min_holdout_scenarios) if m.gjs_quantile is not None else 0,\n"
        "                'model_acceptance_min_required_days': int(m.min_holdout_scenarios) if m.require_model_skill else 0,",
        "MBPO_workspace/src/trainer.py acceptance diagnostics")
    old = ("            max_samples=m.model_max_train_samples, epochs=m.model_epochs,\n"
           "            patience=m.model_patience, batch_size=m.model_batch_size)")
    new = ("            max_samples=m.model_max_train_samples, epochs=m.model_epochs,\n"
           "            patience=m.model_patience, batch_size=m.model_batch_size,\n"
           "            min_acceptance_fraction=m.model_min_acceptance_fraction,\n"
           "            acceptance_bootstrap_replicates=m.model_acceptance_bootstrap_replicates,\n"
           "            acceptance_confidence=m.model_acceptance_confidence)")
    src = replace_once(src, old, new, "MBPO_workspace/src/trainer.py fit parameters")
    old = ("                or int(stats.get('model_holdout_accepted_days',0)) < int(stats.get('model_selection_scenarios',0))\n"
           "                or int(stats.get('model_holdout_min_accepted_draws_per_day',0)) < 8):")
    new = ("                or not np.isfinite(stats.get('model_holdout_stochastic_reward_skill_bootstrap_lcb',np.nan))\n"
           "                or stats.get('model_holdout_stochastic_reward_skill_bootstrap_lcb',-np.inf) <= 0\n"
           "                or float(stats.get('model_holdout_min_acceptance_fraction',0.0)) < m.model_min_acceptance_fraction\n"
           "                or int(stats.get('model_holdout_accepted_days',0)) < int(stats.get('model_acceptance_scenarios',0))\n"
           "                or int(stats.get('model_holdout_min_accepted_draws_per_day',0)) < 8):")
    src = replace_once(src, old, new, "MBPO_workspace/src/trainer.py acceptance gate")
    return replace_once(
        src,
        "                'model_skipped': 'Model-selection gate failed: deterministic skill, accepted stochastic reward skill, or per-day support failed',",
        "                'model_skipped': 'Model-selection gate failed: deterministic skill, independent-day stochastic reward bootstrap bound, acceptance fraction, or physical support failed',",
        "MBPO_workspace/src/trainer.py skip reason")


def transform_replay(src):
    helper = """def _bounded_model_batch(desired, pool_size, draws_used, updates_remaining, max_reuse):
    # Allocate the synthetic draw budget across the remaining episode updates.
    desired, pool_size, draws_used = int(desired), int(pool_size), int(draws_used)
    updates_remaining, max_reuse = int(updates_remaining), float(max_reuse)
    if (desired < 0 or pool_size < 0 or draws_used < 0 or updates_remaining < 1
            or not np.isfinite(max_reuse) or max_reuse <= 0):
        raise ValueError("Invalid synthetic replay budget")
    budget = max(0, int(np.floor(max_reuse * pool_size + 1e-9)) - draws_used)
    return min(desired, pool_size, budget // updates_remaining)


"""
    if "def _bounded_model_batch(" not in src:
        anchor = "from mbpo.geometry10 import TAU, POWER_NORM\n\n\n"
        src = replace_once(src, anchor, anchor + helper,
                           "SB3_workspace/replay.py helper")
    src = replace_once(
        src,
        "    def __init__(self, *args, real_ratio, model_capacity, reward_scale, scenario_seed, model_seed, validation_fraction, **kwargs):",
        "    def __init__(self, *args, real_ratio, model_capacity, reward_scale, scenario_seed, model_seed, validation_fraction, max_model_reuse_per_episode=8.0, updates_per_episode=None, **kwargs):",
        "SB3_workspace/replay.py constructor")
    src = replace_once(
        src, "        self.validation_seed = int(scenario_seed)\n",
        "        self.validation_seed = int(scenario_seed)\n"
        "        self.max_model_reuse_per_episode = float(max_model_reuse_per_episode)\n"
        "        if not np.isfinite(self.max_model_reuse_per_episode) or self.max_model_reuse_per_episode <= 0:\n"
        "            raise ValueError('Invalid maximum synthetic replay reuse')\n"
        "        self.updates_per_episode = (None if updates_per_episode is None else int(updates_per_episode))\n"
        "        if self.updates_per_episode is not None and self.updates_per_episode <= 0:\n"
        "            raise ValueError('updates_per_episode must be positive')\n",
        "SB3_workspace/replay.py reuse config")
    old = ("        desired = batch_size - max(1, int(batch_size*self.real_ratio))\n"
           "        nmodel = min(desired, len(self.model_pool))\n"
           "        nreal = batch_size-nmodel\n")
    new = ("        desired = batch_size - max(1, int(batch_size*self.real_ratio))\n"
           "        nmodel = min(desired, len(self.model_pool))\n"
           "        if nmodel and self.updates_per_episode is not None:\n"
           "            draws_used = sum(int(nm) for _, nm in self.batch_counts)\n"
           "            updates_remaining = max(1, self.updates_per_episode-len(self.batch_counts))\n"
           "            nmodel = _bounded_model_batch(\n"
           "                desired, len(self.model_pool), draws_used, updates_remaining,\n"
           "                self.max_model_reuse_per_episode)\n"
           "        nreal = batch_size-nmodel\n")
    return replace_once(src, old, new, "SB3_workspace/replay.py adaptive sample schedule")


def transform_sb3_workflow(src):
    old_metrics = ("'model_holdout_stochastic_reward_skill_vs_persistence','model_holdout_stochastic_draws'")
    new_metrics = ("'model_holdout_stochastic_reward_skill_vs_persistence',"
                   "'model_holdout_min_acceptance_fraction','model_holdout_acceptance_day_fraction',"
                   "'model_holdout_stochastic_reward_skill_bootstrap_lcb',"
                   "'model_holdout_stochastic_reward_skill_bootstrap_ucb',"
                   "'model_holdout_bootstrap_days','model_holdout_bootstrap_replicates',"
                   "'model_holdout_bootstrap_confidence','model_holdout_bootstrap_role',"
                   "'model_selection_rows','model_selection_scenarios',"
                   "'model_acceptance_rows','model_acceptance_scenarios',"
                   "'model_acceptance_split_enabled','model_acceptance_min_required_days',"
                   "'model_sample_draws_per_pool_item','model_reuse_cap_per_episode',"
                   "'model_holdout_stochastic_draws'")
    src = replace_once(src, old_metrics, new_metrics,
                       "SB3_workspace/workflow.py model metric schema")
    old = ("    kwargs = dict(real_ratio=m.real_ratio, model_capacity=min(m.model_pool_capacity, m.model_retain_epochs*m.rollout_batch_size*m.rollout_length), reward_scale=a['reward_scale'], scenario_seed=owner.seed+1, model_seed=owner.seed+2, validation_fraction=m.model_holdout_fraction)")
    new = ("    kwargs = dict(real_ratio=m.real_ratio, model_capacity=min(m.model_pool_capacity, m.model_retain_epochs*m.rollout_batch_size*m.rollout_length), reward_scale=a['reward_scale'], scenario_seed=owner.seed+1, model_seed=owner.seed+2, validation_fraction=m.model_holdout_fraction, max_model_reuse_per_episode=m.model_max_reuse_per_episode, updates_per_episode=int(owner.env.horizon)*int(a['updates_per_step']))")
    src = replace_once(src, old, new, "SB3_workspace/workflow.py replay configuration")
    old = ("            synthetic_samples_used=int(sum(nm)),real_samples_used=int(sum(nr)),**callback.diagnostic_counts,")
    new = ("            synthetic_samples_used=int(sum(nm)),real_samples_used=int(sum(nr)),\n"
           "            model_sample_draws_per_pool_item=(float(sum(nm)/max(len(owner.model_pool),1)) if mbpo else 0.0),\n"
           "            model_reuse_cap_per_episode=(float(rb.max_model_reuse_per_episode) if mbpo else 0.0),\n"
           "            **callback.diagnostic_counts,")
    return replace_once(src, old, new, "SB3_workspace/workflow.py replay diagnostics")

def transform_sb3_env(src):
    src = replace_once(
        src, "from mbpo.env.simulation_clock import CLOCK",
        "from mbpo.env.simulation_clock import CLOCK",
        "SB3_workspace/env.py shared clock import")
    return replace_once(
        src, "    base = physical.unwrapped\n",
        "    base = physical.unwrapped\n"
        "    if (CLOCK.weather_dt_s != int(interval_seconds)\n"
        "            or CLOCK.control_dt_s != int(interval_seconds)\n"
        "            or CLOCK.control_dt_s % CLOCK.integration_dt_s != 0):\n"
        "        raise ValueError('Geometry10 requires aligned 300 s weather/control intervals and an integer multirate integration grid')\n"
        "    if not bool(getattr(base, 'multirate_enabled', False)):\n"
        "        raise ValueError('Geometry10 production environment is not using the multirate physical integration path')\n",
        "SB3_workspace/env.py active multirate guard")

def transform_dataset(src):
    src = replace_once(
        src, "from .statistics import season,finite,clock_grid",
        "from .statistics import season,finite,clock_grid\nfrom mbpo.env.simulation_clock import CLOCK",
        "PV_experiments/representation/dataset.py clock import")
    src = replace_region(
        src, "def read_dataset(", "\n\ndef render_dataset",
        DATASET_FUNCTIONS, "def integrate_boundary_samples(",
        "PV_experiments/representation/dataset.py 196-boundary resource integration")
    old_heatmap = "    im=ax.imshow(mat.T,aspect='auto',origin='lower',interpolation='nearest',extent=[.5,366.5,8.75+.5/12,8.75+(x.shape[1]+.5)/12]);fig.colorbar(im,ax=ax,label='Mean GHI (W/m²)');"
    new_heatmap = ("    start_hour,start_minute=map(int,CLOCK.episode_start_utc.split(':'));start_hour+=start_minute/60.0\n"
                   "    im=ax.imshow(mat.T,aspect='auto',origin='lower',interpolation='nearest',extent=[.5,366.5,start_hour+.5*CLOCK.control_dt_h,start_hour+(x.shape[1]+.5)*CLOCK.control_dt_h]);fig.colorbar(im,ax=ax,label='Mean GHI (W/m²)');")
    src = replace_once(src, old_heatmap, new_heatmap,
                       "PV_experiments/representation/dataset.py heatmap clock")
    old_manifest = "    figs.finish();write_json(out/'dataset_manifest.json',dict(fingerprint=fingerprint,n_days=len(df),note='Original unperturbed NSRDB modelled weather; post-action episode window, not whole 24-hour daily totals. Calendar day is episode start date.'))"
    new_manifest = ("    figs.finish();write_json(out/'dataset_manifest.json',dict(fingerprint=fingerprint,n_days=len(df),clock_contract=CLOCK.contract(),irradiation_integration='trapezoid_on_196_native_5min_boundaries_v1',profile_grid='195 post-action response samples',weather_reconstruction_assumption=CLOCK.contract().get('weather_reconstruction'),note='Original unperturbed NSRDB modelled weather; complete 195 five-minute intervals integrated from 196 reconstructed native boundaries. Heatmap retains 195 post-action response samples. Calendar day is episode start date.'))")
    return replace_once(src, old_manifest, new_manifest,
                        "PV_experiments/representation/dataset.py aligned manifest")

def transform_statistics(src):
    old = "    return 8.75+(np.arange(horizon)+(0 if decision else 1))*CLOCK.control_dt_h, ('decision' if decision else 'response')"
    new = ("    start_hour,start_minute=map(int,CLOCK.episode_start_utc.split(':'))\n"
           "    start_hour+=start_minute/60.0\n"
           "    return start_hour+(np.arange(horizon)+(0 if decision else 1))*CLOCK.control_dt_h, ('decision' if decision else 'response')")
    return replace_once(src, old, new, "PV_experiments/representation/statistics.py trajectory clock")


def transform_model_validation(src):
    src = replace_once(
        src,
        "from mbpo.geometry10 import TAU, PANEL_AZ, SOLAR, angular_rmse_deg, hold_action\n",
        "from mbpo.geometry10 import TAU, PANEL_AZ, SOLAR, angular_rmse_deg, hold_action\n"
        "from mbpo.env.simulation_clock import CLOCK\n",
        "MBPO_workspace/workflows/06_model_validation.py clock import")
    old_keys = ('"model_holdout_stochastic_acceptance", "model_holdout_stochastic_reward_skill_vs_persistence", '
                '"model_holdout_stochastic_reward_rmse_kwh",')
    new_keys = ('"model_holdout_stochastic_acceptance", "model_holdout_min_acceptance_fraction", '
                '"model_holdout_stochastic_reward_skill_vs_persistence", '
                '"model_holdout_stochastic_reward_skill_bootstrap_lcb", '
                '"model_holdout_bootstrap_days", "model_selection_rows", "model_selection_scenarios", "model_acceptance_rows", "model_acceptance_scenarios", '
                '"model_acceptance_split_enabled", "model_acceptance_min_required_days", '
                '"model_sample_draws_per_pool_item", "model_reuse_cap_per_episode", '
                '"model_holdout_stochastic_reward_rmse_kwh",')
    src = replace_once(src, old_keys, new_keys,
                       "MBPO_workspace/workflows/06_model_validation.py training metrics")
    src = replace_once(
        src, "summary=dict(validation_schema=3,model_status='unfitted',",
        "summary=dict(validation_schema=4,clock_contract=CLOCK.contract(),model_status='unfitted',",
        "MBPO_workspace/workflows/06_model_validation.py unfitted summary clock")
    src = replace_once(
        src, '"validation_schema": 3,',
        '"validation_schema": 4,\n            "clock_contract": CLOCK.contract(),',
        "MBPO_workspace/workflows/06_model_validation.py fitted summary clock")
    return src


def transform_mc_evaluate(src):
    old = "        'scenario_protocol_sha256':split['protocol_sha256'],"
    new = ("        'scenario_protocol_sha256':split['protocol_sha256'],\n"
           "        'clock_contract':CLOCK.contract(),\n"
           "        'weather_sample_interval_s':CLOCK.weather_dt_s,\n"
           "        'decision_interval_s':CLOCK.control_dt_s,\n"
           "        'integration_interval_s':CLOCK.integration_dt_s,\n"
           "        'integration_substeps_per_decision':CLOCK.substeps,")
    return replace_once(src, old, new, "MC evaluation clock metadata")


def transform_convergence(src):
    src = replace_once(
        src,
        "from mbpo.env.trajectory_uncertainty import normalized_spec\n",
        "from mbpo.env.trajectory_uncertainty import normalized_spec, spec_fingerprint\n"
        "from mbpo.audit_support import runtime_identity, dataset_identity, sha_file\n",
        "geometry10_multirate_v1/verify_convergence.py provenance imports")
    selected = """def season_index(month):
    if month in (12, 1, 2):
        return 0  # winter
    if month in (3, 4, 5):
        return 1  # spring
    if month in (6, 7, 8):
        return 2  # summer
    return 3      # autumn


def selected_days(ids):
    # Six deterministic, evenly spaced training days per meteorological season.
    groups = {i: [] for i in range(4)}
    for sid in sorted(ids):
        groups[season_index(pd.Timestamp(sid).month)].append(sid)
    chosen = []
    for season_id in range(4):
        values = groups[season_id]
        if len(values) < 6:
            raise ValueError(
                f"Need at least six training days in season {season_id}; found {len(values)}")
        positions = np.linspace(0, len(values) - 1, 6, dtype=int)
        chosen.extend(values[int(i)] for i in positions)
    return chosen
"""
    src = replace_region(
        src, "def selected_days(", "\n\ndef main(",
        selected, "six deterministic, evenly spaced training days per season",
        "geometry10_multirate_v1/verify_convergence.py 24-day selection")
    src = replace_once(
        src,
        "    cfg=load_config(weather_uncertainty=normalized_spec(json.loads(Path(a.uncertainty_spec).read_text())))\n",
        "    spec=normalized_spec(json.loads(Path(a.uncertainty_spec).read_text()))\n"
        "    cfg=load_config(weather_uncertainty=spec)\n",
        "geometry10_multirate_v1/verify_convergence.py normalized spec")
    src = replace_once(
        src,
        "    days=a.scenario_ids or selected_days(train)\n"
        "    if not days or not set(days)<=train:raise ValueError('Convergence must use training partition only')",
        "    days=list(dict.fromkeys(a.scenario_ids or selected_days(train)))\n"
        "    if len(days)<24:raise ValueError('Convergence requires at least 24 distinct TRAIN days')\n"
        "    if not set(days)<=train:raise ValueError('Convergence must use training partition only')",
        "geometry10_multirate_v1/verify_convergence.py unique 24-day TRAIN set")
    src = replace_once(
        src, "    e=SACEnvironment(cfg.sac.eval_env);report=[]\n",
        "    e=SACEnvironment(cfg.sac.eval_env);report=[];weather_rows=[]\n",
        "geometry10_multirate_v1/verify_convergence.py weather coverage")
    src = replace_once(
        src,
        "            e.reset(scenario_id=sid,realization_id=a.draw);u=e.unwrapped\n",
        "            e.reset(scenario_id=sid,realization_id=a.draw);u=e.unwrapped\n"
        "            weather=u.weather_profile\n"
        "            ghi=np.asarray(weather['ghi'],dtype=float);dhi=np.asarray(weather['dhi'],dtype=float)\n"
        "            diffuse=float(np.sum(dhi)/max(np.sum(ghi),1e-12))\n"
        "            month=int(pd.Timestamp(sid).month)\n"
        "            weather_rows.append(dict(scenario_id=sid,year=int(pd.Timestamp(sid).year),season=season_index(month),diffuse_fraction=diffuse))\n",
        "geometry10_multirate_v1/verify_convergence.py per-day weather coverage")
    old_status = "    status=dict(clock=CLOCK.contract(),scenario_ids=days,draw=a.draw,tolerances="
    new_status = (
        "    root=Path(__file__).resolve().parents[1]\n"
        "    season_counts={str(q):int(sum(int(x['season'])==q for x in weather_rows)) for q in range(4)}\n"
        "    years=sorted({int(x['year']) for x in weather_rows})\n"
        "    diffuse_values=[float(x['diffuse_fraction']) for x in weather_rows if np.isfinite(x['diffuse_fraction'])]\n"
        "    coverage=dict(n_scenarios=len(set(days)),season_counts=season_counts,years=years,n_years=len(years),"
        "diffuse_fraction_min=min(diffuse_values) if diffuse_values else None,"
        "diffuse_fraction_max=max(diffuse_values) if diffuse_values else None,"
        "diffuse_fraction_range=(max(diffuse_values)-min(diffuse_values)) if diffuse_values else None)\n"
        "    status=dict(convergence_schema=2,clock=CLOCK.contract(),"
        "weather_reconstruction=CLOCK.contract().get('weather_reconstruction'),"
        "source_identity=runtime_identity(root,'physical'),dataset_identity=dataset_identity(root),"
        "uncertainty_spec_sha256=spec_fingerprint(spec),"
        "convergence_script_sha256=sha_file(Path(__file__)),"
        "scenario_ids=days,scenario_coverage=coverage,draw_ids=[int(a.draw)],draw=a.draw,tolerances="
    )
    src = replace_once(src, old_status, new_status,
                       "geometry10_multirate_v1/verify_convergence.py certified status")
    return src

def transform_preflight(src):
    src = replace_once(
        src,
        "    parser.add_argument('--out',default='outputs/monte_carlo_environment_audit.json')\n",
        "    parser.add_argument('--out',default='outputs/monte_carlo_environment_audit.json')\n"
        "    parser.add_argument('--convergence-report',default='multirate_convergence.json')\n",
        "physical preflight convergence-report argument")
    src = replace_once(
        src,
        "    from mbpo.env.trajectory_uncertainty import normalized_spec\n",
        "    from mbpo.env.trajectory_uncertainty import normalized_spec, spec_fingerprint\n"
        "    from mbpo.env.simulation_clock import CLOCK\n"
        "    from mbpo.audit_support import runtime_identity, dataset_identity, sha_file\n",
        "physical preflight clock/provenance imports")
    src = replace_once(
        src,
        "    cfg=load_config(weather_uncertainty=spec,require_data=True)\n",
        "    cfg=load_config(weather_uncertainty=spec,require_data=True)\n"
        "    if CLOCK.weather_dt_s != 300 or CLOCK.control_dt_s != 300 or CLOCK.control_dt_s % CLOCK.integration_dt_s:\n"
        "        raise RuntimeError('Invalid Geometry10 multirate clock: weather/control must be 300 s and integration must divide 300 s')\n"
        "    convergence_path=Path(args.convergence_report)\n"
        "    if not convergence_path.is_absolute(): convergence_path=repo_root/convergence_path\n"
        "    if not convergence_path.is_file(): raise RuntimeError('Missing expanded multirate convergence report; run geometry10_multirate_v1/verify_convergence.py first')\n"
        "    convergence=json.loads(convergence_path.read_text(encoding='utf-8'))\n"
        "    coverage=convergence.get('scenario_coverage',{})\n"
        "    season_counts=coverage.get('season_counts',{})\n"
        "    if convergence.get('convergence_schema') != 2: raise RuntimeError('Unsupported or legacy convergence report schema')\n"
        "    if convergence.get('installed_resolution_pass') is not True: raise RuntimeError('Installed integration resolution failed the convergence gate')\n"
        "    if convergence.get('clock') != CLOCK.contract(): raise RuntimeError('Convergence report clock differs from active production clock')\n"
        "    if convergence.get('reference_seconds') != 1: raise RuntimeError('Convergence report must use a 1 s reference')\n"
        "    expected_tolerances={'daily_relative':0.001,'step_p95_wh':0.05,'min_action_gap_wh':0.05}\n"
        "    if convergence.get('tolerances') != expected_tolerances: raise RuntimeError('Convergence report tolerances differ from the frozen protocol')\n"
        "    if len(set(convergence.get('scenario_ids',[]))) < 24 or int(coverage.get('n_scenarios',0)) < 24: raise RuntimeError('Convergence requires at least 24 distinct training days')\n"
        "    if int(coverage.get('n_years',0)) < 4 or any(int(season_counts.get(str(q),0)) < 6 for q in range(4)): raise RuntimeError('Convergence days must cover at least six days per season and four source years')\n"
        "    if convergence.get('draw_ids') is None or len(convergence.get('draw_ids',[])) < 1: raise RuntimeError('Convergence report has no uncertainty draw record')\n"
        "    if convergence.get('weather_reconstruction') != CLOCK.contract().get('weather_reconstruction'): raise RuntimeError('Convergence report uses a different weather reconstruction assumption')\n"
        "    if convergence.get('uncertainty_spec_sha256') != spec_fingerprint(spec): raise RuntimeError('Convergence report uses a different uncertainty specification')\n"
        "    if convergence.get('source_identity') != runtime_identity(repo_root,'physical'): raise RuntimeError('Convergence report was generated from different physical source code')\n"
        "    if convergence.get('dataset_identity') != dataset_identity(repo_root): raise RuntimeError('Convergence report was generated against different NSRDB data')\n"
        "    if convergence.get('convergence_script_sha256') != sha_file(repo_root/'geometry10_multirate_v1/verify_convergence.py'): raise RuntimeError('Convergence report was generated by a different convergence script')\n",
         "physical preflight convergence enforcement")
    src = replace_once(
        src,
        "    split=build_scenario_protocol(cfg.manifest,cfg.protocol)\n",
        "    split=build_scenario_protocol(cfg.manifest,cfg.protocol)\n"
        "    if not set(convergence.get('scenario_ids',[])).issubset(set(split['train_ids'])): raise RuntimeError('Convergence scenario set must be a subset of the frozen TRAIN partition')\n",
        "physical preflight TRAIN-only convergence scenarios")
    src = replace_once(
        src,
        "    u=env.unwrapped\n",
        "    u=env.unwrapped\n"
        "    if not bool(getattr(u,'multirate_enabled',False)): raise AssertionError('Physical preflight did not activate multirate integration')\n"
        "    if env.resolved_mdp.get('interval_physics') != CLOCK.contract(): raise AssertionError('Resolved MDP clock contract differs from the shared clock')\n",
        "physical preflight active multirate assertion")
    src = replace_once(
        src,
        "        obs,reward,done,info=env.step(action)\n",
        "        obs,reward,done,info=env.step(action)\n"
        "        nodes=np.asarray(info.get('integration_weather_nodes'),dtype=float)\n"
        "        if (info.get('integration_dt_s') != CLOCK.integration_dt_s\n"
        "                or info.get('control_dt_s') != CLOCK.control_dt_s\n"
        "                or nodes.ndim != 2 or nodes.shape[0] != CLOCK.substeps\n"
        "                or nodes.shape[1] < 6 or not np.isfinite(nodes).all()):\n"
        "            raise AssertionError('Step info does not match the active multirate integration grid')\n",
        "physical preflight per-step integration assertion")
    src = replace_once(
        src,
        "report={'status':'passed','observation_mode':MODE,'state_dim':STATE_DIM,'source':'real historical TRAIN day plus hypothetical uncertainty realizations',",
        "report={'status':'passed','observation_mode':MODE,'state_dim':STATE_DIM,'clock_contract':CLOCK.contract(),'multirate_active':True,'multirate_convergence_report_sha256':sha_file(convergence_path),'convergence_scenario_coverage':coverage,'source':'real historical TRAIN day plus hypothetical uncertainty realizations',",
        "physical preflight actual report provenance")
    src = replace_once(
        src,
        "report['audit_identity']={'runtime':runtime_identity(repo_root,'physical'),'dataset':dataset_identity(repo_root),'uncertainty':sha256(canonical(json.loads(Path(args.uncertainty_spec).read_text(encoding='utf-8'))))}",
        "report['audit_identity']={'runtime':runtime_identity(repo_root,'physical'),'dataset':dataset_identity(repo_root),'uncertainty':sha256(canonical(json.loads(Path(args.uncertainty_spec).read_text(encoding='utf-8')))),'clock_contract':CLOCK.contract(),'multirate_convergence_report_sha256':sha_file(convergence_path)}",
        "physical preflight audit identity")
    src = replace_once(
        src,
        "    print('PASS: 195 post-action 5-minute UTC transitions; replay, physics and net reward validated')",
        "    print(f'PASS: {CLOCK.horizon} post-action 5-minute UTC transitions; {CLOCK.substeps} physical midpoint nodes per decision; active multirate clock and convergence provenance validated')",
        "physical preflight status")
    return src

def transform_trajectories(src):
    old = ("    plan=dict(schema=2,stage=stage,scope=scope,days=days,draws=M,seeds=data['seeds'],fields=list(FIELDS),weather_fields=list(WEATHER),oracle_fields=list(ORACLE_FIELDS),methods=list(METHODS),action_semantics=ACTION_SEMANTICS,sources=data['sources'],collector_sha256=sha(Path(__file__)))")
    new = ("    plan=dict(schema=3,stage=stage,scope=scope,days=days,draws=M,seeds=data['seeds'],fields=list(FIELDS),weather_fields=list(WEATHER),oracle_fields=list(ORACLE_FIELDS),methods=list(METHODS),action_semantics=ACTION_SEMANTICS,clock_contract=CLOCK.contract(),sources=data['sources'],collector_sha256=sha(Path(__file__)))")
    src = replace_once(src, old, new, "trajectory collection plan clock")
    old_required = ("    required={'schema':2,'stage':stage,'scope':scope,'days':days,'draws':M,'seeds':data['seeds'],'fields':list(FIELDS),'weather_fields':list(WEATHER),'oracle_fields':list(ORACLE_FIELDS),'methods':list(METHODS),'action_semantics':ACTION_SEMANTICS,'sources':data['sources']}")
    new_required = ("    required={'schema':3,'stage':stage,'scope':scope,'days':days,'draws':M,'seeds':data['seeds'],'fields':list(FIELDS),'weather_fields':list(WEATHER),'oracle_fields':list(ORACLE_FIELDS),'methods':list(METHODS),'action_semantics':ACTION_SEMANTICS,'clock_contract':CLOCK.contract(),'sources':data['sources']}")
    return replace_once(src, old_required, new_required,
                        "trajectory renderer validates schema 3 clock contract")

def transform_train(src):
    src = replace_once(
        src, "from mbpo.audit_support import runtime_identity, dataset_identity, exclusive_lock\n",
        "from mbpo.audit_support import runtime_identity, dataset_identity, exclusive_lock, sha_file\n"
        "from mbpo.env.simulation_clock import CLOCK\n",
        "PV_experiments/train.py clock/convergence imports")
    old_identity = "identity={'runtime':runtime_identity(root,'physical'),'dataset':dataset_identity(root),'uncertainty':cfg['uncertainty_sha256']}"
    new_identity = ("identity={'runtime':runtime_identity(root,'physical'),'dataset':dataset_identity(root),"
                    "'uncertainty':cfg['uncertainty_sha256'],'clock_contract':CLOCK.contract(),"
                    "'multirate_convergence_report_sha256':sha_file(root/'multirate_convergence.json')}")
    src = replace_once(src, old_identity, new_identity,
                       "PV_experiments/train.py convergence-bound audit identity")
    old_verified = ("verified=(data.get('status')=='passed' and data.get('fixed_draw_replay') is True "
                    "and data.get('observation_mode')==MODE and data.get('state_dim')==STATE_DIM "
                    "and data.get('audit_identity')==identity)")
    new_verified = ("verified=(data.get('status')=='passed' and data.get('fixed_draw_replay') is True "
                    "and data.get('observation_mode')==MODE and data.get('state_dim')==STATE_DIM "
                    "and data.get('clock_contract')==CLOCK.contract() and data.get('multirate_active') is True "
                    "and data.get('multirate_convergence_report_sha256')==identity['multirate_convergence_report_sha256'] "
                    "and data.get('audit_identity')==identity)")
    return replace_once(src, old_verified, new_verified,
                        "PV_experiments/train.py strict physical preflight validation")

def transform_evaluate(src):
    src = replace_once(
        src, "from mbpo.audit_support import runtime_identity, dataset_identity\n",
        "from mbpo.audit_support import runtime_identity, dataset_identity\n"
        "from mbpo.env.simulation_clock import CLOCK\n",
        "PV_experiments/evaluate.py clock import")
    src = replace_once(
        src, "if d.get('validation_schema')!=3:",
        "if d.get('validation_schema')!=4 or d.get('clock_contract')!=CLOCK.contract():",
        "PV_experiments/evaluate.py model validation schema/clock")
    old = ("    if (info.get('scenario_protocol_sha256')!=split.get('protocol_sha256')\n"
           "          or info.get('n_available_days')!=expected_days):")
    new = ("    if (info.get('clock_contract')!=CLOCK.contract()\n"
           "          or info.get('scenario_protocol_sha256')!=split.get('protocol_sha256')\n"
           "          or info.get('n_available_days')!=expected_days):")
    return replace_once(src, old, new,
                        "PV_experiments/evaluate.py MC report clock validation")

def transform_core(src):
    src = replace_once(
        src,
        "                child_env['PV_AUDIT_EXPECTED_DATASET']=canonical(cfg['dataset_identity'])\n",
        "                child_env['PV_AUDIT_EXPECTED_DATASET']=canonical(cfg['dataset_identity'])\n"
        "                from mbpo.audit_support import sha_file\n"
        "                child_env['PV_AUDIT_EXPECTED_CONVERGENCE']=sha_file(root/'multirate_convergence.json')\n",
        "PV_experiments/core.py training environment convergence binding")
    src = replace_once(
        src, "meta.get('run_schema')!=2",
        "meta.get('run_schema')!=3",
        "PV_experiments/core.py run metadata schema")
    old_identity_block = (
        "        if identity is None or identity.get('runtime')!=cfg['training_runtime'] or any(identity.get('physics',{}).get(k)!=v for k,v in cfg['dataset_identity'].items()):\n"
        "            raise ValueError(f'Run source/dataset identity differs from frozen experiment: {d}')\n")
    new_identity_block = (
        "        if (identity is None or identity.get('runtime')!=cfg['training_runtime']\n"
        "                or any(identity.get('physics',{}).get(k)!=v for k,v in cfg['dataset_identity'].items())\n"
        "                or identity.get('convergence_report_sha256')!=meta.get('convergence_report_sha256')):\n"
        "            raise ValueError(f'Run source/dataset/convergence identity differs from frozen experiment: {d}')\n"
        "        if meta.get('convergence_report_sha256') is not None:\n"
        "            from mbpo.audit_support import sha_file\n"
        "            if meta.get('convergence_report_sha256') != sha_file(root/'multirate_convergence.json'):\n"
        "                raise ValueError(f'Run was trained under a different multirate convergence certificate: {d}')\n"
        "        resolved_path=d/'resolved_mdp.json'\n"
        "        if resolved_path.is_file() and meta.get('clock_contract') != read_json(resolved_path).get('interval_physics'):\n"
        "            raise ValueError(f'Run clock contract differs from its resolved MDP: {d}')\n")
    src = replace_once(src, old_identity_block, new_identity_block,
                       "PV_experiments/core.py strict convergence/clock run validation")
    src = replace_once(
        src,
        "shared=('scenario_protocol_sha256','resolved_mdp_sha256','shared_sac_config_sha256',",
        "shared=('scenario_protocol_sha256','resolved_mdp_sha256','shared_sac_config_sha256','clock_contract','convergence_report_sha256',",
        "PV_experiments/core.py paired run clock/convergence equality")
    return src

def transform_experiment_protocol(src):
    src = replace_once(src, '"run_schema": 2,', '"run_schema": 3,',
                       "experiment protocol run schema")
    return replace_once(
        src,
        '"resolved_mdp_sha256": canonical_json_sha256(resolved_mdp),',
        '"resolved_mdp_sha256": canonical_json_sha256(resolved_mdp),\n'
        '        "clock_contract": resolved_mdp.get("interval_physics"),\n'
        '        "convergence_report_sha256": os.environ.get("PV_AUDIT_EXPECTED_CONVERGENCE"),',
        "experiment protocol clock/convergence provenance")

def transform_audit_support(src):
    old = "identity = {'runtime':runtime_identity(), 'physics':resolved_mdp}"
    new = ("identity = {'runtime':runtime_identity(), 'physics':resolved_mdp, "
           "'convergence_report_sha256':os.environ.get('PV_AUDIT_EXPECTED_CONVERGENCE')}")
    return replace_once(src, old, new,
                        "audit support binds convergence certificate to checkpoint")

TRANSFORMS = [
    ("MBPO_workspace/src/ensemble_tools.py", transform_ensemble_tools),
    ("MBPO_workspace/src/dynamics.py", transform_dynamics),
    ("MBPO_workspace/src/config.py", transform_config),
    ("MBPO_workspace/src/trainer.py", transform_trainer),
    ("SB3_workspace/replay.py", transform_replay),
    ("SB3_workspace/workflow.py", transform_sb3_workflow),
    ("SB3_workspace/env.py", transform_sb3_env),
    ("PV_experiments/representation/dataset.py", transform_dataset),
    ("PV_experiments/representation/statistics.py", transform_statistics),
    ("MBPO_workspace/workflows/06_model_validation.py", transform_model_validation),
    ("MBPO_workspace/workflows/09_monte_carlo_evaluate.py", transform_mc_evaluate),
    ("geometry10_multirate_v1/verify_convergence.py", transform_convergence),
    ("PostProcessing_MC_patch/tools/verify_mc_environment.py", transform_preflight),
    ("PV_experiments/representation/trajectories.py", transform_trajectories),
    ("PV_experiments/evaluate.py", transform_evaluate),
    ("PV_experiments/train.py", transform_train),
    ("PV_experiments/core.py", transform_core),
    ("SAC_workspace/src/training/experiment_protocol.py", transform_experiment_protocol),
    ("mbpo/audit_support.py", transform_audit_support),
]


def git_head(root):
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True,
            stderr=subprocess.STDOUT).strip()
    except Exception as exc:
        fail(f"Could not read Git HEAD from {root}: {exc}")


def git_dirty_targets(root, targets):
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain", "--"] + list(targets),
            cwd=root, text=True, stderr=subprocess.STDOUT)
        return [line for line in out.splitlines() if line.strip()]
    except Exception as exc:
        fail(f"Could not inspect Git status: {exc}")


def add_test_file(root):
    rel = "MBPO_workspace/tests/test_corrective_revision.py"
    path = root / rel
    if path.exists():
        if path.read_text(encoding="utf-8") == NEW_TEST:
            return None
        fail(f"{rel} already exists with different content; move it before installing.")
    return NEW_TEST


def validate_python_source(rel, content):
    if not rel.endswith(".py"):
        return
    try:
        compile(content, rel, "exec")
    except SyntaxError as exc:
        fail(
            f"Generated Python source failed syntax preflight: {rel}: "
            f"{exc.msg} at line {exc.lineno}, column {exc.offset}. "
            "No files have been written."
        )


def build_plan(root):
    plan = {}
    for rel, transform in TRANSFORMS:
        old = read_text(root, rel)
        validate_python_source(rel, old)
        new = transform(old)
        validate_python_source(rel, new)
        if new != old:
            plan[rel] = (old, new)
    new_test = add_test_file(root)
    test_rel = "MBPO_workspace/tests/test_corrective_revision.py"
    if new_test is not None:
        validate_python_source(test_rel, new_test)
        plan[test_rel] = (None, new_test)
    elif (root / test_rel).is_file():
        validate_python_source(test_rel, read_text(root, test_rel))
    return plan


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".corrective_", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def apply_patch(root, plan):
    if not plan:
        print("Already applied: no source changes required.")
        return 0
    head = git_head(root)
    if head != BASE_COMMIT:
        fail(f"Wrong base commit: expected {BASE_COMMIT}, found {head}.")
    dirty = git_dirty_targets(root, plan.keys())
    if dirty:
        fail("Target files have local modifications. Commit/stash them first:\n" + "\n".join(dirty))

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_root = Path(__file__).resolve().parent / "backups" / stamp
    backup_root.mkdir(parents=True, exist_ok=False)
    manifest = {"patch": PATCH_VERSION, "base_commit": head, "created_utc": stamp, "files": {}}

    for rel, (old, new) in plan.items():
        path = root / rel
        existed = path.exists()
        manifest["files"][rel] = {
            "existed": existed,
            "sha256_before": sha256(old.encode()) if old is not None else None
        }
        if existed and old is not None:
            backup = backup_root / rel
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, backup)
        else:
            manifest["files"][rel]["created_by_patch"] = True

    (backup_root / "backup_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")

    written = []
    try:
        for rel, (old, new) in plan.items():
            atomic_write(root / rel, new)
            written.append(rel)
    except Exception:
        for rel in reversed(written):
            item = manifest["files"][rel]
            path = root / rel
            if item["existed"]:
                shutil.copy2(backup_root / rel, path)
            else:
                path.unlink(missing_ok=True)
        raise

    print(f"{PATCH_VERSION} applied: {len(plan)} files changed; "
          "weather/control remain 300 s; integration resolution is unchanged until convergence certification.")
    print(f"Backups: {backup_root}")
    return len(plan)


def rollback(root):
    backup_base = Path(__file__).resolve().parent / "backups"
    if not backup_base.is_dir():
        fail("No patch backup directory exists.")
    backups = sorted(p for p in backup_base.iterdir() if p.is_dir())
    if not backups:
        fail("No patch backup is available.")
    folder = backups[-1]
    manifest_path = folder / "backup_manifest.json"
    if not manifest_path.is_file():
        fail(f"Backup manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel, item in manifest["files"].items():
        target = root / rel
        if item["existed"]:
            backup = folder / rel
            if not backup.is_file():
                fail(f"Backup file missing: {backup}")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(backup, target)
        else:
            target.unlink(missing_ok=True)
    print(f"Rolled back {len(manifest['files'])} files from {folder}")
    return len(manifest["files"])


def verify(root):
    test = root / "MBPO_workspace/tests/test_corrective_revision.py"
    if not test.is_file():
        fail("Corrective test file is missing; apply the patch first.")
    return subprocess.call(
        [sys.executable, "-m", "pytest", "-q", str(test)], cwd=root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".", help="Repository root")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("--apply", action="store_true")
    action.add_argument("--rollback", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if not (root / "mbpo/env/simulation_clock.py").is_file():
        fail(f"Not a repository root: {root}")
    if args.rollback:
        rollback(root)
        return 0
    head = git_head(root)
    if head != BASE_COMMIT:
        fail(f"Wrong base commit: expected {BASE_COMMIT}, found {head}.")
    plan = build_plan(root)
    if args.check:
        if plan:
            print(f"Preflight passed. {len(plan)} files would change:")
            for rel in plan:
                print("  " + rel)
        else:
            print("Preflight passed: corrective patch is already installed.")
        return 0
    apply_patch(root, plan)
    if args.verify:
        return verify(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
