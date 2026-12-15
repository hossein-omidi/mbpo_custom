#!/usr/bin/env python3
"""Enhanced, read-only SAC diagnostic for the mbpo_custom RNN branch.

Run from the repository root:
    python pv_sac_enhanced_diagnostic_v2.py

The script discovers one representative completed multi-day SAC run and one
representative completed two-day SAC run, when available. It reads episode and
evaluation CSV/JSON outputs, reconstructs the logged FIFO replay window, audits
weather features and NSRDB Fill Flag codes, and creates tables/figures plus a ZIP.

Safety / scope:
- SAC diagnostics only; no MBPO training or model-rollout analysis.
- Does NOT start training, evaluate a simulator, run pytest, or modify configs.
- Does NOT load .pt/latest.pt/policy snapshots or include checkpoints in output.
- Does NOT change any source, checkpoint, replay buffer, or existing result.
- Critic-grid statistics are diagnostics of the recorded online critic surface,
  not a physical-optimality certificate or Q calibration against Monte Carlo returns.
- Training actor_std is the logged mean exp(log_std) before tanh squashing;
  it is not the standard deviation of executed physical orientations.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import sys
import traceback
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
except Exception as exc:  # pragma: no cover - environment diagnostic
    print("ERROR: this script requires numpy and pandas in the pv-experiment environment.")
    print(f"Import error: {type(exc).__name__}: {exc}")
    raise SystemExit(2)

VERSION = "2.1.0"
SKIP_DIRS = {
    ".git", ".hg", ".svn", "__pycache__", ".pytest_cache", ".mypy_cache",
    ".venv", "venv", "envs", "node_modules", "site-packages", "dist", "build",
    "wandb", "tensorboard", "ray_tmp", ".idea", ".vscode",
}
METRIC_COLUMNS = [
    "critic_loss", "actor_loss", "alpha_loss", "entropy", "actor_std",
    "q_mean", "target_mean", "critic_grad_norm", "actor_grad_norm", "alpha",
]
ENERGY_COLUMNS = ["return_kwh", "gross_energy_kwh", "movement_cost_kwh"]
MOTION_COLUMNS = [
    "tilt_travel_deg", "azimuth_travel_deg", "total_direction_reversals",
    "mean_daylight_solar_misalignment_deg", "dni_weighted_solar_misalignment_deg",
]


def now_stamp() -> str:
    return datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")


def json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def read_json(path: Path, default=None):
    if not path or not path.is_file():
        return {} if default is None else default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {} if default is None else default


def write_csv(path: Path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    if frame is None:
        return
    if isinstance(frame, list):
        frame = pd.DataFrame(frame)
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return
    frame.to_csv(path, index=False, encoding="utf-8")


def find_repo_root(start: Path) -> Path | None:
    for candidate in [start.resolve(), *start.resolve().parents]:
        if (candidate / "SAC_workspace").is_dir() and (candidate / "SB3_workspace").is_dir():
            return candidate
    return None


def rel(path: Path | None, root: Path) -> str | None:
    if path is None:
        return None
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except Exception:
        return str(path)


def read_csv_safe(path: Path):
    try:
        return pd.read_csv(path, low_memory=False)
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def ancestor_experiment(run_dir: Path, root: Path) -> Path | None:
    current = run_dir.resolve()
    for _ in range(6):
        if (current / "experiment.json").is_file():
            return current
        if current == root or current.parent == current:
            break
        current = current.parent
    return None


def load_candidate(run_dir: Path, root: Path) -> dict:
    meta = read_json(run_dir / "run_metadata.json")
    cfg = read_json(run_dir / "config.json")
    split = read_json(run_dir / "scenario_split.json")
    identity = read_json(run_dir / "training_identity.json")
    exp_dir = ancestor_experiment(run_dir, root)
    experiment = read_json(exp_dir / "experiment.json") if exp_dir else {}
    focus = (split.get("training_blocks") or {}).get("focus_ids")
    selected = experiment.get("selected_days")
    if isinstance(selected, list) and len(selected) == 2:
        family = "two_day"
    elif isinstance(focus, list) and len(focus) == 2:
        family = "two_day"
    elif "two_day_sac" in str(run_dir).lower():
        family = "two_day"
    elif len(split.get("train_ids", [])) > 2:
        family = "multiday"
    else:
        family = "unknown"
    algorithm = str(meta.get("algorithm", "")).lower()
    if algorithm and algorithm != "sac":
        family = "non_sac"
    episodes_path = run_dir / "episodes.csv"
    episode_count = 0
    try:
        # Read only the header + row count efficiently; pandas will read it later.
        with episodes_path.open("r", encoding="utf-8", errors="replace") as f:
            episode_count = max(0, sum(1 for _ in f) - 1)
    except Exception:
        pass
    final_epoch = int(meta.get("final_epoch") or episode_count or 0)
    status = str(meta.get("training_status", meta.get("status", "unknown"))).lower()
    try:
        mtime = episodes_path.stat().st_mtime
    except Exception:
        mtime = 0.0
    completeness = sum([
        int((run_dir / "run_metadata.json").is_file()),
        int((run_dir / "config.json").is_file()),
        int((run_dir / "scenario_split.json").is_file()),
        int((run_dir / "resolved_mdp.json").is_file()),
        int((run_dir / "training_identity.json").is_file()),
        int((run_dir / "periodic_evaluation" / "evaluations.csv").is_file()),
    ])
    return {
        "run_dir": run_dir.resolve(), "experiment_dir": exp_dir,
        "family": family, "algorithm": algorithm or "unknown", "status": status,
        "final_epoch": final_epoch, "episodes_logged": episode_count,
        "seed": meta.get("seed"), "mtime": mtime, "completeness": completeness,
        "metadata": meta, "config": cfg, "split": split, "identity": identity,
        "experiment": experiment,
    }


def discover_candidates(root: Path) -> list[dict]:
    outputs = root / "outputs"
    if not outputs.is_dir():
        return []
    found = []
    for current, dirs, files in os.walk(outputs):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        if "episodes.csv" not in files:
            continue
        run_dir = Path(current)
        try:
            item = load_candidate(run_dir, root)
            if item["family"] in ("two_day", "multiday") and item["algorithm"] in ("sac", "unknown"):
                found.append(item)
        except Exception:
            continue
    return found


def choose_representatives(candidates: list[dict]) -> dict:
    chosen = {}
    for family in ("multiday", "two_day"):
        rows = [x for x in candidates if x["family"] == family]
        if not rows:
            continue
        # Prefer completed runs, then the largest verified logged episode count,
        # then newest episode log. This avoids selecting a recent 50-episode smoke
        # run when a completed 800-episode two-day run is also present.
        rows.sort(key=lambda x: (
            x["status"] == "completed", x["episodes_logged"], x["final_epoch"],
            x["mtime"], x["completeness"]
        ), reverse=True)
        chosen[family] = rows[0]
    return chosen


def numeric_series(frame: pd.DataFrame, column: str):
    if column not in frame.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(frame[column], errors="coerce")


def finite_summary(values) -> dict:
    x = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0, "mean": None, "sd": None, "median": None, "p05": None, "p95": None}
    return {
        "n": int(len(x)), "mean": float(np.mean(x)),
        "sd": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
        "median": float(np.median(x)), "p05": float(np.quantile(x, .05)),
        "p95": float(np.quantile(x, .95)),
    }


def get_algo_config(cfg: dict) -> dict:
    return cfg.get("algo", {}) if isinstance(cfg.get("algo"), dict) else {}


def get_horizon(candidate: dict, episodes: pd.DataFrame) -> int | None:
    meta, cfg = candidate["metadata"], candidate["config"]
    resolved = read_json(candidate["run_dir"] / "resolved_mdp.json")
    value = meta.get("horizon") or resolved.get("horizon")
    if value is None:
        train_env = cfg.get("train_env", {})
        periods = train_env.get("periods")
        if periods is not None:
            value = int(periods) - 1
    if value is None and "env_steps" in episodes and len(episodes) > 1:
        d = pd.to_numeric(episodes.env_steps, errors="coerce").diff().dropna()
        if len(d):
            value = int(d.mode().iloc[0])
    return int(value) if value is not None else None


def analyze_episodes(candidate: dict, outdir: Path) -> dict:
    run_dir = candidate["run_dir"]
    path = run_dir / "episodes.csv"
    frame = pd.read_csv(path, low_memory=False)
    if frame.empty:
        return {"status": "empty", "episodes": 0}
    for col in frame.columns:
        if col not in ("scenario_id", "weather_uncertainty_enabled"):
            try:
                frame[col] = pd.to_numeric(frame[col])
            except (TypeError, ValueError):
                pass
    horizon = get_horizon(candidate, frame)
    algo = get_algo_config(candidate["config"])
    meta = candidate["metadata"]
    start_steps = int(algo.get("start_steps", 0) or 0)
    updates_per_step = int(algo.get("updates_per_step", 1) or 1)
    batch_size = algo.get("batch_size")
    replay_size = algo.get("replay_size")

    checks = {}
    if "epoch" in frame:
        epoch = pd.to_numeric(frame.epoch, errors="coerce")
        checks["epoch_contiguous_from_one"] = bool(np.array_equal(epoch.to_numpy(), np.arange(1, len(frame) + 1)))
    else:
        epoch = pd.Series(np.arange(1, len(frame) + 1))
        checks["epoch_column_present"] = False
    if "env_steps" in frame and horizon:
        env_steps = pd.to_numeric(frame.env_steps, errors="coerce")
        diffs = env_steps.diff().dropna()
        checks["env_steps_increment_matches_horizon"] = bool(len(diffs) == 0 or np.all(diffs.to_numpy() == horizon))
        checks["final_env_steps_matches_metadata"] = bool(
            not meta.get("final_env_steps") or int(env_steps.iloc[-1]) == int(meta["final_env_steps"])
        )
    else:
        env_steps = pd.Series(np.arange(1, len(frame) + 1) * (horizon or 1))
        checks["env_steps_increment_matches_horizon"] = None

    if {"gross_energy_kwh", "movement_cost_kwh", "return_kwh"} <= set(frame.columns):
        gross = pd.to_numeric(frame.gross_energy_kwh, errors="coerce")
        move = pd.to_numeric(frame.movement_cost_kwh, errors="coerce")
        ret = pd.to_numeric(frame.return_kwh, errors="coerce")
        residual = ret - (gross - move)
        checks["return_equals_gross_minus_movement_within_1e-8"] = bool(
            residual.notna().any() and np.nanmax(np.abs(residual.to_numpy())) <= 1e-8
        )
        frame["energy_accounting_residual_kwh"] = residual

    if "updates" in frame and horizon:
        updates = pd.to_numeric(frame.updates, errors="coerce")
        update_delta = updates.diff()
        expected_total = np.maximum(0, env_steps.to_numpy(dtype=float) - start_steps) * updates_per_step
        expected_total = np.floor(expected_total + 1e-9)
        checks["updates_match_sb3_learning_starts_formula"] = bool(
            np.allclose(updates.to_numpy(dtype=float), expected_total, rtol=0, atol=1)
        ) if start_steps >= 0 else None
        frame["updates_delta"] = update_delta
        frame["updates_per_episode"] = update_delta
    else:
        checks["updates_match_sb3_learning_starts_formula"] = None

    # Rolling curves are descriptive; they are not used as a pass/fail criterion.
    for col in ENERGY_COLUMNS + METRIC_COLUMNS + MOTION_COLUMNS:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
            frame[f"{col}_rolling50"] = frame[col].rolling(50, min_periods=5).mean()
            frame[f"{col}_rolling100"] = frame[col].rolling(100, min_periods=10).mean()

    metric_summary = {}
    for col in METRIC_COLUMNS + ENERGY_COLUMNS + MOTION_COLUMNS:
        if col in frame.columns:
            metric_summary[col] = finite_summary(frame[col])
            metric_summary[col]["finite_fraction"] = float(pd.to_numeric(frame[col], errors="coerce").notna().mean())
            first = pd.to_numeric(frame[col], errors="coerce").first_valid_index()
            metric_summary[col]["first_finite_epoch"] = int(frame.loc[first, "epoch"]) if first is not None and "epoch" in frame else (int(first + 1) if first is not None else None)

    day_summary = None
    if "scenario_id" in frame:
        group_cols = [c for c in ["return_kwh", "gross_energy_kwh", "movement_cost_kwh", "alpha", "critic_loss", "actor_loss", "entropy", "actor_std", "q_mean", "target_mean", "critic_grad_norm", "actor_grad_norm", "tilt_travel_deg", "azimuth_travel_deg", "total_direction_reversals", "mean_daylight_solar_misalignment_deg"] if c in frame]
        if group_cols:
            day_summary = frame.groupby("scenario_id", dropna=False)[group_cols].agg(["count", "mean", "std", "min", "max"])
            day_summary.columns = [f"{a}_{b}" for a, b in day_summary.columns]
            day_summary = day_summary.reset_index()
            write_csv(outdir / f"{candidate['family']}_episode_by_day.csv", day_summary)

    write_csv(outdir / f"{candidate['family']}_episodes_enriched.csv", frame)

    # Useful integrity/learning diagnostics, with cautious interpretation.
    q_gap = None
    if {"q_mean", "target_mean"} <= set(frame.columns):
        q_gap = pd.to_numeric(frame.q_mean, errors="coerce") - pd.to_numeric(frame.target_mean, errors="coerce")
    report = {
        "status": "ok", "run_dir": str(run_dir), "episodes": int(len(frame)),
        "horizon": horizon, "final_epoch": int(frame.epoch.iloc[-1]) if "epoch" in frame else len(frame),
        "final_env_steps": int(env_steps.iloc[-1]) if len(env_steps) and np.isfinite(env_steps.iloc[-1]) else None,
        "final_updates": int(pd.to_numeric(frame.updates, errors="coerce").iloc[-1]) if "updates" in frame else None,
        "start_steps": start_steps, "updates_per_step": updates_per_step,
        "batch_size": batch_size, "replay_size_transitions": replay_size,
        "checks": checks, "metric_summary": metric_summary,
        "q_mean_minus_target_mean": finite_summary(q_gap) if q_gap is not None else None,
        "distinct_training_days": int(frame.scenario_id.nunique()) if "scenario_id" in frame else None,
        "episodes_per_day": finite_summary(frame.groupby("scenario_id").size()) if "scenario_id" in frame else None,
        "interpretation_notes": [
            "Episode losses and gradient norms are averages over SB3 optimizer calls recorded during each episode, not independent samples.",
            "actor_std is the mean exp(log_std) before tanh squashing; it is not physical-angle standard deviation.",
            "q_mean and target_mean are batch-level diagnostics. Their difference is not a calibrated prediction error because they are not paired held-out Monte Carlo returns.",
            "A lower critic loss does not by itself establish better policy performance.",
            "Within-day return SD mixes weather-realization and stochastic-policy effects when weather uncertainty is enabled.",
        ],
    }
    return report


def replay_counts(sequence: list[str], horizon: int, capacity: int, train_ids: list[str]) -> dict:
    total = len(sequence) * horizon
    left = max(0, total - capacity)
    counts = Counter()
    for i, sid in enumerate(sequence):
        a, b = i * horizon, (i + 1) * horizon
        overlap = max(0, min(b, total) - max(a, left))
        if overlap:
            counts[str(sid)] += int(overlap)
    values = np.asarray([counts.get(str(s), 0) for s in train_ids], dtype=float)
    probs = values / values.sum() if values.sum() else np.zeros_like(values)
    positive = probs[probs > 0]
    entropy = float(-np.sum(positive * np.log(positive))) if len(positive) else 0.0
    target = np.full(len(train_ids), 1.0 / len(train_ids)) if train_ids else np.asarray([])
    tvd = float(0.5 * np.abs(probs - target).sum()) if len(probs) else None
    return {
        "capacity_transitions": int(capacity), "active_transitions": int(min(total, capacity)),
        "unique_days_retained": int(np.count_nonzero(values)), "training_days": int(len(train_ids)),
        "coverage_fraction": float(np.count_nonzero(values) / len(train_ids)) if train_ids else None,
        "days_missing": int(len(train_ids) - np.count_nonzero(values)),
        "min_transitions_per_day": int(values.min()) if len(values) else None,
        "max_transitions_per_day": int(values.max()) if len(values) else None,
        "uniform_day_tvd": tvd,
        "effective_number_of_days": float(np.exp(entropy)),
        "transitions_by_day": {str(k): int(v) for k, v in counts.items()},
    }


def analyze_schedule_replay(candidate: dict, episodes: pd.DataFrame, horizon: int, forecast_to: int = 8000) -> dict:
    split = candidate["split"]
    train_ids = list(map(str, split.get("train_ids", [])))
    if not train_ids or "scenario_id" not in episodes or not horizon:
        return {"status": "unavailable", "reason": "Missing split, scenario_id, or horizon."}
    actual = episodes.scenario_id.astype(str).tolist()
    seed = int(candidate["metadata"].get("seed", 0) or 0)
    blocks = split.get("training_blocks") or {}
    focus_ids = blocks.get("focus_ids")
    rehearsal_episodes = int(blocks.get("rehearsal_episodes", 0) or 0)
    if isinstance(focus_ids, list) and focus_ids and rehearsal_episodes == 0:
        coverage_ids = list(map(str, focus_ids))
        coverage_basis = "saved focus_ids (no rehearsal episodes); full-catalogue coverage is reported separately"
    else:
        coverage_ids = train_ids
        coverage_basis = "full TRAIN catalogue (scheduler may sample rehearsal days)"
    schedule_report = {"status": "not_reconstructed", "mode": blocks.get("mode"), "mismatch_count": None}
    future_sequence = None
    if blocks:
        try:
            from SAC_workspace.src.training.experiment_protocol import DayBlockSchedule
            schedule = DayBlockSchedule(split, seed)
            expected = [str(schedule.at(i)[0]) for i in range(len(actual))]
            mismatches = [i for i, (a, b) in enumerate(zip(actual, expected)) if a != b]
            schedule_report = {
                "status": "passed" if not mismatches else "failed",
                "mode": blocks.get("mode"), "seed": seed,
                "episodes_compared": min(len(actual), len(expected)),
                "mismatch_count": len(mismatches),
                "first_mismatches": [{"episode": i + 1, "logged": actual[i], "expected": expected[i]} for i in mismatches[:10]],
                "logged_episode_counts_by_day": {str(k): int(v) for k, v in Counter(actual).items()},
                "scheduled_focus_ids": list(map(str, focus_ids)) if isinstance(focus_ids, list) else None,
                "rehearsal_episodes_per_block": rehearsal_episodes,
            }
            future_sequence = [str(schedule.at(i)[0]) for i in range(max(len(actual), forecast_to))]
        except Exception as exc:
            schedule_report = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}
    else:
        schedule_report["reason"] = "No saved training_blocks in scenario_split.json; exact deterministic reconstruction skipped."

    algo = get_algo_config(candidate["config"])
    capacity = algo.get("replay_size")
    try:
        capacity = int(capacity) if capacity is not None else None
    except Exception:
        capacity = None
    total_steps = int(pd.to_numeric(episodes.get("env_steps", pd.Series([len(actual) * horizon])), errors="coerce").iloc[-1])
    known_start = int(pd.to_numeric(episodes.get("env_steps", pd.Series([horizon])), errors="coerce").iloc[0]) - horizon
    history_transitions = total_steps - max(0, known_start)
    replay_report = {"status": "unavailable", "reason": "Replay size is not present in the frozen algo configuration."}
    if capacity:
        if history_transitions >= min(capacity, total_steps):
            primary = replay_counts(actual, horizon, capacity, coverage_ids)
            full_catalogue = replay_counts(actual, horizon, capacity, train_ids)
            replay_report = {"status": "reconstructed_from_complete_logged_fifo_window", **primary,
                             "coverage_basis": coverage_basis,
                             "full_train_catalogue_reference": {k: v for k, v in full_catalogue.items() if k != "transitions_by_day"}}
        else:
            replay_report = {"status": "insufficient_history", "capacity_transitions": capacity,
                             "known_logged_transitions": history_transitions,
                             "reason": "episodes.csv does not cover the complete active FIFO window."}

    forecast_rows = []
    if future_sequence is not None:
        capacities = sorted(set([int(capacity)] if capacity else [] ) | {500000, 1000000, len(train_ids) * horizon, 2 * len(train_ids) * horizon})
        checkpoints = sorted(set([len(actual), 6000, 7560, 8000, forecast_to]))
        for ep in checkpoints:
            if ep < 1 or ep > len(future_sequence):
                continue
            for cap in capacities:
                item = replay_counts(future_sequence[:ep], horizon, cap, coverage_ids)
                full_item = replay_counts(future_sequence[:ep], horizon, cap, train_ids)
                forecast_rows.append({k: v for k, v in item.items() if k != "transitions_by_day"} | {
                    "episodes": ep, "coverage_basis": coverage_basis,
                    "full_train_catalogue_coverage_fraction": full_item.get("coverage_fraction")})
    return {"schedule": schedule_report, "replay_final": replay_report,
            "future_fifo_forecast": forecast_rows,
            "caveat": "FIFO replay is reconstructed from logged episode order and the configured capacity; the actual serialized replay array is not loaded or inspected."}


def find_manifest(root: Path, config: dict) -> Path | None:
    candidates = []
    train_env = config.get("train_env", {}) if isinstance(config, dict) else {}
    raw = train_env.get("manifest") or config.get("manifest")
    if raw:
        p = Path(str(raw))
        candidates.extend([p if p.is_absolute() else root / p, root / "data" / "pv_weather" / "nsrdb" / p.name])
    candidates.extend([
        root / "data/pv_weather/nsrdb/newyork_multiyear_manifest.json",
        root / "data/pv_weather/nsrdb/newyork_manifest.json",
        root / "newyork_multiyear_manifest.json",
    ])
    for p in candidates:
        if p.is_file():
            return p.resolve()
    for p in root.rglob("*manifest*.json"):
        if any(x in p.parts for x in SKIP_DIRS):
            continue
        if "newyork" in p.name.lower() and "weather" not in p.name.lower():
            return p.resolve()
    return None


def resolve_weather_file(root: Path, data_dir: Path, raw: str, year: int):
    raw_path = Path(str(raw))
    candidates = []
    if raw_path.is_absolute():
        candidates.append(raw_path)
    candidates.extend([root / raw_path, data_dir / raw_path.name,
                       root / "data/pv_weather/nsrdb" / raw_path.name,
                       root / "data/pv_weather/nsrdb" / f"newyork_{year}_5min.csv",
                       root / "data/pv_weather/nsrdb" / f"newyork_{year}_5min.zip",
                       data_dir / f"newyork_{year}_5min.zip"])
    for p in candidates:
        if p.is_file():
            return p.resolve()
    basename = raw_path.name or f"newyork_{year}_5min.csv"
    # Some users store the annual NSRDB CSV inside a ZIP archive.
    for current, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in files:
            if not name.lower().endswith(".zip"):
                continue
            zpath = Path(current) / name
            try:
                with zipfile.ZipFile(zpath) as zf:
                    if any(Path(member).name == basename for member in zf.namelist()):
                        return zpath.resolve()
            except Exception:
                continue
    for current, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        if basename in files:
            return (Path(current) / basename).resolve()
    return None


def read_fill_flag_codebook(path: Path) -> dict:
    """Read NSRDB's two metadata rows to map numeric Fill Flag codes to labels."""
    try:
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as zf:
                names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
                member = next((n for n in names if path.stem in Path(n).stem), names[0])
                with zf.open(member) as raw:
                    lines = [next(raw).decode("utf-8-sig", errors="replace"), next(raw).decode("utf-8-sig", errors="replace")]
        else:
            with path.open("r", encoding="utf-8-sig", errors="replace") as raw:
                lines = [next(raw), next(raw)]
        header = next(csv.reader([lines[0]]))
        labels = next(csv.reader([lines[1]]))
        mapping = {}
        for col, label in zip(header, labels):
            match = re.match(r"^\s*Fill Flag\s+(\d+)\s*$", str(col))
            if match:
                mapping[str(int(match.group(1)))] = ("N/A (no flag)" if str(label).strip().upper() == "N/A" else str(label).strip())
        return mapping
    except Exception:
        return {}


def read_nsrdb_source(path: Path):
    wanted = {"Year", "Month", "Day", "Hour", "Minute", "GHI", "DHI", "DNI",
              "Clearsky GHI", "Cloud Type", "Fill Flag", "Temperature", "Wind Speed",
              "Relative Humidity", "Surface Albedo", "Albedo"}
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not names:
                raise ValueError(f"No CSV member in {path.name}")
            member = next((n for n in names if str(path.stem) in Path(n).stem), names[0])
            frame = pd.read_csv(zf.open(member), skiprows=2, usecols=lambda c: str(c).strip() in wanted, low_memory=False)
    else:
        frame = pd.read_csv(path, skiprows=2, usecols=lambda c: str(c).strip() in wanted, low_memory=False)
    frame.columns = [str(c).strip() for c in frame.columns]
    required = ["Year", "Month", "Day", "Hour", "Minute", "GHI", "DHI", "DNI", "Clearsky GHI", "Fill Flag"]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    for col in frame.columns:
        if col not in ("datetime",):
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=["Year", "Month", "Day", "Hour", "Minute"])
    frame["datetime"] = pd.to_datetime({
        "year": frame.Year.astype(int), "month": frame.Month.astype(int),
        "day": frame.Day.astype(int), "hour": frame.Hour.astype(int),
        "minute": frame.Minute.astype(int),
    }, utc=True, errors="coerce")
    return frame.dropna(subset=["datetime"])


def role_for(sid: str, split: dict) -> str:
    for role, key in (("train", "train_ids"), ("validation", "validation_ids"), ("test", "test_ids")):
        if sid in set(map(str, split.get(key, []))):
            return role
    return "unassigned"


def audit_weather(root: Path, candidate: dict, output_dir: Path) -> tuple[dict, pd.DataFrame | None, pd.DataFrame | None]:
    manifest_path = find_manifest(root, candidate["config"])
    if not manifest_path:
        # Reuse an existing daily weather feature export if raw source data is not present.
        prior = sorted((root / "outputs" / "diagnostics").glob("**/daily_weather_features.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
        if prior:
            try:
                features = pd.read_csv(prior[0])
                return ({"status": "reused_existing_feature_export", "source": rel(prior[0], root),
                         "fill_flag_code_audit": "unavailable_without_raw_NSRDB"}, features, None)
            except Exception:
                pass
        return {"status": "unavailable", "reason": "NSRDB manifest not found."}, None, None

    manifest = read_json(manifest_path)
    rows = manifest.get("scenarios", [])
    if not rows:
        return {"status": "failed", "reason": "Manifest contains no scenarios."}, None, None
    data_dir = manifest_path.parent
    env_cfg = candidate["config"].get("train_env", {})
    episode_cfg = manifest.get("episode", {})
    start_time = str(env_cfg.get("start_time") or episode_cfg.get("start_time") or "08:45")
    freq = str(env_cfg.get("freq") or episode_cfg.get("freq") or "5min")
    tz = str(env_cfg.get("tz") or episode_cfg.get("tz") or "UTC")
    periods = int(env_cfg.get("periods") or episode_cfg.get("periods") or 196)
    try:
        interval_hours = pd.Timedelta(freq).total_seconds() / 3600.0
    except Exception:
        interval_hours = 5.0 / 60.0

    year_files = {}
    for row in rows:
        year = int(row.get("source_year", row.get("year")))
        raw = row.get("file_path") or row.get("year_file") or f"newyork_{year}_5min.csv"
        year_files.setdefault(year, str(raw))
    frames, missing = [], []
    codebooks_by_year = {}
    for year, raw in sorted(year_files.items()):
        path = resolve_weather_file(root, data_dir, raw, year)
        if path is None:
            missing.append({"year": year, "file": raw, "reason": "not found"})
            continue
        try:
            x = read_nsrdb_source(path)
            x["source_year"] = year
            frames.append(x)
            codebooks_by_year[str(year)] = read_fill_flag_codebook(path)
        except Exception as exc:
            missing.append({"year": year, "file": str(path), "reason": f"{type(exc).__name__}: {exc}"})
    if not frames:
        return {"status": "unavailable", "missing_files": missing}, None, None
    weather = pd.concat(frames, ignore_index=True).sort_values("datetime").drop_duplicates("datetime")
    wi = weather.set_index("datetime")
    feature_rows, fill_long = [], []
    global_counts = Counter(); daylight_counts = Counter()
    window_observation_total = 0; window_daylight_total = 0
    for row in rows:
        sid = str(row.get("scenario_id") or row.get("date") or "")
        date_text = str(row.get("date") or sid[:10])
        try:
            start = pd.Timestamp(f"{date_text} {start_time}", tz=tz).tz_convert("UTC")
        except Exception:
            start = pd.Timestamp(f"{date_text} {start_time}", tz="UTC")
        times = pd.date_range(start, periods=periods, freq=freq)
        if not times.isin(wi.index).all():
            continue
        x = wi.loc[times].iloc[1:]
        if len(x) != periods - 1:
            continue
        ghi = x.GHI.to_numpy(float); dhi = x.DHI.to_numpy(float); dni = x.DNI.to_numpy(float)
        cghi = x["Clearsky GHI"].to_numpy(float); daylight = cghi > 50.0
        ghi_energy = float(np.nansum(ghi) * interval_hours / 1000.0)
        dghi = float(np.nansum(ghi[daylight])); ddhi = float(np.nansum(dhi[daylight])); dcghi = float(np.nansum(cghi[daylight]))
        diffuse = ddhi / dghi if dghi > 1.0 else np.nan
        clearness = dghi / dcghi if dcghi > 1.0 else np.nan
        ramp_mask = daylight[:-1] & daylight[1:]
        ramps = np.abs(np.diff(ghi)[ramp_mask]) if len(ghi) > 1 else np.asarray([])
        fill = x["Fill Flag"].to_numpy(float)
        fill_day = fill[daylight]
        window_observation_total += int(len(fill))
        window_daylight_total += int(np.sum(daylight))
        for code in fill[np.isfinite(fill)]:
            key = str(int(code)) if float(code).is_integer() else str(code)
            global_counts[key] += 1
        for code in fill_day[np.isfinite(fill_day)]:
            key = str(int(code)) if float(code).is_integer() else str(code)
            daylight_counts[key] += 1
        per_day_codes = Counter(str(int(v)) if float(v).is_integer() else str(v) for v in fill[np.isfinite(fill)] if float(v) != 0.0)
        for code, count in per_day_codes.items():
            fill_long.append({"scenario_id": sid, "year": int(date_text[:4]), "fill_flag_code": code,
                              "observations": int(count), "fraction_of_episode": float(count / len(fill))})
        cloud = x["Cloud Type"].to_numpy(float)[daylight] if "Cloud Type" in x else np.asarray([])
        cloud = cloud[np.isfinite(cloud)]
        regime = "unavailable" if not np.isfinite(diffuse) else ("low_diffuse_lt_0.30" if diffuse < .30 else ("mixed_diffuse_0.30_to_0.60" if diffuse < .60 else "high_diffuse_ge_0.60"))
        def mean_col(name):
            if name not in x:
                return np.nan
            a = x[name].to_numpy(float)
            return float(np.nanmean(a)) if np.isfinite(a).any() else np.nan
        feature_rows.append({
            "scenario_id": sid, "year": int(date_text[:4]), "month": int(date_text[5:7]),
            "day": int(date_text[8:10]), "role": role_for(sid, candidate["split"]),
            "ghi_kwh_m2_approx": ghi_energy, "daylight_diffuse_fraction": diffuse,
            "daylight_clearness_index": clearness,
            "daylight_mean_dni_wm2": float(np.nanmean(dni[daylight])) if daylight.any() else np.nan,
            "ghi_5min_abs_ramp_mean_wm2": float(np.nanmean(ramps)) if len(ramps) else np.nan,
            "ghi_5min_abs_ramp_p95_wm2": float(np.nanquantile(ramps, .95)) if len(ramps) else np.nan,
            "daylight_cloud_type_mode": int(pd.Series(cloud).mode().iloc[0]) if len(cloud) else np.nan,
            "diffuse_regime_heuristic": regime,
            "fill_flag_nonzero_fraction_episode": float(np.mean(fill != 0)),
            "fill_flag_nonzero_fraction_daylight": float(np.mean(fill_day != 0)) if len(fill_day) else np.nan,
            "fill_flag_nonzero_count_episode": int(np.sum(np.isfinite(fill) & (fill != 0))),
            "fill_flag_nonzero_count_daylight": int(np.sum(np.isfinite(fill_day) & (fill_day != 0))),
            "mean_temperature_c": mean_col("Temperature"),
            "mean_wind_speed_ms": mean_col("Wind Speed"),
            "mean_relative_humidity_pct": mean_col("Relative Humidity"),
            "mean_surface_albedo": mean_col("Surface Albedo") if "Surface Albedo" in x else mean_col("Albedo"),
        })
    features = pd.DataFrame(feature_rows)
    fill_long_df = pd.DataFrame(fill_long)
    if not features.empty:
        write_csv(output_dir / "weather_daily_features.csv", features)
    if not fill_long_df.empty:
        write_csv(output_dir / "fill_flag_by_day_and_code.csv", fill_long_df)
        year_code = fill_long_df.groupby(["year", "fill_flag_code"], as_index=False).agg(
            observations=("observations", "sum"), days_with_code=("scenario_id", "nunique"))
        write_csv(output_dir / "fill_flag_by_year_and_code.csv", year_code)
    all_flag_rows = []
    for code in sorted(set(global_counts) | set(daylight_counts), key=lambda x: float(x)):
        all_flag_rows.append({"fill_flag_code_raw": code, "all_observations": global_counts.get(code, 0),
                              "daylight_observations": daylight_counts.get(code, 0),
                              "all_observation_fraction": global_counts.get(code, 0) / max(1, window_observation_total),
                              "daylight_observation_fraction": daylight_counts.get(code, 0) / max(1, window_daylight_total)})
    # Preserve source-header labels by year. The meaning of the codes can vary by NSRDB release.
    label_by_code = defaultdict(set)
    codebook_rows = []
    for year, mapping in codebooks_by_year.items():
        for code, label in mapping.items():
            label_by_code[code].add(label)
            codebook_rows.append({"year": int(year), "fill_flag_code_raw": code, "source_header_label": label})
    for row in all_flag_rows:
        labels = sorted(label_by_code.get(str(row["fill_flag_code_raw"]), set()))
        row["source_header_labels"] = " | ".join(labels) if labels else "not found in source metadata"
    flag_df = pd.DataFrame(all_flag_rows)
    write_csv(output_dir / "fill_flag_code_counts.csv", flag_df)
    write_csv(output_dir / "fill_flag_codebook_by_year.csv", pd.DataFrame(codebook_rows))
    report = {
        "status": "ok" if not features.empty else "no_scenario_windows",
        "manifest": rel(manifest_path, root), "scenarios_in_manifest": len(rows),
        "scenario_windows_analysed": int(len(features)), "missing_weather_files": missing,
        "weather_years_loaded": sorted(int(x) for x in weather.source_year.unique()),
        "episode_window": {"start_time": start_time, "periods": periods, "frequency": freq, "timezone": tz,
                           "transitions_per_day": periods - 1},
        "fill_flag_code_semantics": "Raw integer/string codes are reported without assigning meanings; interpret using the matching NSRDB product/version codebook.",
        "fill_flag_code_counts": flag_df.to_dict(orient="records") if not flag_df.empty else [],
        "unmapped_fill_flag_codes": [r for r in all_flag_rows if not label_by_code.get(str(r["fill_flag_code_raw"]))],
        "fill_flag_codebook_by_year": codebook_rows,
    }
    return report, features, flag_df


def find_latest_evaluation_dir(candidate: dict) -> Path | None:
    exp = candidate.get("experiment_dir") or candidate["run_dir"].parent
    base = exp / "evaluation"
    if not base.is_dir():
        return None
    files = list(base.glob("**/daily_by_draw.csv"))
    if not files:
        return None
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0].parent


def paired_baseline_analysis(eval_dir: Path, weather_features: pd.DataFrame | None, outdir: Path, family: str) -> dict:
    path = eval_dir / "daily_by_draw.csv"
    if not path.is_file():
        return {"status": "unavailable", "reason": "No daily_by_draw.csv in external evaluation folder."}
    df = pd.read_csv(path, low_memory=False)
    if not {"scenario_id", "method", "draw", "net_kwh"} <= set(df.columns):
        return {"status": "invalid_schema", "columns": list(df.columns)}
    sac = df[df.method.astype(str).str.lower() == "sac"].copy()
    astro = df[df.method.astype(str).str.lower().isin(["astronomical", "astronomical_tracker"])].copy()
    if sac.empty or astro.empty:
        return {"status": "no_explicit_sac_astronomical_pair", "methods": sorted(df.method.astype(str).unique().tolist()),
                "note": "No baseline was relabelled as astronomical. Other methods are not assumed to be astronomical."}
    keys = ["scenario_id", "draw"]
    if "weather_sha256" in sac.columns and "weather_sha256" in astro.columns:
        keys.append("weather_sha256")
    left_cols = keys + [c for c in ["net_kwh", "gross_kwh", "movement_kwh"] if c in sac]
    right_cols = keys + [c for c in ["net_kwh", "gross_kwh", "movement_kwh"] if c in astro]
    merged = sac[left_cols].merge(astro[right_cols], on=keys, suffixes=("_sac", "_astronomical"), validate="one_to_one")
    if merged.empty:
        return {"status": "no_common_pairs", "n_sac": len(sac), "n_astronomical": len(astro)}
    merged["net_delta_kwh"] = merged.net_kwh_sac - merged.net_kwh_astronomical
    accounting = {}
    for suffix in ("sac", "astronomical"):
        gross_key, move_key, net_key = f"gross_kwh_{suffix}", f"movement_kwh_{suffix}", f"net_kwh_{suffix}"
        if {gross_key, move_key, net_key} <= set(merged.columns):
            residual = merged[net_key] - (merged[gross_key] - merged[move_key])
            accounting[suffix] = {"max_abs_residual_kwh": float(np.nanmax(np.abs(residual))) if residual.notna().any() else None,
                                  "within_1e-8": bool(residual.notna().any() and np.nanmax(np.abs(residual)) <= 1e-8)}
    if "gross_kwh_sac" in merged and "gross_kwh_astronomical" in merged:
        merged["gross_delta_kwh"] = merged.gross_kwh_sac - merged.gross_kwh_astronomical
    if "movement_kwh_sac" in merged and "movement_kwh_astronomical" in merged:
        merged["movement_delta_kwh"] = merged.movement_kwh_sac - merged.movement_kwh_astronomical
    by_day = merged.groupby("scenario_id", as_index=False).agg(
        n_draws=("net_delta_kwh", "size"), mean_net_delta_kwh=("net_delta_kwh", "mean"),
        sd_net_delta_across_draws_kwh=("net_delta_kwh", "std"), win_fraction=("net_delta_kwh", lambda x: float(np.mean(x > 0))),
        **({"mean_gross_delta_kwh": ("gross_delta_kwh", "mean")} if "gross_delta_kwh" in merged else {}),
        **({"mean_movement_delta_kwh": ("movement_delta_kwh", "mean")} if "movement_delta_kwh" in merged else {}),
    )
    if weather_features is not None and not weather_features.empty:
        by_day = by_day.merge(weather_features, on="scenario_id", how="left")
    write_csv(outdir / f"{family}_paired_sac_minus_astronomical_by_day.csv", by_day)
    day_means = by_day.mean_net_delta_kwh.dropna().to_numpy(float)
    ci = None
    if len(day_means) >= 10:
        rng = np.random.default_rng(20261215)
        boot = np.mean(rng.choice(day_means, size=(5000, len(day_means)), replace=True), axis=1)
        ci = [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]
    return {
        "status": "ok", "evaluation_dir": str(eval_dir), "n_paired_day_draws": int(len(merged)),
        "n_distinct_days": int(by_day.scenario_id.nunique()),
        "pooled_draw_weighted_mean_delta_kwh": float(merged.net_delta_kwh.mean()),
        "equal_day_weighted_mean_delta_kwh": float(day_means.mean()),
        "sd_across_paired_draw_rows_kwh": float(merged.net_delta_kwh.std(ddof=1)) if len(merged) > 1 else 0.0,
        "sac_win_fraction_paired_draws": float(np.mean(merged.net_delta_kwh > 0)),
        "day_cluster_bootstrap_95pct_ci_kwh": ci,
        "uncertainty_note": "Weather draws within a day are repeated realizations, not independent historical days. CI is omitted for fewer than 10 distinct days; when present it resamples day means, not individual draws.",
        "pair_integrity": {"one_to_one_merge": True, "pair_keys": keys, "unmatched_sac_rows": int(len(sac) - len(merged)),
                           "unmatched_astronomical_rows": int(len(astro) - len(merged))},
        "energy_accounting": accounting,
        "by_day": by_day.to_dict(orient="records"),
    }


def periodic_evaluation_analysis(candidate: dict, weather_features: pd.DataFrame | None, outdir: Path, family: str) -> dict:
    pdir = candidate["run_dir"] / "periodic_evaluation"
    eval_path = pdir / "evaluations.csv"
    days_path = pdir / "evaluation_days.csv"
    refs_path = pdir / "evaluation_references.csv"
    if not eval_path.is_file() and not days_path.is_file():
        return {"status": "unavailable", "reason": "No periodic_evaluation CSVs."}
    aggregate = pd.read_csv(eval_path) if eval_path.is_file() else pd.DataFrame()
    days = pd.read_csv(days_path) if days_path.is_file() else pd.DataFrame()
    verification = []
    if not aggregate.empty and not days.empty and {"epoch", "net_energy_kwh"} <= set(days.columns):
        for ep, group in days.groupby("epoch"):
            row = aggregate[pd.to_numeric(aggregate.epoch, errors="coerce") == int(ep)] if "epoch" in aggregate else pd.DataFrame()
            if row.empty:
                continue
            observed_mean = float(pd.to_numeric(group.net_energy_kwh, errors="coerce").mean())
            observed_sd = float(pd.to_numeric(group.net_energy_kwh, errors="coerce").std(ddof=1)) if len(group) > 1 else 0.0
            expected_mean = float(row.iloc[0].get("mean_net_energy_kwh", np.nan))
            expected_sd = float(row.iloc[0].get("sd_net_energy_kwh", np.nan))
            gross_mean = float(pd.to_numeric(group.gross_energy_kwh, errors="coerce").mean()) if "gross_energy_kwh" in group else np.nan
            move_mean = float(pd.to_numeric(group.movement_cost_kwh, errors="coerce").mean()) if "movement_cost_kwh" in group else np.nan
            logged_gross = float(row.iloc[0].get("mean_gross_energy_kwh", np.nan))
            logged_move = float(row.iloc[0].get("mean_movement_cost_kwh", np.nan))
            residual = (pd.to_numeric(group.net_energy_kwh, errors="coerce") -
                        (pd.to_numeric(group.gross_energy_kwh, errors="coerce") - pd.to_numeric(group.movement_cost_kwh, errors="coerce"))) if {"gross_energy_kwh", "movement_cost_kwh"} <= set(group.columns) else pd.Series(dtype=float)
            verification.append({"epoch": int(ep), "n_day_rows": int(len(group)),
                                 "logged_n_scenarios": int(row.iloc[0].get("n_scenarios", len(group))),
                                 "recomputed_mean_net_kwh": observed_mean, "logged_mean_net_kwh": expected_mean,
                                 "mean_abs_diff_kwh": abs(observed_mean - expected_mean),
                                 "recomputed_sd_across_days_kwh": observed_sd, "logged_sd_net_kwh": expected_sd,
                                 "sd_abs_diff_kwh": abs(observed_sd - expected_sd),
                                 "recomputed_mean_gross_kwh": gross_mean, "logged_mean_gross_kwh": logged_gross,
                                 "gross_mean_abs_diff_kwh": abs(gross_mean - logged_gross) if np.isfinite(gross_mean) and np.isfinite(logged_gross) else np.nan,
                                 "recomputed_mean_movement_kwh": move_mean, "logged_mean_movement_kwh": logged_move,
                                 "movement_mean_abs_diff_kwh": abs(move_mean - logged_move) if np.isfinite(move_mean) and np.isfinite(logged_move) else np.nan,
                                 "max_abs_energy_accounting_residual_kwh": float(np.nanmax(np.abs(residual))) if len(residual) and residual.notna().any() else np.nan})
    verify_df = pd.DataFrame(verification)
    if not verify_df.empty:
        write_csv(outdir / f"{family}_periodic_eval_aggregation_check.csv", verify_df)
    final_epoch = int(pd.to_numeric(aggregate.epoch, errors="coerce").max()) if not aggregate.empty and "epoch" in aggregate else None
    final_days = days[pd.to_numeric(days.epoch, errors="coerce") == final_epoch].copy() if final_epoch is not None and not days.empty else pd.DataFrame()
    if not final_days.empty and weather_features is not None and not weather_features.empty:
        final_days = final_days.merge(weather_features, on="scenario_id", how="left")
        if "diffuse_regime_heuristic" in final_days:
            metrics = [c for c in ["net_energy_kwh", "gross_energy_kwh", "movement_cost_kwh", "mean_daylight_solar_misalignment_deg", "total_direction_reversals"] if c in final_days]
            if metrics:
                regime = final_days.groupby("diffuse_regime_heuristic")[metrics].agg(["count", "mean", "std"]).reset_index()
                regime.columns = ["_".join(str(x) for x in col if x) if isinstance(col, tuple) else str(col) for col in regime.columns]
                write_csv(outdir / f"{family}_validation_by_weather_regime.csv", regime)
    if not final_days.empty:
        write_csv(outdir / f"{family}_final_validation_days_with_weather.csv", final_days)
    refs = pd.read_csv(refs_path) if refs_path.is_file() else pd.DataFrame()
    return {
        "status": "ok", "aggregate_evaluation_rows": int(len(aggregate)),
        "evaluation_day_rows": int(len(days)), "final_evaluation_epoch": final_epoch,
        "final_validation_days": int(final_days.scenario_id.nunique()) if not final_days.empty and "scenario_id" in final_days else None,
        "aggregation_reconstruction": {
            "epochs_checked": int(len(verify_df)),
            "max_mean_abs_difference_kwh": float(verify_df.mean_abs_diff_kwh.max()) if not verify_df.empty else None,
            "max_sd_abs_difference_kwh": float(verify_df.sd_abs_diff_kwh.max()) if not verify_df.empty else None,
            "max_gross_mean_abs_difference_kwh": float(verify_df.gross_mean_abs_diff_kwh.max()) if not verify_df.empty and "gross_mean_abs_diff_kwh" in verify_df else None,
            "max_movement_mean_abs_difference_kwh": float(verify_df.movement_mean_abs_diff_kwh.max()) if not verify_df.empty and "movement_mean_abs_diff_kwh" in verify_df else None,
            "max_energy_accounting_residual_kwh": float(verify_df.max_abs_energy_accounting_residual_kwh.max()) if not verify_df.empty and "max_abs_energy_accounting_residual_kwh" in verify_df else None,
        },
        "reference_fields": list(refs.columns) if not refs.empty else [],
        "reference_warning": "Fields named dual_axis_* are retained under that exact label; they are not silently relabelled astronomical.",
        "sd_interpretation": "sd_net_energy_kwh in evaluations.csv is cross-scenario dispersion across fixed evaluation days, not a standard error and not weather-draw uncertainty.",
    }


def action_diagnostics(eval_dir: Path | None, candidate: dict, outdir: Path, family: str) -> dict:
    if eval_dir is None:
        return {"status": "unavailable", "reason": "No external daily_by_draw evaluation folder."}
    path = eval_dir / "trajectories_draw0.csv"
    if not path.is_file():
        return {"status": "unavailable", "reason": "No trajectories_draw0.csv."}
    df = pd.read_csv(path)
    if "method" in df:
        df = df[df.method.astype(str).str.lower() == "sac"].copy()
    result = {"status": "ok", "trajectory_rows": int(len(df)), "interpretation": [
        "The evaluation code uses deterministic=True for SAC trajectories; these commands describe the deployed deterministic policy at the evaluated states, not stochastic exploration samples.",
        "Action coordinates are reported as stored. Physical angle changes are analyzed separately.",
    ]}
    for col in ("action_tilt", "action_azimuth"):
        if col in df:
            a = pd.to_numeric(df[col], errors="coerce")
            result[col] = finite_summary(a)
            if a.notna().any() and a.min() >= -1.0001 and a.max() <= 1.0001:
                result[col]["fraction_near_normalized_bounds_abs_ge_0_98"] = float((a.abs() >= .98).mean())
    for col in ("delta_tilt_deg", "delta_azimuth_deg", "tilt_deg", "azimuth_deg", "interval_mean_power_w"):
        if col in df:
            result[col] = finite_summary(df[col])
    identity = candidate["identity"]
    physics = identity.get("physics", {})
    limits = physics.get("geometry10_command_slew_limits_deg_per_step") or {}
    if limits and {"delta_tilt_deg", "delta_azimuth_deg"} <= set(df.columns):
        tlim = float(limits.get("tilt", np.nan)); alim = float(limits.get("azimuth", np.nan))
        td = pd.to_numeric(df.delta_tilt_deg, errors="coerce").abs()
        ad = pd.to_numeric(df.delta_azimuth_deg, errors="coerce").abs()
        result["slew_limit_diagnostics"] = {
            "configured_tilt_limit_deg_per_step": tlim, "configured_azimuth_limit_deg_per_step": alim,
            "fraction_tilt_at_limit": float((td >= tlim - 1e-5).mean()) if np.isfinite(tlim) and tlim > 0 else None,
            "fraction_azimuth_at_limit": float((ad >= alim - 1e-5).mean()) if np.isfinite(alim) and alim > 0 else None,
        }
    write_csv(outdir / f"{family}_sac_trajectory_actions.csv", df)
    return result


def critic_surface_diagnostics(eval_dir: Path | None, outdir: Path, family: str) -> dict:
    if eval_dir is None or not (eval_dir / "critic_grid.csv").is_file():
        return {"status": "unavailable", "reason": "No critic_grid.csv."}
    df = pd.read_csv(eval_dir / "critic_grid.csv")
    required = {"scenario_id", "decision_step", "actor_command", "tilt_deg", "azimuth_deg", "q1", "q2", "min_q"}
    if not required <= set(df.columns):
        return {"status": "invalid_schema", "missing_columns": sorted(required - set(df.columns))}
    rows = []
    for (sid, step), g in df.groupby(["scenario_id", "decision_step"]):
        grid = g[pd.to_numeric(g.actor_command, errors="coerce") == 0].copy()
        actor = g[pd.to_numeric(g.actor_command, errors="coerce") == 1].copy()
        if grid.empty:
            continue
        q = pd.to_numeric(grid.min_q, errors="coerce").dropna().to_numpy(float)
        q1 = pd.to_numeric(grid.q1, errors="coerce").to_numpy(float)
        q2 = pd.to_numeric(grid.q2, errors="coerce").to_numpy(float)
        # Physical equivalence can only be verified when the export records the
        # executed-pose mapping or the explicit equivalence-group diagnostics.
        has_physical_map = {"current_tilt_deg", "current_azimuth_deg", "delta_tilt_deg",
                            "delta_azimuth_deg", "same_pose_command_count"} <= set(grid.columns)
        unique_n = None
        redundant_fraction = None
        if has_physical_map:
            poses = grid[["tilt_deg", "azimuth_deg"]].round(7).drop_duplicates()
            unique_n = len(poses)
            redundant_fraction = float(1 - unique_n / len(grid)) if len(grid) else None
        row = {
            "scenario_id": str(sid), "decision_step": int(step), "grid_commands": int(len(grid)),
            "physical_pose_mapping_fields_present": bool(has_physical_map),
            "unique_executed_poses": unique_n, "redundant_command_fraction": redundant_fraction,
            "q_min": float(np.min(q)) if len(q) else None, "q_max": float(np.max(q)) if len(q) else None,
            "q_range": float(np.max(q) - np.min(q)) if len(q) else None,
            "q_sd": float(np.std(q, ddof=1)) if len(q) > 1 else 0.0,
            "q_p90_minus_p10": float(np.quantile(q, .9) - np.quantile(q, .1)) if len(q) else None,
            "mean_abs_twin_q_disagreement": float(np.nanmean(np.abs(q1 - q2))) if len(q1) else None,
            "p95_abs_twin_q_disagreement": float(np.nanquantile(np.abs(q1 - q2), .95)) if len(q1) else None,
        }
        if not actor.empty and len(q):
            ar = actor.iloc[0]
            aq = float(ar.min_q)
            row.update({
                "actor_min_q": aq,
                "actor_q_percentile_vs_grid": float(100 * np.mean(q <= aq)),
                "grid_best_min_q": float(np.max(q)),
                "grid_q_regret_actor_units": float(np.max(q) - aq),
                "actor_same_pose_command_count": int(ar.get("same_pose_command_count", 1)) if pd.notna(ar.get("same_pose_command_count", np.nan)) else None,
                "actor_same_pose_min_q_spread": float(ar.get("same_pose_min_q_spread", np.nan)) if pd.notna(ar.get("same_pose_min_q_spread", np.nan)) else None,
            })
        for col in ("same_pose_min_q_spread", "same_pose_q1_spread", "same_pose_q2_spread"):
            if col in grid:
                spread_frame = grid[["tilt_deg", "azimuth_deg", col]].copy()
                spread_frame[col] = pd.to_numeric(spread_frame[col], errors="coerce")
                # The source repeats each equivalence-group spread on every member;
                # reduce to one value per executed pose before summarizing.
                vals = spread_frame.groupby(["tilt_deg", "azimuth_deg"], dropna=False)[col].first().dropna()
                if len(vals):
                    row[f"{col}_p95"] = float(vals.quantile(.95))
                    row[f"{col}_max"] = float(vals.max())
        rows.append(row)
    states = pd.DataFrame(rows)
    write_csv(outdir / f"{family}_critic_surface_state_diagnostics.csv", states)
    if states.empty:
        return {"status": "empty"}
    aggregate_cols = [c for c in ["redundant_command_fraction", "q_range", "q_sd", "mean_abs_twin_q_disagreement",
                                   "grid_q_regret_actor_units", "actor_q_percentile_vs_grid", "actor_same_pose_min_q_spread",
                                   "same_pose_min_q_spread_p95", "same_pose_min_q_spread_max"] if c in states]
    summary = {c: finite_summary(states[c]) for c in aggregate_cols}
    return {
        "status": "ok", "critic_states_analysed": int(len(states)),
        "physical_pose_equivalence_audit_status": ("available" if states.physical_pose_mapping_fields_present.all() else "not_available_in_legacy_grid_export"),
        "summary": summary,
        "interpretation": [
            "Critic grid uses min(Q1,Q2) on normalized action commands. The source implementation explicitly states this is not the entropy-adjusted SAC actor objective and not a physical optimality certificate.",
            "Grid Q regret is in critic units, not kWh. It compares the actor command with the maximum sampled min-Q on a finite grid.",
            "Physical command redundancy and same-pose Q spread are computed only when the critic-grid CSV records current pose, executed deltas, and equivalence-group fields. Legacy exports without those columns are explicitly marked unavailable; no duplicate-action conclusion is inferred from requested target coordinates alone.",
        ],
    }


def weather_regime_performance(candidate: dict, weather_features: pd.DataFrame | None,
                               eval_dir: Path | None, outdir: Path, family: str) -> dict:
    if weather_features is None or weather_features.empty:
        return {"status": "unavailable", "reason": "Weather daily features unavailable."}
    outputs = []
    pdir = candidate["run_dir"] / "periodic_evaluation"
    eval_days = pdir / "evaluation_days.csv"
    if eval_days.is_file():
        df = pd.read_csv(eval_days)
        if "epoch" in df:
            last = pd.to_numeric(df.epoch, errors="coerce").max()
            df = df[pd.to_numeric(df.epoch, errors="coerce") == last].copy()
        df = df.merge(weather_features, on="scenario_id", how="left")
        if "diffuse_regime_heuristic" in df:
            metrics = [c for c in ["net_energy_kwh", "gross_energy_kwh", "movement_cost_kwh",
                                   "mean_daylight_solar_misalignment_deg", "dni_weighted_solar_misalignment_deg",
                                   "total_direction_reversals"] if c in df]
            if metrics:
                g = df.groupby("diffuse_regime_heuristic")[metrics].agg(["count", "mean", "std"]).reset_index()
                g.columns = ["_".join(str(x) for x in col if x) if isinstance(col, tuple) else str(col) for col in g.columns]
                g["evaluation_source"] = "periodic_validation_last_epoch"
                outputs.append(g)
    if eval_dir and (eval_dir / "daily_by_draw.csv").is_file():
        df = pd.read_csv(eval_dir / "daily_by_draw.csv")
        df = df.merge(weather_features, on="scenario_id", how="left")
        if "diffuse_regime_heuristic" in df:
            # First average weather draws within each historical day/method. Days, not draws, are the units for regime comparisons.
            metric_cols = [c for c in ["net_kwh", "gross_kwh", "movement_kwh"] if c in df]
            day = df.groupby(["scenario_id", "method", "diffuse_regime_heuristic"], as_index=False)[metric_cols].mean()
            g = day.groupby(["method", "diffuse_regime_heuristic"])[metric_cols].agg(["count", "mean", "std"]).reset_index()
            g.columns = ["_".join(str(x) for x in col if x) if isinstance(col, tuple) else str(col) for col in g.columns]
            g["evaluation_source"] = "external_paired_evaluation_day_means"
            outputs.append(g)
    if not outputs:
        return {"status": "no_matching_evaluation_rows"}
    combined = pd.concat(outputs, ignore_index=True, sort=False)
    write_csv(outdir / f"{family}_performance_by_weather_regime.csv", combined)
    return {"status": "ok", "rows": int(len(combined)),
            "note": "Diffuse-fraction regimes are descriptive heuristics. For external multi-draw evaluation, draws are averaged within each day before regime summaries so weather draws are not counted as independent days."}



def training_weather_analysis(candidate: dict, weather_features: pd.DataFrame | None, outdir: Path, family: str) -> dict:
    if weather_features is None or weather_features.empty:
        return {"status": "unavailable", "reason": "Weather daily features unavailable."}
    ep_path = candidate["run_dir"] / "episodes.csv"
    frame = pd.read_csv(ep_path, low_memory=False)
    if "scenario_id" not in frame:
        return {"status": "unavailable", "reason": "episodes.csv has no scenario_id."}
    metrics = [c for c in ["return_kwh", "gross_energy_kwh", "movement_cost_kwh", "critic_loss", "actor_loss",
                           "alpha", "entropy", "actor_std", "q_mean", "target_mean", "critic_grad_norm",
                           "actor_grad_norm", "tilt_travel_deg", "azimuth_travel_deg", "total_direction_reversals",
                           "mean_daylight_solar_misalignment_deg"] if c in frame]
    for c in metrics:
        frame[c] = pd.to_numeric(frame[c], errors="coerce")
    # Average repeat visits within each historical day first; days are the units for regime summaries.
    day = frame.groupby("scenario_id", as_index=False)[metrics].mean()
    day = day.merge(weather_features, on="scenario_id", how="left")
    write_csv(outdir / f"{family}_training_day_weather_join.csv", day)
    if "diffuse_regime_heuristic" not in day:
        return {"status": "missing_regime_feature"}
    by_regime = day.groupby("diffuse_regime_heuristic")[metrics].agg(["count", "mean", "std"]).reset_index()
    by_regime.columns = ["_".join(str(x) for x in col if x) if isinstance(col, tuple) else str(col) for col in by_regime.columns]
    write_csv(outdir / f"{family}_training_by_weather_regime.csv", by_regime)
    corr_rows = []
    for weather_col in ["fill_flag_nonzero_fraction_episode", "fill_flag_nonzero_fraction_daylight",
                         "ghi_5min_abs_ramp_mean_wm2", "ghi_5min_abs_ramp_p95_wm2",
                         "daylight_diffuse_fraction", "ghi_kwh_m2_approx"]:
        if weather_col not in day:
            continue
        for metric in [c for c in ["return_kwh", "gross_energy_kwh", "movement_cost_kwh"] if c in day]:
            pair = day[[weather_col, metric]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(pair) >= 10 and pair[weather_col].nunique() > 1 and pair[metric].nunique() > 1:
                rho = pair.corr(method="spearman").iloc[0, 1]
                corr_rows.append({"weather_feature": weather_col, "training_metric": metric,
                                  "n_days": int(len(pair)), "spearman_rho": float(rho)})
    write_csv(outdir / f"{family}_training_weather_spearman.csv", pd.DataFrame(corr_rows))
    return {"status": "ok", "training_days_joined": int(day.scenario_id.nunique()),
            "weather_regime_rows": int(len(by_regime)), "spearman_pairs": int(len(corr_rows)),
            "unit_of_analysis": "one mean row per historical scenario/day; repeated episodes are averaged within day first",
            "correlation_warning": "Spearman correlations are exploratory associations, not causal effects. They are suppressed when fewer than 10 days are available."}


def make_critic_grid_plots(eval_dir: Path | None, outdir: Path, family: str) -> list[str]:
    if eval_dir is None or not (eval_dir / "critic_grid.csv").is_file():
        return []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        data = pd.read_csv(eval_dir / "critic_grid.csv")
        required = {"scenario_id", "decision_step", "actor_command", "tilt_deg", "azimuth_deg", "min_q"}
        if not required <= set(data.columns):
            return []
        saved = []
        for sid, day in data.groupby("scenario_id"):
            steps = sorted(day.decision_step.unique())
            if not steps:
                continue
            fig, axes = plt.subplots(1, len(steps), figsize=(5 * len(steps), 4.4), squeeze=False)
            for ax, step in zip(axes[0], steps):
                state = day[pd.to_numeric(day.decision_step, errors="coerce") == step]
                grid = state[pd.to_numeric(state.actor_command, errors="coerce") == 0]
                actor = state[pd.to_numeric(state.actor_command, errors="coerce") == 1]
                if grid.empty:
                    continue
                pivot = grid.pivot_table(index="tilt_deg", columns="azimuth_deg", values="min_q", aggfunc="mean").sort_index()
                if pivot.shape[0] >= 2 and pivot.shape[1] >= 2:
                    image = ax.contourf(pivot.columns.to_numpy(float), pivot.index.to_numpy(float),
                                        pivot.to_numpy(float), levels=20)
                    fig.colorbar(image, ax=ax, label="min(Q1,Q2), critic units")
                else:
                    ax.scatter(grid.azimuth_deg, grid.tilt_deg, c=grid.min_q, s=12)
                if not actor.empty:
                    ar = actor.iloc[0]
                    ax.scatter([ar.azimuth_deg], [ar.tilt_deg], marker="x", s=70, label="Actor command")
                best = grid.loc[pd.to_numeric(grid.min_q, errors="coerce").idxmax()]
                ax.scatter([best.azimuth_deg], [best.tilt_deg], marker="+", s=70, label="Grid max min-Q")
                ax.set(title=f"Decision step {step}", xlabel="Recorded azimuth coordinate (deg)", ylabel="Recorded tilt coordinate (deg)")
                ax.legend(fontsize=7)
            fig.suptitle(f"{family}: critic min(Q1,Q2) — {sid}\nQ preference is not a physical-optimality certificate")
            fig.tight_layout()
            p = outdir / f"{family}_critic_surface_{sid}.png"
            fig.savefig(p, dpi=150); plt.close(fig); saved.append(p.name)
        return saved
    except Exception:
        return []


def make_weather_plots(output_dir: Path) -> dict:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        return {"status": "skipped", "reason": str(exc)}
    made = []
    feature_path = output_dir / "weather_daily_features.csv"
    if feature_path.is_file():
        d = pd.read_csv(feature_path)
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        if "daylight_diffuse_fraction" in d:
            ax[0].hist(pd.to_numeric(d.daylight_diffuse_fraction, errors="coerce").dropna(), bins=30)
            ax[0].set_title("Daily daylight diffuse fraction")
        if "ghi_5min_abs_ramp_mean_wm2" in d:
            ax[1].hist(pd.to_numeric(d.ghi_5min_abs_ramp_mean_wm2, errors="coerce").dropna(), bins=30)
            ax[1].set_title("Mean absolute 5-min GHI ramp")
        for a in ax: a.grid(alpha=.2); a.set_ylabel("Days")
        fig.tight_layout(); p=output_dir/"weather_distribution.png"; fig.savefig(p,dpi=150); plt.close(fig); made.append(p.name)
    flag_path = output_dir / "fill_flag_code_counts.csv"
    if flag_path.is_file():
        d = pd.read_csv(flag_path, keep_default_na=False)
        if not d.empty:
            labels = [f"{r.fill_flag_code_raw}: {r.source_header_labels}" for r in d.itertuples()]
            fig, ax = plt.subplots(figsize=(10, 4.5))
            x = np.arange(len(d)); width=.38
            ax.bar(x-width/2, pd.to_numeric(d.all_observations), width, label="All episode-window observations")
            ax.bar(x+width/2, pd.to_numeric(d.daylight_observations), width, label="Daylight observations")
            ax.set_xticks(x); ax.set_xticklabels(labels, rotation=25, ha="right")
            ax.set_title("NSRDB Fill Flag raw-code counts (episode windows)"); ax.set_ylabel("Observations"); ax.legend(); ax.grid(axis="y",alpha=.2)
            fig.tight_layout(); p=output_dir/"weather_fill_flag_codes.png"; fig.savefig(p,dpi=150); plt.close(fig); made.append(p.name)
    return {"status": "ok", "figures": made}


def make_replay_forecast_plot(run_out: Path, family: str) -> str | None:
    path = run_out / f"{family}_replay_forecast.csv"
    if not path.is_file(): return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        d = pd.read_csv(path)
        if d.empty or not {"episodes", "capacity_transitions", "coverage_fraction"} <= set(d.columns): return None
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for cap, group in d.groupby("capacity_transitions"):
            group=group.sort_values("episodes")
            ax.plot(group.episodes, 100*group.coverage_fraction, marker="o", label=f"{int(cap):,} transitions")
        ax.set_ylim(-2,102); ax.set_xlabel("Training episodes"); ax.set_ylabel("Active scheduler-population day coverage (%)")
        ax.set_title(f"{family}: predicted FIFO replay day coverage"); ax.grid(alpha=.2); ax.legend()
        fig.tight_layout(); p=run_out/f"{family}_replay_coverage_forecast.png"; fig.savefig(p,dpi=150); plt.close(fig)
        return p.name
    except Exception:
        return None

def make_plots(candidate: dict, outdir: Path, family: str, eval_dir: Path | None):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        return {"status": "skipped", "reason": f"matplotlib unavailable: {exc}"}
    made = []
    ep_path = outdir / f"{family}_episodes_enriched.csv"
    if ep_path.is_file():
        d = pd.read_csv(ep_path)
        x = pd.to_numeric(d.get("env_steps", d.get("epoch")), errors="coerce")
        fig, ax = plt.subplots(2, 3, figsize=(15, 8))
        for a, col, title in zip(ax.flat, ["critic_loss", "actor_loss", "alpha_loss", "alpha", "entropy", "actor_std"],
                                 ["Critic loss", "Actor loss", "Entropy-coefficient loss", "Entropy coefficient α", "Policy entropy", "Actor Gaussian std (pre-tanh)"]):
            if col in d:
                y = pd.to_numeric(d[col], errors="coerce")
                a.plot(x, y, alpha=.25, linewidth=.7, label="episode")
                roll = pd.to_numeric(d.get(f"{col}_rolling50"), errors="coerce")
                if roll.notna().any(): a.plot(x, roll, linewidth=1.7, label="50-episode mean")
                a.set_title(title); a.set_xlabel("Environment transitions"); a.grid(alpha=.2)
                if roll.notna().any(): a.legend(fontsize=7)
        fig.tight_layout(); p=outdir / f"{family}_optimization_signals.png"; fig.savefig(p,dpi=150); plt.close(fig); made.append(p.name)

        fig, ax = plt.subplots(2, 2, figsize=(12, 8))
        for a, col, title in zip(ax.flat, ["gross_energy_kwh", "return_kwh", "movement_cost_kwh", "total_direction_reversals"],
                                 ["Gross energy", "Net reward / energy", "Movement cost", "Direction reversals"]):
            if col in d:
                y = pd.to_numeric(d[col], errors="coerce")
                a.plot(x, y, alpha=.25, linewidth=.7)
                roll = pd.to_numeric(d.get(f"{col}_rolling50"), errors="coerce")
                if roll.notna().any(): a.plot(x, roll, linewidth=1.7)
                a.set_title(title); a.set_xlabel("Environment transitions"); a.grid(alpha=.2)
        fig.tight_layout(); p=outdir / f"{family}_energy_motion.png"; fig.savefig(p,dpi=150); plt.close(fig); made.append(p.name)

        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        for a, col, title in zip(ax, ["q_mean", "critic_grad_norm"], ["Replay-batch Q mean vs Bellman target", "Gradient norms"]):
            if col == "q_mean" and col in d and "target_mean" in d:
                a.plot(x, pd.to_numeric(d.q_mean, errors="coerce"), label="q_mean", alpha=.6)
                a.plot(x, pd.to_numeric(d.target_mean, errors="coerce"), label="target_mean", alpha=.6)
                a.legend()
            elif col in d:
                a.plot(x, pd.to_numeric(d[col], errors="coerce"), label="critic")
                if "actor_grad_norm" in d: a.plot(x, pd.to_numeric(d.actor_grad_norm, errors="coerce"), label="actor")
                a.legend()
            a.set_title(title); a.set_xlabel("Environment transitions"); a.grid(alpha=.2)
        fig.tight_layout(); p=outdir / f"{family}_q_and_gradients.png"; fig.savefig(p,dpi=150); plt.close(fig); made.append(p.name)

    periodic = candidate["run_dir"] / "periodic_evaluation" / "evaluations.csv"
    if periodic.is_file():
        d = pd.read_csv(periodic)
        if "epoch" in d:
            fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
            x = pd.to_numeric(d.epoch, errors="coerce")
            for a, col, title in zip(ax, ["mean_net_energy_kwh", "mean_gross_energy_kwh"], ["Periodic validation net energy", "Periodic validation gross energy"]):
                if col in d: a.plot(x, pd.to_numeric(d[col], errors="coerce"), marker="o", markersize=3)
                a.set_title(title); a.set_xlabel("Training episode"); a.set_ylabel("kWh / day"); a.grid(alpha=.2)
            fig.tight_layout(); p=outdir / f"{family}_validation_learning_curve.png"; fig.savefig(p,dpi=150); plt.close(fig); made.append(p.name)

    if eval_dir and (eval_dir / "trajectories_draw0.csv").is_file():
        d = pd.read_csv(eval_dir / "trajectories_draw0.csv")
        if "method" in d: d=d[d.method.astype(str).str.lower()=="sac"]
        action_cols=[c for c in ["action_tilt","action_azimuth"] if c in d]
        if action_cols:
            fig, ax = plt.subplots(1, len(action_cols), figsize=(5*len(action_cols),4), squeeze=False)
            for a,col in zip(ax[0],action_cols):
                a.hist(pd.to_numeric(d[col],errors="coerce").dropna(),bins=30)
                a.set_title(f"{col} distribution"); a.set_xlabel("Recorded action coordinate"); a.set_ylabel("Count")
            fig.tight_layout(); p=outdir/f"{family}_action_distribution.png"; fig.savefig(p,dpi=150); plt.close(fig); made.append(p.name)

    if eval_dir and (eval_dir / "critic_grid.csv").is_file():
        d = pd.read_csv(eval_dir / "critic_grid.csv")
        if "same_pose_min_q_spread" in d:
            fig, ax = plt.subplots(figsize=(8,4))
            vals = pd.to_numeric(d.loc[pd.to_numeric(d.actor_command,errors="coerce")==0,"same_pose_min_q_spread"],errors="coerce").dropna()
            if len(vals): ax.hist(vals,bins=30); ax.set_title("Critic Q spread among commands with the same executed pose"); ax.set_xlabel("Within-pose min-Q spread (critic units)"); ax.set_ylabel("Command rows")
            fig.tight_layout(); p=outdir/f"{family}_same_pose_q_spread.png"; fig.savefig(p,dpi=150); plt.close(fig); made.append(p.name)
    made.extend(make_critic_grid_plots(eval_dir, outdir, family))
    return {"status": "ok", "figures": made}



def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_run_output_hashes(candidate: dict) -> dict:
    expected = candidate["metadata"].get("training_output_sha256", {}) or {}
    # Verify small reproducibility-critical artifacts only. Checkpoint and policy
    # snapshot files are deliberately excluded and never opened by this script.
    paths = ["episodes.csv", "config.json", "scenario_split.json", "training_identity.json",
             "resolved_mdp.json", "periodic_evaluation/evaluations.csv",
             "periodic_evaluation/evaluation_days.csv", "periodic_evaluation/evaluation_references.csv"]
    rows = []
    for relpath in paths:
        expected_hash = expected.get(relpath)
        path = candidate["run_dir"] / relpath
        if not path.is_file():
            status = "missing_file"
            actual_hash = None
        elif not expected_hash:
            status = "no_expected_hash_in_metadata"
            actual_hash = None
        else:
            actual_hash = sha256_file(path)
            status = "match" if actual_hash == expected_hash else "mismatch"
        rows.append({"file": relpath, "status": status, "expected_sha256": expected_hash,
                     "actual_sha256": actual_hash})
    return {"status": "ok" if all(x["status"] in ("match", "no_expected_hash_in_metadata") for x in rows) else "warning",
            "files_checked": rows,
            "checkpoint_files_opened": False,
            "note": "Only small JSON/CSV run artifacts are hashed. .pt checkpoints and policy snapshots are not opened or hashed."}


def contract_consistency(candidate: dict) -> dict:
    meta, identity, cfg = candidate["metadata"], candidate["identity"], candidate["config"]
    physics = identity.get("physics", {})
    algo = get_algo_config(cfg)
    comparisons = {
        "action_semantics_metadata_vs_identity": (meta.get("action_semantics"), physics.get("action_semantics")),
        "simulator_observation_mode_metadata_vs_identity": (meta.get("observation_mode"), physics.get("observation_mode")),
        "horizon_metadata_vs_identity": (meta.get("horizon"), physics.get("horizon")),
        "policy_observation_mode_metadata_vs_config": (meta.get("policy_observation_mode"), algo.get("policy_observation_mode")),
        "policy_encoder_metadata_vs_config": (meta.get("policy_encoder"), algo.get("policy_encoder")),
    }
    rows = {}
    for key, (a, b) in comparisons.items():
        rows[key] = {"left": a, "right": b, "match": (a == b) if a is not None and b is not None else None}
    return {"checks": rows,
            "all_known_checks_match": all(x["match"] is not False for x in rows.values()),
            "unknown_checks": [k for k, v in rows.items() if v["match"] is None]}

def analyze_one(candidate: dict, root: Path, output_dir: Path, weather_features: pd.DataFrame | None, forecast_to: int = 8000, skip_plots: bool = False) -> dict:
    family = candidate["family"]
    run_out = output_dir / family
    run_out.mkdir(parents=True, exist_ok=True)
    episodes = pd.read_csv(candidate["run_dir"] / "episodes.csv", low_memory=False)
    episode_report = analyze_episodes(candidate, run_out)
    horizon = episode_report.get("horizon")
    replay_report = analyze_schedule_replay(candidate, episodes, horizon, forecast_to=forecast_to) if horizon else {"status": "unavailable"}
    write_csv(run_out / f"{family}_replay_forecast.csv", replay_report.get("future_fifo_forecast", []))
    replay_plot = make_replay_forecast_plot(run_out, family)
    eval_dir = find_latest_evaluation_dir(candidate)
    periodic_report = periodic_evaluation_analysis(candidate, weather_features, run_out, family)
    paired_report = paired_baseline_analysis(eval_dir, weather_features, run_out, family) if eval_dir else {"status": "unavailable"}
    action_report = action_diagnostics(eval_dir, candidate, run_out, family)
    critic_report = critic_surface_diagnostics(eval_dir, run_out, family)
    regime_report = weather_regime_performance(candidate, weather_features, eval_dir, run_out, family)
    train_weather_report = training_weather_analysis(candidate, weather_features, run_out, family)
    plots = {"status": "skipped_by_user"} if skip_plots else make_plots(candidate, run_out, family, eval_dir)
    resolved = read_json(candidate["run_dir"] / "resolved_mdp.json")
    algo = get_algo_config(candidate["config"])
    runtime_sources = candidate["identity"].get("runtime", {}).get("sources", {})
    source_hashes = {k: runtime_sources.get(k) for k in [
        "SB3_workspace/policy.py", "SB3_workspace/workflow.py", "SB3_workspace/features.py",
        "SAC_workspace/src/training/experiment_protocol.py", "SAC_workspace/src/training/replay_buffer.py",
    ] if k in runtime_sources}
    return {
        "family": family, "run_dir": rel(candidate["run_dir"], root),
        "experiment_dir": rel(candidate.get("experiment_dir"), root),
        "seed": candidate["seed"], "status": candidate["status"],
        "episodes_logged": candidate["episodes_logged"], "selected_final_epoch": candidate["final_epoch"],
        "algorithm": candidate["algorithm"], "action_semantics": candidate["metadata"].get("action_semantics") or candidate["identity"].get("physics", {}).get("action_semantics"),
        "policy_observation_mode": candidate["metadata"].get("policy_observation_mode") or candidate["config"].get("algo", {}).get("policy_observation_mode"),
        "policy_encoder": candidate["metadata"].get("policy_encoder") or candidate["config"].get("algo", {}).get("policy_encoder"),
        "branch": candidate["experiment"].get("branch"),
        "branch_commit": candidate["experiment"].get("branch_commit"),
        "config_summary": {k: algo.get(k) for k in ["hidden_sizes", "lr", "gamma", "tau", "reward_scale", "alpha_init", "target_entropy", "min_alpha", "replay_size", "batch_size", "start_steps", "updates_per_step", "policy_observation_mode", "policy_encoder"] if k in algo},
        "training_source_hashes": source_hashes,
        "run_output_hash_verification": verify_run_output_hashes(candidate),
        "contract_consistency": contract_consistency(candidate),
        "resolved_mdp_sha256": candidate["metadata"].get("resolved_mdp_sha256"),
        "observation_contract_sha256": candidate["identity"].get("physics", {}).get("observation_contract_sha256"),
        "physics_contract": {k: candidate["identity"].get("physics", {}).get(k) for k in [
            "action_semantics", "observation_mode", "observation_contract_sha256", "power_source_sha256",
            "pvlib_physics_sha256", "pv_power_backend_sha256", "nsrdb_manifest_sha256",
            "movement_cost_mode", "horizon", "periods", "freq", "start_time", "tz",
        ] if k in candidate["identity"].get("physics", {})},
        "replay_capacity_transitions": get_algo_config(candidate["config"]).get("replay_size"),
        "training": episode_report, "scheduler_replay": replay_report,
        "periodic_evaluation": periodic_report, "paired_astronomical_evaluation": paired_report,
        "action_diagnostics": action_report, "critic_surface_diagnostics": critic_report,
        "weather_regime_performance": regime_report, "training_weather_analysis": train_weather_report,
        "replay_coverage_plot": replay_plot, "plots": plots,
        "resolved_mdp_horizon": resolved.get("horizon"),
        "caveat": "One representative run per family is analyzed; this is not a multi-seed aggregate.",
    }



def compare_run_families(run_reports: dict) -> dict:
    if not {"multiday", "two_day"} <= set(run_reports):
        return {"status": "not_available", "reason": "Both a multi-day and two-day SAC run were not discovered."}
    a, b = run_reports["multiday"], run_reports["two_day"]
    fields = ["action_semantics", "policy_observation_mode", "policy_encoder", "resolved_mdp_sha256",
              "observation_contract_sha256"]
    comparison = {}
    for key in fields:
        va, vb = a.get(key), b.get(key)
        comparison[key] = {"multiday": va, "two_day": vb,
                           "match": (va == vb) if va is not None and vb is not None else None}
    pa, pb = a.get("physics_contract"), b.get("physics_contract")
    sa, sb = a.get("training_source_hashes"), b.get("training_source_hashes")
    comparison["physics_contract_match"] = (pa == pb) if pa and pb else None
    comparison["training_source_hashes_match"] = (sa == sb) if sa and sb else None
    comparison["directly_comparable_action_interface"] = comparison["action_semantics"]["match"] is True
    comparison["directly_comparable_observation_interface"] = all(
        comparison[k]["match"] is True for k in ["policy_observation_mode", "policy_encoder", "observation_contract_sha256"]
    )
    comparison["interpretation"] = (
        "The two runs use matching action and observation contracts."
        if comparison["directly_comparable_action_interface"] and comparison["directly_comparable_observation_interface"]
        else "At least one action/observation contract differs. Do not attribute performance differences solely to scheduler or training duration; treat the runs as different experimental configurations."
    )
    if comparison["physics_contract_match"] is not True or comparison["training_source_hashes_match"] is not True:
        comparison["interpretation"] += " The simulator-physics fingerprint or selected source hashes differ or are unavailable; inspect those fields before a controlled comparison."
    comparison["status"] = "ok"
    return comparison

def write_readme(path: Path, report: dict):
    lines = [
        "# Enhanced SAC diagnostic v2",
        "",
        f"Generated: `{report.get('generated_at')}`",
        f"Repository: `{report.get('repository_root')}`",
        "",
        "## Scope and safety",
        "",
        "- SAC-only, read-only analysis. No training, simulator rollout, pytest, or checkpoint loading.",
        "- No `.pt`, `latest.pt`, replay arrays, or model weights are included in this bundle.",
        "- One representative run per family is analyzed; multiple seeds are not pooled.",
        "- Critic grid is a learned-Q diagnostic, not a physical optimality certificate.",
        "",
        "## Selected runs",
        "",
    ]
    for family, r in report.get("runs", {}).items():
        lines += [f"### {family}", f"- Run: `{r.get('run_dir')}`", f"- Seed: `{r.get('seed')}`",
                  f"- Status: `{r.get('status')}`", f"- Episodes: `{r.get('episodes_logged')}`",
                  f"- Action semantics: `{r.get('action_semantics')}`", f"- Observation mode: `{r.get('policy_observation_mode')}`",
                  f"- Encoder: `{r.get('policy_encoder')}`", ""]
        tr = r.get("training", {})
        lines += ["**Training integrity checks**"]
        for k, v in tr.get("checks", {}).items(): lines.append(f"- {k}: `{v}`")
        sch = r.get("scheduler_replay", {})
        lines += [f"- Scheduler reconstruction: `{sch.get('schedule', {}).get('status')}`",
                  f"- Final replay reconstruction: `{sch.get('replay_final', {}).get('status')}`",
                  f"- Replay coverage: `{(sch.get('replay_final') or {}).get('coverage_fraction')}`", ""]
        lines += ["**Evaluation**",
                  f"- Periodic validation: `{r.get('periodic_evaluation', {}).get('status')}`",
                  f"- Explicit SAC-vs-astronomical pairing: `{r.get('paired_astronomical_evaluation', {}).get('status')}`",
                  f"- Critic surface analysis: `{r.get('critic_surface_diagnostics', {}).get('status')}`",
                  f"- Action trajectory analysis: `{r.get('action_diagnostics', {}).get('status')}`",
                  f"- Training/weather join: `{r.get('training_weather_analysis', {}).get('status')}`", ""]
    lines += [
        "## Interpretation rules",
        "",
        "1. `actor_std` is the mean pre-tanh Gaussian standard deviation (`exp(log_std)`) logged by the repository's SB3 instrumentation. It is not executed angle variability. `alpha` in each episode row is the entropy temperature at the end of that episode; loss/entropy/std fields are episode means over recorded SB3 training calls.",
        "2. `q_mean` and `target_mean` are batch-level training diagnostics, not paired held-out Monte Carlo returns. Their gap is not a Q-calibration error.",
        "3. Critic-grid Q regret is in critic units, not kWh. The source code defines the grid as `min(Q1,Q2)` and explicitly says it is not a physical optimality certificate.",
        "4. Repeated weather draws are averaged within each day for day-level comparisons. Two selected days cannot support population-level inference.",
        "5. `sd_net_energy_kwh` in periodic evaluations is dispersion across fixed validation scenarios, not a standard error.",
        "6. Fill Flag values are reported as raw codes. No code meanings are guessed; use the matching NSRDB product/version codebook.",
        "7. The script does not infer a cause solely from correlation. It reports evidence and limitations separately.",
        "",
        "## Files",
        "",
        "- `audit_summary.json`: full structured report.",
        "- `*_episodes_enriched.csv`: original episode records plus rolling diagnostic columns.",
        "- `*_episode_by_day.csv`: per-scenario training statistics.",
        "- `*_periodic_eval_aggregation_check.csv`: recomputation of aggregate evaluation means/SDs from day-level rows.",
        "- `*_performance_by_weather_regime.csv`: day-level performance grouped by diffuse regime where available.",
        "- `*_critic_surface_state_diagnostics.csv`: sampled critic-grid metrics.",
        "- `*_paired_sac_minus_astronomical_by_day.csv`: paired evaluation differences when explicit astronomical rows exist.",
        "- `weather_daily_features.csv` / `fill_flag_code_counts.csv`: weather and raw Fill Flag summaries.",
        "- `multiday/` and `two_day/`: family-specific CSVs and PNG figures.",
        "- `run_candidates.csv`: all discovered candidate runs and the representative selections.",
        "- `run_output_hash_verification`: in `audit_summary.json`, verifies logged CSV/JSON artifacts against run metadata; checkpoint files are excluded.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Enhanced, read-only SAC diagnostics; no run name required.")
    parser.add_argument("--root", type=Path, default=None, help="Repository root (default: auto-detect from current directory).")
    parser.add_argument("--forecast-episodes", type=int, default=8000, help="Future scheduler/replay forecast horizon; default 8000.")
    parser.add_argument("--skip-plots", action="store_true", help="Skip matplotlib figures.")
    parser.add_argument("--no-zip", action="store_true", help="Write the result directory but do not ZIP it.")
    args = parser.parse_args(argv)

    root = args.root.resolve() if args.root else find_repo_root(Path.cwd())
    if root is None:
        print("ERROR: repository root not detected. Run from mbpo_custom or pass --root /path/to/mbpo_custom")
        raise SystemExit(2)
    if not (root / "SAC_workspace").is_dir():
        print(f"ERROR: {root} does not look like the expected SAC repository root.")
        raise SystemExit(2)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    stamp = now_stamp()
    output_root = root / "outputs" / "diagnostics"
    output_dir = output_root / f"pv_sac_enhanced_diagnostic_v2_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    candidates = discover_candidates(root)
    representatives = choose_representatives(candidates)
    candidate_rows = []
    for c in sorted(candidates, key=lambda x: (x["family"], -x["final_epoch"], -x["mtime"])):
        candidate_rows.append({
            "family": c["family"], "run_dir": rel(c["run_dir"], root), "seed": c["seed"],
            "status": c["status"], "episodes_logged": c["episodes_logged"],
            "final_epoch_metadata": c["final_epoch"], "completeness_score": c["completeness"],
            "selected": any(c["run_dir"] == v["run_dir"] for v in representatives.values()),
        })
    write_csv(output_dir / "run_candidates.csv", pd.DataFrame(candidate_rows))

    # Use one selected candidate's frozen split/config to reconstruct all catalogue weather windows.
    # Prefer the multi-day candidate because it carries the complete training catalogue split.
    weather_candidate = representatives.get("multiday") or representatives.get("two_day")
    weather_report = {"status": "unavailable", "reason": "No usable SAC run candidate."}
    weather_features = None
    flag_counts = None
    if weather_candidate:
        try:
            weather_report, weather_features, flag_counts = audit_weather(root, weather_candidate, output_dir)
        except Exception as exc:
            weather_report = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}",
                              "traceback": traceback.format_exc()[-6000:]}
    elif (root / "outputs/diagnostics").is_dir():
        old = sorted((root / "outputs/diagnostics").glob("**/daily_weather_features.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
        if old:
            weather_features = pd.read_csv(old[0])
            weather_report = {"status": "reused_existing_feature_export", "source": rel(old[0], root),
                              "fill_flag_code_audit": "unavailable_without_raw_NSRDB"}

    weather_plots = make_weather_plots(output_dir) if not args.skip_plots else {"status": "skipped_by_user"}

    run_reports = {}
    for family, candidate in representatives.items():
        try:
            run_reports[family] = analyze_one(candidate, root, output_dir, weather_features, forecast_to=args.forecast_episodes, skip_plots=args.skip_plots)
        except Exception as exc:
            run_reports[family] = {"family": family, "run_dir": rel(candidate["run_dir"], root),
                                   "status": "failed", "reason": f"{type(exc).__name__}: {exc}",
                                   "traceback": traceback.format_exc()[-8000:]}

    environment = {
        "python": sys.version, "platform": sys.platform,
        "numpy": getattr(np, "__version__", None), "pandas": getattr(pd, "__version__", None),
    }
    try:
        import matplotlib
        environment["matplotlib"] = matplotlib.__version__
    except Exception:
        environment["matplotlib"] = None

    report = {
        "tool_version": VERSION, "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "repository_root": str(root), "candidate_count": len(candidates),
        "selection_rule": "One representative per family: completed status first, then highest logged episode count/final epoch, then newest episodes.csv. This is not a multi-seed aggregate.",
        "selected_runs": {k: rel(v["run_dir"], root) for k, v in representatives.items()},
        "run_candidates": candidate_rows, "runs": run_reports,
        "cross_run_comparison": compare_run_families(run_reports),
        "weather_distribution_and_fill_flags": weather_report,
        "weather_plots": weather_plots,
        "environment": environment,
        "safety": {
            "training_started": False, "simulator_rollout_started": False,
            "pytest_started": False, "checkpoint_loaded": False,
            "replay_array_loaded": False, "config_modified": False,
            "checkpoint_modified": False, "source_modified": False,
            "checkpoints_included_in_bundle": False,
        },
        "global_limitations": [
            "Only one representative run per family is selected; do not infer seed robustness from this report.",
            "The script reads recorded metrics. It does not recompute SAC gradients or run fresh policy inference.",
            "Q/target training metrics are not a calibration test against Monte Carlo returns.",
            "No checkpoint or replay array is loaded. FIFO reconstruction is inferred from complete logged episode history and configured capacity.",
            "Weather regime categories use diffuse fraction thresholds and are descriptive, not official meteorological classes.",
        ],
    }
    write_json(output_dir / "audit_summary.json", report)
    write_readme(output_dir / "README_RESULTS.md", report)
    try:
        shutil.copy2(Path(__file__).resolve(), output_dir / "pv_sac_enhanced_diagnostic_v2.py")
    except Exception:
        pass

    bundle = None
    if not args.no_zip:
        bundle = output_root / f"pv_sac_enhanced_diagnostic_bundle_v2_{stamp}.zip"
        with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for p in sorted(output_dir.rglob("*")):
                if p.is_file():
                    zf.write(p, arcname=str(Path(output_dir.name) / p.relative_to(output_dir)))

    print("\n" + "=" * 76)
    print("ENHANCED SAC DIAGNOSTIC V2 COMPLETE")
    print("=" * 76)
    print(f"Repository       : {root}")
    print(f"Candidates       : {len(candidates)}")
    for family, path in report["selected_runs"].items():
        print(f"Selected {family:8s}: {path}")
        r = run_reports.get(family, {})
        print(f"  episodes={r.get('episodes_logged')} schedule={((r.get('scheduler_replay') or {}).get('schedule') or {}).get('status')} "
              f"replay={((r.get('scheduler_replay') or {}).get('replay_final') or {}).get('status')}")
    print(f"Weather audit   : {weather_report.get('status')}")
    print(f"Output directory: {output_dir}")
    if bundle:
        print(f"RESULT ZIP      : {bundle}")
        print("Upload this ZIP back here. Do not upload latest.pt or any checkpoint.")
    print("No training, simulator evaluation, pytest, checkpoint loading, or repository modification was performed.")
    print("=" * 76)


if __name__ == "__main__":
    main()
