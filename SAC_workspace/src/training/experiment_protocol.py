# THERMAL6_MODE_V2
# POSTPROCESSING_TRAJECTORY_UNCERTAINTY_V1
"""Reproducible scenario partitioning and deterministic periodic policy evaluation.

This module deliberately leaves SAC/MBPO learning updates unchanged. It makes the
training, validation, and final-test scenario roles explicit and shared by both
algorithms, then evaluates policies only in the original PV simulator.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

PROTOCOL_VERSION = "pv_nsrdb_month_stratified_v1"
from mbpo.env.baseline_contract import astronomical_action
from mbpo.geometry10 import (MODE, STATE_DIM, ACTION_DIM, ACTION_SEMANTICS,
    hold_action)


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def _stable_key(seed: int, role: str, scenario_id: str) -> str:
    text = f"{int(seed)}|{role}|{scenario_id}".encode("utf-8")
    return hashlib.sha256(text).hexdigest()


def build_scenario_protocol_from_rows(
    rows: list[dict], *, manifest_sha256: str, split_seed: int = 2026,
    validation_days_per_month: int = 1, test_days_per_month: int = 2,
    preferred_validation_ids: list[str] | tuple[str, ...] = (),
    evaluation_interval_episodes: int = 50, target_fraction: float = 0.90,
    sustain_checkpoints: int = 2, bootstrap_replicates: int = 2000,
) -> dict:
    """Create a deterministic month-stratified train/validation/test partition.

    Preferred validation dates are retained first (the five reference dates in
    _nsrdb_base.py). Remaining validation and test dates are selected by a
    stable SHA-256 ordering within each calendar month. All remaining scenarios
    are training-only. Scenario weights are renormalized over training IDs.
    """
    v_per_month = int(validation_days_per_month)
    t_per_month = int(test_days_per_month)
    if v_per_month < 1 or t_per_month < 1:
        raise ValueError("At least one validation and one test day per month are required")
    if int(evaluation_interval_episodes) < 1 or int(sustain_checkpoints) < 1 or int(bootstrap_replicates) < 100:
        raise ValueError("Invalid periodic-evaluation or bootstrap protocol settings")
    if not math.isfinite(float(target_fraction)) or not 0.0 < float(target_fraction) < 1.0:
        raise ValueError("target_fraction must be finite and strictly between zero and one")
    if not rows:
        raise ValueError("The NSRDB manifest contains no scenarios")

    by_month: dict[int, list[dict]] = {month: [] for month in range(1, 13)}
    by_id: dict[str, dict] = {}
    for raw in rows:
        row = dict(raw)
        sid = str(row.get("scenario_id") or row.get("id") or "").strip()
        if not sid:
            try:
                sid = f"{int(row.get('source_year', row['year'])):04d}-{int(row['month']):02d}-{int(row['day']):02d}"
            except Exception as exc:
                raise ValueError(f"Manifest scenario has no valid identifier: {row}") from exc
        try:
            month = int(row["month"])
            year = int(row.get("source_year", row.get("year")))
            day = int(row["day"])
            import datetime as _dt
            _dt.date(year, month, day)
        except Exception as exc:
            raise ValueError(f"Invalid calendar fields for scenario {sid!r}") from exc
        if not 1 <= month <= 12:
            raise ValueError(f"Invalid month for scenario {sid!r}")
        if sid in by_id:
            raise ValueError(f"Duplicate scenario ID in manifest: {sid}")
        row["scenario_id"] = sid
        row["month"] = month
        row["source_year"] = year
        by_id[sid] = row
        by_month[month].append(row)

    preferred = [str(x) for x in preferred_validation_ids]
    missing_preferred = sorted(set(preferred) - set(by_id))
    if missing_preferred:
        raise ValueError(f"Preferred validation scenarios missing from manifest: {missing_preferred}")
    preferred_by_month: dict[int, list[str]] = {m: [] for m in range(1, 13)}
    for sid in preferred:
        preferred_by_month[int(by_id[sid]["month"])].append(sid)

    validation_ids: list[str] = []
    test_ids: list[str] = []
    train_ids: list[str] = []
    for month in range(1, 13):
        candidates = by_month[month]
        minimum = v_per_month + 2  # validation + at least one test day + at least one training day
        if len(candidates) < minimum:
            raise ValueError(
                f"Month {month:02d} has {len(candidates)} scenarios; at least {minimum} "
                "are required for validation, test, and training partitions")
        preferred_month = sorted(preferred_by_month[month])
        if len(preferred_month) > v_per_month:
            raise ValueError(
                f"Month {month:02d} has {len(preferred_month)} preferred validation dates, "
                f"exceeding validation_days_per_month={v_per_month}")
        validation_month = list(preferred_month)
        remaining = [r for r in candidates if r["scenario_id"] not in set(validation_month)]
        remaining.sort(key=lambda r: _stable_key(split_seed, f"validation-{month}", r["scenario_id"]))
        while len(validation_month) < v_per_month:
            validation_month.append(remaining.pop(0)["scenario_id"])
        validation_ids.extend(validation_month)

        remaining.sort(key=lambda r: _stable_key(split_seed, f"test-{month}", r["scenario_id"]))
        actual_test_count = min(t_per_month, len(remaining) - 1)
        month_test = remaining[:actual_test_count]
        test_ids.extend(r["scenario_id"] for r in month_test)
        selected_test = {r["scenario_id"] for r in month_test}
        train_ids.extend(r["scenario_id"] for r in remaining[actual_test_count:])
        if selected_test.intersection(validation_month):
            raise RuntimeError("Internal scenario partition overlap")

    validation_ids = sorted(validation_ids)
    test_ids = sorted(test_ids)
    train_ids = sorted(train_ids)
    all_ids = set(by_id)
    if (set(train_ids) & set(validation_ids) or set(train_ids) & set(test_ids)
            or set(validation_ids) & set(test_ids)
            or set(train_ids) | set(validation_ids) | set(test_ids) != all_ids):
        raise RuntimeError("Scenario partition is not a disjoint exhaustive partition")

    try:
        from mbpo.env.nsrdb_weather import scenario_row_weight
        raw_weights = np.asarray([scenario_row_weight(by_id[sid]) for sid in train_ids], dtype=float)
    except Exception:
        def _fallback_weight(row):
            for key in ("probability", "weight", "sample_weight"):
                if row.get(key) is None:
                    continue
                try:
                    value = float(row[key])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value) and value >= 0.0:
                    return value
            return 1.0
        raw_weights = np.asarray([_fallback_weight(by_id[sid]) for sid in train_ids], dtype=float)
    if (not np.isfinite(raw_weights).all()) or (raw_weights < 0).any():
        raise ValueError("Training scenario weights must be finite and nonnegative")
    if raw_weights.sum() <= 0:
        raw_weights = np.ones(len(train_ids), dtype=float)
    probabilities = raw_weights / raw_weights.sum()

    body = {
        "protocol_version": PROTOCOL_VERSION,
        "split_seed": int(split_seed),
        "manifest_sha256": str(manifest_sha256),
        "validation_days_per_month": v_per_month,
        "test_days_per_month": t_per_month,
        "preferred_validation_ids": preferred,
        "evaluation_interval_episodes": int(evaluation_interval_episodes),
        "target_fraction": float(target_fraction),
        "sustain_checkpoints": int(sustain_checkpoints),
        "bootstrap_replicates": int(bootstrap_replicates),
        "train_ids": train_ids,
        "validation_ids": validation_ids,
        "test_ids": test_ids,
        "train_probabilities": [float(x) for x in probabilities],
        "month_counts": {
            str(m): {
                "train": sum(int(by_id[s]["month"]) == m for s in train_ids),
                "validation": sum(int(by_id[s]["month"]) == m for s in validation_ids),
                "test": sum(int(by_id[s]["month"]) == m for s in test_ids),
            } for m in range(1, 13)
        },
    }
    body["protocol_sha256"] = canonical_json_sha256(body)
    return body


# The block scheduler is an optional TRAIN collection protocol, not a new MDP.
BLOCK_SCHEDULE_MODE = 'focused_day_blocks_v2'


def validate_block_settings(settings):
    keys = {'focus_episodes', 'rehearsal_episodes', 'fixed_draw', 'fixed_initial_orientation'}
    if not isinstance(settings, dict) or not keys <= set(settings) or set(settings)-keys-{'focus_ids'}:
        raise ValueError(f'Training blocks require {sorted(keys)}; optional focus_ids')
    f, r, draw, pose = (settings[k] for k in ('focus_episodes', 'rehearsal_episodes', 'fixed_draw', 'fixed_initial_orientation'))
    if type(f) is not int or f < 1 or type(r) is not int or r < 0:
        raise ValueError('focus_episodes must be positive; rehearsal_episodes must be nonnegative')
    if draw is not None and (type(draw) is not int or draw < 0):
        raise ValueError('fixed_draw must be a nonnegative integer or None')
    if type(pose) is not bool:
        raise ValueError('fixed_initial_orientation must be boolean')
    chosen = settings.get('focus_ids')
    if chosen is not None:
        if (not isinstance(chosen, (list, tuple)) or len(chosen)<1
                or any(not isinstance(sid, str) or not sid for sid in chosen)
                or len(set(chosen))!=len(chosen)):
            raise ValueError('focus_ids must be None or a nonempty list of unique TRAIN scenario IDs')
        chosen = list(chosen)
    return dict(settings, focus_ids=chosen)


def configure_training_blocks(protocol, settings):
    if settings is None:
        return protocol
    spec = validate_block_settings(settings)
    ids = list(protocol['train_ids'])
    if len(set(ids)) != len(ids) or set(ids) & (set(protocol['validation_ids']) | set(protocol['test_ids'])):
        raise ValueError('Invalid or overlapping TRAIN IDs')
    if spec['focus_ids'] is not None and not set(spec['focus_ids']) <= set(ids):
        raise ValueError('focus_ids contain nontraining historical days')
    if len(ids) < 2 or spec['rehearsal_episodes'] > len(ids)-1:
        raise ValueError('Not enough independent TRAIN days for requested rehearsal block')
    weights = np.asarray(protocol['train_probabilities'], dtype=float)
    if weights.shape != (len(ids),) or not np.allclose(weights, 1./len(ids), rtol=0., atol=1e-12):
        raise ValueError('Block scheduling requires uniform original scenario weights; weighted IID remains available')
    body = dict(protocol)
    body['training_blocks'] = dict(mode=BLOCK_SCHEDULE_MODE, **spec)
    body.pop('protocol_sha256', None)
    body['protocol_sha256'] = canonical_json_sha256(body)
    return body


class DayBlockSchedule:
    """Pure episode-indexed day selection; no state from policy or evaluation.

    Focus days are a seeded permutation of eligible TRAIN days, repeated only
    after a full pass. Each block begins with unique randomly chosen rehearsal
    days excluding its focus day, then repeats the focus day. Only the cached
    plan is mutable; any index can be reconstructed without replaying RNG calls.
    """
    def __init__(self, protocol, seed):
        raw = dict(protocol['training_blocks'])
        if raw.pop('mode', None) != BLOCK_SCHEDULE_MODE:
            raise ValueError('Unknown training block mode')
        self.spec = validate_block_settings(raw)
        self.ids = tuple(protocol['train_ids'])
        self.seed = int(seed)
        self.split_seed = int(protocol['split_seed'])
        if self.seed < 0 or self.split_seed < 0 or len(self.ids) < 2 or len(set(self.ids)) != len(self.ids):
            raise ValueError('Invalid block scheduler seed or TRAIN IDs')
        if set(self.ids) & (set(protocol['validation_ids']) | set(protocol['test_ids'])):
            raise ValueError('Evaluation scenario leaked into block scheduler')
        self.anchor_ids = tuple(self.spec['focus_ids'] or self.ids)
        if not set(self.anchor_ids) <= set(self.ids):
            raise ValueError('Nontraining focus day')
        self._id_index = {sid: i for i, sid in enumerate(self.ids)}
        self.focus = self.spec['focus_episodes']
        self.rehearsal = self.spec['rehearsal_episodes']
        if self.rehearsal > len(self.ids)-1:
            raise ValueError('Insufficient distinct rehearsal days')
        weights = np.asarray(protocol['train_probabilities'], dtype=float)
        if weights.shape != (len(self.ids),) or not np.allclose(weights, 1./len(self.ids), rtol=0., atol=1e-12):
            raise ValueError('Nonuniform weights are incompatible with this block scheduler')
        self.width = self.focus + self.rehearsal
        # Independent streams for anchor order and each rehearsal set.
        self.order = None
        self._cycle = -1
        self._block = None
        self._rehearsal = ()

    def _raw_order(self, cycle):
        return np.random.default_rng(np.random.SeedSequence(
            [self.seed, self.split_seed, 0, cycle])).permutation(len(self.anchor_ids))

    def _anchor_order(self, cycle):
        if cycle != self._cycle:
            n = len(self.anchor_ids)
            # With exactly two days, alternating is the only order that
            # avoids merging blocks at every pass boundary. For n>=3 the
            # swap never changes the last entry, enabling random access.
            order = self._raw_order(0 if n <= 2 else cycle)
            if n >= 3 and cycle and order[0] == self._raw_order(cycle-1)[-1]:
                order[0], order[1] = order[1], order[0]
            self.order, self._cycle = order, cycle
        return self.order

    def at(self, completed_episodes):
        if type(completed_episodes) is not int or completed_episodes < 0:
            raise ValueError('Episode index must be a nonnegative integer')
        block, offset = divmod(completed_episodes, self.width)
        cycle, position = divmod(block, len(self.anchor_ids))
        anchor = self.anchor_ids[int(self._anchor_order(cycle)[position])]
        anchor_index = self._id_index[anchor]
        if offset < self.rehearsal:
            if self._block != block:
                rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.split_seed, 1, block]))
                # Sample the indices of N-1 non-anchor days without replacement.
                selected = rng.choice(len(self.ids)-1, size=self.rehearsal, replace=False)
                self._rehearsal = tuple(self.ids[int(i)+(int(i)>=anchor_index)] for i in selected)
                self._block = block
            return self._rehearsal[offset], 'rehearsal', block, anchor
        return anchor, 'focus', block, anchor


def strict_block_max_days(schedule, replay_size, horizon, epochs=None):
    """Necessary upper bound at arbitrary replay offsets, not a gate guarantee."""
    if schedule.rehearsal != 0:
        raise ValueError('Strict-block bound requires zero rehearsal episodes')
    if type(replay_size) is not int or replay_size < 1 or type(horizon) is not int or horizon < 1:
        raise ValueError('Invalid replay capacity or horizon')
    length = horizon * schedule.focus
    bound = min(len(schedule.anchor_ids), 1 + (replay_size + length - 2)//length)
    if epochs is not None:
        if type(epochs) is not int or epochs < 1:
            raise ValueError('Invalid episode budget')
        bound = min(bound, (epochs + schedule.focus - 1)//schedule.focus)
    return bound


def required_model_days(model):
    """Necessary count; persistent role assignments can require many more."""
    m = int(model.min_holdout_scenarios)
    if model.require_model_skill:
        return m + 2*max(8, m)
    return 3*m if model.gjs_quantile is not None else 2*m


def audit_block_history(protocol, seed, rows, horizon, *, expected_epochs=None):
    """Check actual collected days and fixed draw consistency, not return values."""
    schedule = DayBlockSchedule(protocol, seed)
    fixed = {}
    count = 0
    for count, row in enumerate(rows, 1):
        sid = row['scenario_id']
        if (int(row['epoch']) != count or int(row['env_steps']) != count*horizon
                or sid != schedule.at(count-1)[0]):
            raise ValueError(f'Real collection differs from frozen block schedule at episode {count}')
        if schedule.spec['fixed_draw'] is not None:
            # Managed runs require enabled uncertainty. CSV stores exact decimal seeds.
            v = row['weather_realization_seed']
            if v is None or int(v)<0 or str(v)!=str(int(v)):
                raise ValueError('Missing or invalid fixed weather seed')
            if sid in fixed and fixed[sid] != int(v):
                raise ValueError('Fixed weather draw changed for a repeated historical day')
            fixed[sid] = int(v)
    if expected_epochs is not None and count != expected_epochs:
        raise ValueError('Incomplete block history')
    return fixed



def build_year_heldout_protocol_from_rows(
    rows: list[dict], *, manifest_sha256: str, heldout_year: int,
    split_seed: int = 2026, validation_days_per_month: int = 1,
    preferred_validation_ids=(), evaluation_interval_episodes: int = 50,
    target_fraction: float = 0.90, sustain_checkpoints: int = 2,
    bootstrap_replicates: int = 2000,
) -> dict:
    # Train/validate on all non-held-out years; test only on the held-out year.
    import datetime as _dt
    if type(heldout_year) is not int:
        raise ValueError("heldout_year must be an integer source year")
    year = heldout_year
    by_id = {}
    for raw in rows:
        row = dict(raw)
        source_year = int(row.get("source_year", row.get("year")))
        month, day = int(row["month"]), int(row["day"])
        _dt.date(source_year, month, day)
        sid = str(row.get("scenario_id") or row.get("id") or
                  f"{source_year:04d}-{month:02d}-{day:02d}")
        if sid in by_id:
            raise ValueError(f"Duplicate scenario ID in year-held-out manifest: {sid}")
        row.update(scenario_id=sid, source_year=source_year, month=month)
        by_id[sid] = row
    if not by_id:
        raise ValueError("Empty scenario manifest")
    heldout = [row for row in by_id.values() if row["source_year"] == year]
    development = [row for row in by_id.values() if row["source_year"] != year]
    if not heldout or not development:
        raise ValueError(f"Held-out year {year} or development years are absent")
    heldout_months = {int(row["month"]) for row in heldout}
    if heldout_months != set(range(1, 13)):
        missing = sorted(set(range(1, 13)) - heldout_months)
        raise ValueError(f"Held-out year {year} lacks calendar-month coverage: {missing}")
    dev_ids = {row["scenario_id"] for row in development}
    preferred = [str(x) for x in preferred_validation_ids if str(x) in dev_ids]
    dev = build_scenario_protocol_from_rows(
        development, manifest_sha256=manifest_sha256, split_seed=split_seed,
        validation_days_per_month=validation_days_per_month,
        test_days_per_month=1, preferred_validation_ids=preferred,
        evaluation_interval_episodes=evaluation_interval_episodes,
        target_fraction=target_fraction, sustain_checkpoints=sustain_checkpoints,
        bootstrap_replicates=bootstrap_replicates)
    train_ids = sorted(list(dev["train_ids"]) + list(dev["test_ids"]))
    validation_ids = list(dev["validation_ids"])
    test_ids = sorted(row["scenario_id"] for row in heldout)
    if any(not any(int(by_id[sid]["month"]) == month for sid in train_ids)
           for month in range(1, 13)):
        raise ValueError("Year-held-out development data must retain at least one TRAIN day in every month")
    if any(not any(int(by_id[sid]["month"]) == month for sid in validation_ids)
           for month in range(1, 13)):
        raise ValueError("Year-held-out development data must retain at least one VALIDATION day in every month")
    all_ids = set(by_id)
    if (set(train_ids) & set(validation_ids) or set(train_ids) & set(test_ids)
            or set(validation_ids) & set(test_ids)
            or set(train_ids) | set(validation_ids) | set(test_ids) != all_ids):
        raise RuntimeError("Year-held-out split is not disjoint and exhaustive")
    try:
        from mbpo.env.nsrdb_weather import scenario_row_weight
        weights = np.asarray([scenario_row_weight(by_id[sid]) for sid in train_ids], dtype=float)
    except ImportError:
        def fallback_weight(row):
            for key in ("probability", "weight", "sample_weight"):
                if row.get(key) is None:
                    continue
                try:
                    value = float(row[key])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value) and value >= 0.0:
                    return value
            return 1.0
        weights = np.asarray([fallback_weight(by_id[sid]) for sid in train_ids], dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Year-held-out training weights must be finite and nonnegative")
    if weights.sum() <= 0:
        weights = np.ones(len(train_ids), dtype=float)
    weights = weights / weights.sum()
    body = {
        "protocol_version": "pv_nsrdb_year_heldout_v1",
        "split_strategy": "year_heldout",
        "heldout_year": year,
        "development_years": sorted({row["source_year"] for row in development}),
        "split_seed": int(split_seed),
        "manifest_sha256": str(manifest_sha256),
        "validation_days_per_month": int(validation_days_per_month),
        "test_days_per_month": 0,
        "preferred_validation_ids": preferred,
        "evaluation_interval_episodes": int(evaluation_interval_episodes),
        "target_fraction": float(target_fraction),
        "sustain_checkpoints": int(sustain_checkpoints),
        "bootstrap_replicates": int(bootstrap_replicates),
        "train_ids": train_ids,
        "validation_ids": validation_ids,
        "test_ids": test_ids,
        "train_source_years": [int(by_id[sid]["source_year"]) for sid in train_ids],
        "validation_source_years": [int(by_id[sid]["source_year"]) for sid in validation_ids],
        "test_source_years": [int(by_id[sid]["source_year"]) for sid in test_ids],
        "train_probabilities": [float(x) for x in weights],
        "month_counts": {
            str(month): {
                "train": sum(int(by_id[sid]["month"]) == month for sid in train_ids),
                "validation": sum(int(by_id[sid]["month"]) == month for sid in validation_ids),
                "test": sum(int(by_id[sid]["month"]) == month for sid in test_ids),
            } for month in range(1, 13)},
        "heldout_year_test_days": len(test_ids),
    }
    body["protocol_sha256"] = canonical_json_sha256(body)
    return body



def build_scenario_protocol(manifest_path: str | Path, protocol_config: dict) -> dict:
    from mbpo.env.nsrdb_weather import load_scenario_manifest
    manifest_path = Path(manifest_path).resolve()
    manifest = load_scenario_manifest(manifest_path)
    common = dict(
        manifest_sha256=file_sha256(manifest_path),
        split_seed=int(protocol_config.get("split_seed", 2026)),
        validation_days_per_month=int(protocol_config.get("validation_days_per_month", 1)),
        preferred_validation_ids=protocol_config.get("preferred_validation_ids", ()),
        evaluation_interval_episodes=int(protocol_config.get("evaluation_interval_episodes", 50)),
        target_fraction=float(protocol_config.get("target_fraction", 0.90)),
        sustain_checkpoints=int(protocol_config.get("sustain_checkpoints", 2)),
        bootstrap_replicates=int(protocol_config.get("bootstrap_replicates", 2000)),
    )
    heldout_env = os.environ.get("PV_YEAR_HELDOUT_YEAR")
    if heldout_env is not None:
        try:
            heldout_year = int(heldout_env)
        except (TypeError, ValueError) as exc:
            raise ValueError("PV_YEAR_HELDOUT_YEAR must be an integer source year") from exc
        if str(heldout_year) != str(heldout_env).strip():
            raise ValueError("PV_YEAR_HELDOUT_YEAR must be a canonical integer")
        body = build_year_heldout_protocol_from_rows(
            manifest["scenarios"], heldout_year=heldout_year, **common)
    else:
        body = build_scenario_protocol_from_rows(
            manifest["scenarios"],
            test_days_per_month=int(protocol_config.get("test_days_per_month", 2)),
            **common)
    return configure_training_blocks(body, protocol_config.get("training_blocks"))


def persist_scenario_protocol(run_dir: str | Path, protocol: dict, *, resume: bool) -> Path:
    path = Path(run_dir) / "scenario_split.json"
    if resume:
        if not path.is_file():
            raise FileNotFoundError("Resume requires scenario_split.json from the original run")
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved != protocol:
            raise ValueError("Scenario split differs from the original run; refusing resume")
    else:
        if path.exists():
            raise FileExistsError(f"Scenario split already exists: {path}")
        write_json_atomic(path, protocol)
    return path


def prepare_run_metadata(
    run_dir: str | Path, *, algorithm: str, seed: int, config_sha256: str,
    shared_sac_config_sha256: str, resolved_mdp: dict, protocol: dict,
    horizon: int, resume: bool, policy_observation_mode: str = "geometry10",
    policy_encoder=None,
) -> dict:
    run_dir = Path(run_dir)
    path = run_dir / "run_metadata.json"
    metadata = {
        "run_schema": 3,
        "algorithm": str(algorithm),
        "seed": int(seed),
        "config_sha256": str(config_sha256),
        "shared_sac_config_sha256": str(shared_sac_config_sha256),
        "resolved_mdp_sha256": canonical_json_sha256(resolved_mdp),
        "clock_contract": resolved_mdp.get("interval_physics"),
        "convergence_report_sha256": os.environ.get("PV_AUDIT_EXPECTED_CONVERGENCE"),
        "scenario_protocol_sha256": protocol["protocol_sha256"],
        "scenario_split_file": "scenario_split.json",
        "state_dim": STATE_DIM,
        "observation_mode": MODE,
        "action_semantics": ACTION_SEMANTICS,
        "action_dim": ACTION_DIM,
        "horizon": int(horizon),
        "power_model": resolved_mdp.get("power_model", "legacy"),
        "movement_penalty": float(resolved_mdp.get("movement_penalty", 0.0)),
        "movement_cost_mode": resolved_mdp.get("movement_cost_mode"),
        "energy_objective": (
            "gross_DC_kWh_no_actuator_consumption"
            if float(resolved_mdp.get("movement_penalty", 0.0)) == 0.0
            else "DC_kWh_less_configured_movement_cost"),
        "evaluation_protocol_version": protocol.get("protocol_version", PROTOCOL_VERSION),
        "evaluation_interval_episodes": int(protocol["evaluation_interval_episodes"]),
        "target_fraction": float(protocol["target_fraction"]),
        "sustain_checkpoints": int(protocol["sustain_checkpoints"]),
        "bootstrap_replicates": int(protocol["bootstrap_replicates"]),
        "validation_scenario_ids": list(protocol["validation_ids"]),
        "test_scenario_ids": list(protocol["test_ids"]),
        "training_status": "in_progress",
    }
    if policy_observation_mode != "geometry10":
        from SB3_workspace.env import policy_bounds, policy_features
        metadata["policy_observation_mode"] = policy_observation_mode
        metadata["policy_state_dim"] = len(policy_bounds(policy_observation_mode)[0])
        metadata["policy_observation_features"] = list(policy_features(policy_observation_mode))
    if policy_encoder is not None:
        from SB3_workspace.features import normalize_encoder, policy_input_bounds
        if algorithm != 'sac':
            raise ValueError('Temporal encoder is standalone SAC only')
        metadata['policy_encoder'] = normalize_encoder(policy_observation_mode, policy_encoder)
        metadata['policy_observation_shape'] = list(policy_input_bounds(policy_observation_mode, policy_encoder)[0].shape)
    if resume:
        if not path.is_file():
            raise FileNotFoundError("Resume requires run_metadata.json from the original run")
        saved = json.loads(path.read_text(encoding="utf-8"))
        for key, value in metadata.items():
            if key == "training_status":
                continue
            if saved.get(key) != value:
                raise ValueError(f"Run metadata mismatch for {key}: {saved.get(key)!r} != {value!r}")
        return saved
    if path.exists():
        raise FileExistsError(f"Run metadata already exists: {path}")
    metadata["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_json_atomic(path, metadata)
    return metadata


def finish_run_metadata(run_dir: str | Path, *, final_epoch: int, env_steps: int,
                        training_seconds: float, status: str = "completed") -> None:
    path = Path(run_dir) / "run_metadata.json"
    if not path.is_file():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update({"training_status": status, "final_epoch": int(final_epoch),
                 "final_env_steps": int(env_steps),
                 "training_loop_seconds": float(training_seconds),
                 "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    if status == 'completed' and (Path(run_dir)/'training_identity.json').is_file():
        from mbpo.audit_support import sha_file
        from mbpo.audit_release import completed_training_files, check_final_checkpoint
        check_final_checkpoint(run_dir,data)
        data['training_output_sha256']=completed_training_files(run_dir,data)
        data['final_checkpoint_sha256']=sha_file(Path(run_dir)/'latest.pt')
        data['training_identity_sha256']=sha_file(Path(run_dir)/'training_identity.json')
    write_json_atomic(path, data)


def _write_csv_replace(path: Path, fieldnames: list[str], rows: list[dict], *, replace_key: str | None = None,
                       replace_value: Any = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    old_rows = []
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            old_rows = list(reader)
    if replace_key is not None:
        old_rows = [r for r in old_rows if str(r.get(replace_key)) != str(replace_value)]
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(old_rows)
        writer.writerows(rows)
    os.replace(tmp, path)


class PeriodicEvaluator:
    """Evaluate deterministic policies and common baselines on fixed validation days."""

    def __init__(self, env, protocol: dict, run_dir: str | Path, *, algorithm: str,
                 seed: int, config_sha256: str, resolved_mdp: dict):
        self.env = env
        self.protocol = protocol
        self.run_dir = Path(run_dir)
        self.algorithm = str(algorithm)
        self.seed = int(seed)
        self.config_sha256 = str(config_sha256)
        self.resolved_mdp_sha256 = canonical_json_sha256(resolved_mdp)
        self.validation_ids = list(protocol["validation_ids"])
        if tuple(getattr(self.env.observation_space, "shape", ())) != (STATE_DIM,):
            raise ValueError(f"Periodic evaluator requires {STATE_DIM} geometry-aware observation features")
        if tuple(getattr(self.env.action_space, "shape", ())) != (ACTION_DIM,):
            raise ValueError(f"Periodic evaluator requires {ACTION_DIM} continuous actions")
        if bool(getattr(self.env.unwrapped, "randomize_initial_orientation", False)):
            raise ValueError("Periodic evaluation requires a fixed initial panel orientation for paired scenarios")
        self.eval_dir = self.run_dir / "periodic_evaluation"
        self.snapshot_dir = self.run_dir / "policy_snapshots"
        self.eval_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.references_path = self.eval_dir / "evaluation_references.csv"
        self._ensure_references()
        write_json_atomic(self.eval_dir / "protocol.json", {
            "protocol_version": protocol.get("protocol_version", PROTOCOL_VERSION),
            "scenario_protocol_sha256": protocol["protocol_sha256"],
            "validation_scenario_ids": self.validation_ids,
            "evaluation_interval_episodes": int(protocol["evaluation_interval_episodes"]),
            "target_fraction": float(protocol["target_fraction"]),
            "sustain_checkpoints": int(protocol["sustain_checkpoints"]),
            "bootstrap_replicates": int(protocol["bootstrap_replicates"]),
            "policy_evaluation": "deterministic_actor_mean_tanh",
            "action_semantics": ACTION_SEMANTICS,
            "astronomical_baseline": "absolute_solar_target_with_shared_per_step_slew_limits",
            "environment": "original StageAPVTrackingEnv; no learned model transitions",
            "training_diagnostics_window_episodes": 50,
            "direction_reversal_threshold_deg": 1.0,
            "solar_misalignment_sampling": "post-step control-boundary pose; DNI-weighted over daylight",
            "q_metric_units": "SB3 replay reward units; target_mean is entropy-adjusted Bellman target",
            "actor_std_definition": "mean pre-tanh Gaussian standard deviation in normalized action coordinates",
            "geometry10_command_slew_limits_deg_per_step": {
                "tilt": float(getattr(self.env.unwrapped, "max_delta_tilt", 5.0)),
                "azimuth": float(getattr(self.env.unwrapped, "max_delta_azimuth", 10.0)),
            },
            "energy_objective": (
                "gross_DC_kWh_no_actuator_consumption"
                if float(self.env.unwrapped.movement_penalty) == 0.0
                else "DC_kWh_less_configured_movement_cost"),
            "movement_cost_mode": str(self.env.unwrapped.movement_cost_mode),
        })

    def _run_episode(self, scenario_id: str, *, policy=None, controller: str = "fixed") -> dict:
        # A fixed common uncertainty realization maintains identical
        # reference and learned-policy weather at every checkpoint.
        from SB3_workspace.features import evaluation_environment
        env = evaluation_environment(policy if controller == 'policy' else None, self.env)
        obs = env.reset(scenario_id=scenario_id, realization_id=0)
        gross = 0.0
        movement = 0.0
        net = 0.0
        steps = 0
        infos = []
        underlying = env.unwrapped
        for _ in range(env.horizon):
            if controller == "policy":
                from SB3_workspace.env import observation_for_policy
                action = policy.act(observation_for_policy(policy, env, obs), deterministic=True)
            elif controller == "fixed":
                action = hold_action(float(underlying.tilt), float(underlying.azimuth))
            elif controller == "dual_axis_instantaneous":
                action = astronomical_action(underlying)
            else:
                raise ValueError(f"Unknown evaluation controller: {controller}")
            obs, reward, done, info = env.step(action)
            if str(info.get("scenario_id")) != str(scenario_id):
                raise RuntimeError("Evaluation environment changed the explicitly selected NSRDB scenario")
            infos.append(info)
            gross += float(info["energy_kwh"])
            movement += float(info["movement_cost"])
            net += float(reward)
            steps += 1
            if done:
                break
        if steps != self.env.horizon:
            raise RuntimeError(f"Incomplete evaluation episode for {scenario_id}: {steps} steps")
        from mbpo.env.tracking_diagnostics import motion_diagnostics
        return {"scenario_id": scenario_id, "net_energy_kwh": net,
                "gross_energy_kwh": gross, "movement_cost_kwh": movement,
                **motion_diagnostics(infos), "episode_steps": steps}

    def _training_window_metrics(self, epoch: int, window: int = 50) -> dict:
        """Aggregate the latest training-window SAC diagnostics for this checkpoint."""
        if int(epoch) <= 0:
            return {}
        history = self.run_dir / "episodes.csv"
        if not history.is_file():
            raise FileNotFoundError(f"Training history required for checkpoint diagnostics: {history}")
        with history.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        lower = max(0, int(epoch) - int(window))
        selected = [row for row in rows if lower < int(row["epoch"]) <= int(epoch)]
        expected = min(int(window), int(epoch))
        if len(selected) != expected:
            raise RuntimeError(
                f"Checkpoint {epoch}: expected {expected} recent episode rows, found {len(selected)}")
        keys = ("entropy", "actor_std", "q_mean", "target_mean",
                "critic_grad_norm", "actor_grad_norm", "critic_loss",
                "actor_loss", "alpha_loss", "alpha")
        valid = []
        for row in selected:
            try:
                values = {key: float(row[key]) for key in keys}
            except (KeyError, TypeError, ValueError):
                continue
            if all(np.isfinite(value) for value in values.values()):
                valid.append(values)
        result = {"training_diagnostics_window_episodes": int(window),
                  "training_diagnostics_valid_episodes": int(len(valid))}
        for key in keys:
            result[f"train_{key}_mean_last_{window}"] = (
                float(np.mean([row[key] for row in valid])) if valid else None)

        # Recent per-day training performance, in addition to the per-episode rows.
        day_fields = {
            "mean_net_energy_kwh": "return_kwh",
            "mean_gross_energy_kwh": "gross_energy_kwh",
            "mean_movement_cost_kwh": "movement_cost_kwh",
            "mean_tilt_travel_deg": "tilt_travel_deg",
            "mean_azimuth_travel_deg": "azimuth_travel_deg",
            "mean_total_direction_reversals": "total_direction_reversals",
            "mean_daylight_solar_misalignment_deg": "mean_daylight_solar_misalignment_deg",
            "mean_dni_weighted_solar_misalignment_deg": "dni_weighted_solar_misalignment_deg",
        }
        grouped = {}
        for row in selected:
            scenario_id = str(row.get("scenario_id", ""))
            if scenario_id:
                grouped.setdefault(scenario_id, []).append(row)
        focus_ids = (self.protocol.get("training_blocks") or {}).get("focus_ids") or []
        for scenario_id in focus_ids:
            scenario_id = str(scenario_id)
            day_rows = grouped.get(scenario_id, [])
            prefix = f"train_day_{scenario_id}"
            result[f"{prefix}_episodes_last_{window}"] = int(len(day_rows))
            for output_key, source_key in day_fields.items():
                values = []
                for row in day_rows:
                    try:
                        value = float(row[source_key])
                    except (KeyError, TypeError, ValueError):
                        continue
                    if np.isfinite(value):
                        values.append(value)
                result[f"{prefix}_{output_key}_last_{window}"] = (
                    float(np.mean(values)) if values else None)
        return result

    def _ensure_references(self) -> None:
        if self.references_path.is_file():
            with self.references_path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            ids = [r.get("scenario_id") for r in rows]
            if ids != self.validation_ids:
                raise ValueError("Saved evaluation baseline scenarios differ from scenario_split.json")
            for row in rows:
                if row.get("action_semantics") != ACTION_SEMANTICS:
                    raise ValueError("Cached baseline uses incompatible action semantics")
                for key in ("fixed_net_energy_kwh", "dual_axis_net_energy_kwh"):
                    if not math.isfinite(float(row[key])):
                        raise ValueError("Nonfinite saved evaluation reference")
            return
        rows = []
        for sid in self.validation_ids:
            fixed = self._run_episode(sid, controller="fixed")
            dual = self._run_episode(sid, controller="dual_axis_instantaneous")
            rows.append({
                "scenario_id": sid,
                "action_semantics": ACTION_SEMANTICS,
                "fixed_net_energy_kwh": fixed["net_energy_kwh"],
                "fixed_gross_energy_kwh": fixed["gross_energy_kwh"],
                "fixed_movement_cost_kwh": fixed["movement_cost_kwh"],
                "dual_axis_net_energy_kwh": dual["net_energy_kwh"],
                "dual_axis_gross_energy_kwh": dual["gross_energy_kwh"],
                "dual_axis_movement_cost_kwh": dual["movement_cost_kwh"],
                "episode_steps": fixed["episode_steps"],
            })
            for prefix, result in (("fixed", fixed), ("dual_axis", dual)):
                for key in ("tilt_travel_deg", "azimuth_travel_deg",
                            "tilt_direction_reversals", "azimuth_direction_reversals",
                            "total_direction_reversals", "mean_daylight_solar_misalignment_deg",
                            "dni_weighted_solar_misalignment_deg", "daylight_misalignment_samples"):
                    rows[-1][f"{prefix}_{key}"] = result[key]
        fields = list(rows[0])
        _write_csv_replace(self.references_path, fields, rows)

    def _evaluation_manifest(self, epoch, env_steps):
        from mbpo.audit_support import digest, sha_file
        def rows_at(name):
            with (self.eval_dir/name).open(newline='', encoding='utf-8') as stream:
                return [r for r in csv.DictReader(stream) if int(r['epoch']) == int(epoch)]
        days=rows_at('evaluation_days.csv'); ag=rows_at('evaluations.csv')
        if len(ag)!=1 or len(days)!=len(self.validation_ids) or {r['scenario_id'] for r in days}!=set(self.validation_ids):
            raise ValueError('Incomplete periodic evaluation grid')
        for row in days+ag:
            if int(row['env_steps'])!=int(env_steps) or row['algorithm']!=self.algorithm or int(row['seed'])!=self.seed:
                raise ValueError('Periodic evaluation identity mismatch')
        values=np.asarray([float(r['net_energy_kwh']) for r in days])
        if not np.isfinite(values).all() or not np.isclose(values.mean(),float(ag[0]['mean_net_energy_kwh']),rtol=1e-8,atol=1e-10):
            raise ValueError('Periodic aggregate mismatch')
        snapshot=self.snapshot_dir/f"{self.algorithm}_seed{self.seed}_epoch{int(epoch):05d}.pt"
        return {'epoch':int(epoch),'env_steps':int(env_steps),'days':digest(days),'aggregate':digest(ag),'snapshot_sha256':sha_file(snapshot)}

    def has_evaluation(self, *, epoch: int, env_steps: int) -> bool:
        from mbpo.audit_support import read_json
        path=self.eval_dir/f'complete_{int(epoch):05d}.json'
        try:
            return read_json(path)==self._evaluation_manifest(epoch,env_steps)
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def reconcile(self, epoch, horizon):
        """Discard only artifacts beyond the committed checkpoint; verify earlier evaluations."""
        for name in ('evaluation_days.csv','evaluations.csv'):
            path=self.eval_dir/name
            if not path.is_file(): continue
            with path.open(newline='',encoding='utf-8') as stream:
                reader=csv.DictReader(stream); fields=reader.fieldnames; rows=list(reader)
            keep=[r for r in rows if int(r['epoch'])<=epoch]
            if len(keep)!=len(rows):
                import io
                from mbpo.audit_support import atomic_bytes
                output=io.StringIO(newline=''); writer=csv.DictWriter(output,fieldnames=fields)
                writer.writeheader(); writer.writerows(keep); atomic_bytes(path,output.getvalue().encode())
        for path in self.eval_dir.glob('complete_*.json'):
            if int(path.stem.split('_')[-1])>epoch: path.unlink()
        for path in self.snapshot_dir.glob(f'{self.algorithm}_seed{self.seed}_epoch*.pt'):
            if int(path.stem.rsplit('epoch',1)[1])>epoch: path.unlink()
        interval=int(self.protocol['evaluation_interval_episodes'])
        for earlier in range(interval,epoch,interval):
            if not self.has_evaluation(epoch=earlier,env_steps=earlier*horizon):
                raise ValueError(f'Committed historical evaluation {earlier} is missing or corrupt; cannot reconstruct from latest policy')

    def evaluate(self, policy, *, epoch: int, env_steps: int, updates: int) -> dict:
        started = time.perf_counter()
        actor = getattr(policy, "actor", None)
        was_training = bool(actor.training) if actor is not None else None
        if actor is not None:
            actor.eval()
        try:
            from mbpo.audit_support import preserve_global_rng
            day_rows = []
            with preserve_global_rng():
                for sid in self.validation_ids:
                    result = self._run_episode(sid, policy=policy, controller="policy")
                    day_rows.append({
                        "algorithm": self.algorithm, "seed": self.seed,
                        "epoch": int(epoch), "env_steps": int(env_steps),
                        "scenario_id": sid, **result,
                    })
        finally:
            if actor is not None and was_training:
                actor.train()
        values = np.asarray([r["net_energy_kwh"] for r in day_rows], dtype=float)
        gross = np.asarray([r["gross_energy_kwh"] for r in day_rows], dtype=float)
        movement = np.asarray([r["movement_cost_kwh"] for r in day_rows], dtype=float)
        def mean_metric(key):
            values = [float(row[key]) for row in day_rows
                      if np.isfinite(float(row[key]))]
            return float(np.mean(values)) if values else float('nan')
        elapsed = time.perf_counter() - started
        aggregate = {
            "algorithm": self.algorithm, "seed": self.seed,
            "epoch": int(epoch), "env_steps": int(env_steps), "updates": int(updates),
            "n_scenarios": len(day_rows),
            "mean_net_energy_kwh": float(values.mean()),
            "sd_net_energy_kwh": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "median_net_energy_kwh": float(np.median(values)),
            "mean_gross_energy_kwh": float(gross.mean()),
            "mean_movement_cost_kwh": float(movement.mean()),
            "mean_tilt_travel_deg": mean_metric("tilt_travel_deg"),
            "mean_azimuth_travel_deg": mean_metric("azimuth_travel_deg"),
            "mean_tilt_direction_reversals": mean_metric("tilt_direction_reversals"),
            "mean_azimuth_direction_reversals": mean_metric("azimuth_direction_reversals"),
            "mean_total_direction_reversals": mean_metric("total_direction_reversals"),
            "mean_daylight_solar_misalignment_deg": mean_metric("mean_daylight_solar_misalignment_deg"),
            "mean_dni_weighted_solar_misalignment_deg": mean_metric("dni_weighted_solar_misalignment_deg"),
            "evaluation_seconds": float(elapsed),
        }
        aggregate.update(self._training_window_metrics(epoch, window=50))
        eval_dir = self.eval_dir
        day_fields = list(day_rows[0])
        _write_csv_replace(eval_dir / "evaluation_days.csv", day_fields, day_rows,
                           replace_key="epoch", replace_value=epoch)
        aggregate_fields = list(aggregate)
        _write_csv_replace(eval_dir / "evaluations.csv", aggregate_fields, [aggregate],
                           replace_key="epoch", replace_value=epoch)
        self._save_policy_snapshot(policy, epoch=epoch, env_steps=env_steps, updates=updates)
        from mbpo.audit_support import atomic_json
        from mbpo.audit_release import check_snapshot
        check_snapshot(self.snapshot_dir/f"{self.algorithm}_seed{self.seed}_epoch{int(epoch):05d}.pt",self.algorithm,self.seed,epoch,env_steps,updates,self.config_sha256,self.protocol['protocol_sha256'],self.resolved_mdp_sha256)
        atomic_json(self.eval_dir/f'complete_{int(epoch):05d}.json', self._evaluation_manifest(epoch,env_steps))
        return aggregate

    def _save_policy_snapshot(self, policy, *, epoch: int, env_steps: int, updates: int) -> Path:
        import torch
        path = self.snapshot_dir / f"{self.algorithm}_seed{self.seed}_epoch{int(epoch):05d}.pt"
        metadata = {
            "snapshot_schema": 1, "algorithm": self.algorithm, "seed": self.seed,
            "epoch": int(epoch), "env_steps": int(env_steps), "updates": int(updates),
            "config_sha256": self.config_sha256,
            "scenario_protocol_sha256": self.protocol["protocol_sha256"],
            "resolved_mdp_sha256": self.resolved_mdp_sha256,
            "state_dim": STATE_DIM, "action_dim": ACTION_DIM, "observation_mode": MODE,
            "policy_action": "tanh(actor_mean); deterministic evaluation",
        }
        if getattr(policy, "observation_mode", "geometry10") != "geometry10":
            metadata["policy_observation_mode"] = policy.observation_mode
            metadata["policy_state_dim"] = policy.state_dim
        if getattr(policy, 'policy_encoder', None) is not None:
            metadata['policy_encoder'] = policy.policy_encoder
            metadata['policy_observation_shape'] = list(policy.observation_shape)
        state = {k: v.detach().cpu().clone() for k, v in policy.actor.state_dict().items()}
        tmp = path.with_suffix(".tmp")
        torch.save({"metadata": metadata, "actor_state_dict": state}, tmp)
        os.replace(tmp, path)
        return path
