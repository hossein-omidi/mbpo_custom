#!/usr/bin/env python3
"""Audit and, only when provable, recover a failed standalone-SAC run finalization.

This tool does NOT train, alter the latest checkpoint, change replay, or relax the
scheduled-evaluation audit. Missing historical evaluations may be reconstructed
only from per-epoch actor snapshots authenticated by their existing completion
markers. The final epoch may additionally be recovered from latest.pt.

Run from the repository root:
  python -m PV_experiments.recover_sac_finalization --run outputs/paper_experiments/EXP/runs/sac_seed0
  python -m PV_experiments.recover_sac_finalization --run ... --repair

The default is read-only diagnosis.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np


def _json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _rows(path: Path):
    path = Path(path)
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _atomic_json(path: Path, value):
    from mbpo.audit_support import atomic_json
    atomic_json(path, value)


def _assert_finite_state_dict(state, label):
    import torch
    if not isinstance(state, dict) or not state:
        raise ValueError(f"{label} is empty or not a state dictionary.")
    for key, value in state.items():
        if not torch.is_tensor(value) or not torch.isfinite(value).all():
            raise ValueError(f"{label} contains a non-tensor or nonfinite parameter: {key}")


def _same_state_dict(left, right) -> bool:
    import torch
    return (
        set(left) == set(right)
        and all(
            torch.equal(left[key].detach().cpu(), right[key].detach().cpu())
            for key in left
        )
    )


def _expected_epochs(meta):
    horizon = int(meta["horizon"])
    interval = int(meta["evaluation_interval_episodes"])
    final_epoch = int(meta["final_epoch"])
    final_steps = int(meta["final_env_steps"])
    if min(horizon, interval, final_epoch, final_steps) <= 0:
        raise ValueError("Invalid horizon/evaluation interval/final checkpoint schedule")
    if final_steps != horizon * final_epoch:
        raise ValueError(
            f"Checkpoint clock mismatch: {final_steps} transitions != "
            f"{final_epoch} episodes × {horizon} transitions"
        )
    return sorted(set(range(interval, final_epoch + 1, interval)) | {final_epoch})


def _int_or_none(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _grid_diagnostic(run_dir: Path, meta: dict, final_epoch: int):
    meta = dict(meta)
    meta["final_epoch"] = int(final_epoch)
    meta["final_env_steps"] = int(final_epoch) * int(meta["horizon"])
    expected = _expected_epochs(meta)
    expected_set = set(expected)
    validation_ids = set(map(str, meta["validation_scenario_ids"]))
    eval_dir = run_dir / "periodic_evaluation"
    aggregates = _rows(eval_dir / "evaluations.csv")
    daily = _rows(eval_dir / "evaluation_days.csv")

    aggregate_epoch_values = [_int_or_none(row.get("epoch")) for row in aggregates]
    daily_epoch_values = [_int_or_none(row.get("epoch")) for row in daily]
    malformed_aggregate_rows = sum(value is None for value in aggregate_epoch_values)
    malformed_daily_rows = sum(value is None for value in daily_epoch_values)
    aggregate_counts = Counter(
        value for value in aggregate_epoch_values if value is not None
    )
    daily_by_epoch = defaultdict(list)
    for row, epoch in zip(daily, daily_epoch_values):
        if epoch is not None:
            daily_by_epoch[epoch].append(row)

    history_rows = _rows(run_dir / "episodes.csv")
    history_updates = {
        int(row["epoch"]): _int_or_none(row.get("updates"))
        for row in history_rows
        if _int_or_none(row.get("epoch")) is not None
    }

    aggregate_bad_metadata = {}
    for row, epoch in zip(aggregates, aggregate_epoch_values):
        if epoch is None:
            continue
        problems = []
        if str(row.get("algorithm", "")) != str(meta["algorithm"]):
            problems.append("algorithm")
        if _int_or_none(row.get("seed")) != int(meta["seed"]):
            problems.append("seed")
        if _int_or_none(row.get("env_steps")) != epoch * int(meta["horizon"]):
            problems.append("env_steps")
        if _int_or_none(row.get("updates")) != history_updates.get(epoch):
            problems.append("updates")
        if problems:
            aggregate_bad_metadata.setdefault(str(epoch), []).extend(problems)

    daily_bad_metadata = {}
    for row, epoch in zip(daily, daily_epoch_values):
        if epoch is None:
            continue
        problems = []
        if str(row.get("algorithm", "")) != str(meta["algorithm"]):
            problems.append("algorithm")
        if _int_or_none(row.get("seed")) != int(meta["seed"]):
            problems.append("seed")
        if _int_or_none(row.get("env_steps")) != epoch * int(meta["horizon"]):
            problems.append("env_steps")
        if problems:
            daily_bad_metadata.setdefault(str(epoch), []).extend(problems)

    actual_aggregate_epochs = sorted(aggregate_counts)
    actual_daily_epochs = sorted(daily_by_epoch)
    missing_aggregate = [e for e in expected if aggregate_counts[e] == 0]
    duplicate_aggregate = {
        str(e): aggregate_counts[e] for e in expected if aggregate_counts[e] > 1
    }
    unexpected_aggregate = sorted(set(actual_aggregate_epochs) - expected_set)
    missing_daily_epoch = sorted(expected_set - set(actual_daily_epochs))
    unexpected_daily_epoch = sorted(set(actual_daily_epochs) - expected_set)

    daily_bad = {}
    for epoch in expected:
        block = daily_by_epoch.get(epoch, [])
        ids = [str(row.get("scenario_id", "")) for row in block]
        counts = Counter(ids)
        absent = sorted(validation_ids - set(ids))
        extra = sorted(set(ids) - validation_ids)
        duplicates = sorted(k for k, v in counts.items() if v > 1)
        if len(block) != len(validation_ids) or absent or extra or duplicates:
            daily_bad[str(epoch)] = {
                "rows": len(block),
                "expected_rows": len(validation_ids),
                "missing_scenarios": absent,
                "unexpected_scenarios": extra,
                "duplicate_scenarios": duplicates,
            }

    marker_bad = []
    snapshot_missing = []
    snapshot_hash_mismatch = []
    for epoch in expected:
        marker = eval_dir / f"complete_{epoch:05d}.json"
        snapshot = run_dir / "policy_snapshots" / (
            f"{meta['algorithm']}_seed{int(meta['seed'])}_epoch{epoch:05d}.pt"
        )
        if not snapshot.is_file():
            snapshot_missing.append(epoch)
        if not marker.is_file():
            marker_bad.append(epoch)
            continue
        try:
            marker_data = _json(marker)
            if snapshot.is_file() and marker_data.get("snapshot_sha256") != _sha(snapshot):
                snapshot_hash_mismatch.append(epoch)
        except Exception:
            marker_bad.append(epoch)

    report = {
        "run_dir": str(run_dir),
        "algorithm": meta.get("algorithm"),
        "seed": meta.get("seed"),
        "final_epoch": int(final_epoch),
        "horizon": int(meta["horizon"]),
        "final_env_steps": int(final_epoch) * int(meta["horizon"]),
        "evaluation_interval_episodes": int(meta["evaluation_interval_episodes"]),
        "expected_evaluation_epochs": expected,
        "expected_evaluation_count": len(expected),
        "aggregate_rows": len(aggregates),
        "malformed_aggregate_rows": malformed_aggregate_rows,
        "aggregate_epoch_count": len(actual_aggregate_epochs),
        "aggregate_missing_epochs": missing_aggregate,
        "aggregate_duplicate_epochs": duplicate_aggregate,
        "aggregate_unexpected_epochs": unexpected_aggregate,
        "aggregate_bad_metadata": {
            key: sorted(set(value)) for key, value in aggregate_bad_metadata.items()
        },
        "daily_rows": len(daily),
        "malformed_daily_rows": malformed_daily_rows,
        "daily_epoch_count": len(actual_daily_epochs),
        "daily_missing_epochs": missing_daily_epoch,
        "daily_unexpected_epochs": unexpected_daily_epoch,
        "daily_bad_epoch_coverage": daily_bad,
        "daily_bad_metadata": {
            key: sorted(set(value)) for key, value in daily_bad_metadata.items()
        },
        "missing_completion_markers": marker_bad,
        "missing_policy_snapshots": snapshot_missing,
        "marker_snapshot_hash_mismatches": snapshot_hash_mismatch,
    }
    report["grid_rows_match"] = not any((
        missing_aggregate, duplicate_aggregate, unexpected_aggregate,
        missing_daily_epoch, unexpected_daily_epoch, daily_bad,
        aggregate_bad_metadata, daily_bad_metadata,
        malformed_aggregate_rows, malformed_daily_rows,
    ))
    return report


def _load_context(run_dir: Path):
    """Load frozen experiment config and verify it against the current checkout."""
    root = Path.cwd().resolve()
    run_dir = run_dir.resolve()
    if not (root / ".git").exists():
        raise RuntimeError("Run this module from the root of the mbpo_custom Git checkout.")
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
    if run_dir.parent.name != "runs":
        raise ValueError("Expected .../outputs/paper_experiments/EXP/runs/sac_seedN")
    experiment_dir = run_dir.parent.parent
    if not (experiment_dir / "experiment.json").is_file():
        raise FileNotFoundError(f"Missing frozen experiment.json: {experiment_dir}")
    if not (run_dir / "run_metadata.json").is_file():
        raise FileNotFoundError(f"Missing run_metadata.json: {run_dir}")

    meta = _json(run_dir / "run_metadata.json")
    if meta.get("algorithm") != "sac":
        raise ValueError("This recovery tool is for standalone SAC only.")
    seed = int(meta["seed"])
    exp = _json(experiment_dir / "experiment.json")
    if exp.get("algorithms") != ["sac"]:
        raise ValueError("Frozen experiment is not standalone SAC.")
    if int(seed) not in set(map(int, exp.get("seeds", []))):
        raise ValueError("Run seed is not part of the frozen experiment seed set.")

    mode = str(exp.get("policy_observation_mode", ""))
    encoder = exp.get("policy_encoder")
    if not mode:
        raise ValueError("Frozen experiment has no policy_observation_mode.")
    os.environ["PV_POLICY_OBSERVATION_MODE"] = mode
    if encoder is None:
        encoder_name = "mlp"
    elif isinstance(encoder, dict):
        encoder_name = str(encoder.get("type", "weather_gru"))
    else:
        encoder_name = str(encoder)
    os.environ["PV_POLICY_ENCODER"] = encoder_name

    from PV_experiments.core import load_experiment
    manager_cfg = load_experiment(experiment_dir.name, root)
    if manager_cfg.get("algorithms") != ["sac"]:
        raise ValueError("Loaded experiment configuration is not standalone SAC.")

    uncertainty_path = experiment_dir / "uncertainty_spec.json"
    uncertainty = _json(uncertainty_path) if uncertainty_path.is_file() else None
    from SAC_workspace.src.config.config import load_config
    from SAC_workspace.src.training.trainer import config_hash
    cfg = load_config(weather_uncertainty=uncertainty)
    saved_config = _json(run_dir / "config.json")
    if manager_cfg.get("critic_architecture") is not None:
        cfg.algo["critic_architecture"] = manager_cfg["critic_architecture"]
    if manager_cfg.get("sac_variant") is not None:
        cfg.algo["sac_variant"] = manager_cfg["sac_variant"]
    current_config = json.loads(json.dumps(cfg.to_dict(), sort_keys=True))
    if saved_config != current_config:
        raise ValueError(
            "Current SAC configuration differs from the frozen run config. "
            "Do not reconstruct historical evaluations with a different policy architecture."
        )
    current_hash = config_hash(cfg)
    if current_hash != meta.get("config_sha256"):
        raise ValueError("Current SAC config hash differs from run_metadata.json.")
    from SAC_workspace.src.training.experiment_protocol import canonical_json_sha256
    if canonical_json_sha256(cfg.to_dict()) != meta.get("shared_sac_config_sha256"):
        raise ValueError("Shared SAC configuration hash differs from run metadata.")

    from SAC_workspace.src.environment.environment import SACEnvironment
    from SAC_workspace.src.training.experiment_protocol import (
        build_scenario_protocol, canonical_json_sha256,
    )
    # build_scenario_protocol() reads this variable for year-held-out designs.
    # Reconstruct it from the immutable experiment manifest, never from the
    # caller's shell environment.
    heldout_year = manager_cfg.get("year_heldout_year")
    if heldout_year is None:
        os.environ.pop("PV_YEAR_HELDOUT_YEAR", None)
    else:
        os.environ["PV_YEAR_HELDOUT_YEAR"] = str(int(heldout_year))

    protocol = build_scenario_protocol(cfg.manifest, cfg.protocol)
    if int(protocol["evaluation_interval_episodes"]) != int(meta["evaluation_interval_episodes"]):
        raise ValueError("Frozen protocol and run metadata disagree on evaluation cadence.")

    split = _json(run_dir / "scenario_split.json")
    split_body = dict(split)
    saved_protocol_hash = split_body.pop("protocol_sha256", None)
    computed_protocol_hash = canonical_json_sha256(split_body)

    # protocol_sha256 is the digest of the protocol BODY, excluding the digest
    # field itself. This is the same convention used by
    # PV_experiments.standalone_sac.verify_seed().
    if not saved_protocol_hash or computed_protocol_hash != saved_protocol_hash:
        raise ValueError(
            "scenario_split.json failed its canonical self-integrity check: "
            f"stored={saved_protocol_hash!r}, computed={computed_protocol_hash!r}."
        )
    if saved_protocol_hash != meta.get("scenario_protocol_sha256"):
        raise ValueError(
            "scenario_split.json protocol_sha256 differs from run_metadata.json: "
            f"split={saved_protocol_hash!r}, "
            f"metadata={meta.get('scenario_protocol_sha256')!r}."
        )
    if protocol.get("protocol_sha256") != saved_protocol_hash:
        raise ValueError(
            "Reconstructed protocol hash differs from the frozen scenario split: "
            f"reconstructed={protocol.get('protocol_sha256')!r}, "
            f"saved={saved_protocol_hash!r}."
        )
    if split != protocol:
        differing = sorted(
            key for key in (set(split) | set(protocol))
            if split.get(key) != protocol.get(key)
        )
        raise ValueError(
            "Current reconstructed scenario protocol differs from the frozen "
            f"scenario_split.json; differing fields={differing}."
        )
    if list(meta.get("validation_scenario_ids", [])) != list(protocol["validation_ids"]):
        raise ValueError("Run metadata validation days differ from the frozen scenario protocol.")

    train_env = SACEnvironment(cfg.train_env)
    eval_env = SACEnvironment(cfg.eval_env)
    train_env.seed(seed)
    eval_env.seed(seed)
    if int(meta["horizon"]) != int(train_env.horizon):
        train_env.close()
        eval_env.close()
        raise ValueError("Run metadata horizon differs from the physical environment horizon.")
    saved_mdp = _json(run_dir / "resolved_mdp.json")
    from SAC_workspace.src.training.experiment_protocol import canonical_json_sha256
    if canonical_json_sha256(saved_mdp) != meta.get("resolved_mdp_sha256"):
        train_env.close()
        eval_env.close()
        raise ValueError("resolved_mdp.json does not match the run's frozen physical-MDP hash.")
    if saved_mdp != train_env.resolved_mdp or saved_mdp != eval_env.resolved_mdp:
        train_env.close()
        eval_env.close()
        raise ValueError("Current physical MDP differs from resolved_mdp.json.")

    # load_experiment() has already verified the frozen training runtime and
    # every field in its dataset identity against this checkout. Repeat the
    # stored run identity check here without imposing a broader schema.
    training_identity = _json(run_dir / "training_identity.json")
    if training_identity.get("runtime") != manager_cfg.get("training_runtime"):
        train_env.close()
        eval_env.close()
        raise ValueError("Frozen training runtime differs from this checkout.")
    for key, value in manager_cfg.get("dataset_identity", {}).items():
        if training_identity.get("physics", {}).get(key) != value:
            train_env.close()
            eval_env.close()
            raise ValueError(f"Frozen dataset/physics identity mismatch: {key}")
    return root, experiment_dir, manager_cfg, cfg, meta, protocol, train_env, eval_env


def _checkpoint_context(run_dir: Path, meta: dict, cfg, protocol, train_env):
    import torch
    from mbpo.audit_release import checkpoint_identity
    from mbpo.audit_support import episode_commit, sha_file
    checkpoint_path = run_dir / "latest.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing latest.pt: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    epoch = int(checkpoint.get("epoch", -1))
    steps = int(checkpoint.get("env_steps", -1))
    if epoch < 1:
        raise ValueError("latest.pt does not contain a valid committed episode number.")
    if steps != epoch * int(train_env.horizon):
        raise ValueError("latest.pt episode count and transition count disagree.")
    checkpoint_identity(checkpoint, "sac", int(meta["seed"]), epoch, steps)
    if checkpoint.get("hash") != meta.get("config_sha256"):
        raise ValueError("latest.pt config identity differs from run metadata.")
    if checkpoint.get("training_identity_sha256") != sha_file(run_dir / "training_identity.json"):
        raise ValueError("latest.pt training identity differs from training_identity.json.")
    if checkpoint.get("scenario_protocol_sha256") != protocol["protocol_sha256"]:
        raise ValueError("latest.pt scenario protocol differs from scenario_split.json.")
    if checkpoint.get("resolved_mdp", {}) != _json(run_dir / "resolved_mdp.json"):
        raise ValueError("latest.pt physical MDP fingerprint differs from run metadata.")
    history = _rows(run_dir / "episodes.csv")
    if len(history) != epoch:
        raise ValueError(f"episodes.csv has {len(history)} rows; checkpoint commits {epoch}.")
    for expected, row in enumerate(history, start=1):
        if int(row["epoch"]) != expected:
            raise ValueError(f"episodes.csv epoch sequence breaks at row {expected}.")
        if int(row["env_steps"]) != expected * int(train_env.horizon):
            raise ValueError(f"episodes.csv transition sequence breaks at epoch {expected}.")
    if int(history[-1]["updates"]) != int(checkpoint["agent"]["updates"]):
        raise ValueError("Final episodes.csv update count differs from latest.pt.")
    expected_commit = episode_commit(
        run_dir / "episodes.csv", epoch, steps, int(train_env.horizon),
        updates=int(checkpoint["agent"]["updates"]),
    )
    if checkpoint.get("episode_commit") != expected_commit:
        raise ValueError("latest.pt does not commit the current episodes.csv history.")
    if not checkpoint.get("agent", {}).get("actor"):
        raise ValueError("latest.pt has no native SAC actor state.")
    _assert_finite_state_dict(checkpoint["agent"]["actor"], "Final checkpoint actor")
    return checkpoint, history, epoch, steps


def _verify_reference_table(evaluator):
    """Recompute fixed and astronomical references from the frozen physical environment."""
    import numpy as np
    rows = _rows(evaluator.references_path)
    if [r.get("scenario_id") for r in rows] != evaluator.validation_ids:
        raise ValueError("Baseline reference scenario ordering differs from the frozen protocol.")
    fields = (
        ("fixed", "fixed"),
        ("dual_axis", "dual_axis"),
    )
    for row in rows:
        sid = str(row["scenario_id"])
        for prefix, controller in fields:
            result = evaluator._run_episode(
                sid, controller="fixed" if controller == "fixed" else "dual_axis_instantaneous"
            )
            pairs = (
                (f"{prefix}_net_energy_kwh", "net_energy_kwh"),
                (f"{prefix}_gross_energy_kwh", "gross_energy_kwh"),
                (f"{prefix}_movement_cost_kwh", "movement_cost_kwh"),
            )
            for saved_key, result_key in pairs:
                if not np.isclose(float(row[saved_key]), float(result[result_key]),
                                  rtol=1e-9, atol=1e-10):
                    raise ValueError(
                        f"{sid}: saved {controller} reference differs from the physical evaluator ({saved_key})."
                    )
            if int(row["episode_steps"]) != int(result["episode_steps"]):
                raise ValueError(f"{sid}: baseline episode horizon mismatch.")


def _snapshot_status(run_dir, meta, protocol, epoch, env_steps, updates, checkpoint):
    import torch
    from mbpo.audit_release import check_snapshot
    from mbpo.audit_support import sha_file
    algorithm = str(meta["algorithm"])
    seed = int(meta["seed"])
    snapshot = run_dir / "policy_snapshots" / (
        f"{algorithm}_seed{seed}_epoch{epoch:05d}.pt"
    )
    marker_path = run_dir / "periodic_evaluation" / f"complete_{epoch:05d}.json"
    marker = None
    if marker_path.is_file():
        try:
            marker = _json(marker_path)
        except Exception:
            marker = None

    marker_authenticates_snapshot = bool(
        marker is not None and snapshot.is_file()
        and marker.get("snapshot_sha256") == sha_file(snapshot)
    )

    saved = None
    actor_state = None
    snapshot_valid = False
    if snapshot.is_file():
        try:
            check_snapshot(
                snapshot, algorithm, seed, epoch, env_steps, updates,
                meta["config_sha256"], protocol["protocol_sha256"],
                meta["resolved_mdp_sha256"],
            )
            saved = torch.load(snapshot, map_location="cpu", weights_only=False)
            actor_state = saved["actor_state_dict"]
            snapshot_valid = True
        except Exception:
            saved = None
            actor_state = None
            snapshot_valid = False

    if marker_authenticates_snapshot and snapshot_valid:
        if (
            epoch == int(checkpoint["epoch"])
            and not _same_state_dict(actor_state, checkpoint["agent"]["actor"])
        ):
            # A marker can authenticate the snapshot bytes without proving
            # that the final evaluated actor equals latest.pt. The final
            # checkpoint is authoritative; rebuild this final evaluation.
            return (
                snapshot, marker_path, saved,
                checkpoint["agent"]["actor"], True, False,
            )
        return snapshot, marker_path, saved, actor_state, True, True

    if epoch == int(checkpoint["epoch"]):
        # latest.pt is the independently committed source of truth for the
        # final policy. Recreate a missing/corrupt final snapshot from it.
        final_actor = checkpoint["agent"]["actor"]
        _assert_finite_state_dict(final_actor, "Final checkpoint actor")
        if actor_state is not None and snapshot_valid and _same_state_dict(
            actor_state, final_actor
        ):
            return snapshot, marker_path, saved, actor_state, True, False
        return snapshot, marker_path, saved, final_actor, True, False

    # Intermediate policies have no full optimizer/replay checkpoint. Without
    # a marker-authenticated actor snapshot they cannot be reconstructed fairly.
    return snapshot, marker_path, saved, actor_state, False, False


def _diagnose(run_dir: Path, meta: dict, checkpoint, history, final_epoch: int):
    temp_meta = dict(meta)
    temp_meta["final_epoch"] = int(final_epoch)
    temp_meta["final_env_steps"] = int(final_epoch) * int(meta["horizon"])
    report = _grid_diagnostic(run_dir, temp_meta, final_epoch)
    report["training_status_on_disk"] = meta.get("training_status")
    report["checkpoint_epoch"] = int(checkpoint["epoch"])
    report["checkpoint_env_steps"] = int(checkpoint["env_steps"])
    report["episodes_csv_rows"] = len(history)
    from mbpo.audit_support import sha_file
    report["final_updates"] = int(checkpoint["agent"]["updates"])
    report["latest_checkpoint_sha256"] = sha_file(run_dir / "latest.pt")
    report["config_sha256"] = meta.get("config_sha256")
    report["scenario_protocol_sha256"] = meta.get("scenario_protocol_sha256")
    report["resolved_mdp_sha256"] = meta.get("resolved_mdp_sha256")
    unexpected = sorted(
        set(map(int, report.get("aggregate_unexpected_epochs", [])))
        | set(map(int, report.get("daily_unexpected_epochs", [])))
    )
    aggregate_rows = _rows(run_dir / "periodic_evaluation" / "evaluations.csv")
    daily_rows = _rows(run_dir / "periodic_evaluation" / "evaluation_days.csv")
    history_by_epoch = {
        int(row["epoch"]): row for row in history
        if _int_or_none(row.get("epoch")) is not None
    }
    report["unexpected_evaluation_details"] = {}
    for epoch in unexpected:
        snapshot = run_dir / "policy_snapshots" / (
            f"{meta['algorithm']}_seed{int(meta['seed'])}_epoch{epoch:05d}.pt"
        )
        marker = run_dir / "periodic_evaluation" / f"complete_{epoch:05d}.json"
        ag = [r for r in aggregate_rows if _int_or_none(r.get("epoch")) == epoch]
        days = [r for r in daily_rows if _int_or_none(r.get("epoch")) == epoch]
        marker_hash_matches = False
        if marker.is_file() and snapshot.is_file():
            try:
                marker_hash_matches = (
                    _json(marker).get("snapshot_sha256") == sha_file(snapshot)
                )
            except Exception:
                marker_hash_matches = False
        history_row = history_by_epoch.get(epoch)
        report["unexpected_evaluation_details"][str(epoch)] = {
            "aggregate_rows": len(ag),
            "daily_rows": len(days),
            "history_row_exists": history_row is not None,
            "history_updates": (
                _int_or_none(history_row.get("updates"))
                if history_row is not None else None
            ),
            "aggregate_updates": (
                _int_or_none(ag[0].get("updates")) if len(ag) == 1 else None
            ),
            "snapshot_exists": snapshot.is_file(),
            "marker_exists": marker.is_file(),
            "marker_snapshot_hash_matches": marker_hash_matches,
        }
    final_snapshot = run_dir / "policy_snapshots" / (
        f"{meta['algorithm']}_seed{int(meta['seed'])}_epoch{int(final_epoch):05d}.pt"
    )
    if final_snapshot.is_file():
        try:
            import torch
            snapshot_data = torch.load(final_snapshot, map_location="cpu", weights_only=False)
            report["final_snapshot_actor_matches_checkpoint"] = _same_state_dict(
                snapshot_data["actor_state_dict"], checkpoint["agent"]["actor"]
            )
        except Exception as exc:
            report["final_snapshot_actor_matches_checkpoint"] = False
            report["final_snapshot_actor_check_error"] = str(exc)
    else:
        report["final_snapshot_actor_matches_checkpoint"] = None
    report["repair_policy"] = (
        "Only authenticated per-epoch actor snapshots are eligible for reconstruction. "
        "No latest-policy substitution is allowed for historical epochs."
    )
    return report


def _reconciled_training_time(meta, history, evaluations, off_schedule_records=()):
    """Reconcile a wall-clock timer against durations retained in the run logs."""
    missing_episode_durations = 0
    missing_evaluation_durations = 0
    try:
        episode_seconds = []
        for row in history:
            value = row.get("episode_seconds")
            if value in (None, ""):
                missing_episode_durations += 1
            else:
                episode_seconds.append(float(value))
        evaluation_seconds = []
        for row in evaluations:
            value = row.get("evaluation_seconds")
            if value in (None, ""):
                missing_evaluation_durations += 1
            else:
                evaluation_seconds.append(float(value))
        evaluation_seconds.extend(
            float(row["evaluation_seconds"]) for row in off_schedule_records
        )
    except (TypeError, ValueError, KeyError) as exc:
        raise RuntimeError(
            "Cannot reconstruct a defensible training-time lower bound from committed logs."
        ) from exc
    logged_times = np.asarray(episode_seconds + evaluation_seconds, dtype=float)
    if (
        len(episode_seconds) != len(history)
        or not np.isfinite(logged_times).all()
        or np.any(logged_times < 0)
    ):
        raise RuntimeError(
            "Cannot reconstruct a defensible training-time lower bound from committed logs."
        )
    lower_bound = float(sum(episode_seconds) + sum(evaluation_seconds))
    if not np.isfinite(lower_bound):
        raise RuntimeError(
            "Cannot reconstruct a defensible training-time lower bound from committed logs."
        )

    reconciliation = {
        "committed_episode_rows": len(history),
        "episode_durations_included": len(episode_seconds),
        "missing_episode_duration_rows": missing_episode_durations,
        "periodic_evaluation_rows": len(evaluations),
        "evaluation_durations_included": len(evaluation_seconds) - len(off_schedule_records),
        "missing_evaluation_duration_rows": missing_evaluation_durations,
        "off_schedule_evaluation_durations_included": len(off_schedule_records),
        "logged_duration_lower_bound_seconds": lower_bound,
    }

    original = meta.get(
        "original_training_loop_seconds_before_recovery",
        meta.get("training_loop_seconds"),
    )
    prior_source = str(meta.get("training_loop_seconds_source", ""))
    prior_recovered = (
        "sum_of_committed_episode_and_periodic_evaluation_seconds" in prior_source
    )
    if prior_recovered:
        recovered_seconds = meta.get("training_loop_seconds")
        try:
            recovered_seconds = float(recovered_seconds)
        except (TypeError, ValueError):
            recovered_seconds = lower_bound
        if not np.isfinite(recovered_seconds):
            recovered_seconds = lower_bound
        recovered_seconds = max(recovered_seconds, lower_bound)
        reconciliation["recovered_seconds_preserved"] = recovered_seconds
        return (
            recovered_seconds,
            prior_source,
            original,
            reconciliation,
        )

    try:
        original_seconds = float(meta.get("training_loop_seconds"))
    except (TypeError, ValueError):
        original_seconds = float("nan")
    from SAC_workspace.src.training.experiment_protocol import verified_session_total
    measured_session_sum = verified_session_total(meta, len(history)) is not None
    if (
        measured_session_sum
        and not missing_episode_durations
        and not missing_evaluation_durations
        and np.isfinite(original_seconds)
        and original_seconds >= lower_bound
    ):
        return (
            original_seconds,
            "complete_measured_training_session_sum_meets_logged_duration_lower_bound",
            original,
            reconciliation,
        )

    source = (
        "sum_of_committed_episode_and_periodic_evaluation_seconds; "
        "excludes unlogged orchestration/checkpoint overhead"
    )
    if missing_evaluation_durations:
        source += f"; lower bound omits {missing_evaluation_durations} missing evaluation durations"
    if off_schedule_records:
        source += "; includes authenticated off-schedule evaluation durations"
    if original is not None:
        if measured_session_sum and np.isfinite(original_seconds) and original_seconds < lower_bound:
            source += "; measured session sum inconsistent with logged-duration lower bound"
        elif np.isfinite(original_seconds) and original_seconds < lower_bound:
            source += "; original timer is shorter than the committed-duration lower bound"
        else:
            source += "; unverified legacy timer not accepted as cumulative session accounting"
    reconciliation["original_timer_seconds"] = original
    return lower_bound, source, original, reconciliation


def _build_evaluator(run_dir, meta, cfg, protocol, train_env, eval_env):
    from SB3_workspace.workflow import attach_native
    from SAC_workspace.src.training.experiment_protocol import PeriodicEvaluator

    seed = int(meta["seed"])
    owner = SimpleNamespace(
        cfg=cfg,
        env=train_env,
        seed=seed,
        scenario_protocol=protocol,
        scenario_rng=np.random.default_rng(
            seed + int(cfg.protocol["split_seed"]) + 17
        ),
    )
    attach_native(owner, _json(run_dir.parent.parent / "experiment.json")["device"], False)
    evaluator = PeriodicEvaluator(
        eval_env, protocol, run_dir,
        algorithm="sac", seed=seed,
        config_sha256=meta["config_sha256"],
        resolved_mdp=train_env.resolved_mdp,
    )
    return owner, evaluator


def _quarantine_off_schedule_epochs(meta, history_by_epoch, evaluator, owner, epochs):
    """Archive only off-grid evaluations authenticated by the existing audit contracts.

    The original CSVs, marker and snapshot have already been copied to the
    recovery backup by _repair(). No policy is re-evaluated or substituted here.
    """
    if not epochs:
        return []
    import io
    import torch
    from mbpo.audit_release import check_snapshot
    from mbpo.audit_support import atomic_bytes, sha_file

    epochs = sorted(set(map(int, epochs)))
    epoch_set = set(epochs)
    aggregate_path = evaluator.eval_dir / "evaluations.csv"
    daily_path = evaluator.eval_dir / "evaluation_days.csv"
    aggregate_rows = _rows(aggregate_path)
    daily_rows = _rows(daily_path)
    validation_ids = list(evaluator.validation_ids)
    records = []

    for epoch in epochs:
        if epoch <= 0 or epoch >= max(history_by_epoch):
            raise ValueError(
                f"Off-schedule epoch {epoch} is outside the committed historical range."
            )
        history_row = history_by_epoch.get(epoch)
        if history_row is None:
            raise ValueError(
                f"Off-schedule epoch {epoch} has no committed episodes.csv row."
            )
        updates = _int_or_none(history_row.get("updates"))
        if updates is None:
            raise ValueError(
                f"Off-schedule epoch {epoch} has invalid training update metadata."
            )
        env_steps = epoch * int(meta["horizon"])
        ag = [r for r in aggregate_rows if _int_or_none(r.get("epoch")) == epoch]
        days = [r for r in daily_rows if _int_or_none(r.get("epoch")) == epoch]
        ids = [str(r.get("scenario_id", "")) for r in days]
        if len(ag) != 1:
            raise ValueError(
                f"Off-schedule epoch {epoch} must have exactly one aggregate row."
            )
        if (
            len(days) != len(validation_ids)
            or len(set(ids)) != len(ids)
            or set(ids) != set(validation_ids)
        ):
            raise ValueError(
                f"Off-schedule epoch {epoch} does not have exact validation-day coverage."
            )
        for row in ag + days:
            if (
                str(row.get("algorithm")) != str(meta["algorithm"])
                or _int_or_none(row.get("seed")) != int(meta["seed"])
                or _int_or_none(row.get("env_steps")) != env_steps
            ):
                raise ValueError(
                    f"Off-schedule epoch {epoch} has mismatched run/step metadata."
                )
        if _int_or_none(ag[0].get("updates")) != updates:
            raise ValueError(
                f"Off-schedule epoch {epoch} update count differs from episodes.csv."
            )
        try:
            evaluation_seconds = float(ag[0]["evaluation_seconds"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Off-schedule epoch {epoch} has no valid evaluation duration."
            ) from exc
        if not np.isfinite(evaluation_seconds) or evaluation_seconds < 0:
            raise ValueError(
                f"Off-schedule epoch {epoch} has an invalid evaluation duration."
            )

        snapshot = evaluator.snapshot_dir / (
            f"{evaluator.algorithm}_seed{evaluator.seed}_epoch{epoch:05d}.pt"
        )
        marker = evaluator.eval_dir / f"complete_{epoch:05d}.json"
        if not snapshot.is_file() or not marker.is_file():
            raise ValueError(
                f"Off-schedule epoch {epoch} is not authenticated: its actor "
                "snapshot or completion marker is missing. Nothing was quarantined."
            )
        check_snapshot(
            snapshot, evaluator.algorithm, evaluator.seed, epoch, env_steps,
            updates, meta["config_sha256"], evaluator.protocol["protocol_sha256"],
            meta["resolved_mdp_sha256"],
        )
        saved = torch.load(snapshot, map_location="cpu", weights_only=False)
        actor_state = saved["actor_state_dict"]
        current_state = owner.agent.actor.state_dict()
        if (
            set(actor_state) != set(current_state)
            or any(
                tuple(actor_state[key].shape) != tuple(current_state[key].shape)
                for key in current_state
            )
        ):
            raise ValueError(
                f"Off-schedule epoch {epoch} actor shape differs from the frozen policy."
            )
        expected_marker = evaluator._evaluation_manifest(epoch, env_steps)
        if _json(marker) != expected_marker:
            raise ValueError(
                f"Off-schedule epoch {epoch} marker does not authenticate its "
                "aggregate, daily rows and snapshot."
            )
        records.append({
            "epoch": epoch,
            "env_steps": env_steps,
            "updates": updates,
            "evaluation_seconds": evaluation_seconds,
            "aggregate_rows": 1,
            "daily_rows": len(days),
            "snapshot_sha256": sha_file(snapshot),
            "marker_sha256": sha_file(marker),
        })

    # Remove only the authenticated off-grid rows. The complete original CSVs
    # are retained in the recovery backup and restored on any later failure.
    for path, expected_per_epoch in (
        (aggregate_path, 1),
        (daily_path, len(validation_ids)),
    ):
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            rows = list(reader)
        if not fields or "epoch" not in fields:
            raise ValueError(f"{path}: missing epoch column; refusing quarantine.")
        kept = []
        removed = Counter()
        for row in rows:
            value = _int_or_none(row.get("epoch"))
            if value is None:
                raise ValueError(f"{path}: malformed epoch; refusing quarantine.")
            if value in epoch_set:
                removed[value] += 1
            else:
                kept.append(row)
        expected_counts = {epoch: expected_per_epoch for epoch in epochs}
        if dict(removed) != expected_counts:
            raise ValueError(
                f"{path}: off-grid row counts changed during recovery; refusing quarantine."
            )
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(kept)
        atomic_bytes(path, output.getvalue().encode("utf-8"))

    for epoch in epochs:
        (evaluator.eval_dir / f"complete_{epoch:05d}.json").unlink()
        (evaluator.snapshot_dir / (
            f"{evaluator.algorithm}_seed{evaluator.seed}_epoch{epoch:05d}.pt"
        )).unlink()
    return records


def _repair(run_dir: Path, meta: dict, checkpoint, history, final_epoch: int,
            final_steps: int, cfg, protocol, train_env, eval_env):
    import torch
    from mbpo.audit_release import check_final_checkpoint, completed_training_files, check_snapshot
    from mbpo.audit_support import sha_file
    from SAC_workspace.src.training.experiment_protocol import finish_run_metadata

    recovery_started = time.perf_counter()
    temp_meta = dict(meta)
    temp_meta["final_epoch"] = int(final_epoch)
    temp_meta["final_env_steps"] = int(final_steps)
    expected = _expected_epochs(temp_meta)
    history_by_epoch = {int(row["epoch"]): row for row in history}
    if set(history_by_epoch) != set(range(1, final_epoch + 1)):
        raise ValueError("Training history is not a complete contiguous episode grid.")

    saved_protocol_path = run_dir / "periodic_evaluation" / "protocol.json"
    references_path = run_dir / "periodic_evaluation" / "evaluation_references.csv"
    if not saved_protocol_path.is_file():
        raise FileNotFoundError("Missing frozen periodic_evaluation/protocol.json.")
    if not references_path.is_file():
        raise FileNotFoundError("Missing frozen periodic_evaluation/evaluation_references.csv.")
    saved_protocol_bytes = saved_protocol_path.read_bytes()
    saved_protocol = json.loads(saved_protocol_bytes.decode("utf-8"))

    try:
        owner, evaluator = _build_evaluator(
            run_dir, meta, cfg, protocol, train_env, eval_env
        )
    except Exception:
        saved_protocol_path.write_bytes(saved_protocol_bytes)
        raise
    if _json(saved_protocol_path) != saved_protocol:
        saved_protocol_path.write_bytes(saved_protocol_bytes)
        raise ValueError(
            "Periodic evaluator protocol differs from the frozen run. "
            "No historical evaluation has been changed."
        )
    # Preserve the exact bytes that were included in the original run seal.
    saved_protocol_path.write_bytes(saved_protocol_bytes)
    _verify_reference_table(evaluator)

    report = _grid_diagnostic(run_dir, temp_meta, final_epoch)
    if report["malformed_aggregate_rows"] or report["malformed_daily_rows"]:
        raise ValueError(
            "Malformed CSV rows have no reliable epoch key and will not be deleted or reassigned: "
            f"aggregate={report['malformed_aggregate_rows']}, "
            f"daily={report['malformed_daily_rows']}."
        )
    unexpected_epochs = sorted(
        set(map(int, report["aggregate_unexpected_epochs"]))
        | set(map(int, report["daily_unexpected_epochs"]))
    )
    bad_metadata_epochs = (
        set(map(int, report["aggregate_bad_metadata"]))
        | set(map(int, report["daily_bad_metadata"]))
    )

    # Back up only the files this recovery operation can modify, outside run_dir.
    backup_root = run_dir.parent.parent / "recovery_backups"
    backup_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = backup_root / f"sac_seed{int(meta['seed'])}_{stamp}"
    backup.mkdir(parents=False, exist_ok=False)
    mutable = [
        evaluator.eval_dir / "evaluations.csv",
        evaluator.eval_dir / "evaluation_days.csv",
    ]
    for epoch in sorted(set(expected) | set(unexpected_epochs)):
        mutable.extend([
            evaluator.eval_dir / f"complete_{epoch:05d}.json",
            evaluator.snapshot_dir / (
                f"sac_seed{int(meta['seed'])}_epoch{epoch:05d}.pt"
            ),
        ])
    originals = {}
    for path in mutable:
        if path.is_file():
            originals[path] = path.read_bytes()
            target = backup / path.relative_to(run_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(originals[path])
        else:
            originals[path] = None

    original_meta_bytes = (run_dir / "run_metadata.json").read_bytes()
    repaired_epochs = []
    off_schedule_records = []
    try:
        if unexpected_epochs:
            off_schedule_records = _quarantine_off_schedule_epochs(
                meta, history_by_epoch, evaluator, owner, unexpected_epochs
            )
            report = _grid_diagnostic(run_dir, temp_meta, final_epoch)
            if (
                report["aggregate_unexpected_epochs"]
                or report["daily_unexpected_epochs"]
                or report["malformed_aggregate_rows"]
                or report["malformed_daily_rows"]
            ):
                raise RuntimeError(
                    "Off-schedule evaluation quarantine did not restore the frozen grid."
                )
        for epoch in expected:
            env_steps = epoch * int(meta["horizon"])
            updates = int(history_by_epoch[epoch]["updates"])
            snapshot, marker, saved, actor_state, trusted, marker_authenticated = _snapshot_status(
                run_dir, temp_meta, protocol, epoch, env_steps, updates, checkpoint
            )
            if not trusted:
                raise RuntimeError(
                    f"Epoch {epoch}: no authenticated actor snapshot is available. "
                    "Historical policy weights will not be substituted with latest.pt."
                )
            if (
                evaluator.has_evaluation(epoch=epoch, env_steps=env_steps)
                and epoch not in bad_metadata_epochs
                and marker_authenticated
            ):
                continue

            if actor_state is None:
                if epoch != final_epoch:
                    raise RuntimeError(f"Epoch {epoch}: missing historical actor snapshot.")
                actor_state = checkpoint["agent"]["actor"]

            # Strict state-dict loading checks that the saved actor has the
            # exact Weather-GRU + actor architecture expected by this run.
            owner.agent.actor.load_state_dict(actor_state, strict=True)
            if not _same_state_dict(owner.agent.actor.state_dict(), actor_state):
                raise RuntimeError(f"Epoch {epoch}: actor state failed exact round-trip.")

            keep_original_snapshot = (
                saved is not None and trusted and marker_authenticated
            )
            original_snapshot_bytes = snapshot.read_bytes() if keep_original_snapshot else None

            evaluator.evaluate(
                owner.agent, epoch=epoch, env_steps=env_steps, updates=updates
            )

            if keep_original_snapshot:
                # The policy snapshot is immutable input. Restore its exact bytes,
                # then re-authenticate the newly reconstructed raw evaluation rows.
                snapshot.write_bytes(original_snapshot_bytes)
                check_snapshot(
                    snapshot, "sac", int(meta["seed"]), epoch, env_steps, updates,
                    meta["config_sha256"], protocol["protocol_sha256"],
                    meta["resolved_mdp_sha256"],
                )
                _atomic_json(
                    marker,
                    evaluator._evaluation_manifest(epoch, env_steps),
                )

            if not evaluator.has_evaluation(epoch=epoch, env_steps=env_steps):
                raise RuntimeError(f"Epoch {epoch}: reconstructed evaluation did not seal.")
            repaired_epochs.append(epoch)

        # The final checkpoint and final evaluated actor must be exactly equal.
        check_final_checkpoint(run_dir, temp_meta)
        training_files = completed_training_files(run_dir, temp_meta)
        if not training_files:
            raise RuntimeError("Training artifact audit returned an empty inventory.")

        # Restored evaluations belong to recovery, never to the training clock.
        training_evaluations = _rows(evaluator.eval_dir / "evaluations.csv")
        restored_epochs = set(repaired_epochs) | set(meta.get("reconstructed_evaluation_epochs", []))
        for row in training_evaluations:
            if int(row["epoch"]) in restored_epochs:
                row["evaluation_seconds"] = None
        (
            training_seconds,
            timing_source,
            original_training_seconds,
            timing_reconciliation,
        ) = (
            _reconciled_training_time(
                meta,
                history,
                training_evaluations,
                off_schedule_records,
            )
        )

        finish_run_metadata(
            run_dir,
            final_epoch=final_epoch,
            env_steps=final_steps,
            training_seconds=training_seconds,
            status="completed",
            record_training_session=False,
        )
        sealed = _json(run_dir / "run_metadata.json")
        sealed["finalization_recovered"] = True
        sealed["finalization_recovery_script_sha256"] = sha_file(Path(__file__))
        sealed["finalization_recovery_utc"] = datetime.now(timezone.utc).isoformat()
        sealed["finalization_recovery_original_status"] = meta.get("training_status")
        if original_training_seconds is not None:
            sealed["original_training_loop_seconds_before_recovery"] = (
                original_training_seconds
            )
        sealed["finalization_recovery_method"] = (
            "authenticated_per_epoch_actor_snapshots_and_original_periodic_evaluator"
        )
        if not timing_source.startswith("complete_measured_"):
            sealed["training_timing_complete"] = False
        sealed["training_loop_seconds_source"] = timing_source
        sealed["training_timing_reconciliation"] = timing_reconciliation
        sealed["reconstructed_evaluation_epochs"] = sorted(restored_epochs)
        sealed["recovery_seconds_before_metadata_write"] = time.perf_counter() - recovery_started
        sealed["quarantined_off_schedule_evaluation_epochs"] = unexpected_epochs
        sealed["quarantined_off_schedule_evaluation_records"] = off_schedule_records
        sealed["quarantined_off_schedule_evaluation_backup"] = (
            str(backup.relative_to(run_dir.parent.parent)) if off_schedule_records else None
        )
        _atomic_json(run_dir / "run_metadata.json", sealed)

        # Final independent verification through the same release checker.
        from PV_experiments.scientific_checks import verify_completed_run
        verify_completed_run(run_dir, _json(run_dir / "run_metadata.json"))
        return {
            "status": "completed_recovered",
            "final_epoch": final_epoch,
            "final_env_steps": final_steps,
            "reconstructed_evaluation_epochs": repaired_epochs,
            "training_output_sha256": sealed["training_output_sha256"],
            "final_checkpoint_sha256": sealed["final_checkpoint_sha256"],
            "backup_directory": str(backup),
            "training_loop_seconds_source": timing_source,
            "quarantined_off_schedule_evaluation_epochs": unexpected_epochs,
            "quarantined_off_schedule_evaluation_records": off_schedule_records,
        }
    except Exception:
        # Transactional rollback: preserve the original incomplete run exactly.
        for path, content in originals.items():
            if content is None:
                path.unlink(missing_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
        (run_dir / "run_metadata.json").write_bytes(original_meta_bytes)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True,
                        help=".../outputs/paper_experiments/EXP/runs/sac_seedN")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--diagnose", action="store_true",
                        help="read-only schedule and checkpoint audit (default)")
    action.add_argument("--repair", action="store_true",
                        help="reconstruct only provable missing evaluations and finalize")
    args = parser.parse_args(argv)
    run_dir = args.run.resolve()

    if run_dir.parent.name != "runs":
        print(
            "RECOVERY STOPPED: --run must point to <experiment>/runs/sac_seedN",
            file=sys.stderr,
        )
        return 2
    experiment_dir = run_dir.parent.parent
    lock_path = experiment_dir.parent / f".{experiment_dir.name}.training.lock"
    from mbpo.audit_support import exclusive_lock
    try:
        with exclusive_lock(lock_path):
            return _run_locked(args, run_dir)
    except Exception as exc:
        print(f"RECOVERY STOPPED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


def _run_locked(args, run_dir):
    context = None
    train_env = eval_env = None
    try:
        root, experiment_dir, manager_cfg, cfg, meta, protocol, train_env, eval_env = (
            _load_context(run_dir)
        )
        checkpoint, history, final_epoch, final_steps = _checkpoint_context(
            run_dir, meta, cfg, protocol, train_env
        )
        if final_epoch != int(manager_cfg["epochs"]):
            raise ValueError(
                f"Checkpoint is at episode {final_epoch}, but the frozen experiment "
                f"budget is {manager_cfg['epochs']}; it is not a completed run."
            )
        report = _diagnose(run_dir, meta, checkpoint, history, final_epoch)
        print(json.dumps(report, indent=2, sort_keys=True))
        if not args.repair:
            if report["grid_rows_match"]:
                print(
                    "\nThe schedule row grid is complete. Run --repair to verify "
                    "markers/snapshots and finalize metadata."
                )
            else:
                print(
                    "\nThe schedule grid is incomplete. Run --repair only if the "
                    "missing epochs have authenticated policy snapshots."
                )
            return 0
        # Agreement between two saved manifests alone does not verify active code.
        from mbpo.audit_support import runtime_identity, sha_file
        from PV_experiments.core import convergence_path
        if (runtime_identity(root) != manager_cfg["training_runtime"]
                or sha_file(convergence_path(manager_cfg, root)) != meta["convergence_report_sha256"]):
            raise ValueError("Restore the frozen training runtime and certificate before repair")
        result = _repair(
            run_dir, meta, checkpoint, history, final_epoch, final_steps,
            cfg, protocol, train_env, eval_env,
        )
        print("\nRECOVERY RESULT")
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except Exception as exc:
        print(f"RECOVERY STOPPED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    finally:
        if train_env is not None:
            train_env.close()
        if eval_env is not None:
            eval_env.close()


if __name__ == "__main__":
    raise SystemExit(main())
