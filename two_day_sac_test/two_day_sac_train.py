#!/usr/bin/env python3
"""Train native SB3 SAC on exactly two randomly selected NSRDB TRAIN days.

This is an external experiment wrapper. It reuses SACTrainer, DayBlockSchedule,
PVEnv, NativePolicy, and the repository's existing physical preflight.
No simulator, SAC, replay, or GRU core code is modified.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

POLICY_MODE = "thermal6_solar_relative"


def current_branch_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unresolved"


BRANCH_COMMIT = current_branch_commit()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def parse_seed_list(value: str | None) -> list[int]:
    if value is None:
        return [0]
    from PV_experiments.core import parse_seeds
    parsed = parse_seeds(value)
    if not parsed:
        raise ValueError("At least one training seed is required")
    return [int(x) for x in parsed]


def parse_day_ids(value: str | None) -> list[str] | None:
    """Parse an optional ordered pair of ISO dates."""
    if value is None:
        return None
    from datetime import date
    days = [part.strip() for part in str(value).split(',')]
    if len(days) != 2 or any(not day for day in days) or len(set(days)) != 2:
        raise ValueError('--days must contain exactly two distinct comma-separated ISO dates')
    try:
        if any(date.fromisoformat(day).isoformat() != day for day in days):
            raise ValueError
    except ValueError as exc:
        raise ValueError('--days must contain two valid YYYY-MM-DD dates') from exc
    return days


def resolve_budget(args, saved_plan=None):
    if args.episodes_total is not None and args.episodes_per_day is not None:
        raise ValueError("Use either --episodes-total or --episodes-per-day, not both")
    if saved_plan is not None:
        per_day = int(saved_plan["episodes_per_day"])
        total = int(saved_plan["total_episodes_per_seed"])
        if args.episodes_total is not None and int(args.episodes_total) != total:
            raise ValueError("Requested total episode budget differs from the frozen experiment")
        if args.episodes_per_day is not None and int(args.episodes_per_day) != per_day:
            raise ValueError("Requested per-day episode budget differs from the frozen experiment")
        return per_day, total
    if args.episodes_total is not None:
        total = int(args.episodes_total)
        if total < 2 or total % 2:
            raise ValueError("--episodes-total must be a positive even number")
        return total // 2, total
    per_day = 800 if args.episodes_per_day is None else int(args.episodes_per_day)
    if per_day < 1:
        raise ValueError("--episodes-per-day must be positive")
    return per_day, 2 * per_day


def set_policy_environment(encoder: str) -> None:
    os.environ["PV_POLICY_OBSERVATION_MODE"] = POLICY_MODE
    os.environ["PV_POLICY_ENCODER"] = encoder


def configure_runtime_audit() -> None:
    from mbpo.audit_support import (
        ROOT as REPO_ROOT, dataset_identity, digest, runtime_identity, sha_file,
    )
    from PV_experiments.core import canonical
    convergence = REPO_ROOT / "multirate_convergence.json"
    if not convergence.is_file():
        raise FileNotFoundError(
            f"Missing {convergence}. Run the repository's multirate convergence audit first."
        )
    os.environ["PV_AUDIT_EXPECTED_RUNTIME"] = digest(runtime_identity(REPO_ROOT))
    os.environ["PV_AUDIT_EXPECTED_DATASET"] = canonical(dataset_identity(REPO_ROOT))
    os.environ["PV_AUDIT_EXPECTED_CONVERGENCE"] = sha_file(convergence)


def ensure_physical_preflight(outdir: Path, spec_path: Path, raw_spec: dict) -> Path:
    from mbpo.audit_support import ROOT as REPO_ROOT, physical_preflight_identity, sha_file
    from PV_experiments.core import canonical, sha256

    audit = outdir / "physical_audit.json"
    convergence = REPO_ROOT / "multirate_convergence.json"
    expected = physical_preflight_identity(
        REPO_ROOT, sha256(canonical(raw_spec)), convergence
    )

    report = None
    if audit.is_file():
        try:
            report = json.loads(audit.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            report = None

    def valid_report(value: dict | None) -> bool:
        return (
            isinstance(value, dict)
            and value.get("status") == "passed"
            and value.get("fixed_draw_replay") is True
            and value.get("audit_identity") == expected
        )

    # Reuse only a complete audit bound to the current source/data/spec identity.
    if not valid_report(report):
        if audit.exists():
            print("Discarding stale or incomplete physical audit:", audit, flush=True)
            audit.unlink()
        cmd = [
            sys.executable, "-m", "PostProcessing_MC_patch.tools.verify_mc_environment",
            "--uncertainty-spec", str(spec_path),
            "--out", str(audit),
        ]
        print("PHYSICAL PREFLIGHT:", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)
        report = json.loads(audit.read_text(encoding="utf-8"))

    if not valid_report(report):
        raise RuntimeError(
            "Physical preflight is absent, failed, or does not match the current "
            "source/data/convergence/spec identity. Do not skip this check."
        )
    print("Physical preflight: PASSED; audit SHA256:", sha_file(audit), flush=True)
    return audit


def load_and_validate_spec(spec_path: Path) -> tuple[dict, dict]:
    from mbpo.env.trajectory_uncertainty import normalized_spec

    raw = json.loads(spec_path.read_text(encoding="utf-8"))
    spec = normalized_spec(raw)
    if not spec.get("enabled"):
        raise ValueError("The uncertainty specification must have enabled=true")
    return raw, spec


def make_config_and_protocol(encoder: str, spec: dict, block_settings: dict | None = None):
    # Set module-level policy settings before materializing SACConfig.
    from SAC_workspace.src.config import config as config_module
    from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol

    config_module.POLICY_OBSERVATION_MODE = POLICY_MODE
    config_module.POLICY_ENCODER = encoder
    # First build the leakage-safe train/validation/test partition without a
    # block schedule. The selected days must come from train_ids only.
    config_module.TRAINING_BLOCKS = None
    base_cfg = config_module.load_config(weather_uncertainty=spec)
    base_protocol = build_scenario_protocol(base_cfg.manifest, base_cfg.protocol)

    if block_settings is not None:
        config_module.TRAINING_BLOCKS = dict(block_settings)
        cfg = config_module.load_config(weather_uncertainty=spec)
        protocol = build_scenario_protocol(cfg.manifest, cfg.protocol)
        return cfg, base_protocol, protocol

    return base_cfg, base_protocol, None


def build_block_settings(selected_days: list[str], episodes_per_day: int) -> dict:
    # With exactly two anchors, one-episode blocks alternate the focus day.
    # episodes_per_day remains the requested allocation for each anchor.
    return {
        "focus_episodes": 1,
        "rehearsal_episodes": 0,
        "fixed_draw": None,
        "fixed_initial_orientation": True,
        "focus_ids": list(selected_days),
    }


def verify_episode_allocation(run_dir: Path, selected_days: list[str], episodes_per_day: int,
                              total_episodes: int, protocol: dict, seed: int, horizon: int) -> None:
    path = run_dir / "episodes.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Training history missing: {path}")
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != total_episodes:
        raise RuntimeError(
            f"{run_dir}: expected {total_episodes} completed episodes, found {len(rows)}"
        )
    counts = Counter(str(row["scenario_id"]) for row in rows)
    expected = Counter({str(day): episodes_per_day for day in selected_days})
    for row in rows:
        net = float(row["return_kwh"])
        gross = float(row["gross_energy_kwh"])
        movement = float(row["movement_cost_kwh"])
        if not np.isclose(net, gross - movement, rtol=0.0, atol=1e-8):
            raise RuntimeError(f"{run_dir}: episode net-energy accounting failed")
    if counts != expected:
        raise RuntimeError(
            f"{run_dir}: training did not use exactly the two selected days. "
            f"Expected {expected}; observed {counts}"
        )
    epochs = [int(row["epoch"]) for row in rows]
    if epochs != list(range(1, total_episodes + 1)):
        raise RuntimeError(f"{run_dir}: episode indices are missing, duplicated, or out of order")
    from SAC_workspace.src.training.experiment_protocol import audit_block_history
    audit_block_history(protocol, seed, rows, horizon, expected_epochs=total_episodes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="Unique experiment name")
    parser.add_argument("--uncertainty-spec", type=Path, default=None,
                        help="Enabled uncertainty JSON; required for a new experiment")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--episodes-per-day", type=int, default=None,
                        help="Episodes on EACH selected day (default: 800; total 1600)")
    budget.add_argument("--episodes-total", type=int, default=None,
                        help="Total episodes across both days; must be even (e.g. 800 = 400/day)")
    parser.add_argument("--seeds", default=None, help="e.g. 0 or 0:4; default: seed 0")
    parser.add_argument("--selection-seed", type=int, default=None,
                        help="Seed for uniform random selection of two TRAIN days; default 2026")
    parser.add_argument("--days", default=None,
                        help="Optional ordered pair of TRAIN dates: YYYY-MM-DD,YYYY-MM-DD")
    parser.add_argument("--encoder", choices=("weather_gru", "mlp"), default=None,
                        help="Policy encoder; default weather_gru")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--resume", action="store_true",
                        help="Resume incomplete seed runs from their native latest.pt checkpoints")
    args = parser.parse_args(argv)

    if Path.cwd().resolve() != ROOT.resolve():
        raise RuntimeError(f"Run from repository root: {ROOT}")
    if args.threads < 1:
        raise ValueError("--threads must be positive")

    from PV_experiments.core import validate_name
    validate_name(args.name)
    outdir = ROOT / "outputs" / "two_day_sac" / args.name

    if args.resume:
        if not (outdir / "experiment.json").is_file():
            raise FileNotFoundError("--resume requested but experiment.json does not exist")
        plan = json.loads((outdir / "experiment.json").read_text(encoding="utf-8"))
        encoder = args.encoder or plan["policy_encoder_name"]
        episodes_per_day, total_episodes = resolve_budget(args, plan)
        seeds = parse_seed_list(args.seeds) if args.seeds is not None else list(plan["seeds"])
        selection_seed = int(plan["selection_seed"])
        if args.selection_seed is not None and args.selection_seed != selection_seed:
            raise ValueError("Selection seed differs from the frozen two-day plan")
        selected_days = list(plan["selected_days"])
        spec_file = outdir / "uncertainty_spec.json"
        if args.uncertainty_spec is not None:
            supplied_raw, _ = load_and_validate_spec(args.uncertainty_spec.resolve())
            saved_raw = json.loads(spec_file.read_text(encoding="utf-8"))
            if supplied_raw != saved_raw:
                raise ValueError("Uncertainty specification differs from the frozen experiment")
        raw_spec, spec = load_and_validate_spec(spec_file)
        if sorted(seeds) != sorted(plan["seeds"]):
            raise ValueError("Resume must use the original frozen seed set")
        if encoder != plan["policy_encoder_name"]:
            raise ValueError("Resume must use the original policy encoder")
    else:
        if outdir.exists():
            if (outdir / "experiment.json").exists():
                raise FileExistsError(
                    f"Experiment already has a frozen plan: {outdir}. "
                    "Use a new --name or --resume."
                )
            allowed_preflight_files = {"uncertainty_spec.json", "physical_audit.json"}
            unexpected = sorted(
                p.name for p in outdir.iterdir()
                if p.name not in allowed_preflight_files or not p.is_file()
            )
            if unexpected:
                raise FileExistsError(
                    f"Refusing to overwrite non-preflight artifacts in {outdir}: "
                    f"{unexpected}"
                )
            print("Recovering preflight-only experiment directory:", outdir, flush=True)

        encoder = args.encoder or "weather_gru"
        episodes_per_day, total_episodes = resolve_budget(args)
        seeds = parse_seed_list(args.seeds)
        selection_seed = 2026 if args.selection_seed is None else int(args.selection_seed)
        if selection_seed < 0:
            raise ValueError("--selection-seed must be nonnegative")
        if args.uncertainty_spec is None:
            raise ValueError("--uncertainty-spec is required for a new experiment")
        supplied_spec_path = args.uncertainty_spec.resolve()
        raw_spec, spec = load_and_validate_spec(supplied_spec_path)
        outdir.mkdir(parents=True, exist_ok=True)
        spec_file = outdir / "uncertainty_spec.json"
        if spec_file.is_file():
            saved_raw = json.loads(spec_file.read_text(encoding="utf-8"))
            if saved_raw != raw_spec:
                raise ValueError(
                    "Existing preflight-only directory contains a different "
                    "uncertainty specification; use a new --name."
                )
        else:
            write_json(spec_file, raw_spec)
        plan = None
        selected_days = []

    set_policy_environment(encoder)
    if args.resume and plan.get("policy_encoder") is not None:
        from SAC_workspace.src.config import config as _config_module
        _config_module.WEATHER_GRU = dict(plan["policy_encoder"])

    import torch
    torch.set_num_threads(args.threads)

    # Reconstruct the frozen split and select exactly two eligible TRAIN days.
    requested_days = parse_day_ids(args.days)
    _, base_protocol, _ = make_config_and_protocol(encoder, spec)
    train_ids = list(base_protocol["train_ids"])
    if len(train_ids) < 2:
        raise RuntimeError("The frozen training partition contains fewer than two days")

    if args.resume:
        if not set(selected_days).issubset(set(train_ids)) or len(selected_days) != 2:
            raise ValueError("Saved focus days are no longer in the current TRAIN partition")
        if requested_days is not None and requested_days != selected_days:
            raise ValueError("--days differs from the frozen two-day experiment")
        block_settings = dict(plan["training_blocks"])
        block_settings["focus_ids"] = selected_days
    else:
        if requested_days is None:
            rng = np.random.default_rng(selection_seed)
            selected_days = [str(x) for x in rng.choice(
                np.asarray(train_ids, dtype=object), size=2, replace=False)]
        else:
            selected_days = requested_days
        if not set(selected_days).issubset(set(train_ids)):
            raise ValueError(
                f"Requested focus days are not both in the TRAIN partition: {selected_days}")
        block_settings = build_block_settings(selected_days, episodes_per_day)

    from SAC_workspace.src.config import config as config_module
    expected_encoder = dict(config_module.WEATHER_GRU) if encoder == "weather_gru" else None
    config_module.TRAINING_BLOCKS = dict(block_settings)
    cfg = config_module.load_config(weather_uncertainty=spec)
    # Freeze the requested episode budget in the SAC config snapshot itself.
    cfg.algo["epochs"] = int(total_episodes)
    from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol
    try:
        protocol = build_scenario_protocol(cfg.manifest, cfg.protocol)
    except ValueError as exc:
        if "uniform" in str(exc).lower():
            raise RuntimeError(
                "The existing DayBlockSchedule requires uniform training-day probabilities; "
                "the current catalogue protocol is weighted. No core changes were made."
            ) from exc
        raise

    if protocol.get("training_blocks", {}).get("focus_ids") != selected_days:
        raise RuntimeError("The configured DayBlockSchedule does not contain the two selected days")
    if protocol["training_blocks"]["focus_episodes"] != 1:
        raise RuntimeError("Two-day training must alternate focus days after every episode")
    if protocol["training_blocks"]["rehearsal_episodes"] != 0:
        raise RuntimeError("The two-day diagnostic must not include rehearsal days")
    if cfg.train_env.get("randomize_initial_orientation") is not False:
        raise RuntimeError("Two-day training requires the configured fixed initial panel orientation")
    if cfg.algo.get("policy_observation_mode") != POLICY_MODE:
        raise RuntimeError("Unexpected policy observation mode")
    if cfg.algo.get("policy_encoder") != expected_encoder:
        raise RuntimeError("The materialized policy encoder differs from the requested encoder")
    from mbpo.env.simulation_clock import CLOCK
    horizon = int(CLOCK.horizon)
    if total_episodes * horizon <= int(cfg.algo["start_steps"]):
        raise ValueError("The total two-day transition budget does not exceed SAC warm-up")

    # The run metadata records a verifiable physical preflight identity.
    audit = ensure_physical_preflight(outdir, spec_file, raw_spec)
    configure_runtime_audit()
    from mbpo.audit_support import sha_file
    from PV_experiments.core import canonical, sha256
    plan_payload = {
        "schema": 1,
        "name": args.name,
        "repository": "hossein-omidi/mbpo_custom",
        "branch": "RNN",
        "branch_commit": BRANCH_COMMIT,
        "policy_observation_mode": POLICY_MODE,
        "policy_encoder_name": encoder,
        "policy_encoder": expected_encoder,
        "selection_seed": selection_seed,
        "selected_days": selected_days,
        "train_catalogue_size": len(train_ids),
        "training_blocks": block_settings,
        "episodes_per_day": episodes_per_day,
        "total_episodes_per_seed": total_episodes,
        "seeds": seeds,
        "transitions_per_episode": horizon,
        "total_transitions_per_seed": total_episodes * horizon,
        "uncertainty_spec_sha256": sha256(canonical(raw_spec)),
        "scenario_protocol_sha256": protocol["protocol_sha256"],
        "physical_audit_sha256": sha_file(audit),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "running",
        "training_scope": "SAC only; no MBPO dynamics or synthetic replay",
        "replay_backend": "stable_baselines3.common.buffers.ReplayBuffer",
        "synthetic_replay": False,
        "model_rollouts": False,
    }
    plan_path = outdir / "experiment.json"
    if args.resume:
        for key in (
            "selected_days", "training_blocks", "episodes_per_day",
            "total_episodes_per_seed", "seeds", "uncertainty_spec_sha256",
            "scenario_protocol_sha256", "physical_audit_sha256", "policy_encoder_name",
        ):
            if plan.get(key) != plan_payload.get(key):
                raise ValueError(f"Resume identity mismatch for {key}")
        plan_payload = dict(plan)
        plan_payload["status"] = "running"
    write_json(plan_path, plan_payload)
    write_json(outdir / "selected_days.json", {
        "selection_seed": selection_seed,
        "selected_train_scenario_ids": selected_days,
        "train_catalogue_size": len(train_ids),
    })

    # Mirror the managed trainer's runtime/data/convergence guards.
    from SAC_workspace.src.training.trainer import SACTrainer
    from PV_experiments.scientific_checks import verify_completed_run

    print("\nTWO-DAY TRAINING PLAN", flush=True)
    print("Selected TRAIN days:", selected_days, flush=True)
    print(f"Episodes/day: {episodes_per_day}; total episodes/seed: {total_episodes}", flush=True)
    print(f"Seeds: {seeds}; policy: {POLICY_MODE} + {encoder}", flush=True)
    print(f"Real transitions/seed: {total_episodes * horizon:,}", flush=True)
    print("Schedule:", protocol["training_blocks"], flush=True)

    for seed in seeds:
        run_dir = outdir / f"seed{seed}"
        metadata_path = run_dir / "run_metadata.json"
        if metadata_path.is_file():
            old_meta = json.loads(metadata_path.read_text(encoding="utf-8"))
            if old_meta.get("training_status") == "completed":
                if int(old_meta.get("final_epoch", -1)) != total_episodes:
                    raise ValueError(f"{run_dir}: completed run has a different episode count")
                verify_completed_run(run_dir, old_meta)
                if int(old_meta.get("final_env_steps", -1)) != total_episodes * horizon:
                    raise RuntimeError(f"{run_dir}: final simulator transition count is inconsistent")
                verify_episode_allocation(run_dir, selected_days, episodes_per_day, total_episodes,
                                          protocol, seed, horizon)
                print(f"SKIP completed seed {seed}", flush=True)
                continue

        resume_path = None
        if run_dir.exists():
            if not args.resume:
                raise FileExistsError(f"Incomplete run exists at {run_dir}; rerun with --resume")
            checkpoint = run_dir / "latest.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Cannot resume without {checkpoint}")
            resume_path = checkpoint

        print(f"\nStarting native SAC seed {seed}", flush=True)
        trainer = SACTrainer(
            cfg, run_dir, seed=seed, device="cpu",
            resume=str(resume_path) if resume_path is not None else None,
        )
        try:
            from stable_baselines3.common.buffers import ReplayBuffer
            if type(trainer.agent.model.replay_buffer) is not ReplayBuffer:
                raise RuntimeError("SAC-only diagnostic must use the unmodified SB3 ReplayBuffer")
            trainer.train(epochs=total_episodes)
        finally:
            # SACTrainer closes both physical environments in train()'s finally block.
            del trainer
            gc.collect()

        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        verify_completed_run(run_dir, meta)
        if int(meta.get("final_env_steps", -1)) != total_episodes * horizon:
            raise RuntimeError(f"{run_dir}: final simulator transition count is inconsistent")
        verify_episode_allocation(run_dir, selected_days, episodes_per_day, total_episodes,
                                  protocol, seed, horizon)
        print(f"Completed seed {seed}: {run_dir}", flush=True)

    plan_payload["status"] = "completed"
    plan_payload["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_json(plan_path, plan_payload)
    print("\nTRAINING COMPLETE:", outdir, flush=True)
    print("Next: run two_day_sac_evaluate.py, then two_day_sac_plot.py.", flush=True)


if __name__ == "__main__":
    main()
