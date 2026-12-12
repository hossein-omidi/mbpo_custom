from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train native SB3 SAC–Weather-GRU on two random NSRDB training days."
    )
    p.add_argument("--name", required=True, help="Unique diagnostic run name.")
    p.add_argument("--seed", type=int, default=0, help="SAC and block-schedule seed.")
    p.add_argument(
        "--selection-seed", type=int, default=None,
        help="Seed for selecting the two days; defaults to --seed."
    )
    p.add_argument(
        "--episodes", type=int, default=800,
        help="Total complete-day episodes; must be even. Default: 800 (400 per day)."
    )
    p.add_argument(
        "--uncertainty-spec", type=Path, default=None,
        help=("Enabled weather-uncertainty JSON. Defaults to "
              "PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json.")
    )
    p.add_argument("--preflight", type=Path, default=None,
                   help="Reuse an existing physical audit only if its full identity matches.")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--resume", action="store_true",
                   help="Resume this exact diagnostic from its committed latest.pt.")
    p.add_argument("--dry-run", action="store_true",
                   help="Select and print the two days and effective settings; do not train.")
    return p


def _write_selection(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("No day-selection rows to write.")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _set_rnn_environment() -> None:
    os.environ.setdefault("PV_POLICY_OBSERVATION_MODE", "thermal6_solar_relative")
    os.environ.setdefault("PV_POLICY_ENCODER", "weather_gru")
    if os.environ["PV_POLICY_OBSERVATION_MODE"] != "thermal6_solar_relative":
        raise RuntimeError(
            "This diagnostic is for the RNN branch's thermal6_solar_relative policy. "
            "Unset or correct PV_POLICY_OBSERVATION_MODE."
        )
    if os.environ["PV_POLICY_ENCODER"] != "weather_gru":
        raise RuntimeError(
            "This diagnostic requires the existing Weather-GRU encoder. "
            "Unset or correct PV_POLICY_ENCODER."
        )


def main(argv=None) -> None:
    args = parser().parse_args(argv)
    if args.seed < 0 or args.threads < 1:
        raise SystemExit("--seed must be nonnegative and --threads must be positive.")
    if args.episodes < 2 or args.episodes % 2:
        raise SystemExit("--episodes must be an even integer of at least 2.")
    _set_rnn_environment()
    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(args.threads))

    import numpy as np
    import torch
    torch.set_num_threads(args.threads)

    from mbpo.audit_support import (
        ROOT, atomic_json, dataset_identity, digest, physical_preflight_identity,
        read_json, runtime_identity, sha_file
    )
    from mbpo.env.nsrdb_weather import load_scenario_manifest
    from mbpo.env.simulation_clock import CLOCK
    from mbpo.env.trajectory_uncertainty import normalized_spec
    from PV_experiments.core import canonical, sha256, validate_name
    from SAC_workspace.src.config.config import load_config
    from SAC_workspace.src.training.experiment_protocol import (
        DayBlockSchedule, audit_block_history, build_scenario_protocol
    )
    from SAC_workspace.src.training.trainer import SACTrainer

    if Path.cwd().resolve() != ROOT.resolve():
        raise RuntimeError(f"Run this command from the repository root: {ROOT}")

    validate_name(args.name)
    base_dir = ROOT / "outputs" / "two_day_sac" / args.name
    run_dir = base_dir / "sac_run"
    metadata_path = base_dir / "two_day_metadata.json"
    default_spec = ROOT / "PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json"

    if args.resume:
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Cannot resume: {metadata_path} does not exist.")
        metadata = read_json(metadata_path)
        spec_path = base_dir / "uncertainty_spec.json"
        if not spec_path.is_file():
            raise FileNotFoundError(f"Cannot resume: {spec_path} does not exist.")
        raw_spec = read_json(spec_path)
        if args.uncertainty_spec is not None:
            supplied_path = args.uncertainty_spec
            if not supplied_path.is_absolute():
                supplied_path = ROOT / supplied_path
            if canonical(read_json(supplied_path)) != canonical(raw_spec):
                raise ValueError("Resume uncertainty specification differs from the original run.")
        if args.episodes != int(metadata["episodes"]):
            raise ValueError("Resume episode budget differs from the frozen original run.")
        if args.seed != int(metadata["seed"]):
            raise ValueError("Resume seed differs from the frozen original run.")
        selection_seed = int(metadata["selection_seed"])
        selected_days = list(metadata["selected_days"])
    else:
        if base_dir.exists():
            raise FileExistsError(
                f"Output already exists: {base_dir}. Choose a new --name or use --resume."
            )
        spec_path = args.uncertainty_spec or Path(
            "PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json"
        )
        if not spec_path.is_absolute():
            spec_path = ROOT / spec_path
        if not spec_path.is_file():
            raise FileNotFoundError(f"Uncertainty specification not found: {spec_path}")
        raw_spec = read_json(spec_path)
        selection_seed = args.seed if args.selection_seed is None else args.selection_seed
        if selection_seed < 0:
            raise SystemExit("--selection-seed must be nonnegative.")
        selected_days = []

    spec = normalized_spec(raw_spec)
    if not spec.get("enabled", False):
        raise ValueError(
            "This runner uses the repository's fixed-draw block scheduler and requires "
            "an enabled uncertainty specification. The default 5% file is a hypothetical "
            "sensitivity assumption, not calibrated NSRDB measurement accuracy."
        )

    cfg0 = load_config(weather_uncertainty=spec)
    mode = cfg0.algo.get("policy_observation_mode")
    encoder = cfg0.algo.get("policy_encoder")
    if mode != "thermal6_solar_relative" or not encoder or encoder.get("type") != "weather_gru":
        raise ValueError(
            "Effective configuration is not the expected thermal6_solar_relative + Weather-GRU SAC."
        )

    base_protocol_config = dict(cfg0.protocol)
    base_protocol_config.pop("training_blocks", None)
    base_protocol = build_scenario_protocol(cfg0.manifest, base_protocol_config)

    if args.resume:
        if len(selected_days) != 2 or not set(selected_days) <= set(base_protocol["train_ids"]):
            raise ValueError("Saved selected days are not two members of the current TRAIN partition.")
    else:
        rng = np.random.default_rng(selection_seed)
        selected_days = [
            str(x) for x in rng.choice(
                np.asarray(base_protocol["train_ids"], dtype=object),
                size=2, replace=False
            ).tolist()
        ]

    episodes_per_day = args.episodes // 2
    training_blocks = {
        "focus_episodes": episodes_per_day,
        "rehearsal_episodes": 0,
        "fixed_draw": 0,
        "fixed_initial_orientation": True,
        "focus_ids": selected_days,
    }
    protocol_config = dict(base_protocol_config)
    protocol_config["training_blocks"] = training_blocks

    train_env_config = dict(cfg0.train_env)
    train_env_config["randomize_initial_orientation"] = False
    algo_config = dict(cfg0.algo)
    algo_config["epochs"] = int(args.episodes)
    cfg = replace(
        cfg0,
        train_env=train_env_config,
        algo=algo_config,
        protocol=protocol_config,
    )

    protocol = build_scenario_protocol(cfg.manifest, cfg.protocol)
    schedule = DayBlockSchedule(protocol, args.seed)
    episode_order = [
        schedule.at(0)[0],
        schedule.at(episodes_per_day)[0],
    ]
    if set(episode_order) != set(selected_days) or episode_order[0] == episode_order[1]:
        raise RuntimeError("Two-day schedule did not produce the two selected days.")
    counts = Counter(schedule.at(i)[0] for i in range(args.episodes))
    if counts != Counter({sid: episodes_per_day for sid in selected_days}):
        raise RuntimeError(f"Unexpected episode allocation: {dict(counts)}")

    if args.episodes * CLOCK.horizon <= int(cfg.algo["start_steps"]):
        raise ValueError(
            "Episode budget does not exceed SAC's configured random-exploration warm-up; "
            "the policy would receive no gradient updates."
        )

    manifest = load_scenario_manifest(cfg.manifest)
    manifest_rows = {}
    for row in manifest["scenarios"]:
        year = int(row.get("source_year", row.get("year")))
        month = int(row["month"])
        day = int(row["day"])
        sid = str(row.get("scenario_id") or row.get("id") or f"{year:04d}-{month:02d}-{day:02d}")
        manifest_rows[sid] = row
    selection_rows = []
    for sid in selected_days:
        row = manifest_rows[sid]
        selection_rows.append({
            "scenario_id": sid,
            "source_year": int(row.get("source_year", row.get("year"))),
            "month": int(row["month"]),
            "day": int(row["day"]),
            "episodes_allocated": episodes_per_day,
            "schedule_order": episode_order.index(sid) + 1,
            "weather_draw": 0,
        })
    selection_rows.sort(key=lambda r: r["schedule_order"])

    uncertainty_sha = sha256(canonical(raw_spec))
    expected_audit_identity = physical_preflight_identity(
        ROOT, uncertainty_sha, ROOT / "multirate_convergence.json"
    )

    plan = {
        "name": args.name,
        "algorithm": "native_sb3_sac",
        "policy_observation_mode": mode,
        "policy_encoder": encoder,
        "seed": int(args.seed),
        "selection_seed": int(selection_seed),
        "episodes": int(args.episodes),
        "episodes_per_day": int(episodes_per_day),
        "selected_days": selected_days,
        "actual_schedule_order": episode_order,
        "training_draw": 0,
        "fixed_initial_orientation": True,
        "horizon": int(CLOCK.horizon),
        "total_real_transitions": int(args.episodes * CLOCK.horizon),
        "protocol_sha256": protocol["protocol_sha256"],
        "uncertainty_sha256": uncertainty_sha,
        "training_run_dir": str(run_dir.relative_to(ROOT)),
    }

    if args.dry_run:
        print(json.dumps({"plan": plan, "day_selection": selection_rows}, indent=2))
        return

    if args.resume:
        if not run_dir.joinpath("latest.pt").is_file():
            raise FileNotFoundError(f"Cannot resume: {run_dir / 'latest.pt'} does not exist.")
        if not metadata_path.is_file():
            raise FileNotFoundError(metadata_path)
        saved = read_json(metadata_path)
        for key in ("selected_days", "episodes", "episodes_per_day", "protocol_sha256",
                    "uncertainty_sha256", "actual_schedule_order", "seed"):
            if saved.get(key) != plan.get(key):
                raise ValueError(f"Resume metadata mismatch for {key}.")
        audit_path = base_dir / "physical_audit.json"
        if not audit_path.is_file():
            raise FileNotFoundError("Resume requires the original physical_audit.json.")
        audit_report = read_json(audit_path)
    else:
        base_dir.mkdir(parents=True, exist_ok=False)
        atomic_json(base_dir / "uncertainty_spec.json", raw_spec)
        _write_selection(base_dir / "day_selection.csv", selection_rows)

        audit_path = base_dir / "physical_audit.json"
        if args.preflight is not None:
            supplied_audit = args.preflight
            if not supplied_audit.is_absolute():
                supplied_audit = ROOT / supplied_audit
            if not supplied_audit.is_file():
                raise FileNotFoundError(supplied_audit)
            shutil.copyfile(supplied_audit, audit_path)
        else:
            subprocess.run(
                [
                    sys.executable, "-m",
                    "PostProcessing_MC_patch.tools.verify_mc_environment",
                    "--uncertainty-spec", str(base_dir / "uncertainty_spec.json"),
                    "--out", str(audit_path),
                ],
                cwd=ROOT, check=True
            )
        audit_report = read_json(audit_path)

        plan.update({
            "physical_audit_sha256": sha_file(audit_path),
            "training_script_sha256": sha_file(Path(__file__)),
            "created_utc_epoch": int(__import__("time").time()),
        })
        atomic_json(metadata_path, plan)

    if audit_report.get("status") != "passed":
        raise RuntimeError("Physical preflight did not pass.")
    if audit_report.get("fixed_draw_replay") is not True:
        raise RuntimeError("Physical preflight did not verify fixed weather-draw replay.")
    if audit_report.get("audit_identity") != expected_audit_identity:
        raise RuntimeError(
            "Physical preflight identity does not match the current code, data, "
            "uncertainty specification and convergence certificate."
        )
    if args.resume:
        saved = read_json(metadata_path)
        if saved.get("physical_audit_sha256") != sha_file(audit_path):
            raise ValueError("Physical audit file changed since the original run.")

    # Reproduce the provenance guards normally injected by PV_experiments.core.execute().
    os.environ["PV_AUDIT_EXPECTED_RUNTIME"] = digest(runtime_identity(ROOT, "training"))
    os.environ["PV_AUDIT_EXPECTED_DATASET"] = canonical(dataset_identity(ROOT))
    os.environ["PV_AUDIT_EXPECTED_CONVERGENCE"] = sha_file(ROOT / "multirate_convergence.json")

    print("Two-day SAC experiment plan:")
    print(json.dumps(plan, indent=2), flush=True)
    print("Day allocation:")
    for row in selection_rows:
        print(row, flush=True)

    trainer = SACTrainer(
        cfg, run_dir, seed=args.seed, device="cpu",
        resume=(run_dir / "latest.pt") if args.resume else None,
    )
    trainer.train(epochs=args.episodes)

    history_path = run_dir / "episodes.csv"
    with history_path.open(newline="", encoding="utf-8") as f:
        history = list(csv.DictReader(f))
    audit_block_history(
        protocol, args.seed, history, CLOCK.horizon,
        expected_epochs=args.episodes,
    )
    actual_counts = Counter(row["scenario_id"] for row in history)
    if actual_counts != Counter({sid: episodes_per_day for sid in selected_days}):
        raise RuntimeError(f"Collected episode counts differ from the requested plan: {dict(actual_counts)}")

    # Save a portable SB3 model archive in addition to the full resumable checkpoint.
    trainer.agent.model.save(str(base_dir / "native_sac_final.zip"))

    final_metadata = read_json(metadata_path)
    final_metadata.update({
        "training_status": "completed",
        "actual_episode_counts": dict(actual_counts),
        "final_epoch": int(trainer.epoch),
        "final_env_steps": int(trainer.env_steps),
        "final_sac_updates": int(trainer.agent.updates),
        "final_alpha": float(trainer.agent.alpha),
        "latest_checkpoint_sha256": sha_file(run_dir / "latest.pt"),
        "completed_training_script_sha256": sha_file(Path(__file__)),
    })
    atomic_json(metadata_path, final_metadata)
    print(f"Training completed. Run directory: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
