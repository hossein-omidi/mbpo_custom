from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from dataclasses import replace
from pathlib import Path


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate the trained two-day SAC policy against the astronomical tracker."
    )
    p.add_argument("--name", required=True)
    p.add_argument(
        "--extra-draws", type=int, default=0,
        help="Additional weather realizations after training draw 0. Default 0 evaluates draw 0 only."
    )
    p.add_argument("--overwrite", action="store_true")
    return p


def _set_rnn_environment() -> None:
    os.environ.setdefault("PV_POLICY_OBSERVATION_MODE", "thermal6_solar_relative")
    os.environ.setdefault("PV_POLICY_ENCODER", "weather_gru")
    if os.environ["PV_POLICY_OBSERVATION_MODE"] != "thermal6_solar_relative":
        raise RuntimeError("Evaluation must use PV_POLICY_OBSERVATION_MODE=thermal6_solar_relative.")
    if os.environ["PV_POLICY_ENCODER"] != "weather_gru":
        raise RuntimeError("Evaluation must use PV_POLICY_ENCODER=weather_gru.")


def main(argv=None) -> None:
    args = parser().parse_args(argv)
    if args.extra_draws < 0:
        raise SystemExit("--extra-draws must be nonnegative.")
    _set_rnn_environment()

    import numpy as np

    from mbpo.audit_support import (
        ROOT, atomic_json, dataset_identity, digest, physical_preflight_identity,
        read_json, runtime_identity, sha_file
    )
    from mbpo.env.trajectory_uncertainty import normalized_spec
    from PV_experiments.core import canonical, sha256, validate_name
    from PV_experiments.single_day import assert_pair, evaluate, write_csv
    from SAC_workspace.src.config.config import load_config
    from SAC_workspace.src.environment.environment import SACEnvironment
    from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol
    from SAC_workspace.src.training.trainer import SACTrainer

    if Path.cwd().resolve() != ROOT.resolve():
        raise RuntimeError(f"Run this command from the repository root: {ROOT}")
    validate_name(args.name)

    base_dir = ROOT / "outputs" / "two_day_sac" / args.name
    run_dir = base_dir / "sac_run"
    metadata_path = base_dir / "two_day_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Training metadata not found: {metadata_path}")
    metadata = read_json(metadata_path)
    if metadata.get("training_status") != "completed":
        raise RuntimeError("Training run is not marked completed.")
    if int(metadata.get("final_epoch", -1)) != int(metadata["episodes"]):
        raise RuntimeError("Final checkpoint episode count differs from the requested budget.")

    evaluation_dir = base_dir / "evaluation"
    if evaluation_dir.exists() and not args.overwrite:
        raise FileExistsError(
            f"{evaluation_dir} already exists. Use --overwrite to replace this evaluation."
        )
    if evaluation_dir.exists():
        import shutil
        shutil.rmtree(evaluation_dir)
    evaluation_dir.mkdir(parents=True, exist_ok=False)

    raw_spec = read_json(base_dir / "uncertainty_spec.json")
    spec = normalized_spec(raw_spec)
    uncertainty_sha = sha256(canonical(raw_spec))
    expected_audit = physical_preflight_identity(
        ROOT, uncertainty_sha, ROOT / "multirate_convergence.json"
    )
    audit_path = base_dir / "physical_audit.json"
    audit_report = read_json(audit_path)
    if audit_report.get("audit_identity") != expected_audit:
        raise ValueError("Physical preflight no longer matches current source/data/spec identity.")
    if metadata.get("physical_audit_sha256") != sha_file(audit_path):
        raise ValueError("Saved physical preflight file changed after training.")

    # Match the environment identity used when the native SAC checkpoint was created.
    os.environ["PV_AUDIT_EXPECTED_RUNTIME"] = digest(runtime_identity(ROOT, "training"))
    os.environ["PV_AUDIT_EXPECTED_DATASET"] = canonical(dataset_identity(ROOT))
    os.environ["PV_AUDIT_EXPECTED_CONVERGENCE"] = sha_file(ROOT / "multirate_convergence.json")

    cfg0 = load_config(weather_uncertainty=spec)
    base_protocol_config = dict(cfg0.protocol)
    base_protocol_config.pop("training_blocks", None)

    blocks = {
        "focus_episodes": int(metadata["episodes_per_day"]),
        "rehearsal_episodes": 0,
        "fixed_draw": 0,
        "fixed_initial_orientation": True,
        "focus_ids": list(metadata["selected_days"]),
    }
    protocol_config = dict(base_protocol_config)
    protocol_config["training_blocks"] = blocks
    train_env_config = dict(cfg0.train_env)
    train_env_config["randomize_initial_orientation"] = False
    algo_config = dict(cfg0.algo)
    algo_config["epochs"] = int(metadata["episodes"])
    cfg = replace(
        cfg0, train_env=train_env_config, algo=algo_config, protocol=protocol_config
    )

    protocol = build_scenario_protocol(cfg.manifest, cfg.protocol)
    if protocol["protocol_sha256"] != metadata["protocol_sha256"]:
        raise ValueError("Current scenario protocol differs from the frozen two-day training protocol.")

    trainer = SACTrainer(
        cfg, run_dir, seed=int(metadata["seed"]), device="cpu",
        resume=run_dir / "latest.pt",
    )
    if trainer.epoch != int(metadata["episodes"]):
        raise RuntimeError("Loaded checkpoint does not contain the expected final episode.")

    env = SACEnvironment(cfg.eval_env)
    if env.resolved_mdp != trainer.env.resolved_mdp:
        raise ValueError("Evaluation and training physical MDP fingerprints differ.")

    evaluation_rows = []
    trajectory_rows = []
    methods = ("sac", "astronomical")
    try:
        for sid in metadata["selected_days"]:
            for draw in range(args.extra_draws + 1):
                paired = []
                for method in methods:
                    result, trajectory, _ = evaluate(
                        env,
                        trainer.agent if method == "sac" else None,
                        sid,
                        draw,
                        method,
                        trace=(draw == 0),
                    )
                    result["scenario_id"] = sid
                    paired.append(result)
                    evaluation_rows.append(result)
                    if draw == 0:
                        for item in trajectory:
                            trajectory_rows.append({
                                "scenario_id": sid,
                                "draw": draw,
                                **item,
                            })
                assert_pair(paired)
            print(f"Evaluated {sid}", flush=True)
    finally:
        env.close()
        trainer.env.close()
        if trainer.eval_env is not None:
            trainer.eval_env.close()

    by_day = {}
    for sid in metadata["selected_days"]:
        by_day[sid] = {}
        for method in methods:
            values = [
                float(row["net_kwh"]) for row in evaluation_rows
                if row["scenario_id"] == sid and row["method"] == method
            ]
            gross = [
                float(row["gross_kwh"]) for row in evaluation_rows
                if row["scenario_id"] == sid and row["method"] == method
            ]
            movement = [
                float(row["movement_kwh"]) for row in evaluation_rows
                if row["scenario_id"] == sid and row["method"] == method
            ]
            by_day[sid][method] = {
                "mean_net_kwh": float(np.mean(values)),
                "sd_net_kwh": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "mean_gross_kwh": float(np.mean(gross)),
                "mean_movement_kwh": float(np.mean(movement)),
                "n_draws": len(values),
            }
        sac_net = by_day[sid]["sac"]["mean_net_kwh"]
        astro_net = by_day[sid]["astronomical"]["mean_net_kwh"]
        delta = sac_net - astro_net
        by_day[sid]["sac_minus_astronomical_kwh"] = float(delta)
        by_day[sid]["sac_improvement_percent"] = (
            float(100.0 * delta / abs(astro_net)) if abs(astro_net) > 1e-12 else None
        )

    sac_total = sum(by_day[sid]["sac"]["mean_net_kwh"] for sid in metadata["selected_days"])
    astro_total = sum(by_day[sid]["astronomical"]["mean_net_kwh"] for sid in metadata["selected_days"])
    total_delta = sac_total - astro_total
    summary = {
        "name": args.name,
        "algorithm": "native_sb3_sac",
        "policy_observation_mode": metadata["policy_observation_mode"],
        "policy_encoder": metadata["policy_encoder"],
        "training_days": list(metadata["selected_days"]),
        "training_episodes": int(metadata["episodes"]),
        "episodes_per_day": int(metadata["episodes_per_day"]),
        "training_weather_draw": 0,
        "evaluation_draws": list(range(args.extra_draws + 1)),
        "methods": list(methods),
        "by_day": by_day,
        "two_day_total_mean_net_kwh": {
            "sac": float(sac_total),
            "astronomical": float(astro_total),
            "sac_minus_astronomical": float(total_delta),
            "sac_improvement_percent": (
                float(100.0 * total_delta / abs(astro_total))
                if abs(astro_total) > 1e-12 else None
            ),
        },
        "scope": (
            "Within-sample diagnostic on the same two training days. "
            "This is not an independent generalization test or proof of global optimality."
        ),
    }

    write_csv(evaluation_dir / "evaluation_by_day.csv", evaluation_rows)
    write_csv(evaluation_dir / "trajectories_draw0.csv", trajectory_rows)
    atomic_json(evaluation_dir / "summary.json", summary)
    print(json.dumps(summary["two_day_total_mean_net_kwh"], indent=2), flush=True)
    print(f"Evaluation written to: {evaluation_dir}", flush=True)


if __name__ == "__main__":
    main()
