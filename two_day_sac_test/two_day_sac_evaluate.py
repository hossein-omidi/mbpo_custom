#!/usr/bin/env python3
"""Evaluate a two-day native SAC checkpoint against the repository's baselines.

Uses the existing SACEnvironment, NativePolicy checkpoint adapter, and
PV_experiments.single_day.evaluate() implementation. Evaluation is on the two
TRAIN days used for fitting, with common weather realizations for every method.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_seed_list(value: str | None, defaults: list[int]) -> list[int]:
    if value is None:
        return list(defaults)
    from PV_experiments.core import parse_seeds
    parsed = parse_seeds(value)
    if not parsed:
        raise ValueError("No seeds selected")
    return [int(x) for x in parsed]


def configure_policy_module(saved_cfg: dict, split: dict):
    mode = saved_cfg["algo"].get("policy_observation_mode", "geometry10")
    encoder = saved_cfg["algo"].get("policy_encoder")
    os.environ["PV_POLICY_OBSERVATION_MODE"] = mode
    os.environ["PV_POLICY_ENCODER"] = "weather_gru" if encoder is not None else "mlp"

    from SAC_workspace.src.config import config as config_module
    config_module.POLICY_OBSERVATION_MODE = mode
    config_module.POLICY_ENCODER = "weather_gru" if encoder is not None else "mlp"
    if encoder is not None:
        config_module.WEATHER_GRU = dict(encoder)

    block_spec = saved_cfg["protocol"].get("training_blocks")
    if block_spec is None:
        raise ValueError("The saved SAC configuration has no two-day training block schedule")
    config_module.TRAINING_BLOCKS = dict(block_spec)

    from mbpo.env.trajectory_uncertainty import normalized_spec
    cfg = config_module.load_config(
        weather_uncertainty=normalized_spec(saved_cfg["train_env"]["weather_uncertainty"])
    )
    # The diagnostic freezes its explicit total episode budget in config.json.
    cfg.algo["epochs"] = int(saved_cfg["algo"]["epochs"])
    from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol
    reconstructed = build_scenario_protocol(cfg.manifest, cfg.protocol)
    if reconstructed != split:
        raise ValueError("Current catalogue/configuration does not reproduce the saved scenario split")
    reconstructed_json = json.loads(json.dumps(cfg.to_dict(), sort_keys=True))
    if reconstructed_json != saved_cfg:
        raise ValueError("Current SAC configuration differs from the training run's frozen config.json")
    return cfg, mode, encoder


def split_protocol_sha256(run_dir: Path) -> str:
    split = json.loads((run_dir / "scenario_split.json").read_text(encoding="utf-8"))
    return str(split["protocol_sha256"])


def load_native_policy(cfg, run_dir: Path, seed: int, selected_days: list[str], total_episodes: int):
    from SAC_workspace.src.training.trainer import config_hash
    from SB3_workspace.policy import NativePolicy
    from mbpo.audit_release import load_verified_checkpoint
    from mbpo.audit_support import sha_file
    from PV_experiments.scientific_checks import verify_completed_run

    meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    verify_completed_run(run_dir, meta)
    if meta.get("algorithm") != "sac" or int(meta.get("seed", -1)) != seed:
        raise ValueError(f"{run_dir}: run metadata is not the requested SAC seed")
    if meta.get("scenario_protocol_sha256") != split_protocol_sha256(run_dir):
        raise ValueError(f"{run_dir}: run metadata scenario protocol differs from its split")
    if int(meta.get("final_epoch", -1)) != total_episodes:
        raise ValueError(f"{run_dir}: final epoch differs from the two-day episode budget")
    if meta.get("policy_observation_mode", "geometry10") != cfg.algo.get("policy_observation_mode", "geometry10"):
        raise ValueError(f"{run_dir}: policy observation mode differs from the checkpoint config")
    if meta.get("policy_encoder") != cfg.algo.get("policy_encoder"):
        raise ValueError(f"{run_dir}: policy encoder differs from the checkpoint config")

    split = json.loads((run_dir / "scenario_split.json").read_text(encoding="utf-8"))
    blocks = split.get("training_blocks", {})
    if blocks.get("focus_ids") != selected_days or blocks.get("rehearsal_episodes") != 0:
        raise ValueError(f"{run_dir}: saved training schedule is not the requested two-day schedule")

    checkpoint_path = run_dir / "latest.pt"
    data, loaded_sha = load_verified_checkpoint(
        checkpoint_path, "sac", expected_seed=seed,
        expected_epoch=total_episodes, expected_sha=meta.get("final_checkpoint_sha256"),
    )
    if data.get("hash") != config_hash(cfg):
        raise ValueError("Checkpoint SAC configuration hash differs from the reconstructed config")
    if data.get("scenario_protocol_sha256") != split.get("protocol_sha256"):
        raise ValueError("Checkpoint scenario protocol differs from scenario_split.json")
    if data.get("training_identity_sha256") != sha_file(run_dir / "training_identity.json"):
        raise ValueError("Checkpoint training identity differs from training_identity.json")
    resolved = json.loads((run_dir / "resolved_mdp.json").read_text(encoding="utf-8"))
    if data.get("resolved_mdp") != resolved:
        raise ValueError("Checkpoint physical MDP differs from resolved_mdp.json")
    if int(data.get("env_steps", -1)) != int(total_episodes * meta["horizon"]):
        raise ValueError("Checkpoint environment-step count is inconsistent with episode count")

    a = cfg.algo
    agent = NativePolicy(
        hidden_sizes=a["hidden_sizes"], lr=a["lr"], gamma=a["gamma"], tau=a["tau"],
        reward_scale=a["reward_scale"], alpha_init=a["alpha_init"],
        target_entropy=a["target_entropy"], min_alpha=a["min_alpha"],
        device="cpu", observation_mode=a.get("policy_observation_mode", "geometry10"),
        policy_encoder=a.get("policy_encoder"),
    )
    agent.load_state_dict(data["agent"])
    agent.actor.eval()
    agent.loaded_checkpoint_sha256 = loaded_sha
    return agent, meta, split, loaded_sha


def paired_rows(daily_rows: list[dict], selected_days: list[str], seed: int) -> list[dict]:
    lookup = {
        (str(row["scenario_id"]), int(row["draw"]), str(row["method"])): row
        for row in daily_rows
    }
    out = []
    for sid in selected_days:
        draws = sorted({int(r["draw"]) for r in daily_rows if str(r["scenario_id"]) == sid})
        for draw in draws:
            sac = lookup[(sid, draw, "sac")]
            astro = lookup[(sid, draw, "astronomical")]
            delta = float(sac["net_kwh"]) - float(astro["net_kwh"])
            denominator = float(astro["net_kwh"])
            out.append({
                "seed": int(seed), "scenario_id": sid, "draw": int(draw),
                "sac_net_kwh": float(sac["net_kwh"]),
                "astronomical_net_kwh": denominator,
                "sac_minus_astronomical_kwh": delta,
                "improvement_percent": 100.0 * delta / denominator if abs(denominator) > 1e-12 else None,
                "sac_gross_kwh": float(sac["gross_kwh"]),
                "sac_movement_kwh": float(sac["movement_kwh"]),
                "astronomical_movement_kwh": float(astro["movement_kwh"]),
                "sac_tilt_travel_deg": float(sac["tilt_travel_deg"]),
                "sac_azimuth_travel_deg": float(sac["azimuth_travel_deg"]),
                "astronomical_tilt_travel_deg": float(astro["tilt_travel_deg"]),
                "astronomical_azimuth_travel_deg": float(astro["azimuth_travel_deg"]),
                "sac_wins": int(delta > 0.0),
            })
    return out


def summarize(paired: list[dict], selected_days: list[str], seed: int, draws: int) -> dict:
    by_day = {}
    for sid in selected_days:
        rows = [r for r in paired if r["scenario_id"] == sid]
        delta = np.asarray([r["sac_minus_astronomical_kwh"] for r in rows], dtype=float)
        pct_values = [r["improvement_percent"] for r in rows if r["improvement_percent"] is not None]
        improvement_mean = float(np.mean(pct_values)) if pct_values else None
        by_day[sid] = {
            "n_weather_draws": len(rows),
            "mean_sac_minus_astronomical_kwh": float(delta.mean()),
            "sd_sac_minus_astronomical_kwh": float(delta.std(ddof=1)) if len(delta) > 1 else 0.0,
            "mean_improvement_percent": improvement_mean,
            "sac_win_fraction": float(np.mean(delta > 0.0)),
            "mean_sac_net_kwh": float(np.mean([r["sac_net_kwh"] for r in rows])),
            "mean_astronomical_net_kwh": float(np.mean([r["astronomical_net_kwh"] for r in rows])),
        }
    all_delta = np.asarray([r["sac_minus_astronomical_kwh"] for r in paired], dtype=float)
    all_pct = [r["improvement_percent"] for r in paired if r["improvement_percent"] is not None]
    return {
        "seed": int(seed),
        "selected_training_days": list(selected_days),
        "weather_draw_ids": list(range(draws)),
        "n_paired_day_draws": len(paired),
        "by_day": by_day,
        "pooled_descriptive": {
            "mean_sac_minus_astronomical_kwh": float(all_delta.mean()),
            "sd_across_paired_day_draws_kwh": float(all_delta.std(ddof=1)) if len(all_delta) > 1 else 0.0,
            "mean_improvement_percent": float(np.mean(all_pct)) if all_pct else None,
            "sac_win_fraction": float(np.mean(all_delta > 0.0)),
        },
        "interpretation": (
            "Descriptive paired comparison on two TRAIN days and the requested weather draws. "
            "Weather draws are not independent historical days; this is not a population "
            "confidence interval and does not establish a global optimum."
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=4,
                        help="Evaluate draw IDs 0..draws-1; default 4")
    parser.add_argument("--seeds", default=None, help="Subset of frozen seeds, e.g. 0 or 0:4")
    parser.add_argument("--tag", default="final_v1", help="New evaluation output tag")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)

    if Path.cwd().resolve() != ROOT.resolve():
        raise RuntimeError(f"Run from repository root: {ROOT}")
    if args.draws < 2:
        raise ValueError("Use at least two common weather draws; draw 0 is included")
    if args.threads < 1:
        raise ValueError("--threads must be positive")

    exp_dir = args.experiment_dir.resolve()
    plan_path = exp_dir / "experiment.json"
    if not plan_path.is_file():
        raise FileNotFoundError(f"Missing experiment plan: {plan_path}")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan.get("status") != "completed":
        raise RuntimeError("Training plan is not marked completed")
    selected_days = list(plan["selected_days"])
    if len(selected_days) != 2 or len(set(selected_days)) != 2:
        raise ValueError("Expected exactly two distinct selected days")
    seeds = parse_seed_list(args.seeds, list(plan["seeds"]))

    import torch
    torch.set_num_threads(args.threads)

    from PV_experiments.single_day import evaluate, assert_pair, critic_grid
    from SAC_workspace.src.environment.environment import SACEnvironment

    for seed in seeds:
        run_dir = exp_dir / f"seed{seed}"
        saved_cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        split = json.loads((run_dir / "scenario_split.json").read_text(encoding="utf-8"))
        cfg, mode, encoder = configure_policy_module(saved_cfg, split)

        if plan["policy_observation_mode"] != mode or plan["policy_encoder"] != encoder:
            raise ValueError("Experiment plan and frozen SAC policy representation differ")
        if split["protocol_sha256"] != plan["scenario_protocol_sha256"]:
            raise ValueError("Experiment plan and per-seed scenario protocol differ")
        agent, meta, split, checkpoint_sha = load_native_policy(
            cfg, run_dir, seed, selected_days, int(plan["total_episodes_per_seed"])
        )

        outdir = exp_dir / "evaluation" / f"seed{seed}" / args.tag
        if outdir.exists():
            raise FileExistsError(f"Evaluation output already exists: {outdir}. Choose another --tag.")
        outdir.mkdir(parents=True, exist_ok=False)

        env = SACEnvironment(cfg.eval_env)
        env.seed(seed)
        daily_rows, trajectory_rows, critic_rows = [], [], []
        methods = ("sac", "astronomical", "fixed", "horizontal")
        try:
            resolved = json.loads((run_dir / "resolved_mdp.json").read_text(encoding="utf-8"))
            if env.resolved_mdp != resolved:
                raise ValueError("Evaluation physical MDP differs from the training checkpoint")
            if bool(getattr(env.unwrapped, "randomize_initial_orientation", False)):
                raise RuntimeError("Evaluation must use the fixed initial panel orientation")
            for sid in selected_days:
                for draw in range(args.draws):
                    paired = []
                    for method in methods:
                        policy = agent if method == "sac" else None
                        summary, trace, states = evaluate(
                            env, policy, sid, draw, method, trace=(draw == 0)
                        )
                        summary = dict(seed=seed, scenario_id=sid, **summary)
                        paired.append(summary)
                        if draw == 0:
                            for row in trace:
                                trajectory_rows.append(dict(seed=seed, scenario_id=sid, draw=draw, **row))
                            if method == "sac":
                                for row in critic_grid(agent, states):
                                    critic_rows.append(dict(seed=seed, scenario_id=sid, **row))
                    assert_pair(paired)
                    daily_rows.extend(paired)
                    print(f"Evaluated seed={seed}, day={sid}, draw={draw}", flush=True)
        finally:
            env.close()

        paired = paired_rows(daily_rows, selected_days, seed)
        write_csv(outdir / "daily_by_draw.csv", daily_rows)
        write_csv(outdir / "paired_differences.csv", paired)
        write_csv(outdir / "trajectories_draw0.csv", trajectory_rows)
        if critic_rows:
            write_csv(outdir / "critic_grid.csv", critic_rows)

        summary = summarize(paired, selected_days, seed, args.draws)
        summary.update({
            "experiment": plan["name"],
            "policy_observation_mode": mode,
            "policy_encoder": encoder,
            "checkpoint_sha256": checkpoint_sha,
            "checkpoint_epoch": int(meta["final_epoch"]),
            "scenario_protocol_sha256": split["protocol_sha256"],
            "methods": list(methods),
            "astronomical_baseline": "Repository astronomical_action with the original physical actuator constraints",
            "energy_objective": "Daily gross DC energy minus configured actuator movement cost",
            "evaluation_environment": "Original Stage A physical simulator; no synthetic/model rollouts",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        write_json(outdir / "summary.json", summary)
        write_json(outdir / "evaluation_manifest.json", {
            "schema": 1,
            "experiment": plan["name"],
            "seed": seed,
            "selected_days": selected_days,
            "draws": args.draws,
            "checkpoint_sha256": checkpoint_sha,
            "files": {
                name: sha_file(outdir / name)
                for name in ("daily_by_draw.csv", "paired_differences.csv", "trajectories_draw0.csv")
            },
        })
        print("\nPAIRED SAC − ASTRONOMICAL (kWh):", flush=True)
        for sid, row in summary["by_day"].items():
            print(f"  {sid}: {row['mean_sac_minus_astronomical_kwh']:+.6f}", flush=True)
        print("Evaluation output:", outdir, flush=True)

    print("Evaluation complete.", flush=True)


if __name__ == "__main__":
    main()
