"""Portable, weights-only final-epoch inference from sealed historical SAC runs."""

from pathlib import Path
import hashlib
import json

import pandas as pd
import torch

from mbpo.audit_support import digest, sha_file
from PV_experiments.scientific_checks import verify_completed_run
from SB3_workspace.env import PVEnv, policy_features
from SB3_workspace.policy import NativePolicy

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/pv_weather/nsrdb"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(exp):
    cfg = read(exp / "experiment.json")
    seeds = cfg["seeds"]
    require(
        cfg["name"] == exp.name
        and cfg["algorithms"] == ["sac"]
        and seeds
        and len(set(seeds)) == len(seeds)
        and all(type(s) is int for s in seeds),
        "Expected managed standalone SAC and distinct frozen seeds",
    )
    spec = read(exp / "uncertainty_spec.json")
    require(
        spec == {"enabled": False} and digest(spec) == cfg["uncertainty_sha256"],
        "This protocol requires original historical weather",
    )
    require(
        cfg["policy_observation_mode"] == "thermal6_solar_relative"
        and cfg["policy_encoder"]
        and cfg["policy_observation_features"]
        == list(policy_features(cfg["policy_observation_mode"])),
        "Expected solar-relative Weather-GRU",
    )
    for paths in (cfg["training_runtime"]["sources"], cfg["dependency_manifest_sha256"]):
        for name, expected in paths.items():
            p = (ROOT / name).resolve()
            require(
                p.is_relative_to(ROOT) and sha_file(p) == expected, "Frozen source differs: " + name
            )
    records, shared = {}, None
    for seed in seeds:
        run = exp / "runs" / f"sac_seed{seed}"
        meta = read(run / "run_metadata.json")
        verify_completed_run(run, meta)
        identity = read(run / "training_identity.json")
        physics = read(run / "resolved_mdp.json")
        saved = read(run / "config.json")
        split = read(run / "scenario_split.json")
        epoch = meta["final_epoch"]
        conf = hashlib.sha256(json.dumps(saved, sort_keys=True).encode()).hexdigest()
        require(
            meta["algorithm"] == "sac"
            and meta["seed"] == seed
            and epoch == cfg["epochs"]
            and meta["final_env_steps"] == epoch * 195
            and conf == meta["config_sha256"]
            and digest(saved) == meta["shared_sac_config_sha256"]
            and identity["runtime"] == cfg["training_runtime"]
            and all(
                meta[k] == cfg[k]
                for k in (
                    "policy_encoder",
                    "policy_observation_mode",
                    "policy_observation_shape",
                    "policy_observation_features",
                )
            )
            and physics == identity["physics"]
            and digest(physics) == meta["resolved_mdp_sha256"]
            and not saved["eval_env"]["weather_uncertainty"]["enabled"]
            and not saved["eval_env"]["randomize_initial_orientation"]
            and all(physics[k] == v for k, v in cfg["dataset_identity"].items()),
            f"Run identity mismatch for seed {seed}",
        )
        cert = exp if cfg["device"] == "cuda" else ROOT
        require(
            sha_file(cert / "multirate_convergence.json")
            == meta["convergence_report_sha256"]
            == identity["convergence_report_sha256"],
            "Convergence certificate changed",
        )
        protocol = split.pop("protocol_sha256")
        require(
            digest(split) == protocol == meta["scenario_protocol_sha256"]
            and split["manifest_sha256"] == physics["nsrdb_manifest_sha256"],
            "Partition mismatch",
        )
        ids = sum([split[k + "_ids"] for k in ("train", "validation", "test")], [])
        require(
            len(ids) == len(set(ids))
            and split["validation_ids"] == meta["validation_scenario_ids"]
            and split["test_ids"] == meta["test_scenario_ids"],
            "Partition overlap or drift",
        )
        current = (physics, saved, split)
        require(shared is None or shared == current, "Training contracts differ across seeds")
        shared = current
        snapshot = run / "policy_snapshots" / f"sac_seed{seed}_epoch{epoch:05d}.pt"
        require(
            sha_file(snapshot)
            == meta["training_output_sha256"][snapshot.relative_to(run).as_posix()],
            "Unsealed final actor",
        )
        val = exp / "evaluations/validation" / f"seed{seed}"
        seal = read(val / "manager_provenance.json")
        v = seal["identity"]
        require(
            v["experiment"] == exp.name
            and v["seed"] == seed
            and v["mode"] == "validation"
            and v["checkpoint_sha256"] == meta["final_checkpoint_sha256"]
            and v["protocol_sha256"] == protocol
            and v["draws_per_day"] == 1
            and v["rollout_sha256"] == sha_file(ROOT / "PV_experiments/single_day.py")
            and all(
                sha_file(val / n) == seal["files"][n]
                for n in ("daily_by_draw.csv", "trajectories_draw0.csv", "summary.json")
            ),
            "Validation seal mismatch",
        )
        ref = pd.read_csv(val / "daily_by_draw.csv").set_index(
            ["scenario_id", "method"], verify_integrity=True
        )
        require(
            set(ref.index)
            == {
                (d, m)
                for d in split["validation_ids"]
                for m in ("sac", "astronomical", "fixed", "horizontal")
            }
            and (ref.draw == 0).all(),
            "Incomplete historical validation",
        )
        records[seed] = (snapshot, meta, ref)
    require(
        sha_file(DATA / "newyork_multiyear_manifest.json") == physics["nsrdb_manifest_sha256"],
        "Original New York manifest changed",
    )
    for year, checksum in physics["nsrdb_year_file_sha256"].items():
        require(sha_file(DATA / f"newyork_{year}_5min.csv") == checksum, "Weather changed: " + year)
    return cfg, saved, physics, split, records


def actor(env, saved, record):
    path, meta, _ = record
    state = torch.load(path, weights_only=True, map_location="cpu")
    info, algo = state["metadata"], saved["algo"]
    for k in (
        "seed",
        "algorithm",
        "config_sha256",
        "scenario_protocol_sha256",
        "resolved_mdp_sha256",
        "policy_observation_mode",
        "policy_encoder",
        "policy_observation_shape",
    ):
        require(info[k] == meta[k], "Snapshot mismatch: " + k)
    require(
        info["epoch"] == meta["final_epoch"]
        and info["env_steps"] == meta["final_env_steps"]
        and algo["policy_observation_mode"] == "thermal6_solar_relative"
        and algo["policy_encoder"] == info["policy_encoder"],
        "Incorrect actor epoch or features",
    )
    mode = algo["policy_observation_mode"]
    agent = NativePolicy(
        env=PVEnv(env, observation_mode=mode),
        observation_mode=mode,
        policy_encoder=algo["policy_encoder"],
        hidden_sizes=algo["hidden_sizes"],
        critic_architecture=algo.get("critic_architecture"),
        device="cpu",
        replay_size=2,
        sac_variant=algo.get("sac_variant"),
    )
    agent.actor.load_state_dict(state["actor_state_dict"], strict=True)
    require(
        all(torch.isfinite(t).all() for t in agent.actor.state_dict().values()), "Nonfinite actor"
    )
    agent.actor.eval().requires_grad_(False)
    return agent
