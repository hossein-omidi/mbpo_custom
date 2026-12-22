"""Validation audit. Run from the repository used for training. Only use --probe with your own trusted local checkpoint."""

import argparse, json, hashlib, sys, zipfile, traceback
from pathlib import Path
import numpy as np
import pandas as pd


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:
        return (
            hashlib.file_digest(f, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else hashlib.sha256(f.read()).hexdigest()
        )


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def probe(root, r, v, t, meta, rows):
    sys.path.insert(0, str(Path.cwd()))
    import torch
    import importlib
    from SAC_workspace.src.environment.environment import SACEnvironment
    from MBPO_workspace.src.config import load_config
    from SB3_workspace.features import evaluation_environment
    from SB3_workspace.env import observation_for_policy
    from mbpo.env.baseline_contract import astronomical_action
    from mbpo.audit_support import dataset_identity

    torch.set_num_threads(1)
    cfg = load_config(weather_uncertainty=read(root / "uncertainty_spec.json"))
    check(
        dataset_identity() == read(root / "experiment.json")["dataset_identity"],
        "NSRDB identity differs",
    )
    architecture = read(r / "config.json")["algo"].get("critic_architecture")
    check(architecture == read(root / "experiment.json").get("critic_architecture"),
          "Critic architecture mismatch")
    if architecture is not None:
        cfg.sac.algo["critic_architecture"] = architecture
    variant = read(r / "config.json")["algo"].get("sac_variant")
    check(variant == read(root / "experiment.json").get("sac_variant"), "Variant mismatch")
    if variant:
        cfg.sac.algo["sac_variant"] = variant
    mc = importlib.import_module("MBPO_workspace.workflows.09_monte_carlo_evaluate")
    policy = mc.load_policy(
        cfg, "sac", r / "latest.pt", read(root / "experiment.json")["device"],
        expected_protocol_sha256=meta["scenario_protocol_sha256"],
        expected_seed=meta["seed"], expected_epoch=meta["final_epoch"],
        expected_sha=meta["final_checkpoint_sha256"],
    )
    model = policy.model
    model.policy.set_training_mode(False)
    env = evaluation_environment(policy, SACEnvironment(cfg.sac.eval_env))
    daily = (
        pd.read_csv(v / "daily_by_draw.csv")
        .query("draw==0 and method=='sac'")
        .set_index("scenario_id")
    )
    valid = set(read(r / "scenario_split.json")["validation_ids"])
    try:
        for sid, step in [
            ("2019-04-27", 29),
            ("2019-04-27", 34),
            ("2019-05-15", 24),
            ("2021-03-02", 90),
            ("2020-12-16", 90),
        ]:
            check(sid in valid, "Validation only")
            trace = t[(t.scenario_id == sid) & (t.method == "sac")].sort_values("step")
            acts = trace[["action_tilt", "action_azimuth"]].to_numpy()
            k = step - 1
            for name in [
                "actor",
                "hold",
                "tilt_up",
                "tilt_down",
                "sun_tilt",
                "sun_both",
                "stop_alias",
            ]:
                obs = env.reset(scenario_id=sid, realization_id=0)
                u = env.unwrapped
                check(
                    u._weather_profile_sha256 == daily.loc[sid, "weather_sha256"],
                    "Weather mismatch",
                )
                for a in acts[:k]:
                    obs = env.step(a)[0]
                x = observation_for_policy(policy, env, obs)
                a = model.predict(x, deterministic=True)[0]
                np.testing.assert_allclose(a, acts[k], rtol=0, atol=2e-5)
                sun = astronomical_action(u)
                act = dict(
                    actor=a,
                    hold=[0, 0],
                    tilt_up=[1, a[1]],
                    tilt_down=[-1, a[1]],
                    sun_tilt=[sun[0], a[1]],
                    sun_both=sun,
                    stop_alias=[0, a[1]],
                )[name]
                if name == "stop_alias" and (u.tilt != 0 or a[0] >= 0):
                    continue
                act = np.asarray(act, dtype=np.float32)
                with torch.no_grad():
                    q1, q2 = model.critic(
                        torch.as_tensor(x[None], dtype=torch.float32, device=model.device),
                        torch.as_tensor(act[None], device=model.device),
                    )
                result = dict(
                    date=sid,
                    step=step,
                    command=name,
                    tilt=u.tilt,
                    azimuth=u.azimuth,
                    dni=u._current_weather()["dni"],
                    a_tilt=act[0],
                    a_az=act[1],
                    Q1_scaled=q1.item(),
                    Q2_scaled=q2.item(),
                )
                obs, reward, done, _ = env.step(act)
                result.update(
                    next_tilt=u.tilt, next_azimuth=u.azimuth, first_Wh=1000 * reward
                )
                total = reward
                while not done:
                    x = observation_for_policy(policy, env, obs)
                    obs, reward, done, _ = env.step(
                        model.predict(x, deterministic=True)[0]
                    )
                    total += reward
                if name == "actor":
                    np.testing.assert_allclose(
                        total, trace.net_kwh.iloc[k:].sum(), rtol=0, atol=2e-5
                    )
                rows.append(dict(result, remaining_Wh=1000 * total))
            print("Probed", sid, step, flush=True)
    finally:
        env.close()


def cycle_statistics(e, meta, split):
    from SAC_workspace.src.training.experiment_protocol import DayBlockSchedule

    end = meta["final_epoch"]
    interval = split["evaluation_interval_episodes"]
    check(
        interval > 0 and interval == meta["evaluation_interval_episodes"],
        "Cadence mismatch",
    )
    expected = sorted(set(range(interval, end + 1, interval)) | {end})
    check(
        sorted(e.epoch.tolist()) == expected
        and (e.seed == meta["seed"]).all()
        and (e.algorithm == "sac").all()
        and (e.env_steps == e.epoch * meta["horizon"]).all()
        and np.isfinite(e.mean_net_energy_kwh).all(),
        "Unexpected evaluation grid",
    )
    schedule = DayBlockSchedule(split, meta["seed"])
    length = len(schedule.anchor_ids) * (schedule.focus + schedule.rehearsal)
    cycles = ((e.epoch - 1) // length + 1).rename("cycle")
    return e.groupby(cycles).mean_net_energy_kwh.agg(["size", "mean", "std", "max"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Load only your own trusted latest.pt and run deterministic alternative actions",
    )
    parser.add_argument("--out", type=Path, default=Path("pv20160_evidence.zip"))
    args = parser.parse_args()
    root = args.root.resolve()
    r = root / "runs" / f"sac_seed{args.seed}"
    v = root / "evaluations/validation" / f"seed{args.seed}"
    check(not args.out.exists(), "Use a new --out filename")
    check(root not in args.out.resolve().parents, "Write outside the experiment")
    meta = read(r / "run_metadata.json")
    check(
        meta["final_epoch"] > 0
        and meta["training_status"] == "completed"
        and meta["algorithm"] == "sac"
        and meta["seed"] == args.seed,
        "Expected a completed SAC run for this seed",
    )
    check(
        meta["final_checkpoint_sha256"]
        == read(v / "summary.json")["checkpoint_sha256"],
        "Evaluation mismatch",
    )
    summary = read(v / "summary.json")
    split = read(r / "scenario_split.json")
    check(
        summary["seed"] == args.seed
        and summary["stage"] == "validation"
        and summary["protocol_sha256"]
        == split["protocol_sha256"]
        == meta["scenario_protocol_sha256"],
        "Validation identity mismatch",
    )
    files = read(v / "manager_provenance.json")["files"]
    check(
        {"summary.json", "trajectories_draw0.csv", "daily_by_draw.csv"} <= set(files),
        "Missing evaluation fingerprint",
    )
    for f, h in files.items():
        check(Path(f).name == f and sha(v / f) == h, "Evaluation export mismatch")
    t = pd.read_csv(v / "trajectories_draw0.csv")
    check(
        set(t.draw) == {0} and set(t.scenario_id) == set(split["validation_ids"]),
        "Unexpected dates",
    )
    g = t.pivot(index=["scenario_id", "step"], columns="method", values="net_kwh")
    z = t[t.method == "sac"].set_index(["scenario_id", "step"]).sort_index().copy()
    z["loss_Wh"] = 1000 * (g.astronomical - g.sac)
    z["rolling_hour_Wh"] = z.groupby(level=0).loss_Wh.transform(
        lambda x: x.rolling(12).sum()
    )
    peak = z.loc[z.groupby(level=0).rolling_hour_Wh.idxmax().tolist()]
    e = pd.read_csv(r / "periodic_evaluation/evaluations.csv")
    cycles = cycle_statistics(e, meta, split)
    last = e.loc[e.epoch == meta["final_epoch"], "mean_net_energy_kwh"].item()
    observed = z.groupby(level=0).net_kwh.sum().mean()
    check(
        np.isclose(last, observed, rtol=1e-8, atol=1e-10),
        "Final draw-zero energy mismatch",
    )
    print(cycles)
    rows = []
    error = None
    if args.probe:
        try:
            probe(root, r, v, t, meta, rows)
        except Exception:
            error = traceback.format_exc().replace(str(Path.home()), "~")
            print(error, file=sys.stderr)
    with zipfile.ZipFile(args.out, "x", compression=zipfile.ZIP_DEFLATED) as out:
        out.writestr("cycles_kWh.csv", cycles.to_csv())
        out.writestr("worst_hour_end.csv", peak.to_csv())
        out.writestr("draw0_sac.csv", z.to_csv())
        out.writestr(
            "status.json",
            json.dumps(
                dict(
                    checkpoint=meta["final_checkpoint_sha256"],
                    seed=args.seed,
                    final_epoch=meta["final_epoch"],
                    probe=args.probe,
                    complete=error is None,
                    rows=len(rows),
                )
            ),
        )
        if rows:
            out.writestr("counterfactuals.csv", pd.DataFrame(rows).to_csv(index=False))
        if error:
            out.writestr("error.txt", error)
    print("Created", args.out.resolve())
    if error:
        sys.exit(1)


if __name__ == "__main__":
    main()
