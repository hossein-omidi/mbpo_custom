"""Run from the repository root with python -m PV_experiments.geo --help."""

import argparse
import platform
import tempfile
from pathlib import Path
from importlib.metadata import version

import pandas as pd
import torch

from mbpo.audit_support import digest, sha_file
from PV_experiments.core import validate_name
from PV_experiments.representation.common import new_output, write_json
from .frozen import ROOT, DATA, actor, read, require, verify
from .site import SiteEnv, catalogue, quantize
from .rollout import collect, ENERGY
from .profiles import checked_profiles, combine, site_calendar
from .report import render, pairs

CENTERS = {
    "phoenix_az": (33.45, -112.07),
    "seattle_wa": (47.61, -122.33),
    "miami_fl": (25.76, -80.19),
    "denver_co": (39.74, -104.99),
}


def inventory(folder):
    return {
        p.relative_to(folder).as_posix(): sha_file(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p != folder / "seal.json"
    }


def seal(folder):
    write_json(folder / "seal.json", inventory(folder))


def check(folder):
    require(read(folder / "seal.json") == inventory(folder), f"Changed outputs: {folder}")


def publish(target, data, sites, days, seeds, title, protocol, profiles):
    with new_output(target) as out:
        write_json(out / "protocol.json", protocol)
        data.to_csv(out / "daily.csv", index=False)
        pd.concat([site_calendar(s, protocol["sites"][s]["start_time"], days)
                   for s in sites]).to_csv(out / "site_calendar.csv", index=False)
        render(data, sites, days, seeds, out, title, profiles)
        seal(out)


def validate(folder, frozen, protocol, tmp):
    cfg, saved, physics, split, records = frozen
    days = split["validation_ids"]
    f = tmp / "nyc.json"
    site = catalogue(DATA, "New York", list(map(int, physics["nsrdb_year_file_sha256"])), days, f)
    env = SiteEnv(saved, physics, site, f, 0.0)
    try:
        agents = {seed: actor(env, saved, r) for seed, r in records.items()}
        if folder.exists():
            check(folder)
            require(read(folder / "protocol.json") == protocol, "Validation protocol changed")
            return agents
        with new_output(folder) as out:
            data, errors = collect(env, agents, days, "New York", out, records)
            errors.to_csv(out / "absolute_error_kwh.csv", index=False)
            require(errors[ENERGY].ge(0).all().all(), "Missing validation reference energy")
            maximum = errors.groupby("method")[ENERGY].max()
            print(maximum)
            require(
                maximum.loc["sac"].max() <= 1e-5 and maximum.drop("sac").max().max() <= 1e-9,
                "Replay outside CPU portability tolerance. Inspect the printed errors.",
            )
            write_json(out / "protocol.json", protocol)
            write_json(out / "site.json", site)
            data.to_csv(out / "daily.csv", index=False)
            site_calendar("New York", site["start_time"], days).to_csv(
                out / "site_calendar.csv", index=False)
            render(
                data,
                ["New York"],
                days,
                cfg["seeds"],
                out,
                "New York validation • continuous control",
                pd.read_csv(out / "profiles.csv", float_precision="round_trip"),
            )
            seal(out)
        return agents
    finally:
        env.close()


def run(args, tmp):
    exp = ROOT / "outputs/paper_experiments" / validate_name(args.name)
    base = exp / "geographic"
    if args.command == "replot":
        require(args.tag and args.new_tag, "Provide the report --tag and a fresh --new-tag")
        src = base / f"report_{validate_name(args.tag)}"
        check(src)
        plan = read(src / "protocol.json")
        require(plan["tag"] == args.tag and plan["name"] == args.name, "Incorrect report")
        data = pd.read_csv(src / "daily.csv", float_precision="round_trip")
        dest = base / f"replot_{validate_name(args.new_tag)}"
        title = f"External sites • {plan['year']} • " + (
            f"{plan['increment_quantum_deg']:g}° increments"
            if plan["increment_quantum_deg"]
            else "continuous control"
        )
        plan["replot_source_sha256"] = sha_file(src / "seal.json")
        plan["replot_code_sha256"] = sha_file(Path(__file__).with_name("report.py"))
        plan["replot_profiles_sha256"] = sha_file(Path(__file__).with_name("profiles.py"))
        profiles = src / "profiles.csv"
        require(profiles.exists() or "PV_experiments/geo/profiles.py" not in plan["code"],
                "Missing required profiles")
        publish(dest, data, list(plan["sites"]), plan["dates"], plan["seeds"], title, plan,
                pd.read_csv(profiles, float_precision="round_trip") if profiles.exists() else None)
        print("Replotted:", dest)
        return
    torch.set_num_threads(1)
    frozen = verify(exp)
    cfg, saved, physics, split, records = frozen
    seeds = cfg["seeds"]
    sources = {
        p.relative_to(ROOT).as_posix(): sha_file(p)
        for p in sorted(Path(__file__).parent.glob("*.py"))
    }
    for name in ["scientific_checks", "single_day", "representation/common", "core"]:
        p = ROOT / "PV_experiments" / (name + ".py")
        sources[p.relative_to(ROOT).as_posix()] = sha_file(p)
    common = dict(
        name=args.name,
        experiment_sha256=sha_file(exp / "experiment.json"),
        code=sources,
        seeds=seeds,
        validation_dates=split["validation_ids"],
        original_split=records[seeds[0]][1]["scenario_protocol_sha256"],
        snapshots={str(k): sha_file(v[0]) for k, v in records.items()},
        metadata={str(k): digest(v[1]) for k, v in records.items()},
        references={
            str(k): sha_file(
                exp / "evaluations/validation" / f"seed{k}" / "manager_provenance.json"
            )
            for k in seeds
        },
        inference="CPU deterministic final actor, no optimization",
        runtime={k: version(k) for k in cfg["training_runtime"]["dependencies"]},
        python=platform.python_version(),
        system=platform.system(),
        training_clock=physics["interval_physics"],
    )
    validation = base / ("nyc_" + digest(common)[:12])
    if args.command == "validate":
        validate(validation, frozen, common, tmp)
        print("Verified New York replay:", validation)
        return
    require(
        args.year is not None and 1998 <= args.year < 2100 and args.tag, "Specify --year and --tag"
    )
    quantize([0.0, 0.0], args.quantum)
    tag = validate_name(args.tag)
    y = args.year
    years = [y] if args.omit_dec31 else [y, y + 1]
    days = list(pd.date_range(f"{y}-01-01", f"{y}-12-31").strftime("%Y-%m-%d"))
    if args.omit_dec31:
        days = days[:-1]
    sites, paths = {}, {}
    for name, center in CENTERS.items():
        paths[name] = tmp / (name + ".json")
        sites[name] = catalogue(DATA / "geographic" / name, name, years, days, paths[name], center)
        print(name, sites[name]["location_id"], sites[name]["start_time"], "UTC")
    require(
        len({s["location_id"] for s in sites.values()} | {"2733340"}) == len(sites) + 1,
        "Repeated site or New York in external evaluation",
    )
    protocol = dict(
        **common,
        sites=sites,
        dates=days,
        year=y,
        increment_quantum_deg=args.quantum,
        rounding="nearest, ties to even" if args.quantum else "continuous",
        control_seconds=300,
        integration_seconds=15,
        tag=tag,
        historical_draw=0,
        excluded_dates=[f"{y}-12-31"] if args.omit_dec31 else [],
        scope="External geography only. No temporal holdout claim. Independent daily resets.",
    )
    plan = base / f"plan_{tag}"
    if args.command == "plan":
        with new_output(plan) as out:
            write_json(out / "protocol.json", protocol)
            seal(out)
        print("Review the frozen plan before evaluating:", plan)
        return
    check(plan)
    require(
        read(plan / "protocol.json") == protocol,
        "Frozen plan differs. Check data, settings or sources.",
    )
    agents = validate(validation, frozen, common, tmp)
    target = base / f"report_{tag}"
    require(not target.exists(), "Report already exists. Use a new tag.")
    frames, parts = [], []
    for name, site in sites.items():
        env = SiteEnv(saved, physics, site, paths[name], args.quantum)
        try:
            # Independent sealed monthly chunks permit restart after interruption.
            for month in range(1, 13):
                subset = [d for d in days if int(d[5:7]) == month]
                folder = base / f"parts_{tag}" / name / f"{month:02d}"
                if not folder.exists():
                    with new_output(folder) as out:
                        frame, _ = collect(env, agents, subset, name, out)
                        pairs(frame, [name], subset, seeds)
                        frame.to_csv(out / "daily.csv", index=False)
                        write_json(
                            out / "identity.json",
                            dict(plan=digest(protocol), site=name, month=month),
                        )
                        seal(out)
                check(folder)
                require(
                    read(folder / "identity.json")
                    == dict(plan=digest(protocol), site=name, month=month),
                    "Incompatible cached evaluation",
                )
                frame = pd.read_csv(folder / "daily.csv", float_precision="round_trip")
                paired = pairs(frame, [name], subset, seeds)
                profile = pd.read_csv(folder / "profiles.csv", float_precision="round_trip")
                checked_profiles(profile, paired, [name], seeds, subset)
                parts.append(profile)
                frames.append(frame)
        finally:
            env.close()
    # Do not publish if an input changed during a long evaluation.
    for name, site in sites.items():
        require(
            catalogue(DATA / "geographic" / name, name, years, days, paths[name], CENTERS[name])
            == site,
            "Weather changed during evaluation",
        )
    title = f"External sites • {y} • " + (
        f"{args.quantum:g}° increments" if args.quantum else "continuous control"
    )
    publish(target, pd.concat(frames, ignore_index=True), list(sites), days, seeds, title, protocol, combine(parts))
    print("Published:", target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["validate", "plan", "run", "replot"])
    parser.add_argument("--name", default="sac_v4_hist_dueling_multiseed_100")
    parser.add_argument("--year", type=int)
    parser.add_argument("--tag")
    parser.add_argument("--new-tag")
    parser.add_argument(
        "--quantum", type=float, default=0.0, help="Common degree increment. Zero means continuous."
    )
    parser.add_argument(
        "--omit-dec31", action="store_true", help="Use if no following annual UTC file is available"
    )
    parser.add_argument("--confirm-external", action="store_true")
    args = parser.parse_args()
    if args.command == "replot" and (args.year or args.quantum or args.omit_dec31):
        parser.error("Replot uses the saved protocol only")
    if args.command != "replot" and args.new_tag:
        parser.error("--new-tag applies only to replot")
    if args.command == "run" and not args.confirm_external:
        parser.error("Review the saved plan then add --confirm-external")
    if args.command == "validate" and (args.quantum or args.year or args.tag or args.omit_dec31):
        parser.error("Validation replays only the original continuous-control validation dates")
    with tempfile.TemporaryDirectory(prefix="pvgeo-") as tmp:
        run(args, Path(tmp))


if __name__ == "__main__":
    main()
