"""Run from the repository root with Python 3.9+. Standard library only.
Reads selected files as bytes. Never imports the project or loads a model.
"""
import argparse
import csv
import hashlib
import json
import platform
import re
import sys
import zipfile
from datetime import datetime
from importlib import metadata
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def linked(path):
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", help="Managed experiment name")
    parser.add_argument("--weather", type=Path, help="Additional folder of extracted NSRDB SAM CSVs")
    parser.add_argument("--list", action="store_true", help="Preview collected paths without writing")
    args = parser.parse_args()
    root = Path.cwd().resolve()
    if not (root / "PV_experiments/suite.py").is_file():
        parser.error("Run from the project root containing PV_experiments/suite.py")
    choices = sorted((root / "outputs/paper_experiments").glob("*/experiment.json"))
    choices = [p for p in choices if not linked(p) and not linked(p.parent)
               and p.resolve().is_relative_to(root) and read(p).get("algorithms") == ["sac"]]
    if args.name:
        choices = [p for p in choices if p.parent.name == args.name]
    if not choices:
        parser.error("No matching standalone SAC experiment in outputs/paper_experiments. Check --name and experiment.json.")
    if len(choices) > 1:
        for i, p in enumerate(choices, 1):
            print(i, p.parent.name, read(p).get("policy_observation_mode"), read(p).get("seeds"))
        choice = input("Select the experiment number: ").strip()
        if not choice.isdigit() or not 1 <= int(choice) <= len(choices):
            parser.error("Invalid selection")
        choices = [choices[int(choice) - 1]]
    exp = choices[0].parent
    cfg = read(choices[0])
    seeds = cfg.get("seeds")
    if not isinstance(seeds, list) or not seeds or any(type(s) != int for s in seeds):
        parser.error("Invalid or missing seed list")
    files, expected, warnings = {}, {}, []

    def add(p, required=True, sha=None, base=root, prefix=""):
        name = prefix + p.relative_to(base).as_posix()
        if not p.is_file() or linked(p) or not p.resolve().is_relative_to(base):
            if required:
                warnings.append("Missing or linked: " + name)
            return
        if name in files and files[name] != p:
            raise ValueError("Duplicate archive name " + name)
        files[name] = p
        if sha:
            expected[name] = sha

    for folder in ("PV_experiments", "SB3_workspace", "SAC_workspace/src",
                   "MBPO_workspace/src", "MBPO_workspace/workflows", "mbpo/env",
                   "examples/config/pv_tracking", "thermal6_mode_v2"):
        for p in (root / folder).rglob("*.py"):
            add(p)
    for name in ("mbpo/geometry10.py", "mbpo/audit_support.py", "mbpo/audit_release.py",
                 "PostProcessing_MC_patch/tools/verify_mc_environment.py",
                 "scripts/prepare_nsrdb_newyork_catalog.py", "pv-experiment-packages.txt",
                 "pv-experiment-environment.yml", "mbpo/__init__.py",
                 "MBPO_workspace/__init__.py", "SAC_workspace/__init__.py"):
        add(root / name, False)
    for name, sha in cfg.get("training_runtime", {}).get("sources", {}).items():
        key = name.replace(chr(92), "/")
        if key in files:
            expected[key] = sha
        else:
            warnings.append("Training source outside collection or missing: " + key)
    add(exp / "experiment.json")
    spec = exp / "uncertainty_spec.json"
    add(spec)
    if spec.relative_to(root).as_posix() in files and cfg.get("uncertainty_sha256"):
        canonical = json.dumps(read(spec), ensure_ascii=False, sort_keys=True,
                               separators=(",", ":"), allow_nan=False)
        if hashlib.sha256(canonical.encode()).hexdigest() != cfg["uncertainty_sha256"]:
            warnings.append("Frozen uncertainty specification differs")
    for key in ("environment/pv-experiment.yml", "SAC_workspace/requirements-sac.txt",
                "MBPO_workspace/requirements-mbpo.txt"):
        add(root / key, sha=cfg.get("dependency_manifest_sha256", {}).get(key))
    for key in ("SB3_workspace/policy.py", "PV_experiments/core.py", "PV_experiments/train.py",
                "SAC_workspace/src/training/experiment_protocol.py"):
        add(root / ".pv_pipeline_patch_backups/pv_rnn_pipeline_fix_20261217" / key, False)
    add((exp if cfg.get("device") == "cuda" else root) / "multirate_convergence.json")
    for seed in seeds:
        run = exp / "runs" / f"sac_seed{seed}"
        mp = run / "run_metadata.json"
        add(mp)
        meta = read(mp) if mp.relative_to(root).as_posix() in files else {}
        if meta.get("training_status") != "completed" or not meta.get("final_checkpoint_sha256"):
            warnings.append(f"Seed {seed} is incomplete or unsealed")
        add(run / "latest.pt", sha=meta.get("final_checkpoint_sha256"))
        for name in ("config.json", "resolved_mdp.json", "scenario_split.json",
                     "episodes.csv", "training_identity.json", "periodic_evaluation/protocol.json",
                     "periodic_evaluation/evaluations.csv", "periodic_evaluation/evaluation_days.csv",
                     "periodic_evaluation/evaluation_references.csv"):
            add(run / name)
        seals = meta.get("training_output_sha256") or {}
        if not seals:
            warnings.append(f"Seed {seed} lacks training output hashes")
        for name, sha in seals.items():
            key = name.replace(chr(92), "/")
            if re.fullmatch(r"policy_snapshots/sac_seed-?\d+_epoch\d+\.pt|periodic_evaluation/complete_\d+\.json", key):
                add(run / key, sha=sha)
            elif (run / key).is_relative_to(root) and (run / key).relative_to(root).as_posix() in files:
                expected[(run / key).relative_to(root).as_posix()] = sha
            else:
                warnings.append(f"Seed {seed} sealed file missing or outside collection: {key}")
        for stage in ("smoke", "validation", "test"):
            folder = exp / "evaluations" / stage / f"seed{seed}"
            for name in ("summary.json", "daily_by_draw.csv", "manager_provenance.json",
                         "trajectories_draw0.csv"):
                add(folder / name, False)

    data = root / "data/pv_weather/nsrdb"
    add(data / "newyork_multiyear_manifest.json")
    if not list(data.glob("newyork_*_5min.csv")):
        warnings.append("No prepared New York annual files found")
    for p in data.glob("newyork_*_5min.csv"):
        add(p)
    for p in (data / "geographic").rglob("*.json"):
        if p.name in ("locations.json", "manifest.json"):
            add(p)
    extra = args.weather.resolve() if args.weather else None
    if extra and (not extra.is_dir() or extra == root):
        parser.error("--weather must point to a dedicated NSRDB folder")
    external = 0
    for folder in [data] + ([extra] if extra else []):
        for p in folder.rglob("*.csv"):
            if linked(p) or not p.resolve().is_relative_to(folder) or p.resolve().is_relative_to(data) and folder != data:
                continue
            if p.parent == data and p.match("newyork_*_5min.csv"):
                continue
            with p.open("rb") as f:
                header = f.readline(8192).decode("utf-8-sig", "replace")
            if {"Latitude", "Longitude", "Time Zone", "Location ID"} <= set(next(csv.reader([header]), [])):
                if folder == data:
                    add(p)
                else:
                    add(p, base=folder, prefix="additional_weather/")
                external += 1
    print("Selected:", exp.name, "Seeds:", seeds, "Mode:", cfg.get("policy_observation_mode"))
    print(len(files), "files,", round(sum(p.stat().st_size for p in files.values()) / 2**20, 1),
          "MiB before compression.", external, "additional weather CSVs.")
    if not external:
        print("No additional SAM CSVs detected. External weather can be uploaded separately.")
    if args.list:
        print(*sorted(files), *warnings, sep="\n")
        return

    versions = {}
    for pkg in ("stable-baselines3", "torch", "gym", "gymnasium", "pvlib", "numpy",
                "pandas", "scipy", "matplotlib"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    report = dict(experiment=exp.name, seeds=seeds, python=platform.python_version(),
                  system=platform.system(), versions=versions, warnings=warnings, files={})
    out = root / datetime.now().strftime("pv_review_%Y%m%d_%H%M%S_%f.zip")
    with zipfile.ZipFile(out, "x", zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        for name, p in sorted(files.items()):
            before = p.stat()
            digest = hashlib.sha256()
            with p.open("rb") as src, z.open(name, "w", force_zip64=True) as dst:
                for block in iter(lambda: src.read(1024 * 1024), b""):
                    digest.update(block)
                    dst.write(block)
            after = p.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                warnings.append("Changed during collection: " + name)
            if name in expected and digest.hexdigest() != expected[name]:
                warnings.append("Hash differs from frozen record: " + name)
            report["files"][name] = dict(bytes=before.st_size, sha256=digest.hexdigest())
        z.writestr("COLLECTION.json", json.dumps(report, indent=2))
    with zipfile.ZipFile(out) as z:
        bad = z.testzip()
        if bad:
            raise SystemExit("Corrupt ZIP member: " + bad)
    for message in warnings[:10]:
        print("WARNING:", message)
    print("ZIP integrity passed.", len(warnings), "collection warnings. See COLLECTION.json.")
    print("Output:", out, f"({out.stat().st_size/2**20:.1f} MiB)")
    print("Review before sharing. Includes source, model weights and original metadata with possible local paths.")


if __name__ == "__main__":
    main()
