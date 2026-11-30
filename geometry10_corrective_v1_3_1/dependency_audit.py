#!/usr/bin/env python3
"""Read-only dependency and legacy-Gym audit for the Geometry10 workspace."""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import re
import subprocess
import sys
from pathlib import Path

PACKAGES = (
    "simple-worm", "numpy", "matplotlib", "scipy", "pandas", "torch",
    "gym", "gymnasium", "pvlib", "stable-baselines3",
)
SOURCE_DIRS = (
    "MBPO_workspace", "SB3_workspace", "SAC_workspace", "mbpo",
    "PV_experiments", "examples", "PostProcessing_MC_patch",
)
GYM_IMPORT = re.compile(
    r"^\s*(?:import\s+gym(?:\s|,|$)|from\s+gym(?:\.|\s+import))"
)


def dist_info(name: str):
    try:
        d = md.distribution(name)
    except md.PackageNotFoundError:
        return None
    direct_url = d.read_text("direct_url.json")
    try:
        direct_url = json.loads(direct_url) if direct_url else None
    except Exception:
        pass
    return {
        "name": d.metadata.get("Name", name),
        "version": d.version,
        "location": str(d.locate_file("")),
        "requires": d.requires or [],
        "direct_url": direct_url,
    }


def scan_gym_imports(root: Path):
    hits = []
    for dirname in SOURCE_DIRS:
        folder = root / dirname
        if not folder.is_dir():
            continue
        for path in folder.rglob("*.py"):
            if any(part in {".git", "__pycache__", ".pytest_cache", "site-packages"}
                   for part in path.parts):
                continue
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except (UnicodeDecodeError, OSError):
                continue
            for line_no, line in enumerate(lines, 1):
                if GYM_IMPORT.match(line):
                    hits.append(f"{path.relative_to(root)}:{line_no}: {line.strip()}")
    return hits


def reverse_dependencies(package_name: str):
    target = package_name.lower().replace("_", "-")
    users = []
    for d in md.distributions():
        for req in d.requires or []:
            name = re.split(r"[<>=!~;\[]", req, maxsplit=1)[0].strip().lower().replace("_", "-")
            if name == target:
                users.append(f"{d.metadata.get('Name', '?')}=={d.version}: {req}")
    return sorted(set(users))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    root = Path(args.root).resolve()

    print("Python:", sys.version.replace("\n", " "))
    print("\nInstalled distributions:")
    for name in PACKAGES:
        info = dist_info(name)
        if info is None:
            print(f"  {name}: NOT INSTALLED")
            continue
        print(f"  {info['name']}=={info['version']}")
        if name == "simple-worm":
            print("    location:", info["location"])
            print("    editable/source URL:", info["direct_url"])
            print("    Requires-Dist:")
            for req in info["requires"]:
                print("      ", req)

    gym_hits = scan_gym_imports(root)
    gym_users = reverse_dependencies("gym")
    print("\nLegacy Gym import scan:")
    if gym_hits:
        print("  Direct imports found:")
        for hit in gym_hits:
            print("   ", hit)
    else:
        print("  No direct `import gym` / `from gym` found in the scanned project source.")
        print("  The inspected SB3 path uses Gymnasium.")
    print("  Installed distributions declaring Gym:")
    if gym_users:
        for user in gym_users:
            print("   ", user)
    else:
        print("    none")

    print("\nCurrent pip consistency:")
    check = subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        text=True, capture_output=True
    )
    print((check.stdout + check.stderr).strip() or "No broken requirements reported.")
    print("\nRead-only audit only: no packages were installed, upgraded, or removed.")

    print("\nCandidate minimal alignment (do not run until resolver preview is reviewed):")
    print("  NumPy 2.2.6 (keeps SciPy 1.13.1 below its NumPy <2.3 ceiling)")
    print("  Matplotlib 3.10.9 (satisfies matplotlib>=3.10)")
    if gym_hits or gym_users:
        print("  IMPORTANT: resolve the legacy Gym dependency/import before moving to NumPy 2.")
    else:
        print("  Legacy Gym appears unused by scanned project source; removal is optional after checking other tools.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
