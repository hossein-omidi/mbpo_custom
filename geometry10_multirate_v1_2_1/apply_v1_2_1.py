#!/usr/bin/env python3
"""Safe V1.2.1 wrapper: repairs the one incorrect PV_experiments/core.py anchor.

This wrapper does not edit the original V1.2 installer. It loads it, corrects
the anchor in memory, then delegates --check/--apply/--rollback to that
installer. Source changes remain exactly those defined by the reviewed V1.2
patch.
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

BASE_COMMITS = {
    "a5c5140e297132946c71885c80417ec244e797e4",  # SB3-multirate-v1 base
    "3e6de6f56d23b7290ccb6034955b5b225a646c9d",  # v2: patch files only
}

BAD_OLD = (
    "    if cfg.get('dataset_identity') is not None and cfg['dataset_identity']!=dataset_identity(root):\n"
    "        raise ValueError('Current data differ from frozen experiment')\n"
    "    frozen=base_path(name,root)/'uncertainty_spec.json'"
)
GOOD_OLD = (
    "    if cfg.get('dataset_identity') is not None and cfg['dataset_identity']!=dataset_identity(root):\n"
    "        raise ValueError('Current data differ from frozen experiment')\n"
    "    return cfg"
)
GOOD_NEW = (
    "    if cfg.get('dataset_identity') is not None and cfg['dataset_identity']!=dataset_identity(root):\n"
    "        raise ValueError('Current data differ from frozen experiment')\n"
    "    if cfg.get('clock_contract') != CLOCK.contract():\n"
    "        raise ValueError('Frozen experiment clock contract differs from the active simulator')\n"
    "    return cfg"
)


def _root_from_args(argv: list[str]) -> Path:
    for i, arg in enumerate(argv):
        if arg == "--root" and i + 1 < len(argv):
            return Path(argv[i + 1]).resolve()
        if arg.startswith("--root="):
            return Path(arg.split("=", 1)[1]).resolve()
    return Path.cwd().resolve()


def _verify_base(root: Path) -> None:
    try:
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    except Exception as exc:
        raise SystemExit(f"Cannot verify Git base at {root}: {exc}") from exc

    if head not in BASE_COMMITS:
        raise SystemExit(
            "Refusing to patch an unverified repository revision.\n"
            f"Found HEAD: {head}\n"
            "Expected the inspected SB3-multirate-v1 base or the v2 commit "
            "that adds only the patch files."
        )

    required = (
        "geometry10_multirate_v1_2/apply.py",
        "PV_experiments/core.py",
        "mbpo/env/simulation_clock.py",
        "MBPO_workspace/src/trainer.py",
        "SB3_workspace/workflow.py",
    )
    missing = [p for p in required if not (root / p).is_file()]
    if missing:
        raise SystemExit("Repository root/source files missing: " + ", ".join(missing))


def _load_and_repair_installer(root: Path):
    original_path = root / "geometry10_multirate_v1_2" / "apply.py"
    if not original_path.is_file():
        raise SystemExit(
            f"Original V1.2 installer not found: {original_path}\n"
            "Keep geometry10_multirate_v1_2/ beside this V1.2.1 folder."
        )

    spec = importlib.util.spec_from_file_location("_geometry10_multirate_v12", original_path)
    if spec is None or spec.loader is None:
        raise SystemExit("Could not load the original V1.2 installer.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    original_builder = module.build_operations

    def repaired_builder():
        operations = original_builder()
        entries = operations.get("PV_experiments/core.py", [])
        repaired = 0
        already_repaired = 0

        for i, (old, new, expected) in enumerate(entries):
            if old == BAD_OLD:
                entries[i] = (GOOD_OLD, GOOD_NEW, expected)
                repaired += 1
            elif old == GOOD_OLD and new == GOOD_NEW:
                already_repaired += 1

        if repaired + already_repaired != 1:
            raise RuntimeError(
                "V1.2.1 could not uniquely identify the core.py installer anchor: "
                f"repaired={repaired}, already_repaired={already_repaired}. "
                "No repository files have been changed."
            )
        return operations

    module.build_operations = repaired_builder
    module.PATCH_VERSION = "1.2.1"
    return module


def main() -> None:
    argv = sys.argv[1:]
    root = _root_from_args(argv)

    # Rollback must remain possible after source files have been modified.
    if "--rollback" not in argv:
        _verify_base(root)

    module = _load_and_repair_installer(root)
    module.main()


if __name__ == "__main__":
    main()
