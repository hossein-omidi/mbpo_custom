#!/usr/bin/env python3
"""Install the precision-safe Stage 4 actuator-audit correction."""
from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import textwrap
from datetime import datetime, timezone
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
STATE_NAME = ".geometry10_stage4b_actuator_precision_state.json"
BACKUP_ROOT = "geometry10_stage4b_actuator_precision/backups"
OLD_EPISODE_SHA256 = "76dbdcc57921a96f1559d9ccadb6f84a0961da7570072de6707cfa8accfdf02a"
NEW_EPISODE_SHA256 = "564709e045e7b6c4b8f526c9e7d1a0ea68a68d0bca04076e15a468eb4d42d94d"
HELPER_SHA256 = "dcd147a122d3e007a59d1fd1eb36514893d644ee6adcfa2e84047fc5a5a36a52"


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fragment(name: str) -> str:
    return read(PACKAGE / "payload" / name)


def function_bounds(source: str, name: str) -> tuple[int, int]:
    module = ast.parse(source)
    found = [node for node in module.body
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
             and node.name == name]
    if len(found) != 1:
        raise RuntimeError(f"Expected exactly one top-level function {name!r}, found {len(found)}")
    node = found[0]
    start = min([node.lineno] + [d.lineno for d in node.decorator_list])
    return start, node.end_lineno


def function_text(source: str, name: str) -> str:
    start, end = function_bounds(source, name)
    lines = source.splitlines(keepends=True)
    return textwrap.dedent("".join(lines[start - 1:end])).strip()


def replace_function(source: str, name: str, replacement: str) -> str:
    start, end = function_bounds(source, name)
    lines = source.splitlines(keepends=True)
    new = textwrap.dedent(replacement).strip("\n") + "\n"
    return "".join(lines[:start - 1]) + new + "".join(lines[end:])


def insert_before_function(source: str, name: str, block: str) -> str:
    start, _ = function_bounds(source, name)
    lines = source.splitlines(keepends=True)
    insert = textwrap.dedent(block).strip("\n") + "\n\n"
    return "".join(lines[:start - 1]) + insert + "".join(lines[start - 1:])


def transform_preflight(source: str) -> str:
    helper = fragment("expected_actuator_motion.pyfrag")
    replacement = fragment("one_episode.pyfrag")
    current_episode = function_text(source, "one_episode")
    current_episode_hash = hashlib.sha256(current_episode.encode("utf-8")).hexdigest()

    has_helper = "def expected_actuator_motion(" in source
    if has_helper:
        current_helper = function_text(source, "expected_actuator_motion")
        helper_hash = hashlib.sha256(current_helper.encode("utf-8")).hexdigest()
        if helper_hash != HELPER_SHA256:
            raise RuntimeError(
                "verify_mc_environment.py: expected_actuator_motion exists but differs; "
                "refusing to overwrite local edits"
            )
    else:
        if current_episode_hash != OLD_EPISODE_SHA256:
            raise RuntimeError(
                "verify_mc_environment.py: one_episode is not the reviewed Stage 4 "
                "implementation; refusing to overwrite local edits"
            )
        source = insert_before_function(source, "one_episode", helper)

    current_episode = function_text(source, "one_episode")
    current_episode_hash = hashlib.sha256(current_episode.encode("utf-8")).hexdigest()
    if current_episode_hash == NEW_EPISODE_SHA256:
        return source
    if current_episode_hash != OLD_EPISODE_SHA256:
        raise RuntimeError(
            "verify_mc_environment.py: one_episode differs from both the reviewed "
            "pre-patch and installed Stage 4B contracts"
        )
    return replace_function(source, "one_episode", replacement)


def build_plan(root: Path):
    target = root / "PostProcessing_MC_patch/tools/verify_mc_environment.py"
    if not target.is_file():
        raise RuntimeError(f"Required preflight script is missing: {target.relative_to(root)}")
    source = read(target)
    required = (
        "def one_episode(",
        "def validate_convergence_certificate(",
        "movement_seconds",
        "pose_transition",
    )
    if not all(marker in source for marker in required):
        raise RuntimeError("Preflight source does not match the reviewed Stage 3/4 contract")

    updated = transform_preflight(source)
    ast.parse(updated, filename=str(target))
    plan = {}
    if updated.encode("utf-8") != target.read_bytes():
        plan["PostProcessing_MC_patch/tools/verify_mc_environment.py"] = (
            target.read_bytes(), updated.encode("utf-8")
        )

    test_rel = "MBPO_workspace/tests/test_stage4_actuator_audit.py"
    test_path = root / test_rel
    test_bytes = (PACKAGE / "payload/test_stage4_actuator_audit.py").read_bytes()
    if test_path.exists():
        if test_path.read_bytes() != test_bytes:
            raise RuntimeError(
                f"{test_rel} already exists with different content; refusing to overwrite"
            )
    else:
        plan[test_rel] = (None, test_bytes)
    return plan


def write_atomic(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".stage4b-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def compile_plan(root: Path, plan):
    for rel, (_old, new) in plan.items():
        if rel.endswith(".py"):
            compile(new.decode("utf-8"), str(root / rel), "exec")


def print_plan(plan, show_diff: bool):
    print(f"Stage 4B source preflight: PASS; {len(plan)} files require changes")
    for rel, (old, new) in plan.items():
        print(f"  {'ADD' if old is None else 'UPDATE'}: {rel}")
        if show_diff and old is not None:
            diff = difflib.unified_diff(
                old.decode("utf-8").splitlines(True),
                new.decode("utf-8").splitlines(True),
                fromfile=rel + " (before)",
                tofile=rel + " (after)",
            )
            sys.stdout.writelines(diff)


def restore(root: Path, backup_dir: Path, installed_hashes: dict | None = None):
    state_path = root / STATE_NAME
    if not state_path.is_file():
        raise RuntimeError("No Stage 4B installation state exists")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    for rel, backup_rel in state["backups"].items():
        target = root / rel
        if installed_hashes is not None and target.exists():
            expected = installed_hashes.get(rel)
            if expected and sha(target.read_bytes()) != expected:
                raise RuntimeError(f"Rollback refused: {rel} changed after installation")
        if backup_rel is None:
            target.unlink(missing_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((backup_dir / backup_rel).read_bytes())
    state_path.unlink(missing_ok=True)
    print("Stage 4B rollback completed; exact original bytes restored")


def run_focused_tests(root: Path):
    tests = [
        "MBPO_workspace/tests/test_stage4_actuator_audit.py",
        "MBPO_workspace/tests/test_stage4_convergence_contract.py",
        "MBPO_workspace/tests/test_stage2_acceptance.py",
    ]
    command = [sys.executable, "-m", "pytest", "-q", *tests]
    print("Running focused Stage 4B actuator, certificate and Stage 2 regressions:")
    print(" ".join(command))
    return subprocess.run(command, cwd=root, check=False).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--diff", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--rollback", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if not root.is_dir():
        parser.error(f"Repository root does not exist: {root}")
    if sum((args.check, args.apply, args.rollback)) != 1:
        parser.error("Choose exactly one of --check, --apply, or --rollback")
    if args.verify and not args.apply:
        parser.error("--verify requires --apply")

    if args.rollback:
        state_path = root / STATE_NAME
        if not state_path.is_file():
            raise SystemExit("No Stage 4B installation state found")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        restore(root, root / state["backup_dir"], state.get("installed_hashes"))
        return 0

    plan = build_plan(root)
    compile_plan(root, plan)
    if args.check:
        print_plan(plan, args.diff)
        return 0

    if not plan:
        print("Stage 4B actuator precision correction already installed; zero files require changes")
        if args.verify:
            return run_focused_tests(root)
        return 0

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup_dir = root / BACKUP_ROOT / stamp
    backups = {}
    installed_hashes = {}
    for rel, (old, _new) in plan.items():
        if old is None:
            backups[rel] = None
        else:
            backup_rel = rel + ".before"
            backup_path = backup_dir / backup_rel
            backup_path.parent.mkdir(parents=True, exist_ok=True)
            backup_path.write_bytes(old)
            backups[rel] = backup_rel

    try:
        for rel, (_old, new) in plan.items():
            write_atomic(root / rel, new)
            installed_hashes[rel] = sha(new)

        if build_plan(root):
            raise RuntimeError("Post-install idempotence check failed")

        state = {
            "schema": 1,
            "created_utc": stamp,
            "backup_dir": str(backup_dir.relative_to(root)),
            "backups": backups,
            "installed_hashes": installed_hashes,
        }
        write_atomic(root / STATE_NAME, json.dumps(state, indent=2, sort_keys=True).encode("utf-8"))
        print(f"Stage 4B installed: {len(plan)} files changed")
        print(f"Exact backups: {backup_dir}")

        if args.verify:
            code = run_focused_tests(root)
            if code != 0:
                print("Focused verification failed; restoring exact pre-install bytes.", file=sys.stderr)
                restore(root, backup_dir, installed_hashes)
                return code
        print("Stage 4B installation and idempotence: PASS")
        return 0
    except Exception:
        for rel, backup_rel in backups.items():
            target = root / rel
            if backup_rel is None:
                target.unlink(missing_ok=True)
            elif (backup_dir / backup_rel).is_file():
                target.write_bytes((backup_dir / backup_rel).read_bytes())
        raise


if __name__ == "__main__":
    raise SystemExit(main())
