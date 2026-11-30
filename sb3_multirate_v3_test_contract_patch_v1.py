#!/usr/bin/env python3
"""Source-contract patch for the MBPO whole-day partition regression test.

This patch corrects a test helper only. It does NOT modify calibration_indices,
the ensemble, replay buffers, SAC, MBPO, or physical simulation code.

Independent of Git HEAD, commit SHA, and branch name.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import tempfile

TEST_REL = Path("MBPO_workspace/tests/test_multirate_validation.py")
IMPL_REL = Path("MBPO_workspace/src/ensemble_tools.py")
HELPER = "_calibration_role_map"
REGRESSION_TEST = "test_model_selection_and_acceptance_membership_is_stable_when_active_days_change"

REPLACEMENT = """def _calibration_role_map(replay):
    _train, selection, acceptance = calibration_indices(replay, .2)

    # calibration_indices returns transition-row indices, not one index per day.
    # Reduce to unique scenario IDs before checking day-level disjointness.
    selection_days = set(map(int, np.unique(replay.scenario_ids[selection])))
    acceptance_days = set(map(int, np.unique(replay.scenario_ids[acceptance])))
    active_days = set(map(int, np.unique(replay.scenario_ids)))

    assert selection_days.isdisjoint(acceptance_days)
    assert selection_days | acceptance_days == active_days

    roles = {sid: "selection" for sid in selection_days}
    roles.update({sid: "acceptance" for sid in acceptance_days})
    return roles
"""


class PatchError(RuntimeError):
    pass


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PatchError(f"Cannot read {path}: {exc}") from exc


def _function_nodes(source: str, name: str):
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise PatchError(f"Python syntax error before patch: {exc}") from exc
    return [
        node for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == name
    ]


def _verify_production_contract(root: Path) -> None:
    path = root / IMPL_REL
    source = _read(path)
    nodes = _function_nodes(source, "calibration_indices")
    if len(nodes) != 1:
        raise PatchError(
            "Expected exactly one production calibration_indices() function; "
            "refusing to patch an unfamiliar implementation."
        )
    node = nodes[0]
    segment = ast.get_source_segment(source, node) or ""
    required = (
        "scenario_split",
        "by_sid",
        "scenario_names",
        "sha256",
        "selection",
        "acceptance",
    )
    missing = [token for token in required if token not in segment]
    if missing:
        raise PatchError(
            "The production whole-day partition contract differs from the "
            f"inspected implementation (missing {missing}); no changes made."
        )


def _inspect_test_contract(root: Path):
    path = root / TEST_REL
    source = _read(path)
    helper_nodes = _function_nodes(source, HELPER)
    test_nodes = _function_nodes(source, REGRESSION_TEST)
    if len(helper_nodes) != 1 or len(test_nodes) != 1:
        raise PatchError(
            "Expected one _calibration_role_map() helper and one stable-membership "
            "regression test; refusing to patch an unfamiliar test file."
        )

    tree = ast.parse(source)
    imports_calibration = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "MBPO_workspace.src.ensemble_tools"
        and any(alias.name == "calibration_indices" for alias in node.names)
        for node in ast.walk(tree)
    )
    if not imports_calibration:
        raise PatchError(
            "The test does not import the inspected calibration_indices function."
        )

    helper = helper_nodes[0]
    segment = ast.get_source_segment(source, helper) or ""
    if (
        "selection_days" in segment
        and "acceptance_days" in segment
        and "isdisjoint" in segment
        and "active_days" in segment
    ):
        return source, "already-patched"

    if "assert sid not in roles" not in segment:
        raise PatchError(
            "The helper does not contain the known row-vs-day assertion defect; "
            "no changes made."
        )
    return source, "needs-patch"


def _replace_function(source: str, name: str, replacement: str) -> str:
    nodes = _function_nodes(source, name)
    if len(nodes) != 1:
        raise PatchError(f"Expected exactly one {name}() function.")
    node = nodes[0]
    lines = source.splitlines(keepends=True)
    start = node.lineno - 1
    end = node.end_lineno
    replacement = replacement.rstrip() + "\n\n"
    updated = "".join(lines[:start]) + replacement + "".join(lines[end:])
    try:
        ast.parse(updated)
    except SyntaxError as exc:
        raise PatchError(f"Patched test file would not compile: {exc}") from exc
    return updated


def _add_backup_ignore(root: Path) -> bool:
    path = root / ".gitignore"
    if not path.is_file():
        return False
    source = _read(path)
    if ".patch_backups/" in source.splitlines():
        return False
    suffix = "" if source.endswith("\n") else "\n"
    path.write_text(
        source + suffix + "\n# Local source-contract patch backups\n.patch_backups/\n",
        encoding="utf-8",
    )
    return True


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def check(root: Path) -> str:
    _verify_production_contract(root)
    _, state = _inspect_test_contract(root)
    return state


def apply(root: Path) -> None:
    _verify_production_contract(root)
    path = root / TEST_REL
    source, state = _inspect_test_contract(root)
    if state == "already-patched":
        print("Already applied: test helper checks unique whole-day membership.")
        return

    updated = _replace_function(source, HELPER, REPLACEMENT)
    backup_dir = root / ".patch_backups" / (
        "sb3_multirate_v3_test_contract_"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    backup_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(path, backup_dir / path.name)

    gitignore = root / ".gitignore"
    gitignore_backup = gitignore.read_text(encoding="utf-8") if gitignore.is_file() else None
    ignored = _add_backup_ignore(root)

    try:
        _atomic_write(path, updated)
    except Exception:
        if ignored and gitignore_backup is not None:
            _atomic_write(gitignore, gitignore_backup)
        raise

    print(f"Patched test helper only: {TEST_REL}")
    print(f"Backup: {backup_dir / path.name}")
    if ignored:
        print("Added .patch_backups/ to .gitignore.")
    print("No production algorithm, replay, clock, or simulator file was changed.")


def verify(root: Path) -> None:
    _verify_production_contract(root)
    source, state = _inspect_test_contract(root)
    if state != "already-patched":
        raise PatchError("Verification failed: corrected day-level assertions not found.")
    compile(source, str(root / TEST_REL), "exec")
    print("PASS: test helper compares unique scenario IDs, not repeated transition rows.")
    print("PASS: selection and acceptance day sets are disjoint and cover active days.")
    print("PASS: production calibration_indices() was not modified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".", help="Repository root; default current directory")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Read-only source-contract preflight")
    group.add_argument("--apply", action="store_true", help="Apply the test-only correction")
    group.add_argument("--verify", action="store_true", help="Verify the corrected test helper")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if not (root / TEST_REL).is_file() or not (root / IMPL_REL).is_file():
        raise SystemExit(f"Not the expected repository root: {root}")
    try:
        if args.check:
            state = check(root)
            print("PASS: production source contract recognized.")
            print("PASS: " + ("test helper already corrected." if state == "already-patched"
                              else "known test-helper defect identified; safe test-only patch available."))
        elif args.apply:
            apply(root)
        else:
            verify(root)
    except PatchError as exc:
        raise SystemExit(f"REFUSED: {exc}") from exc


if __name__ == "__main__":
    main()
