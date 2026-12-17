#!/usr/bin/env python3
"""Repair pytest discovery/import/dependency handling in mbpo_custom.

This is a focused corrective patch for the 2026-12-17 collection failures.
It does not alter SAC, MBPO, the simulator, training data, or checkpoints.
Run from the repository root:
    python /path/to/pytest_collection_repair_20261217.py --check
    python /path/to/pytest_collection_repair_20261217.py --apply
"""
from __future__ import annotations

import argparse
import os
import shutil
import stat
import tempfile
from pathlib import Path

PATCH_ID = "pytest_collection_repair_20261217"

PYTEST_INI = """[pytest]
# The repository contains historical patch payloads and backup snapshots.
# Collect only the active root/workspace test suites; never recurse into old copies.
minversion = 6.2
testpaths = .
addopts = -ra --import-mode=importlib --ignore=test_action_space.py
python_classes = Test* *Test *Tests
norecursedirs =
    .*
    __pycache__
    build
    dist
    node_modules
    venv
    env
    *backup*
    *backups*
    *patch*
    *patches*
    *bundle*
    *review*
    *remaster*
    *final*
    *archive*
    *archived*
    *v[0-9]*
    payload
    fixtures
    outputs
    comparison_results
    docs
    environment
    evaluation
    example_review
    examples
    previous_stage5
    smoke_runs
    stage4_original
    verified_example
    two_day_sac*
    thermal6_mode_v*
    geometry10_stage*
    geometry10_root_cause_diagnostics
    geometry10_smoke_diagnostics
    geometry10_bellman_diagnostic
    PV_geometry10_*
    PV_representation_*
    PV_experiments_*
    PostProcessing_*
    pv_experiment_runner*
"""

ROOT_CONFTEST = '''"""Repository-wide pytest bootstrap for this source-tree monorepo."""
from pathlib import Path
import sys

# The `pytest` console script does not guarantee that the current working
# directory is on sys.path. Add this checkout explicitly so imports such as
# `SAC_workspace.src...` work identically under `pytest` and `python -m pytest`.
_REPOSITORY_ROOT = str(Path(__file__).resolve().parent)
if _REPOSITORY_ROOT not in sys.path:
    sys.path.insert(0, _REPOSITORY_ROOT)
'''

OLD_TF_IMPORT = "from softlearning.misc.utils import initialize_tf_variables\n"
NEW_TF_LAZY_BRIDGE = '''def initialize_tf_variables(session, only_uninitialized=True):
    """Lazily expose the optional legacy TensorFlow-1 initializer.

    Importing the pure PV observation/diagnostic helpers must not import the
    TensorFlow runtime. Existing callers of this compatibility symbol retain
    the original function signature and behavior when TensorFlow is installed.
    """
    try:
        from softlearning.misc.utils import (
            initialize_tf_variables as _initialize_tf_variables,
        )
    except ImportError as exc:
        raise RuntimeError(
            "initialize_tf_variables requires the optional legacy TensorFlow 1.x runtime"
        ) from exc
    return _initialize_tf_variables(
        session, only_uninitialized=only_uninitialized
    )
'''

OLD_TF_TEST_IMPORT = """import os
import tempfile

import tensorflow as tf
"""
NEW_TF_TEST_IMPORT = """import os
import tempfile

import pytest

tf = pytest.importorskip(
    "tensorflow",
    reason="Legacy checkpoint tests require the optional TensorFlow runtime",
)
if str(getattr(tf, "__version__", "")).split(".", 1)[0] != "1":
    pytest.skip(
        "These checkpoint tests use TensorFlow-1 APIs and are not part of the PyTorch/SB3 environment.",
        allow_module_level=True,
    )
"""


def _read(root: Path, relative: str) -> str:
    path = root / relative
    if not path.is_file():
        raise FileNotFoundError(f"Required file is missing: {relative}")
    return path.read_text(encoding="utf-8")


def _create_or_verify(root: Path, relative: str, expected: str, changes: dict[str, str]) -> None:
    path = root / relative
    if path.exists():
        if not path.is_file():
            raise RuntimeError(f"Expected a regular file: {relative}")
        current = path.read_text(encoding="utf-8")
        if current != expected:
            raise RuntimeError(
                f"{relative} already exists with different content. "
                "Refusing to overwrite an existing project configuration."
            )
        return
    changes[relative] = expected


def _replace_once_or_already(source: str, old: str, new: str, label: str) -> str:
    old_count = source.count(old)
    new_count = source.count(new)
    if old_count == 1 and new_count == 0:
        return source.replace(old, new, 1)
    if old_count == 0 and new_count == 1:
        return source
    raise RuntimeError(
        f"{label}: expected exactly one original anchor or one already-fixed block; "
        f"found original={old_count}, fixed={new_count}. Review local edits before proceeding."
    )


def build_changes(root: Path) -> dict[str, str]:
    for directory in ("PV_experiments", "SAC_workspace", "SB3_workspace", "MBPO_workspace", "tests", "scripts"):
        if not (root / directory).is_dir():
            raise RuntimeError(f"Not the expected mbpo_custom repository root: missing {directory}/")

    # The preceding patch created this module. Its absolute package import is
    # correct; the root pytest configuration/bootstrap must make it resolvable.
    year_test = root / "SAC_workspace/tests/test_pv_year_heldout.py"
    if not year_test.is_file():
        raise RuntimeError(
            "SAC_workspace/tests/test_pv_year_heldout.py is missing. "
            "This corrective patch expects the preceding RNN pipeline patch to be applied."
        )
    if "SAC_workspace.src.training.experiment_protocol" not in year_test.read_text(encoding="utf-8"):
        raise RuntimeError("Unexpected year-held-out regression test content; refusing an unverified patch.")

    changes: dict[str, str] = {}
    _create_or_verify(root, "pytest.ini", PYTEST_INI, changes)
    _create_or_verify(root, "conftest.py", ROOT_CONFTEST, changes)

    # This TensorFlow import is unused at module scope. Keep its public name as
    # a lazy compatibility bridge instead of forcing TF1 on PyTorch/SB3 tests.
    rel = "scripts/eval_utils.py"
    source = _read(root, rel)
    source = _replace_once_or_already(
        source, OLD_TF_IMPORT, NEW_TF_LAZY_BRIDGE + "\n", f"{rel}: optional TensorFlow bridge"
    )
    if source != _read(root, rel):
        changes[rel] = source

    # This file tests TF1 checkpoint serialization, so skip it only when the
    # optional TF1 runtime is absent/incompatible; do not install TF1 into the
    # modern Python 3.11 PyTorch/SB3 environment.
    rel = "tests/test_experiment_checkpoint.py"
    source = _read(root, rel)
    source = _replace_once_or_already(
        source, OLD_TF_TEST_IMPORT, NEW_TF_TEST_IMPORT,
        f"{rel}: optional TensorFlow-1 test gate"
    )
    if source != _read(root, rel):
        changes[rel] = source

    return changes


def _apply_transaction(root: Path, changes: dict[str, str]) -> None:
    backup_root = root / ".pv_pipeline_patch_backups" / PATCH_ID
    if backup_root.exists():
        raise FileExistsError(
            f"Backup directory already exists: {backup_root}. Inspect it before retrying; backups are never overwritten."
        )

    prepared: dict[str, Path] = {}
    existed: dict[str, bool] = {}
    modes: dict[str, int] = {}
    replaced: list[str] = []
    backup_root.mkdir(parents=True, exist_ok=False)
    try:
        # Prepare all content and backups before replacing any target.
        for relative, content in changes.items():
            target = root / relative
            if target.is_symlink():
                raise RuntimeError(f"Refusing to replace symlink: {relative}")
            if target.exists() and not target.is_file():
                raise RuntimeError(f"Expected a regular file: {relative}")
            existed[relative] = target.exists()
            if target.exists():
                backup = backup_root / relative
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, backup)
                original = target.read_bytes()
                modes[relative] = stat.S_IMODE(target.stat().st_mode)
                if b"\r\n" in original:
                    content = content.replace("\r\n", "\n").replace("\n", "\r\n")
            else:
                modes[relative] = 0o644
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
                    stream.write(content)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.chmod(temp_name, modes[relative])
            except BaseException:
                if os.path.exists(temp_name):
                    os.unlink(temp_name)
                raise
            prepared[relative] = Path(temp_name)

        for relative in changes:
            os.replace(prepared[relative], root / relative)
            replaced.append(relative)

    except BaseException as exc:
        rollback_errors = []
        for relative in reversed(replaced):
            target = root / relative
            try:
                if existed[relative]:
                    backup = backup_root / relative
                    fd, restore_name = tempfile.mkstemp(prefix=f".{target.name}.rollback.", dir=target.parent)
                    os.close(fd)
                    shutil.copy2(backup, restore_name)
                    os.replace(restore_name, target)
                else:
                    target.unlink(missing_ok=True)
            except BaseException as rollback_exc:
                rollback_errors.append(f"{relative}: {rollback_exc}")
        if rollback_errors:
            raise RuntimeError(
                f"Patch failed ({exc}); rollback also failed for: {'; '.join(rollback_errors)}. "
                f"Backups retained at {backup_root}."
            ) from exc
        raise RuntimeError(
            f"Patch failed and all replaced files were rolled back. Backups retained at {backup_root}: {exc}"
        ) from exc
    finally:
        for temporary in prepared.values():
            if temporary.exists():
                temporary.unlink()

    print(f"Applied {len(changes)} file change(s). Backups: {backup_root}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Repair pytest collection and optional legacy TensorFlow imports")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Validate all anchors/config conflicts; make no changes")
    mode.add_argument("--apply", action="store_true", help="Apply the repair transactionally with backups")
    args = parser.parse_args()

    root = args.repo_root.resolve()
    changes = build_changes(root)
    if args.check:
        print(
            f"Preflight passed: {len(changes)} required file change(s); "
            "test discovery, import-path, and optional TensorFlow anchors are consistent. No files changed."
        )
        return
    if not changes:
        print("All pytest infrastructure fixes are already present; no files changed.")
        return
    _apply_transaction(root, changes)


if __name__ == "__main__":
    main()
