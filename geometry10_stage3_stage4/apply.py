#!/usr/bin/env python3
"""Commit-independent, source-contract-based Stage 3/4 installer."""
from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
import textwrap

PACKAGE = Path(__file__).resolve().parent
STATE_NAME = ".geometry10_stage3_stage4_state.json"
BACKUP_ROOT = ".geometry10_stage3_stage4_backups"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def fragment(relative: str) -> str:
    return read(PACKAGE / "payload" / relative).rstrip() + "\n"


def replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count == 0:
        if new in source:
            return source
        raise RuntimeError(f"{label}: expected source anchor not found")
    if count != 1:
        raise RuntimeError(f"{label}: expected one source anchor, found {count}")
    return source.replace(old, new, 1)


def function_bounds(source: str, name: str):
    tree = ast.parse(source)
    found = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name]
    if len(found) != 1:
        raise RuntimeError(f"Expected exactly one top-level function {name!r}, found {len(found)}")
    node = found[0]
    start = min([node.lineno] + [d.lineno for d in node.decorator_list])
    return start, node.end_lineno


def replace_function(source: str, name: str, replacement: str) -> str:
    start, end = function_bounds(source, name)
    lines = source.splitlines(keepends=True)
    new = textwrap.dedent(replacement).strip("\n") + "\n"
    return "".join(lines[:start - 1]) + new + "".join(lines[end:])



def insert_after_function(source: str, name: str, block: str) -> str:
    if "def physical_preflight_identity(" in source and name == "dataset_identity":
        return source
    start, end = function_bounds(source, name)
    lines = source.splitlines(keepends=True)
    insert = "\n\n" + textwrap.dedent(block).strip("\n") + "\n"
    return "".join(lines[:end]) + insert + "".join(lines[end:])


def insert_before_function(source: str, name: str, block: str) -> str:
    if "def validate_convergence_certificate(" in source:
        return source
    start, _ = function_bounds(source, name)
    lines = source.splitlines(keepends=True)
    insert = textwrap.dedent(block).strip("\n") + "\n\n"
    return "".join(lines[:start - 1]) + insert + "".join(lines[start - 1:])


def transform_clock(source: str) -> str:
    if "integration_dt_s: int = 30" in source:
        source = replace_once(
            source, "integration_dt_s: int = 30",
            "integration_dt_s: int = 15", "SimulationClock selected default"
        )
    elif "integration_dt_s: int = 15" not in source:
        raise RuntimeError("simulation_clock.py: unrecognized integration_dt_s default")
    if "CLOCK = SimulationClock(integration_dt_s=15)" in source:
        source = replace_once(
            source, "CLOCK = SimulationClock(integration_dt_s=15)",
            "CLOCK = SimulationClock()", "canonical CLOCK singleton"
        )
    elif "CLOCK = SimulationClock()" not in source:
        raise RuntimeError("simulation_clock.py: unrecognized canonical CLOCK declaration")
    return source


def transform_audit_support(source: str) -> str:
    block = fragment("mbpo/audit_support_constants.pyfrag")
    if "MULTIRATE_CONVERGENCE_SCHEMA = 3" in source:
        required = (
            "MULTIRATE_CONVERGENCE_TOLERANCES",
            "MULTIRATE_CANDIDATE_RESOLUTIONS_S",
            "MULTIRATE_REFERENCE_SECONDS",
            "MULTIRATE_MIN_DRAWS",
            "MULTIRATE_WEATHER_SAMPLING_SEMANTICS",
        )
        if not all(x in source for x in required):
            raise RuntimeError("audit_support.py: partially installed Stage 4 protocol constants")
    else:
        anchor = "ROOT = Path(__file__).resolve().parents[1]\n"
        source = replace_once(source, anchor, anchor + "\n" + block + "\n", "audit-support protocol constants")
    source = insert_after_function(
        source, "dataset_identity",
        fragment("mbpo/physical_preflight_identity.pyfrag"),
    )
    return source


def transform_convergence_script(source: str) -> str:
    old_import = "from mbpo.audit_support import runtime_identity, dataset_identity, sha_file"
    new_import = """from mbpo.audit_support import (
    runtime_identity, dataset_identity, sha_file, digest, atomic_json,
    MULTIRATE_CONVERGENCE_SCHEMA, MULTIRATE_CONVERGENCE_TOLERANCES,
    MULTIRATE_CANDIDATE_RESOLUTIONS_S, MULTIRATE_REFERENCE_SECONDS,
    MULTIRATE_MIN_SCENARIOS, MULTIRATE_MIN_DAYS_PER_SEASON,
    MULTIRATE_MIN_SOURCE_YEARS, MULTIRATE_MIN_DRAWS,
    MULTIRATE_WEATHER_SAMPLING_SEMANTICS,
)"""
    if new_import not in source:
        source = replace_once(source, old_import, new_import, "convergence protocol imports")
    source = replace_function(source, "main", fragment("geometry10_multirate_v1/convergence_main.pyfrag"))
    return source


def transform_preflight(source: str) -> str:
    source = insert_before_function(
        source, "one_episode",
        fragment("PostProcessing_MC_patch/tools/convergence_certificate.pyfrag")
    )
    source = replace_function(
        source, "one_episode",
        fragment("PostProcessing_MC_patch/tools/one_episode.pyfrag")
    )
    source = replace_function(
        source, "main",
        fragment("PostProcessing_MC_patch/tools/main.pyfrag")
    )
    return source



def transform_managed_train(source: str) -> str:
    old_import = "from mbpo.audit_support import runtime_identity, dataset_identity, exclusive_lock, sha_file"
    new_import = "from mbpo.audit_support import exclusive_lock, physical_preflight_identity"
    if new_import not in source:
        source = replace_once(source, old_import, new_import, "managed preflight identity import")
    old_identity = "identity={'runtime':runtime_identity(root,'physical'),'dataset':dataset_identity(root),'uncertainty':cfg['uncertainty_sha256'],'clock_contract':CLOCK.contract(),'multirate_convergence_report_sha256':sha_file(root/'multirate_convergence.json')}"
    new_identity = "identity=physical_preflight_identity(root,cfg['uncertainty_sha256'],root/'multirate_convergence.json')"
    if new_identity not in source:
        source = replace_once(source, old_identity, new_identity, "managed preflight identity construction")
    return source

def transform_legacy_audit(source: str) -> str:
    marker = "Legacy 117-step scientific audit is incompatible with current Geometry10"
    if marker in source:
        return source
    anchor = "from __future__ import annotations\n"
    guard = (
        "\nif __name__ == '__main__':\n"
        "    raise SystemExit(\n"
        "        'Legacy 117-step scientific audit is incompatible with current Geometry10 multirate reports; '\n"
        "        'use the managed PV_experiments workflow and its current scientific checks.'\n"
        "    )\n"
    )
    return replace_once(source, anchor, anchor + guard, "legacy scientific audit retirement")


def replace_legacy_test(source: str, target: str, required_markers: tuple[str, ...], new_marker: str, label: str) -> str:
    if new_marker in source:
        if source != target:
            raise RuntimeError(f"{label}: replacement marker exists but file differs; refusing to overwrite local edits")
        return source
    if not all(marker in source for marker in required_markers):
        raise RuntimeError(f"{label}: legacy source contract does not match the reviewed test")
    return target



def replace_markdown_section(source: str, start_heading: str, end_heading: str,
                             replacement: str, label: str) -> str:
    start = source.find(start_heading)
    end = source.find(end_heading, start + len(start_heading)) if start >= 0 else -1
    if start < 0 or end < 0:
        if replacement.strip() in source:
            return source
        raise RuntimeError(f"{label}: expected Markdown section boundaries not found")
    return source[:start] + replacement.rstrip() + "\n\n" + source[end:]


def transform_multirate_readme(source: str) -> str:
    if "Stage 4 certificate is schema 3" not in source:
        source = replace_once(
            source,
            "30 s candidate midpoint integration",
            "15 s production midpoint integration",
            "active integration-resolution documentation",
        )
        title_end = source.find("\n")
        banner = (
            "\n> **Current-branch correction:** the active production clock is 15 s. "
            "The old commit-specific `simple-worm` installation steps and historical 30 s/default, four-day and one-draw convergence instructions "
            "are superseded by `geometry10_stage3_stage4/README.md`. Do not reuse the "
            "old convergence JSON as a Stage 4 certificate.\n"
        )
        if "Current-branch correction" not in source:
            source = source[:title_end + 1] + banner + source[title_end + 1:]
        source = replace_markdown_section(
            source,
            "## Numerical convergence gate — before training",
            "## Managed integration pilot",
            fragment("geometry10_multirate_v1/convergence_readme_section.mdfrag"),
            "current Stage 4 convergence documentation",
        )
    if "Stage 2 requires at least eight active selection days" not in source:
        source = replace_markdown_section(
            source,
            "## Managed integration pilot",
            "## Verification status / limitations",
            fragment("geometry10_multirate_v1/pilot_readme_section.mdfrag"),
            "Stage 2-aware managed pilot documentation",
        )
    source = source.replace(
        "## Installation: CPU, from the audited source",
        "## Historical V1 installation notes (not the current Stage 3/4 installation)",
        1,
    )
    source = source.replace(
        "## Verification status / limitations",
        "## Historical V1 verification status (not a Stage 4 certificate)",
        1,
    )
    return source


def source_contracts(root: Path):
    required = {
        "mbpo/geometry10.py": ("STATE_DIM", "ACTION_DIM", "def pose_transition"),
        "SB3_workspace/policy.py": ("stable_baselines3", "class NativePolicy"),
        "SB3_workspace/replay.py": ("class MixedReplay",),
        "MBPO_workspace/src/ensemble_tools.py": ("def model_acceptance_passes", "def calibration_ready"),
        "MBPO_workspace/src/trainer.py": ("def validate_model_fit_frequency", "run_native_episode"),
        "geometry10_multirate_v1/verify_convergence.py": ("def actions_and_poses", "def selected_days", "def main"),
        "PostProcessing_MC_patch/tools/verify_mc_environment.py": ("def one_episode", "def main"),
        "MBPO_workspace/workflows/03_evaluate.py": ("unsupported for Geometry10",),
    }
    for rel, markers in required.items():
        path = root / rel
        if not path.is_file():
            raise RuntimeError(f"Required active source file is missing: {rel}")
        content = read(path)
        missing = [m for m in markers if m not in content]
        if missing:
            raise RuntimeError(f"Source contract mismatch in {rel}: missing {missing}")
    managed_train = read(root / "PV_experiments/train.py")
    if not ("multirate_convergence_report_sha256" in managed_train
            or "physical_preflight_identity" in managed_train):
        raise RuntimeError("PV_experiments/train.py lacks the current managed physical-preflight identity contract")
    readme_path = root / "geometry10_multirate_v1/README.md"
    if not readme_path.is_file():
        raise RuntimeError("Required active documentation is missing: geometry10_multirate_v1/README.md")
    readme = read(readme_path)
    if not (("## Numerical convergence gate — before training" in readme)
            or ("## Numerical convergence gate — current Stage 4 contract" in readme)):
        raise RuntimeError("Multirate README lacks both the historical and current convergence section")


def build_plan(root: Path):
    source_contracts(root)
    targets = {}

    def transform(rel, fn):
        path = root / rel
        if not path.is_file():
            raise RuntimeError(f"Required target file is missing: {rel}")
        original = path.read_bytes()
        before = original.decode("utf-8")
        after = fn(before)
        ast.parse(after, filename=rel) if rel.endswith(".py") else None
        if after.encode("utf-8") != original:
            targets[rel] = (original, after.encode("utf-8"))

    transform("mbpo/env/simulation_clock.py", transform_clock)
    transform("mbpo/audit_support.py", transform_audit_support)
    transform("geometry10_multirate_v1/verify_convergence.py", transform_convergence_script)
    transform("PostProcessing_MC_patch/tools/verify_mc_environment.py", transform_preflight)
    transform("MBPO_workspace/workflows/07_audit_scientific_results.py", transform_legacy_audit)
    transform("PV_experiments/train.py", transform_managed_train)
    transform("geometry10_multirate_v1/README.md", transform_multirate_readme)

    workflow_rel = "MBPO_workspace/tests/test_workflow_audit_v53.py"
    workflow_target = read(PACKAGE / "payload/MBPO_workspace/tests/test_workflow_audit_v53.py")
    transform(
        workflow_rel,
        lambda s: replace_legacy_test(
            s, workflow_target,
            ("test_last_report_does_not_expect_nonexistent_plots_key", "ReadOnlyNumericalAuditV53"),
            "def test_legacy_evaluation_cli_is_retired",
            "Stage 3 workflow regression tests",
        ),
    )

    mock_rel = "MBPO_workspace/tests/test_z_mock_end_to_end.py"
    mock_target = read(PACKAGE / "payload/MBPO_workspace/tests/test_z_mock_end_to_end.py")
    transform(
        mock_rel,
        lambda s: replace_legacy_test(
            s, mock_target,
            ("test_mock_training_synthetic_and_resume", "SACConfig("),
            "def test_clock_default_is_the_active_production_clock",
            "Stage 3 mock end-to-end regression test",
        ),
    )

    new_rel = "MBPO_workspace/tests/test_stage4_convergence_contract.py"
    new_path = root / new_rel
    new_bytes = (PACKAGE / "payload/MBPO_workspace/tests/test_stage4_convergence_contract.py").read_bytes()
    if new_path.exists():
        existing = new_path.read_bytes()
        if existing != new_bytes:
            raise RuntimeError(f"{new_rel} already exists with different content; refusing to overwrite")
    else:
        targets[new_rel] = (None, new_bytes)
    return targets


def write_atomic(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".stage34-", suffix=".tmp", dir=str(path.parent))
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


def print_plan(root: Path, plan, show_diff: bool):
    print(f"Stage 3/4 source preflight: PASS; {len(plan)} files require changes")
    for rel, (old, new) in plan.items():
        status = "ADD" if old is None else "UPDATE"
        print(f"  {status}: {rel}")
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
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else None
    if state is None:
        raise RuntimeError("No Stage 3/4 installation state exists")
    for rel, backup_rel in state["backups"].items():
        target = root / rel
        if installed_hashes is not None and target.exists():
            expected = installed_hashes.get(rel)
            if expected and sha(target.read_bytes()) != expected:
                raise RuntimeError(f"Rollback refused: {rel} has changed since installation")
        target.parent.mkdir(parents=True, exist_ok=True)
        if backup_rel is None:
            target.unlink(missing_ok=True)
        else:
            target.write_bytes((backup_dir / backup_rel).read_bytes())
    state_path.unlink(missing_ok=True)
    print("Stage 3/4 rollback completed; exact original bytes restored")


def run_focused_tests(root: Path):
    tests = [
        "MBPO_workspace/tests/test_workflow_audit_v53.py",
        "MBPO_workspace/tests/test_z_mock_end_to_end.py",
        "MBPO_workspace/tests/test_stage4_convergence_contract.py",
        "SB3_workspace/tests/test_native_runtime.py::test_reference_time_grid_is_strictly_five_minutes",
        "MBPO_workspace/tests/test_stage2_acceptance.py",
    ]
    command = [sys.executable, "-m", "pytest", "-q", *tests]
    print("Running focused Stage 3/4 and Stage 2 regression tests:")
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
            raise SystemExit("No Stage 3/4 installation state found")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        backup_dir = root / state["backup_dir"]
        restore(root, backup_dir, state.get("installed_hashes"))
        return 0

    plan = build_plan(root)
    compile_plan(root, plan)
    if args.check:
        print_plan(root, plan, args.diff)
        return 0

    if not plan:
        print("Stage 3/4 already installed; zero files require changes")
        if args.verify:
            return run_focused_tests(root)
        return 0

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup_dir = root / BACKUP_ROOT / stamp
    backups = {}
    original_hashes = {}
    installed_hashes = {}
    for rel, (old, new) in plan.items():
        target = root / rel
        if old is not None:
            backup_rel = rel + ".before"
            backup_path = backup_dir / backup_rel
            backup_path.parent.mkdir(parents=True, exist_ok=True)
            backup_path.write_bytes(old)
            backups[rel] = backup_rel
            original_hashes[rel] = sha(old)
        else:
            backups[rel] = None

    try:
        for rel, (_old, new) in plan.items():
            write_atomic(root / rel, new)
            installed_hashes[rel] = sha(new)

        # Verify idempotence before running any test.
        remaining = build_plan(root)
        if remaining:
            raise RuntimeError("Post-install idempotence check failed")

        state = {
            "schema": 1,
            "created_utc": stamp,
            "backup_dir": str(backup_dir.relative_to(root)),
            "backups": backups,
            "original_hashes": original_hashes,
            "installed_hashes": installed_hashes,
        }
        write_atomic(root / STATE_NAME, json.dumps(state, indent=2, sort_keys=True).encode("utf-8"))
        print(f"Stage 3/4 installed: {len(plan)} files changed")
        print(f"Exact backups: {backup_dir}")

        if args.verify:
            code = run_focused_tests(root)
            if code != 0:
                print("Focused verification failed; restoring exact pre-install bytes.", file=sys.stderr)
                restore(root, backup_dir, installed_hashes)
                return code
        print("Stage 3/4 installation and idempotence: PASS")
        return 0
    except Exception:
        # A failed write or failed idempotence check is rolled back transactionally.
        for rel, backup_rel in backups.items():
            target = root / rel
            if backup_rel is None:
                target.unlink(missing_ok=True)
            elif (backup_dir / backup_rel).is_file():
                target.write_bytes((backup_dir / backup_rel).read_bytes())
        raise


if __name__ == "__main__":
    raise SystemExit(main())
