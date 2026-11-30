#!/usr/bin/env python3
"""Repair the v1.3 ensemble-source quoting bug and add installer syntax preflight.

Run from the repository root:
  python geometry10_corrective_v1_3_1/repair.py --root . --check
  python geometry10_corrective_v1_3_1/repair.py --root . --apply
  python geometry10_corrective_v1_3_1/repair.py --root . --apply --verify

This script changes only:
  - MBPO_workspace/src/ensemble_tools.py
  - geometry10_corrective_v1_3/apply.py
It does not install, upgrade, or remove Python packages.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

BAD_QUOTE = r'\"\"\"'


def fail(message: str) -> None:
    raise RuntimeError(message)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read(path: Path) -> str:
    if not path.is_file():
        fail(f"Required file is missing: {path}")
    return path.read_text(encoding="utf-8")


def atomic_write(path: Path, content: str) -> None:
    fd, tmp_name = tempfile.mkstemp(
        prefix=".geometry10_repair_", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def validate_python(path_label: str, source: str) -> None:
    try:
        compile(source, path_label, "exec")
    except SyntaxError as exc:
        fail(
            f"Python syntax preflight failed for {path_label}: "
            f"{exc.msg} (line {exc.lineno}, column {exc.offset}). "
            "No files have been changed."
        )


def repair_ensemble(source: str) -> tuple[str, bool]:
    start = source.find("def calibration_indices(")
    end = source.find("\n\ndef calibration_counts", start)
    if start < 0 or end < 0:
        fail("Could not isolate calibration_indices() in ensemble_tools.py.")

    region = source[start:end]
    count = region.count(BAD_QUOTE)
    if count == 2:
        region = region.replace(BAD_QUOTE, '"""')
    elif count == 0:
        pass  # Already repaired.
    else:
        fail(
            "Unexpected number of escaped triple-quote markers in "
            f"calibration_indices(): {count}; expected 0 or 2."
        )

    updated = source[:start] + region + source[end:]
    validate_python("MBPO_workspace/src/ensemble_tools.py", updated)
    return updated, updated != source


def corrected_balanced_split_block() -> str:
    # No nested docstring: comments avoid another escaping defect.
    return (
        '    balanced_split = """def calibration_indices(replay, fraction):\n'
        '    # Deterministic, balanced, whole-day split inside the model holdout.\n'
        '    # Days are assigned within meteorological seasons, then alternated\n'
        '    # after stable hashing to avoid accidental hash-parity imbalance.\n'
        '    import hashlib\n'
        '    train, holdout = replay.scenario_split(fraction, seed=0)\n'
        '    by_season = {}\n'
        '    by_sid = {}\n'
        '    for idx in holdout:\n'
        '        sid = int(replay.scenario_ids[int(idx)])\n'
        '        by_sid.setdefault(sid, []).append(int(idx))\n'
        '    for sid, rows in by_sid.items():\n'
        '        name = str(replay.scenario_names[sid])\n'
        '        try:\n'
        '            month = int(name[5:7])\n'
        '            if month in (12, 1, 2):\n'
        '                season_id = 0\n'
        '            elif month in (3, 4, 5):\n'
        '                season_id = 1\n'
        '            elif month in (6, 7, 8):\n'
        '                season_id = 2\n'
        '            else:\n'
        '                season_id = 3\n'
        '        except Exception:\n'
        '            season_id = 0\n'
        '        key = hashlib.sha256(("pv-model-split-v2|" + name).encode()).digest()\n'
        '        by_season.setdefault(season_id, []).append((key, sid, rows))\n'
        '\n'
        '    selection, acceptance = [], []\n'
        '    for season_id in sorted(by_season):\n'
        '        ordered = sorted(by_season[season_id], key=lambda item: item[0])\n'
        '        for j, (_, _, rows) in enumerate(ordered):\n'
        '            (selection if j % 2 == 0 else acceptance).extend(rows)\n'
        '    return (np.asarray(train, dtype=np.int64),\n'
        '            np.asarray(selection, dtype=np.int64),\n'
        '            np.asarray(acceptance, dtype=np.int64))\n'
        '"""\n'
    )


def repair_installer(source: str) -> tuple[str, bool]:
    if 'PATCH_VERSION = "geometry10_corrective_v1_3"' not in source:
        fail("The target installer is not geometry10_corrective_v1_3/apply.py.")

    start = source.find("    balanced_split = ")
    marker = '\n    src = replace_region(\n        src, "def calibration_indices("'
    end = source.find(marker, start)
    if start < 0 or end < 0:
        fail("Could not isolate the balanced_split template in v1.3/apply.py.")

    new_block = corrected_balanced_split_block()
    updated = source[:start] + new_block + source[end + 1:]

    old_plan = """def build_plan(root):
    plan = {}
    for rel, transform in TRANSFORMS:
        old = read_text(root, rel)
        new = transform(old)
        if new != old:
            plan[rel] = (old, new)
    new_test = add_test_file(root)
    if new_test is not None:
        plan["MBPO_workspace/tests/test_corrective_revision.py"] = (None, new_test)
    return plan
"""
    new_plan = """def validate_python_source(rel, content):
    if not rel.endswith(".py"):
        return
    try:
        compile(content, rel, "exec")
    except SyntaxError as exc:
        fail(
            f"Generated Python source failed syntax preflight: {rel}: "
            f"{exc.msg} at line {exc.lineno}, column {exc.offset}. "
            "No files have been written."
        )


def build_plan(root):
    plan = {}
    for rel, transform in TRANSFORMS:
        old = read_text(root, rel)
        validate_python_source(rel, old)
        new = transform(old)
        validate_python_source(rel, new)
        if new != old:
            plan[rel] = (old, new)
    new_test = add_test_file(root)
    test_rel = "MBPO_workspace/tests/test_corrective_revision.py"
    if new_test is not None:
        validate_python_source(test_rel, new_test)
        plan[test_rel] = (None, new_test)
    elif (root / test_rel).is_file():
        validate_python_source(test_rel, read_text(root, test_rel))
    return plan
"""
    if new_plan not in updated:
        if old_plan not in updated:
            fail("Could not find the expected v1.3 build_plan() for syntax-preflight insertion.")
        updated = updated.replace(old_plan, new_plan, 1)

    validate_python("geometry10_corrective_v1_3/apply.py", updated)

    module = ast.parse(updated)
    fn = next(
        node for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "transform_ensemble_tools"
    )
    assignment = next(
        node for node in fn.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "balanced_split"
                for target in node.targets)
    )
    generated_source = ast.literal_eval(assignment.value)
    validate_python("generated calibration_indices() template", generated_source)

    return updated, updated != source


def make_backup(root: Path, files: list[tuple[Path, str]]) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = root / "geometry10_corrective_v1_3_1" / "backups" / stamp
    backup.mkdir(parents=True, exist_ok=False)
    manifest = {"patch": "geometry10_corrective_v1_3_1", "files": {}}
    for path, content in files:
        rel = path.relative_to(root)
        target = backup / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        manifest["files"][str(rel)] = {"sha256_before": sha256(content)}
    (backup / "backup_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return backup


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--apply", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    if not (root / "mbpo/env/simulation_clock.py").is_file():
        fail(f"Not a repository root: {root}")

    ensemble_path = root / "MBPO_workspace/src/ensemble_tools.py"
    installer_path = root / "geometry10_corrective_v1_3/apply.py"
    test_path = root / "MBPO_workspace/tests/test_corrective_revision.py"

    ensemble_old = read(ensemble_path)
    installer_old = read(installer_path)
    ensemble_new, ensemble_changed = repair_ensemble(ensemble_old)
    installer_new, installer_changed = repair_installer(installer_old)

    if not test_path.is_file():
        fail("The v1.3 regression test file is missing; apply the v1.3 patch first.")
    test_source = read(test_path)
    validate_python(str(test_path.relative_to(root)), test_source)

    changes = []
    if ensemble_changed:
        changes.append((ensemble_path, ensemble_old, ensemble_new))
    if installer_changed:
        changes.append((installer_path, installer_old, installer_new))

    print("Syntax preflight: PASS")
    print("  MBPO_workspace/src/ensemble_tools.py: PASS")
    print("  geometry10_corrective_v1_3/apply.py: PASS")
    print("  MBPO_workspace/tests/test_corrective_revision.py: PASS")

    if args.check:
        if changes:
            print("Repair required:")
            for path, _, _ in changes:
                print("  " + str(path.relative_to(root)))
        else:
            print("Already repaired: no file changes required.")
        return 0

    if changes:
        backup = make_backup(root, [(path, old) for path, old, _ in changes])
        written = []
        try:
            for path, _, new in changes:
                atomic_write(path, new)
                written.append(path)
        except Exception:
            for path in reversed(written):
                original = next(old for p, old, _ in changes if p == path)
                atomic_write(path, original)
            raise
        print(f"Repaired {len(changes)} files.")
        print(f"Backups: {backup}")
    else:
        print("Already repaired: no file changes required.")

    if args.verify:
        return subprocess.call(
            [sys.executable, "-m", "pytest", "-q", str(test_path)],
            cwd=root
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
