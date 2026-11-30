#!/usr/bin/env python3
"""Select the coarsest numerically passing integration step from a fresh report.

Run after applying the corrective patch and generating multirate_convergence.json:
  python geometry10_corrective_v1_3/set_resolution.py --root . \
      --report multirate_convergence.json --uncertainty-spec PATH --apply

The helper changes only CLOCK = SimulationClock(integration_dt_s=...).
A new convergence report must be generated after the clock changes.
"""
from __future__ import annotations
import argparse, json, re, shutil, sys, tempfile, os
from datetime import datetime, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--report", default="multirate_convergence.json")
    parser.add_argument("--uncertainty-spec")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--apply", action="store_true")
    group.add_argument("--rollback", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if args.rollback:
        backup_root = root / "geometry10_corrective_v1_3/backups/resolution"
        backups = sorted(p for p in backup_root.iterdir() if p.is_dir()) if backup_root.is_dir() else []
        if not backups:
            raise SystemExit("No saved clock-resolution backup exists.")
        latest = backups[-1]
        backup_file = latest / "simulation_clock.py"
        if not backup_file.is_file():
            raise SystemExit(f"Clock backup is missing: {backup_file}")
        shutil.copy2(backup_file, root / "mbpo/env/simulation_clock.py")
        print(f"Restored clock from {backup_file}")
        print("Regenerate the convergence report after restoring the clock.")
        return 0
    if not args.uncertainty_spec:
        raise SystemExit("--uncertainty-spec is required unless --rollback is used.")
    sys.path.insert(0, str(root))

    from mbpo.env.simulation_clock import CLOCK
    from mbpo.env.trajectory_uncertainty import normalized_spec, spec_fingerprint
    from mbpo.audit_support import runtime_identity, dataset_identity, sha_file

    report_path = Path(args.report)
    if not report_path.is_absolute():
        report_path = root / report_path
    spec_path = Path(args.uncertainty_spec)
    if not spec_path.is_absolute():
        spec_path = root / spec_path
    clock_path = root / "mbpo/env/simulation_clock.py"
    script_path = root / "geometry10_multirate_v1/verify_convergence.py"

    if not report_path.is_file() or not spec_path.is_file():
        raise SystemExit("Missing convergence report or uncertainty specification.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    spec = normalized_spec(json.loads(spec_path.read_text(encoding="utf-8")))

    if report.get("convergence_schema") != 2:
        raise SystemExit("Legacy convergence report: regenerate it with v1.3.")
    if report.get("reference_seconds") != 1:
        raise SystemExit("Convergence report must use the 1 s reference.")
    if report.get("tolerances") != {
            "daily_relative": 0.001, "step_p95_wh": 0.05, "min_action_gap_wh": 0.05}:
        raise SystemExit("Convergence report does not use the frozen numerical tolerances.")
    if report.get("clock") != CLOCK.contract():
        raise SystemExit("Report clock does not match the currently installed clock.")
    coverage = report.get("scenario_coverage", {})
    counts = coverage.get("season_counts", {})
    if (int(coverage.get("n_scenarios", 0)) < 24
            or int(coverage.get("n_years", 0)) < 4
            or any(int(counts.get(str(q), 0)) < 6 for q in range(4))):
        raise SystemExit("Convergence report lacks the required 24-day seasonal/year coverage.")
    if report.get("source_identity") != runtime_identity(root, "physical"):
        raise SystemExit("Physical source identity changed since convergence was measured.")
    if report.get("dataset_identity") != dataset_identity(root):
        raise SystemExit("NSRDB dataset identity changed since convergence was measured.")
    if report.get("uncertainty_spec_sha256") != spec_fingerprint(spec):
        raise SystemExit("Uncertainty specification differs from the convergence report.")
    if report.get("convergence_script_sha256") != sha_file(script_path):
        raise SystemExit("Convergence script changed since the report was generated.")

    recommended = report.get("recommended_seconds")
    if isinstance(recommended, bool) or not isinstance(recommended, int):
        raise SystemExit("No eligible integration resolution was found.")
    if recommended not in (1, 5, 10, 15, 30, 60) or 300 % recommended:
        raise SystemExit(f"Unsupported recommended integration interval: {recommended}")
    rows = report.get("results", [])
    steps = sorted({int(row["step_seconds"]) for row in rows
                    if int(row.get("step_seconds", 0)) != int(report.get("reference_seconds", 1))})
    eligible = []
    required_days = int(coverage.get("n_scenarios", 0))
    for step in steps:
        step_rows = [row for row in rows if int(row.get("step_seconds", 0)) == step]
        if len({str(row.get("scenario_id")) for row in step_rows}) == required_days and all(
                bool(row.get("pass")) for row in step_rows):
            eligible.append(step)
    if not eligible or recommended != max(eligible):
        raise SystemExit("recommended_seconds is not the coarsest passing resolution in the report.")

    source = clock_path.read_text(encoding="utf-8")
    match = re.search(
        r"^CLOCK\s*=\s*SimulationClock\(integration_dt_s=(\d+)\)\s*$",
        source, flags=re.MULTILINE)
    if not match:
        raise SystemExit("Could not locate the single canonical CLOCK declaration.")
    current = int(match.group(1))
    if current == recommended:
        print(f"Clock already uses the coarsest passing resolution: {current} s.")
        return 0
    print(f"Convergence-selected integration interval: {current} s -> {recommended} s.")
    if not args.apply:
        print("Dry run only. Re-run with --apply to update the one CLOCK declaration.")
        return 0

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_dir = root / "geometry10_corrective_v1_3/backups/resolution" / stamp
    backup_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(clock_path, backup_dir / "simulation_clock.py")
    updated = source[:match.start(1)] + str(recommended) + source[match.end(1):]
    fd, tmp_name = tempfile.mkstemp(prefix=".clock_", suffix=".tmp", dir=clock_path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(updated)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, clock_path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    (backup_dir / "selection.json").write_text(json.dumps({
        "previous_integration_dt_s": current,
        "selected_integration_dt_s": recommended,
        "source_report_sha256": sha_file(report_path),
        "backup": str(backup_dir / "simulation_clock.py"),
        "note": "Rerun convergence after changing the clock; old report is no longer valid."
    }, indent=2), encoding="utf-8")
    print(f"Updated CLOCK to {recommended} s. Backup: {backup_dir}")
    print("MANDATORY: regenerate multirate_convergence.json before physical preflight or training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
