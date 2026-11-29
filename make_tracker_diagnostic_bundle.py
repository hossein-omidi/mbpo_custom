#!/usr/bin/env python3
"""
Create a compact, read-only diagnostic bundle for the managed Geometry10
SAC/MBPO experiment. Run from the repository root.

Example:
  python make_tracker_diagnostic_bundle.py \
      --name target_corrective_pilot --seeds 0 1 \
      --tag V1 --trajectory-tag V1 --stage validation

The bundle excludes model checkpoints and includes raw rich trajectories only
for one outcome-blind representative day per available season by default.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import subprocess
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ALLOWED = {".json", ".csv", ".png", ".pdf", ".txt", ".log", ".md", ".yaml", ".yml"}
CODE_PATHS = [
    "mbpo",
    "SAC_workspace/src",
    "MBPO_workspace/src",
    "MBPO_workspace/workflows",
    "PV_experiments",
    "examples/config/pv_tracking",
    "geometry10.py",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_output(root: Path, *args: str) -> str:
    try:
        p = subprocess.run(
            ["git", *args], cwd=root, text=True, capture_output=True, check=False
        )
        return (p.stdout or "") + (("\n[stderr]\n" + p.stderr) if p.stderr else "")
    except Exception as exc:
        return f"[git command unavailable: {exc}]\n"


def season(month: int) -> str:
    if month in (12, 1, 2):
        return "DJF"
    if month in (3, 4, 5):
        return "MAM"
    if month in (6, 7, 8):
        return "JJA"
    return "SON"


def representative_days(days: list[str]) -> list[str]:
    groups: dict[str, list[str]] = {s: [] for s in ("DJF", "MAM", "JJA", "SON")}
    for day in sorted(days):
        month = int(day[5:7])
        groups[season(month)].append(day)
    return [v[(len(v) - 1) // 2] for v in groups.values() if v]


def add_file(
    zf: zipfile.ZipFile,
    path: Path,
    arcname: str,
    included: list[dict],
) -> bool:
    if not path.is_file() or path.is_symlink():
        return False
    zf.write(path, arcname)
    included.append(
        {
            "path": arcname,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
    )
    return True


def add_tree(
    zf: zipfile.ZipFile,
    source: Path,
    arc_prefix: str,
    included: list[dict],
    missing: list[str],
    *,
    allowed: set[str] = ALLOWED,
) -> None:
    if not source.is_dir():
        missing.append(str(source))
        return
    for p in sorted(source.rglob("*")):
        if p.is_file() and not p.is_symlink() and p.suffix.lower() in allowed:
            rel = p.relative_to(source).as_posix()
            add_file(zf, p, f"{arc_prefix}/{rel}", included)


def reversal_count(values, deadband: float = 0.5) -> int:
    """Count direction reversals after removing near-zero movements."""
    import numpy as np

    x = np.asarray(values, dtype=float)
    x = x[np.abs(x) > deadband]
    if len(x) < 2:
        return 0
    signs = np.sign(x)
    return int(np.count_nonzero(signs[1:] != signs[:-1]))


def derive_switching_metrics(
    rich_dir: Path,
    seeds: list[int],
    days: list[str],
    included: list[dict],
    zf: zipfile.ZipFile,
    raw_scope: str,
    stage: str,
    trajectory_tag: str,
) -> dict:
    """
    Geometry10 raw fields:
      0 power_w, 1 gross_kwh, 2 movement_kwh, 3 net_kwh,
      4 tilt_deg, 5 azimuth_deg, 6 action_tilt, 7 action_azimuth,
      8 delta_tilt_deg, 9 delta_azimuth_deg, 10 poa_wm2, 11 cell_temp_c.

    raw array axes: weather_draw x method x 195 steps x 12 fields.
    method order: fixed_no_motion, sun_tracking, sac, mbpo.
    """
    import numpy as np

    methods = ("fixed_no_motion", "sun_tracking", "sac", "mbpo")
    if raw_scope == "all":
        selected_days = days
    else:
        selected_days = representative_days(days)

    rows = []
    absent = []
    for seed in seeds:
        for day in selected_days:
            p = rich_dir / f"seed{seed}" / f"{day}.npz"
            if not p.is_file():
                absent.append(str(p))
                continue
            with np.load(p, allow_pickle=False) as data:
                raw = np.asarray(data["raw"], dtype=float)
                oracle = np.asarray(data["oracle"], dtype=float)

            if raw.ndim != 4 or raw.shape[1:] != (4, 195, 12):
                raise ValueError(f"Unexpected rich trajectory shape in {p}: {raw.shape}")
            if oracle.shape != (raw.shape[0], 195, 5):
                raise ValueError(f"Unexpected oracle shape in {p}: {oracle.shape}")
            if not np.isfinite(raw).all() or not np.isfinite(oracle).all():
                raise ValueError(f"Nonfinite trajectory values in {p}")

            # Include exactly the raw files used for the derived switching table.
            add_file(
                zf, p,
                f"experiment/representation_trajectories/{stage}/full_{trajectory_tag}/seed{seed}/{day}.npz",
                included,
            )

            for draw in range(raw.shape[0]):
                for mi, method in enumerate(methods):
                    q = raw[draw, mi]
                    dtilt = q[:, 8]
                    daz = q[:, 9]
                    a_tilt = q[:, 6]
                    a_az = q[:, 7]
                    power = q[:, 0]
                    gross = q[:, 1]
                    movement = q[:, 2]
                    net = q[:, 3]
                    rows.append(
                        {
                            "seed": seed,
                            "scenario_id": day,
                            "draw": draw,
                            "method": method,
                            "gross_kwh": float(gross.sum()),
                            "movement_kwh": float(movement.sum()),
                            "net_kwh": float(net.sum()),
                            "tilt_travel_deg": float(np.abs(dtilt).sum()),
                            "azimuth_travel_deg": float(np.abs(daz).sum()),
                            "tilt_reversals_gt_0p5deg": reversal_count(dtilt),
                            "azimuth_reversals_gt_0p5deg": reversal_count(daz),
                            "tilt_move_fraction_gt_0p1deg": float(np.mean(np.abs(dtilt) > 0.1)),
                            "azimuth_move_fraction_gt_0p1deg": float(np.mean(np.abs(daz) > 0.1)),
                            "mean_abs_tilt_command": float(np.mean(np.abs(a_tilt))),
                            "mean_abs_azimuth_command": float(np.mean(np.abs(a_az))),
                            "tilt_command_boundary_fraction": float(np.mean(np.abs(a_tilt) >= 0.98)),
                            "azimuth_command_boundary_fraction": float(np.mean(np.abs(a_az) >= 0.98)),
                            "mean_power_w": float(np.mean(power)),
                            "mean_oracle_gross_gap_w": float(np.mean(oracle[draw, :, 0] - power)),
                        }
                    )

    if rows:
        per_draw_buffer = io.StringIO()
        writer = csv.DictWriter(per_draw_buffer, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        per_draw_text = per_draw_buffer.getvalue()
        zf.writestr("derived/switching_metrics_by_seed_day_draw.csv", per_draw_text)
        included.append({
            "path": "derived/switching_metrics_by_seed_day_draw.csv",
            "bytes": len(per_draw_text.encode()),
            "sha256": hashlib.sha256(per_draw_text.encode()).hexdigest(),
        })

        numeric = [
            k for k in rows[0]
            if k not in ("seed", "scenario_id", "draw", "method")
        ]
        summary_rows = []
        for method in methods:
            subset = [r for r in rows if r["method"] == method]
            for field in numeric:
                values = np.asarray([r[field] for r in subset], dtype=float)
                summary_rows.append(
                    {
                        "method": method,
                        "metric": field,
                        "n_seed_day_draws": int(len(values)),
                        "mean": float(np.mean(values)),
                        "median": float(np.median(values)),
                        "q95": float(np.quantile(values, 0.95)),
                    }
                )
        summary_buffer = io.StringIO()
        writer = csv.DictWriter(summary_buffer, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
        summary_text = summary_buffer.getvalue()
        zf.writestr("derived/switching_metrics_summary.csv", summary_text)
        included.append({
            "path": "derived/switching_metrics_summary.csv",
            "bytes": len(summary_text.encode()),
            "sha256": hashlib.sha256(summary_text.encode()).hexdigest(),
        })

    return {
        "raw_scope": raw_scope,
        "selected_days": selected_days,
        "raw_files_missing": absent,
        "n_seed_day_draw_rows": len(rows),
        "reversal_deadband_degrees": 0.5,
        "move_deadband_degrees": 0.1,
        "method_order": list(methods),
        "field_order": [
            "power_w", "gross_kwh", "movement_kwh", "net_kwh",
            "tilt_deg", "azimuth_deg", "action_tilt", "action_azimuth",
            "delta_tilt_deg", "delta_azimuth_deg", "poa_wm2", "cell_temp_c",
        ],
        "note": (
            "Reversal counts are descriptive, based on executed signed angular "
            "increments after excluding movements <=0.5 degrees. They are not "
            "a formal stability test. The tilt action is an absolute normalized "
            "tilt target; the azimuth action is a relative normalized azimuth "
            "offset under the current Geometry10 contract."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".", help="Repository root")
    parser.add_argument("--name", required=True, help="Managed experiment name")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--stage", choices=("validation",), default="validation")
    parser.add_argument("--tag", default="V1", help="represent --tag")
    parser.add_argument("--trajectory-tag", default="V1", help="represent --trajectory-tag")
    parser.add_argument("--realization-id", type=int, default=0)
    parser.add_argument(
        "--raw-scope", choices=("representative", "all"), default="representative",
        help="Include raw NPZ for one middle day per season, or every collected day",
    )
    parser.add_argument("--out", default=None, help="Output ZIP path")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    base = root / "outputs" / "paper_experiments" / args.name
    if not base.is_dir():
        raise FileNotFoundError(f"Experiment directory not found: {base}")
    if not args.seeds or any(s < 0 for s in args.seeds) or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("--seeds must be distinct nonnegative integers")

    representation = base / "representation" / args.stage / f"all_{args.tag}"
    rich_dir = base / "representation_trajectories" / args.stage / f"full_{args.trajectory_tag}"
    out = Path(args.out).resolve() if args.out else root / f"{args.name}_tracker_diagnostic_bundle.zip"
    out.parent.mkdir(parents=True, exist_ok=True)

    included: list[dict] = []
    missing: list[str] = []
    selected_days: list[str] = []
    switching_info = None

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        # Frozen experiment definition and uncertainty assumptions.
        for rel in ("experiment.json", "uncertainty_spec.json"):
            p = base / rel
            if not add_file(zf, p, f"experiment/{rel}", included):
                missing.append(str(p))

        # Training histories and run provenance/configuration; no checkpoints.
        for seed in args.seeds:
            for alg in ("sac", "mbpo"):
                run_dir = base / "runs" / f"{alg}_seed{seed}"
                for rel in (
                    "run_metadata.json", "training_identity.json", "scenario_split.json",
                    "resolved_mdp.json", "config.json", "episodes.csv", "recovery_events.json",
                ):
                    p = run_dir / rel
                    if p.exists():
                        add_file(zf, p, f"experiment/runs/{alg}_seed{seed}/{rel}", included)
                add_tree(
                    zf, run_dir / "periodic_evaluation",
                    f"experiment/runs/{alg}_seed{seed}/periodic_evaluation",
                    included, missing,
                )

        # The exact validation Monte Carlo tables and model-validation outputs.
        for seed in args.seeds:
            add_tree(
                zf, base / "evaluations" / "validation" / f"seed{seed}",
                f"experiment/evaluations/validation/seed{seed}", included, missing,
            )
            add_tree(
                zf,
                base / "evaluations" / "model" / f"seed{seed}" / f"realization{args.realization_id}",
                f"experiment/evaluations/model/seed{seed}/realization{args.realization_id}",
                included, missing,
            )

        # Sample-complexity and across-seed Monte Carlo reports.
        add_tree(zf, base / "reports", "experiment/reports", included, missing)

        # Unified representation: training, learning, evaluation, model and
        # trajectory figures/tables/manifests.
        add_tree(zf, representation, f"experiment/representation/{args.stage}/all_{args.tag}", included, missing)

        # Rich trajectory manifest/audit plus selected raw NPZs.
        if rich_dir.is_dir():
            for p in sorted(rich_dir.rglob("*")):
                if p.is_file() and not p.is_symlink() and p.suffix.lower() in ALLOWED:
                    add_file(
                        zf, p,
                        f"experiment/representation_trajectories/{args.stage}/full_{args.trajectory_tag}/{p.relative_to(rich_dir).as_posix()}",
                        included,
                    )
            manifest_path = rich_dir / "trajectory_manifest.json"
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                days = list(manifest.get("days", []))
                selected_days = days if args.raw_scope == "all" else representative_days(days)
                switching_info = derive_switching_metrics(
                    rich_dir, args.seeds, days, included, zf, args.raw_scope,
                    args.stage, args.trajectory_tag
                )
        else:
            missing.append(str(rich_dir))

        # Existing job logs are useful for warnings, skipped model fits and errors.
        add_tree(zf, base / "logs", "experiment/logs", included, missing)

        # Record the exact local checkout identity and relevant uncommitted source diff.
        git_text = []
        for label, cmd in (
            ("root", ("rev-parse", "--show-toplevel")),
            ("branch", ("branch", "--show-current")),
            ("commit", ("rev-parse", "HEAD")),
            ("status", ("status", "--short --branch")),
            ("diff_stat", ("diff", "--stat", "HEAD", "--", *CODE_PATHS)),
        ):
            git_text.append(f"===== {label} =====\n{git_output(root, *cmd)}")
        git_info = "\n".join(git_text)
        zf.writestr("git/git_state.txt", git_info)
        included.append({"path": "git/git_state.txt", "bytes": len(git_info.encode()), "sha256": hashlib.sha256(git_info.encode()).hexdigest()})

        diff = git_output(root, "diff", "--binary", "HEAD", "--", *CODE_PATHS)
        if diff.strip():
            zf.writestr("git/relevant_working_tree_diff.patch", diff)
            included.append({"path": "git/relevant_working_tree_diff.patch", "bytes": len(diff.encode()), "sha256": hashlib.sha256(diff.encode()).hexdigest()})

        bundle_manifest = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "experiment": args.name,
            "stage": args.stage,
            "seeds": args.seeds,
            "representation_tag": args.tag,
            "trajectory_tag": args.trajectory_tag,
            "model_realization_id": args.realization_id,
            "selected_raw_days": selected_days,
            "switching_metrics": switching_info,
            "missing_optional_paths": sorted(set(missing)),
            "excluded": [
                "latest.pt and other model checkpoints",
                "raw NSRDB source files",
                "held-out test evaluation outputs",
                "raw trajectory NPZ files outside the selected day scope unless --raw-scope all",
                "Python environments and credentials",
            ],
            "included_files": included,
        }
        zf.writestr(
            "bundle_manifest.json",
            json.dumps(bundle_manifest, indent=2, ensure_ascii=False),
        )

    print(f"Created: {out}")
    print(f"Size: {out.stat().st_size / (1024**2):.1f} MiB")
    print(f"Included files: {len(included)}")
    print(f"Selected raw trajectory days: {selected_days or 'none'}")
    print(f"Missing optional paths: {len(set(missing))}")
    if switching_info:
        print(f"Raw trajectory rows summarized: {switching_info['n_seed_day_draw_rows']}")
        if switching_info["raw_files_missing"]:
            print("Missing selected NPZ files:")
            for p in switching_info["raw_files_missing"]:
                print("  ", p)
    print("\nUpload this ZIP to the conversation. Do not upload latest.pt yet.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
