#!/usr/bin/env python3
"""Run the two-day SAC training, paired physical evaluation, and plotting steps."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="Unique two-day experiment name")
    parser.add_argument("--uncertainty-spec", type=Path, required=True)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--episodes-per-day", type=int, default=None,
                        help="Default 800 per day (1600 total)")
    budget.add_argument("--episodes-total", type=int, default=None,
                        help="Total across both days; e.g. 800 means 400 per day")
    parser.add_argument("--seeds", default="0", help="e.g. 0 or 0:4; default one seed")
    parser.add_argument("--selection-seed", type=int, default=2026)
    parser.add_argument("--days", default=None,
                        help="Optional ordered pair of TRAIN dates: YYYY-MM-DD,YYYY-MM-DD")
    parser.add_argument("--encoder", choices=("weather_gru", "mlp"), default="weather_gru")
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--tag", default="final_v1")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    if Path.cwd().resolve() != ROOT.resolve():
        raise RuntimeError(f"Run from repository root: {ROOT}")
    if args.draws < 2:
        raise ValueError("--draws must be at least 2")
    if args.threads < 1:
        raise ValueError("--threads must be positive")

    train_cmd = [
        sys.executable, str(HERE / "two_day_sac_train.py"),
        "--name", args.name,
        "--uncertainty-spec", str(args.uncertainty_spec.resolve()),
        "--seeds", args.seeds,
        "--selection-seed", str(args.selection_seed),
        "--encoder", args.encoder,
        "--threads", str(args.threads),
    ]
    if args.days is not None:
        train_cmd += ["--days", args.days]
    if args.episodes_total is not None:
        train_cmd += ["--episodes-total", str(args.episodes_total)]
    elif args.episodes_per_day is not None:
        train_cmd += ["--episodes-per-day", str(args.episodes_per_day)]
    if args.resume:
        train_cmd.append("--resume")

    experiment_dir = ROOT / "outputs" / "two_day_sac" / args.name
    evaluate_cmd = [
        sys.executable, str(HERE / "two_day_sac_evaluate.py"),
        "--experiment-dir", str(experiment_dir),
        "--draws", str(args.draws),
        "--tag", args.tag,
        "--threads", str(args.threads),
    ]
    plot_cmd = [
        sys.executable, str(HERE / "two_day_sac_plot.py"),
        "--experiment-dir", str(experiment_dir),
        "--tag", args.tag,
    ]

    for label, command in (
        ("TRAIN", train_cmd),
        ("EVALUATE", evaluate_cmd),
        ("PLOT", plot_cmd),
    ):
        print(f"\n===== {label} =====", flush=True)
        print(" ".join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)

    print("\nTWO-DAY SAC TEST COMPLETE", flush=True)
    print("Experiment:", experiment_dir, flush=True)
    print("Plots:", experiment_dir / "plots" / args.tag, flush=True)


if __name__ == "__main__":
    main()
