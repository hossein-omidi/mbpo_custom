from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Plot the two-day SAC–GRU diagnostic.")
    p.add_argument("--name", required=True)
    return p


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _number(row: dict, key: str):
    try:
        value = float(row[key])
        return value if value == value and abs(value) != float("inf") else None
    except (KeyError, TypeError, ValueError):
        return None


def _moving_average(values, window=20):
    import numpy as np
    if len(values) < window:
        return np.asarray(values, dtype=float), np.arange(len(values))
    out = np.convolve(np.asarray(values, dtype=float), np.ones(window) / window, mode="valid")
    return out, np.arange(window - 1, len(values))


def main(argv=None) -> None:
    args = parser().parse_args(argv)
    from mbpo.audit_support import ROOT, read_json
    from PV_experiments.core import validate_name
    validate_name(args.name)
    base = ROOT / "outputs" / "two_day_sac" / args.name
    metadata = read_json(base / "two_day_metadata.json")
    history = _read_csv(base / "sac_run" / "episodes.csv")
    evaluation_dir = base / "evaluation"
    evaluation = _read_csv(evaluation_dir / "evaluation_by_day.csv")
    trajectories = _read_csv(evaluation_dir / "trajectories_draw0.csv")
    if not history or not evaluation or not trajectories:
        raise ValueError("Training/evaluation CSV files are incomplete; run training and evaluation first.")

    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = base / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    days = list(metadata["selected_days"])
    day_order = {sid: i for i, sid in enumerate(days)}

    # 1. Training return, entropy coefficient, and actor/critic losses.
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    for sid in days:
        rows = sorted(
            [r for r in history if r["scenario_id"] == sid],
            key=lambda r: int(r["epoch"])
        )
        x = np.asarray([int(r["epoch"]) for r in rows])
        y = [_number(r, "return_kwh") for r in rows]
        valid = [(xx, yy) for xx, yy in zip(x, y) if yy is not None]
        if valid:
            vx, vy = zip(*valid)
            smooth, sx = _moving_average(vy, window=20)
            axes[0].plot(vx, vy, alpha=0.20, linewidth=0.7)
            axes[0].plot(np.asarray(vx)[sx], smooth, linewidth=1.8, label=sid)
        alpha = [_number(r, "alpha") for r in rows]
        if any(v is not None for v in alpha):
            axes[1].plot(x, alpha, linewidth=1.2, label=sid)
        actor = [_number(r, "actor_loss") for r in rows]
        critic = [_number(r, "critic_loss") for r in rows]
        if any(v is not None for v in actor):
            axes[2].plot(x, actor, linewidth=1.2, label=f"{sid} actor")
        if any(v is not None for v in critic):
            axes[2].plot(x, critic, linewidth=1.2, linestyle="--", label=f"{sid} critic")

    axes[0].set_ylabel("Episode net energy (kWh)")
    axes[0].set_title("Native SAC training on two fixed NSRDB days (20-episode moving average)")
    axes[1].set_ylabel("Entropy coefficient α")
    axes[2].set_ylabel("Optimization loss")
    axes[2].set_xlabel("Training episode")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_dir / "training_curves.png", dpi=170)
    plt.close(fig)

    # 2. Paired final net-energy comparison.
    means = {}
    for sid in days:
        means[sid] = {}
        for method in ("sac", "astronomical"):
            vals = [
                float(r["net_kwh"]) for r in evaluation
                if r["scenario_id"] == sid and r["method"] == method
            ]
            means[sid][method] = float(np.mean(vals))
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(days))
    width = 0.34
    ax.bar(x - width / 2, [means[d]["sac"] for d in days], width, label="SAC–GRU")
    ax.bar(x + width / 2, [means[d]["astronomical"] for d in days], width, label="Astronomical")
    ax.set_xticks(x, days)
    ax.set_ylabel("Net energy (kWh)")
    ax.set_title("Final paired net-energy comparison on the two training days")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "net_energy_comparison.png", dpi=170)
    plt.close(fig)

    # 3. Daylight orientation and cumulative net-energy trajectories.
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharex="col")
    for col, sid in enumerate(days):
        day_rows = [
            r for r in trajectories
            if r["scenario_id"] == sid and int(r["draw"]) == 0
        ]
        for method in ("sac", "astronomical"):
            rows = sorted(
                [r for r in day_rows if r["method"] == method],
                key=lambda r: int(r["step"])
            )
            if not rows:
                continue
            step = [int(r["step"]) for r in rows]
            axes[0, col].plot(step, [float(r["tilt_deg"]) for r in rows], label=method)
            axes[1, col].plot(step, [float(r["azimuth_deg"]) for r in rows], label=method)
            axes[2, col].plot(
                step, [float(r["cumulative_net_kwh"]) for r in rows], label=method
            )
        axes[0, col].set_title(sid)
        axes[0, col].set_ylabel("Tilt (degrees)")
        axes[1, col].set_ylabel("Azimuth (degrees)")
        axes[2, col].set_ylabel("Cumulative net energy (kWh)")
        axes[2, col].set_xlabel("Five-minute control step")
        for row in range(3):
            axes[row, col].grid(alpha=0.25)
            axes[row, col].legend()
    fig.suptitle("Panel-orientation trajectories: SAC–GRU versus astronomical tracking")
    fig.tight_layout()
    fig.savefig(plot_dir / "orientation_trajectories.png", dpi=170)
    plt.close(fig)

    manifest = {
        "plots": [
            "training_curves.png",
            "net_energy_comparison.png",
            "orientation_trajectories.png",
        ],
        "training_days": days,
        "comparison": "SAC–GRU versus astronomical tracker",
    }
    (plot_dir / "plot_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Plots written to: {plot_dir}", flush=True)


if __name__ == "__main__":
    main()
