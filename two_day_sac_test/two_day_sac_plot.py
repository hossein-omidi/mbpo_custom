#!/usr/bin/env python3
"""Create training, validation, energy-comparison and trajectory plots."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_fig(fig, path: Path) -> None:
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_training(run_dir: Path, selected_days: list[str], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame = pd.read_csv(run_dir / "episodes.csv")
    if frame.empty:
        raise ValueError(f"No training history in {run_dir}")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax = axes[0, 0]
    for sid in selected_days:
        g = frame[frame.scenario_id.astype(str) == sid].sort_values("epoch")
        if not g.empty:
            ax.plot(g.epoch, g.return_kwh.rolling(25, min_periods=1).mean(),
                    label=sid, linewidth=1.5)
    ax.set(title="Training return by selected day",
           xlabel="Episode", ylabel="Net energy per training episode (kWh)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    axes[0, 1].plot(frame.epoch, frame.alpha, linewidth=1.2)
    axes[0, 1].set(title="Entropy coefficient", xlabel="Episode", ylabel="Alpha")
    axes[0, 1].grid(alpha=0.25)

    for field in ("critic_loss", "actor_loss"):
        if field in frame:
            values = pd.to_numeric(frame[field], errors="coerce")
            smooth = values.rolling(25, min_periods=1).mean()
            axes[1, 0].plot(frame.epoch, smooth, label=field)
    axes[1, 0].set(title="Native SB3 optimization losses",
                   xlabel="Episode", ylabel="Loss (25-episode rolling mean)")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.25)

    axes[1, 1].plot(frame.epoch, frame.env_steps, linewidth=1.2)
    axes[1, 1].set(title="Environment interaction budget",
                   xlabel="Episode", ylabel="Real simulator transitions")
    axes[1, 1].grid(alpha=0.25)
    save_fig(fig, out / "training_diagnostics.png")


def plot_validation(run_dir: Path, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    eval_file = run_dir / "periodic_evaluation" / "evaluations.csv"
    ref_file = run_dir / "periodic_evaluation" / "evaluation_references.csv"
    if not eval_file.is_file() or not ref_file.is_file():
        return
    ev = pd.read_csv(eval_file)
    refs = pd.read_csv(ref_file)
    if ev.empty or refs.empty:
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ev.epoch, ev.mean_net_energy_kwh, marker="o",
            markersize=3, label="SAC — validation days")
    ax.axhline(refs.dual_axis_net_energy_kwh.mean(), linestyle="--",
               label="Astronomical — validation days")
    ax.axhline(refs.fixed_net_energy_kwh.mean(), linestyle=":",
               label="Fixed — validation days")
    ax.set(title="Periodic evaluation on the independent validation partition",
           xlabel="Training episode", ylabel="Mean daily net energy (kWh)")
    ax.legend()
    ax.grid(alpha=0.25)
    save_fig(fig, out / "validation_learning_curve.png")


def plot_final_energy(eval_dir: Path, selected_days: list[str], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    daily = pd.read_csv(eval_dir / "daily_by_draw.csv")
    methods = [m for m in ("sac", "astronomical", "fixed", "horizontal")
               if m in set(daily.method)]
    fig, axes = plt.subplots(1, len(selected_days), figsize=(6 * len(selected_days), 5),
                             squeeze=False)
    for ax, sid in zip(axes[0], selected_days):
        subset = daily[daily.scenario_id.astype(str) == sid]
        means = [subset.loc[subset.method == m, "net_kwh"].mean() for m in methods]
        sds = [
            subset.loc[subset.method == m, "net_kwh"].std(ddof=1)
            if subset.loc[subset.method == m, "net_kwh"].nunique() > 1 else 0.0
            for m in methods
        ]
        x = np.arange(len(methods))
        ax.bar(x, means, yerr=sds, capsize=4)
        ax.set_xticks(x, methods, rotation=20)
        ax.set(title=f"Selected training day: {sid}",
               ylabel="Daily net energy (kWh)")
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Final deterministic SAC policy versus physical baselines")
    save_fig(fig, out / "final_net_energy_comparison.png")


def plot_trajectories(eval_dir: Path, selected_days: list[str], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    trace_path = eval_dir / "trajectories_draw0.csv"
    if not trace_path.is_file():
        return
    trace = pd.read_csv(trace_path)
    methods = [m for m in ("sac", "astronomical", "fixed", "horizontal")
               if m in set(trace.method)]
    for sid in selected_days:
        day = trace[trace.scenario_id.astype(str) == sid]
        if day.empty:
            continue
        fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
        for method in methods:
            g = day[day.method == method].sort_values("step")
            if g.empty:
                continue
            axes[0].plot(g.step, g.interval_mean_power_w, label=method)
            axes[1].plot(g.step, g.tilt_deg, label=method)
            axes[2].plot(g.step, g.azimuth_deg, label=method)
            axes[3].plot(g.step, g.cumulative_net_kwh, label=method)
        axes[0].set_ylabel("Interval-mean power (W)")
        axes[1].set_ylabel("Tilt (degrees)")
        axes[2].set_ylabel("Azimuth (degrees)")
        axes[3].set_ylabel("Cumulative net energy (kWh)")
        axes[3].set_xlabel("Five-minute control step")
        for ax in axes:
            ax.grid(alpha=0.25)
        axes[0].legend(ncol=4, fontsize=8)
        fig.suptitle(f"Daylight tracking trajectories — {sid}, weather draw 0")
        save_fig(fig, out / f"trajectories_{sid}.png")


def plot_movement(eval_dir: Path, selected_days: list[str], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    daily = pd.read_csv(eval_dir / "daily_by_draw.csv")
    methods = [m for m in ("sac", "astronomical", "fixed", "horizontal")
               if m in set(daily.method)]
    fields = [
        ("movement_kwh", "Movement cost (kWh)"),
        ("tilt_travel_deg", "Total tilt travel (degrees)"),
        ("azimuth_travel_deg", "Total azimuth travel (degrees)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    width = 0.8 / max(len(methods), 1)
    for ax, (field, ylabel) in zip(axes, fields):
        x = np.arange(len(selected_days))
        for j, method in enumerate(methods):
            vals = []
            for sid in selected_days:
                g = daily[(daily.scenario_id.astype(str) == sid) & (daily.method == method)]
                vals.append(float(g[field].mean()) if not g.empty else np.nan)
            ax.bar(x - 0.4 + width * (j + 0.5), vals, width=width, label=method)
        ax.set_xticks(x, selected_days, rotation=15)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.suptitle("Actuator movement diagnostics across paired weather draws")
    save_fig(fig, out / "movement_diagnostics.png")


def plot_critic_surfaces(eval_dir: Path, selected_days: list[str], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = eval_dir / "critic_grid.csv"
    if not path.is_file():
        return
    data = pd.read_csv(path)
    for sid in selected_days:
        day = data[data.scenario_id.astype(str) == sid]
        steps = sorted(day.decision_step.unique())
        if not steps:
            continue
        fig, axes = plt.subplots(1, len(steps), figsize=(5 * len(steps), 4.5), squeeze=False)
        for ax, step in zip(axes[0], steps):
            grid = day[(day.decision_step == step) & (day.actor_command == 0)]
            actor = day[(day.decision_step == step) & (day.actor_command == 1)]
            if grid.empty or actor.empty:
                continue
            pivot = grid.pivot_table(
                index="tilt_deg", columns="azimuth_deg", values="min_q",
                aggfunc="mean",
            ).sort_index()
            x = pivot.columns.to_numpy(float)
            y = pivot.index.to_numpy(float)
            z = pivot.to_numpy(float)
            image = ax.contourf(x, y, z, levels=20)
            actor_row = actor.iloc[0]
            best = grid.loc[grid.min_q.idxmax()]
            ax.scatter(actor_row.azimuth_deg, actor_row.tilt_deg, marker="x",
                       s=70, label="Actor command")
            ax.scatter(best.azimuth_deg, best.tilt_deg, marker="+",
                       s=70, label="Maximum sampled min-Q")
            ax.set(title=f"Decision step {step}", xlabel="Azimuth (degrees)",
                   ylabel="Tilt (degrees)")
            ax.legend(fontsize=7)
            fig.colorbar(image, ax=ax, label="min(Q1, Q2)")
        fig.suptitle(
            f"Critic action surfaces — {sid}. Q preference is not a physical optimality certificate."
        )
        save_fig(fig, out / f"critic_surfaces_{sid}.png")


def plot_across_seeds(exp_dir: Path, seeds: list[int], tag: str, selected_days: list[str],
                      out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames = []
    for seed in seeds:
        path = exp_dir / "evaluation" / f"seed{seed}" / tag / "paired_differences.csv"
        if path.is_file():
            frame = pd.read_csv(path)
            frame["seed"] = seed
            frames.append(frame)
    if not frames:
        return
    all_rows = pd.concat(frames, ignore_index=True)
    grouped = all_rows.groupby(["seed", "scenario_id"], as_index=False)[
        "sac_minus_astronomical_kwh"
    ].mean()
    grouped.to_csv(out / "paired_difference_by_seed_day.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    for sid in selected_days:
        g = grouped[grouped.scenario_id.astype(str) == sid].sort_values("seed")
        ax.plot(g.seed, g.sac_minus_astronomical_kwh, marker="o", label=sid)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set(title="Paired SAC − astronomical net energy by training seed",
           xlabel="Training seed", ylabel="Mean difference across weather draws (kWh)")
    ax.legend()
    ax.grid(alpha=0.25)
    save_fig(fig, out / "paired_difference_across_seeds.png")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--tag", default="final_v1")
    parser.add_argument("--seeds", default=None)
    args = parser.parse_args(argv)

    if Path.cwd().resolve() != ROOT.resolve():
        raise RuntimeError(f"Run from repository root: {ROOT}")
    exp_dir = args.experiment_dir.resolve()
    plan = load_json(exp_dir / "experiment.json")
    selected_days = list(plan["selected_days"])
    if args.seeds is None:
        seeds = [int(x) for x in plan["seeds"]]
    else:
        from PV_experiments.core import parse_seeds
        seeds = [int(x) for x in parse_seeds(args.seeds)]
    plot_root = exp_dir / "plots" / args.tag
    plot_root.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        run_dir = exp_dir / f"seed{seed}"
        eval_dir = exp_dir / "evaluation" / f"seed{seed}" / args.tag
        if not eval_dir.is_dir():
            raise FileNotFoundError(f"Run evaluation first: {eval_dir}")
        out = plot_root / f"seed{seed}"
        out.mkdir(parents=True, exist_ok=True)
        plot_training(run_dir, selected_days, out)
        plot_validation(run_dir, out)
        plot_final_energy(eval_dir, selected_days, out)
        plot_trajectories(eval_dir, selected_days, out)
        plot_movement(eval_dir, selected_days, out)
        plot_critic_surfaces(eval_dir, selected_days, out)
        print("Plots:", out, flush=True)

    plot_across_seeds(exp_dir, seeds, args.tag, selected_days, plot_root)
    print("All plots saved:", plot_root, flush=True)


if __name__ == "__main__":
    main()
