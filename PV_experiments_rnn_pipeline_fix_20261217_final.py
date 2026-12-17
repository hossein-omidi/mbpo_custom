#!/usr/bin/env python3
# Guarded PV pipeline patch for RNN @ 37827e3736e5735709c5a100e0f3a59ad4ac0398.
# Includes source-anchor fixes, periodic snapshot sealing, transactional apply,
# relative-action trajectory validation, and year-held-out split regression tests.
# Run from repository root:
#   python PV_experiments_rnn_pipeline_fix_20261217.py --check
#   python PV_experiments_rnn_pipeline_fix_20261217_final.py --apply
# This patch does not change policy observations, Weather-GRU inputs, reward,
# PV simulator, NSRDB/PVLib integration, or the SAC optimization algorithm.

from __future__ import annotations
import argparse
import ast
import os
import re
import shutil
import sys
import subprocess
import stat
import tempfile
from pathlib import Path

PATCH_ID = "pv_rnn_pipeline_fix_20261217"
EXPECTED_COMMIT = "37827e3736e5735709c5a100e0f3a59ad4ac0398"


def replace_once(source, old, new, label):
    if old == new:
        raise RuntimeError(f"{label}: refusing a no-op source replacement")
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected one source anchor, found {count}")
    return source.replace(old, new, 1)


def replace_function(source, name, replacement):
    pattern = re.compile(rf"(?m)^def {re.escape(name)}\s*\(")
    found = list(pattern.finditer(source))
    if len(found) != 1:
        raise RuntimeError(f"{name}: expected one top-level function, found {len(found)}")
    start = found[0].start()
    tail = source[found[0].end():]
    nxt = re.search(r"(?m)^(?:def|class)\s+\w+\s*[\(:]", tail)
    end = found[0].end() + nxt.start() if nxt else len(source)
    return source[:start] + replacement.rstrip() + "\n\n\n" + source[end:].lstrip("\n")


def read(root, rel):
    path = root / rel
    if not path.is_file():
        raise FileNotFoundError(f"Required source file is missing: {rel}")
    return path.read_text(encoding="utf-8")


def build_changes(root):
    changes = {}

    # Native SB3: add a read-only twin-Q disagreement diagnostic. No loss,
    # gradient, optimizer, action, replay or network parameter is changed.
    rel = "SB3_workspace/policy.py"
    s = read(root, rel)
    s = replace_once(s,
        "'train/critic_grad_norm': 'critic_grad_norm',\n        'train/actor_grad_norm': 'actor_grad_norm',",
        "'train/critic_grad_norm': 'critic_grad_norm',\n"
        "        'train/actor_grad_norm': 'actor_grad_norm',\n"
        "        'train/q_disagreement': 'q_disagreement',",
        "EpisodeLogger metric registry")
    s = replace_once(s,
        "'critic_grad_norms': [], 'actor_grad_norms': []}",
        "'critic_grad_norms': [], 'actor_grad_norms': [], 'q_disagreement': None}",
        "SAC trace initialization")
    s = replace_once(s,
        '''        def observe_critic(_module, _inputs, output):
            trace = active[0]
            if trace is not None and trace['q'] is None:
                trace['q'] = minimum_twin_q(output)
''',
        '''        def observe_critic(_module, _inputs, output):
            trace = active[0]
            if trace is not None and trace['q'] is None:
                trace['q'] = minimum_twin_q(output)
                if not isinstance(output, (tuple, list)) or len(output) != 2:
                    raise RuntimeError('Expected exactly two SB3 critic heads')
                trace['q_disagreement'] = float(
                    (output[0].detach() - output[1].detach()).abs().mean().item())
''',
        "Twin-Q diagnostic hook")
    s = replace_once(s,
        "'critic_grad_norm', 'actor_grad_norm')}",
        "'critic_grad_norm', 'actor_grad_norm', 'q_disagreement')}",
        "SAC collected metric registry")
    s = replace_once(s,
        "or trace['q_next'] is None or trace['actor_std'] is None\n                    or not trace['critic_grad_norms']",
        "or trace['q_next'] is None or trace['actor_std'] is None\n"
        "                    or trace['q_disagreement'] is None\n"
        "                    or not trace['critic_grad_norms']",
        "SAC diagnostic contract")
    s = replace_once(s,
        "collected['actor_grad_norm'].append(float(np.mean(trace['actor_grad_norms'])))",
        "collected['actor_grad_norm'].append(float(np.mean(trace['actor_grad_norms'])))\n"
        "            collected['q_disagreement'].append(float(trace['q_disagreement']))",
        "SAC Q-disagreement aggregation")
    changes[rel] = s


    # SAC-only training-health plots; older logs remain readable.
    rel = "PV_experiments/representation/training.py"
    s = read(root, rel)
    helper = r'''
def _final_checkpoint_q_disagreement(cfg, seeds, root):
    """Measure Q1−Q2 disagreement on frozen validation policy states.

    This is a final-checkpoint diagnostic, not a historical training-time trace.
    It avoids changing the immutable SB3 training/runtime source.
    """
    import importlib
    import torch
    from PV_experiments.core import run_path, read_json
    from PV_experiments.representation.trajectories import load_physics_config
    from SAC_workspace.src.environment.environment import SACEnvironment
    mc = importlib.import_module("MBPO_workspace.workflows.09_monte_carlo_evaluate")
    from PV_experiments.single_day import evaluate
    phys = load_physics_config(cfg, root)
    rows = []
    for seed in seeds:
        run = run_path(cfg, "sac", seed, root)
        meta = read_json(run/"run_metadata.json")
        split = read_json(run/"scenario_split.json")
        agent = mc.load_policy(
            phys, "sac", run/"latest.pt", cfg["device"],
            expected_protocol_sha256=split["protocol_sha256"],
            expected_seed=seed, expected_epoch=cfg["epochs"],
            expected_sha=meta["final_checkpoint_sha256"])
        env = SACEnvironment(phys.sac.eval_env)
        try:
            for sid in split["validation_ids"]:
                _, _, states = evaluate(env, agent, sid, 0, "sac", trace=True)
                if len(states) != env.horizon:
                    raise ValueError(f"{sid}: incomplete final-checkpoint Q diagnostic states")
                observations = np.stack([row[0] for row in states]).astype(np.float32)
                actions = np.stack([row[1] for row in states]).astype(np.float32)
                with torch.no_grad():
                    q1, q2 = agent.model.critic(
                        torch.as_tensor(observations, dtype=torch.float32, device=agent.model.device),
                        torch.as_tensor(actions, dtype=torch.float32, device=agent.model.device))
                q1 = q1.detach().cpu().numpy().reshape(-1)
                q2 = q2.detach().cpu().numpy().reshape(-1)
                if not np.isfinite(np.r_[q1,q2]).all():
                    raise FloatingPointError("Nonfinite final-checkpoint twin-Q diagnostic")
                rows.append(dict(seed=int(seed),scenario_id=str(sid),
                    mean_abs_q_disagreement=float(np.mean(np.abs(q1-q2))),
                    q1_mean=float(np.mean(q1)),q2_mean=float(np.mean(q2)),
                    n_policy_steps=int(len(q1)),
                    units="SB3 scaled reward units; final checkpoint on deterministic validation states"))
        finally:
            env.close()
    return pd.DataFrame(rows)


def render_sac_optimizer_health(cfg,frames,seeds,root,figs,out):
    metrics = (
        ("entropy", "Policy entropy (nats)"),
        ("actor_std", "Mean pre-tanh actor standard deviation"),
        ("q_disagreement", "Mean absolute twin-Q disagreement"),
        ("actor_grad_norm", "Actor global gradient L2 norm"),
        ("critic_grad_norm", "Critic global gradient L2 norm"),
        ("q_mean", "Mean minimum twin-Q value"),
        ("target_mean", "Mean entropy-adjusted Bellman target"),
    )
    fig, axes = plt.subplots(4, 2, figsize=(11, 12), sharex=True)
    rows = []
    for ax, (field, label) in zip(axes.flat, metrics):
        curves, steps = [], None
        for seed in seeds:
            frame = frames["sac", seed]
            if field not in frame.columns:
                continue
            values = pd.to_numeric(frame[field], errors="coerce").rolling(
                25, min_periods=1).mean().to_numpy(float)
            x = finite(frame.env_steps)
            if not np.isfinite(values).any():
                continue
            if steps is None:
                steps = x
            elif not np.array_equal(steps, x):
                raise ValueError("SAC diagnostic step grids differ across seeds")
            curves.append(values)
            rows.extend(dict(seed=int(seed), env_steps=int(t), metric=field,
                             trailing_mean=float(v) if np.isfinite(v) else np.nan)
                        for t, v in zip(x, values))
        if curves:
            matrix = np.stack(curves)
            valid = np.isfinite(matrix).all(axis=0)
            mean = matrix[:, valid].mean(axis=0)
            sd = matrix[:, valid].std(axis=0, ddof=1) if matrix.shape[0] > 1 else None
            line(ax, steps[valid], mean, "sac", sd)
            ax.legend(fontsize=7)
        else:
            ax.text(.5, .5, "Not logged in these run files",
                    transform=ax.transAxes, ha="center", va="center")
        ax.set_ylabel(label)
        style(ax)
    axes[-1, 0].set_xlabel("Real simulator transitions")
    axes[-1, 1].set_visible(False)
    save_csv(out, "training_optimizer_health.csv", rows or [
        dict(seed=int(seed), env_steps=np.nan, metric="unavailable", trailing_mean=np.nan)
        for seed in seeds])
    figs.save(fig, "T03_sac_optimizer_health",
              "Are entropy, actor scale, twin critics and optimization gradients healthy?",
              "25-episode trailing means within seed, then mean ± sample SD across training seeds. Entropy, actor standard deviation and gradient norms are native SB3 diagnostics.",
              "episodes.csv")

    qframe = _final_checkpoint_q_disagreement(cfg,seeds,root)
    save_csv(out,"final_checkpoint_q_disagreement.csv",qframe)
    fig, ax = plt.subplots(figsize=(9,4.8))
    for seed, block in qframe.groupby("seed"):
        block = block.sort_values("scenario_id")
        ax.plot(np.arange(len(block)),block.mean_abs_q_disagreement,marker="o",
                label=f"Seed {seed}")
    ax.set(xlabel="Frozen validation day index",
           ylabel="Mean |Q1 − Q2| (SB3 scaled reward units)")
    style(ax);ax.legend()
    figs.save(fig,"T04_final_checkpoint_q_disagreement",
        "How far apart are the twin critics on final-checkpoint validation trajectories?",
        "Per-day mean absolute Q1−Q2 over deterministic policy states. This is explicitly a final-checkpoint diagnostic, not a reconstructed training-time curve.",
        "final_checkpoint_q_disagreement.csv")
'''
    s = replace_once(s, "def render_training(cfg,seeds,root,out):",
                     helper + "\n\ndef render_training(cfg,seeds,root,out):",
                     "SAC optimizer-health helper insertion")
    s = replace_once(s,
        "    if algorithms==['sac']:\n        figs.finish();return sources",
        "    if algorithms==['sac']:\n"
        "        render_sac_optimizer_health(cfg, frames, seeds, root, figs, out)\n"
        "        figs.finish();return sources",
        "SAC optimizer-health figure hook")
    s = replace_once(s,
        "note='Actor/critic losses require actual optimizer updates; entropy and gradient-norm legacy columns are not native measurements.'",
        "note='Standalone SAC entropy, actor standard deviation, twin-Q disagreement and pre-optimizer gradient norms are measured by the native SB3 instrumenter. Missing values before optimization or in legacy logs remain missing.'",
        "Optimizer status note")
    changes[rel] = s

    # New standalone-SAC multi-seed estimator and figures.
    new_statistics = r'''# Cross-training-seed statistics for standalone SAC.
# Seed SD is computed over independently trained policies, not weather draws.
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .common import Figures, save_csv, style, write_json

METHODS = ("sac", "astronomical", "fixed", "horizontal")
BASELINES = ("astronomical", "fixed", "horizontal")
LABELS = {"sac": "SAC", "astronomical": "Astronomical",
          "fixed": "Fixed", "horizontal": "Horizontal"}


def _sample_sd(values):
    values = np.asarray(values, dtype=float)
    return float(values.std(ddof=1)) if values.size > 1 else None


def _matrices(frame, days, draws, field):
    idx = frame.set_index(["scenario_id", "draw", "method"], verify_integrity=True)
    expected = pd.MultiIndex.from_product(
        [days, draws, METHODS], names=["scenario_id", "draw", "method"])
    if len(idx) != len(expected) or not idx.index.isin(expected).all():
        raise ValueError("Incomplete standalone day/draw/method grid")
    idx = idx.reindex(expected)
    result = {}
    for method in METHODS:
        block = idx.xs(method, level="method")
        a = block[field].unstack("draw").reindex(index=days, columns=draws).to_numpy(float)
        if a.shape != (len(days), len(draws)) or not np.isfinite(a).all():
            raise ValueError(f"Invalid {method}/{field} matrix")
        result[method] = a
    return result


def _compare_trace(reference, candidate, method, seed):
    a = reference[reference.method == method].sort_values(
        ["scenario_id", "step"]).reset_index(drop=True)
    b = candidate[candidate.method == method].sort_values(
        ["scenario_id", "step"]).reset_index(drop=True)
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        raise ValueError(f"Seed {seed}: {method} trace coverage differs")
    for col in a.columns:
        if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
            if not np.allclose(a[col].to_numpy(float), b[col].to_numpy(float),
                               rtol=1e-9, atol=1e-10, equal_nan=True):
                raise ValueError(f"Seed {seed}: deterministic {method} trace differs in {col}")
        elif not a[col].astype(str).equals(b[col].astype(str)):
            raise ValueError(f"Seed {seed}: deterministic {method} trace differs in {col}")


def render_multiseed_evaluation(daily_frames, trace_frames, seeds, stage, out):
    if len(daily_frames) != len(seeds) or len(trace_frames) != len(seeds) or len(seeds) < 2:
        raise ValueError("Multi-seed inputs do not match selected seeds")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    days = sorted(daily_frames[0].scenario_id.astype(str).unique())
    draws = sorted(int(x) for x in daily_frames[0].draw.unique())
    if len(days) < 2 or len(draws) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Need distinct seeds, at least two days and two weather draws")

    per_seed, paired_rows = [], []
    reference_weather, reference_baselines = None, {}
    reference_trace = trace_frames[0]
    for seed, daily, trace in zip(seeds, daily_frames, trace_frames):
        if sorted(daily.scenario_id.astype(str).unique()) != days:
            raise ValueError(f"Seed {seed}: historical-day grid differs")
        if sorted(int(x) for x in daily.draw.unique()) != draws:
            raise ValueError(f"Seed {seed}: draw grid differs")
        net = _matrices(daily, days, draws, "net_kwh")
        gross = _matrices(daily, days, draws, "gross_kwh")
        movement = _matrices(daily, days, draws, "movement_kwh")

        weather = (daily.drop_duplicates(["scenario_id", "draw"])
                   .set_index(["scenario_id", "draw"])["weather_sha256"].sort_index())
        if len(weather) != len(days) * len(draws):
            raise ValueError(f"Seed {seed}: duplicate or missing weather fingerprints")
        if reference_weather is None:
            reference_weather = weather
        elif not reference_weather.equals(weather):
            raise ValueError(f"Seed {seed}: weather fingerprints differ across seeds")

        for method in BASELINES:
            base = (daily[daily.method == method].set_index(["scenario_id", "draw"])
                    .sort_index()[["weather_sha256", "gross_kwh", "movement_kwh", "net_kwh",
                                   "initial_tilt_deg", "initial_azimuth_deg"]])
            if method not in reference_baselines:
                reference_baselines[method] = base
            else:
                ref = reference_baselines[method]
                if not ref.index.equals(base.index) or not ref.weather_sha256.equals(base.weather_sha256):
                    raise ValueError(f"Seed {seed}: {method} baseline grid/weather differs")
                for field in ("gross_kwh", "movement_kwh", "net_kwh",
                              "initial_tilt_deg", "initial_azimuth_deg"):
                    if not np.allclose(ref[field].to_numpy(float), base[field].to_numpy(float),
                                       rtol=0.0, atol=1e-10):
                        raise ValueError(f"Seed {seed}: deterministic {method} baseline differs in {field}")
            _compare_trace(reference_trace, trace, method, seed)

        for method in METHODS:
            a = net[method]
            day_means = a.mean(axis=1)
            per_seed.append(dict(seed=int(seed), method=method,
                mean_gross_kwh=float(gross[method].mean()),
                mean_movement_kwh=float(movement[method].mean()),
                mean_net_kwh=float(a.mean()),
                between_day_sd_kwh=float(day_means.std(ddof=1)) if len(days) > 1 else None,
                within_day_rms_weather_sd_kwh=float(np.sqrt(a.var(axis=1, ddof=1).mean())),
                n_historical_days=len(days), draws_per_day=len(draws)))
        for baseline in BASELINES:
            delta = net["sac"] - net[baseline]
            day_means = delta.mean(axis=1)
            per_seed.append(dict(seed=int(seed), method=f"sac_minus_{baseline}",
                mean_gross_kwh=None, mean_movement_kwh=None, mean_net_kwh=float(delta.mean()),
                between_day_sd_kwh=float(day_means.std(ddof=1)) if len(days) > 1 else None,
                within_day_rms_weather_sd_kwh=float(np.sqrt(delta.var(axis=1, ddof=1).mean())),
                n_historical_days=len(days), draws_per_day=len(draws)))
            for di, sid in enumerate(days):
                for ri, draw in enumerate(draws):
                    paired_rows.append(dict(seed=int(seed), scenario_id=sid, draw=int(draw),
                        baseline=baseline, sac_net_kwh=float(net["sac"][di, ri]),
                        baseline_net_kwh=float(net[baseline][di, ri]),
                        paired_difference_kwh=float(delta[di, ri])))

    seed_table = pd.DataFrame(per_seed)
    save_csv(out, "multi_seed_by_seed.csv", seed_table)
    save_csv(out, "paired_day_draw_differences.csv", pd.DataFrame(paired_rows))
    summary_rows = []
    for method, block in seed_table.groupby("method", sort=False):
        for metric in ("mean_gross_kwh", "mean_movement_kwh", "mean_net_kwh",
                       "between_day_sd_kwh", "within_day_rms_weather_sd_kwh"):
            values = pd.to_numeric(block[metric], errors="coerce").dropna().to_numpy(float)
            if values.size:
                summary_rows.append(dict(stage=stage, method=method, metric=metric,
                    mean_across_training_seeds=float(values.mean()),
                    sample_sd_across_training_seeds=_sample_sd(values),
                    n_training_seeds=int(values.size), n_historical_days=len(days),
                    draws_per_day=len(draws)))
    save_csv(out, "multi_seed_summary.csv", pd.DataFrame(summary_rows))

    figs = Figures(out)
    order = list(METHODS)
    means, sds = [], []
    for method in order:
        values = seed_table.loc[seed_table.method == method, "mean_net_kwh"].to_numpy(float)
        means.append(float(values.mean()))
        sds.append(_sample_sd(values))
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(x, means, width=.62, alpha=.8)
    if len(seeds) > 1:
        ax.errorbar(x, means, yerr=np.asarray(sds, float), fmt="none",
                    color="black", capsize=4)
    ax.set(xticks=x, xticklabels=[LABELS[m] for m in order],
           ylabel="Mean net energy (kWh / historical day)")
    style(ax)
    figs.save(fig, "MS01_net_energy_across_training_seeds",
        "How does final net energy vary across independently trained SAC policies?",
        "Mean of seed-level equal-day/equal-draw means; error bars are sample SD across training seeds, not confidence intervals.",
        "multi_seed_by_seed.csv")

    gain_methods = [f"sac_minus_{m}" for m in BASELINES]
    gain_means, gain_sds = [], []
    for method in gain_methods:
        values = seed_table.loc[seed_table.method == method, "mean_net_kwh"].to_numpy(float)
        gain_means.append(float(values.mean()))
        gain_sds.append(_sample_sd(values))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(len(gain_methods))
    ax.axhline(0., color="black", linewidth=.8)
    ax.bar(x, gain_means, width=.62, alpha=.8)
    if len(seeds) > 1:
        ax.errorbar(x, gain_means, yerr=np.asarray(gain_sds, float), fmt="none",
                    color="black", capsize=4)
    ax.set(xticks=x, xticklabels=[f"SAC − {LABELS[m]}" for m in BASELINES],
           ylabel="Paired net-energy difference (kWh / day)")
    style(ax)
    figs.save(fig, "MS02_paired_gains_across_training_seeds",
        "Does SAC improve net energy against each paired baseline across seeds?",
        "Matched day/draw differences are formed before averaging within each seed; error bars are sample SD across seed-level means.",
        "paired_day_draw_differences.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, metric, title, ylabel in (
        (axes[0], "within_day_rms_weather_sd_kwh", "Within-day weather uncertainty",
         "RMS sample SD across weather draws (kWh/day)"),
        (axes[1], "between_day_sd_kwh", "Between-day variability",
         "Sample SD across historical-day means (kWh/day)")):
        values, errors = [], []
        for method in order:
            block = seed_table[seed_table.method == method][metric].dropna().to_numpy(float)
            values.append(float(block.mean()))
            errors.append(_sample_sd(block))
        x = np.arange(len(order))
        ax.bar(x, values, width=.62, alpha=.8)
        if len(seeds) > 1:
            ax.errorbar(x, values, yerr=np.asarray(errors, float), fmt="none",
                        color="black", capsize=4)
        ax.set(xticks=x, xticklabels=[LABELS[m] for m in order],
               title=title, ylabel=ylabel)
        style(ax)
    figs.save(fig, "MS03_weather_uncertainty_vs_day_variability",
        "Are weather-realization uncertainty and historical-day variability kept separate?",
        "Within-day RMS sample SD is computed across weather draws for each seed/day; between-day SD is computed across day means. Error bars show sample SD across training seeds.",
        "multi_seed_by_seed.csv")
    figs.finish()
    write_json(out / "multi_seed_report_notes.json", dict(
        stage=stage, seeds=[int(x) for x in seeds], days=days, draws_per_day=len(draws),
        baseline_consistency_verified=True, weather_fingerprint_consistency_verified=True,
        paired_differences_preserved=True,
        note="Seed SD is descriptive, not a confidence interval. Within-day weather SD and between-day SD are separate estimands. No annual extrapolation."))
    return dict(n_seeds=len(seeds), n_days=len(days), draws_per_day=len(draws))
'''
    stat_path = root / "PV_experiments/representation/standalone_statistics.py"
    if stat_path.exists() and stat_path.read_text(encoding="utf-8") != new_statistics:
        raise RuntimeError("standalone_statistics.py already exists with different content")
    changes["PV_experiments/representation/standalone_statistics.py"] = new_statistics


    # Standalone SAC: prove periodic final-checkpoint evaluation equals MC draw 0.
    rel = "PV_experiments/standalone_sac.py"
    s = read(root, rel)
    s = replace_once(s,
        "    if cfg.get('algorithms') != ['sac']:\n        raise ValueError('Expected managed standalone SAC experiment')\n",
        "    if cfg.get('algorithms') != ['sac']:\n        raise ValueError('Expected managed standalone SAC experiment')\n"
        "    from SAC_workspace.src.config.config import POLICY_OBSERVATION_MODE, configured_policy_encoder\n"
        "    if POLICY_OBSERVATION_MODE != cfg.get('policy_observation_mode'):\n"
        "        raise ValueError('Set PV_POLICY_OBSERVATION_MODE to the frozen experiment mode before reporting')\n"
        "    if configured_policy_encoder(POLICY_OBSERVATION_MODE) != cfg.get('policy_encoder'):\n"
        "        raise ValueError('Set PV_POLICY_ENCODER to the frozen experiment encoder before reporting')\n",
        "Frozen policy mode and encoder verification")
    periodic_helper = r'''
def _validate_periodic_consistency(run_dir, meta, split, daily, stage, days):
    if stage not in ("smoke", "validation") or run_dir is None:
        return
    import csv
    import numpy as np
    import pandas as pd
    from mbpo.audit_support import digest, sha_file
    from mbpo.audit_release import check_snapshot
    run_dir = Path(run_dir)
    directory = run_dir / "periodic_evaluation"
    required = ("evaluation_days.csv", "evaluations.csv", "evaluation_references.csv")
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        raise ValueError("Periodic validation artifacts are missing: " + ", ".join(missing))
    periodic = pd.read_csv(directory / "evaluation_days.csv", dtype={"scenario_id": str})
    aggregate = pd.read_csv(directory / "evaluations.csv")
    references = pd.read_csv(directory / "evaluation_references.csv", dtype={"scenario_id": str})
    def raw_rows(filename):
        with (directory / filename).open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))
    all_day_rows = raw_rows("evaluation_days.csv")
    all_aggregate_rows = raw_rows("evaluations.csv")
    final_epoch = int(meta["final_epoch"])
    final_day_rows = [row for row in all_day_rows if int(row["epoch"]) == final_epoch]
    final_aggregate_rows = [row for row in all_aggregate_rows if int(row["epoch"]) == final_epoch]
    final = periodic[periodic.epoch.astype(int) == final_epoch]
    if (len(final) != len(meta["validation_scenario_ids"]) or
            set(final.scenario_id.astype(str)) != set(meta["validation_scenario_ids"]) or
            final.scenario_id.duplicated().any()):
        raise ValueError("Final periodic evaluation does not cover the frozen validation days")
    if (not (final.env_steps.astype(int) == int(meta["final_env_steps"])).all() or
            not (final.seed.astype(int) == int(meta["seed"])).all() or
            set(final.algorithm.astype(str)) != {"sac"}):
        raise ValueError("Final periodic validation identity differs from the completed SAC run")
    final = final.set_index("scenario_id", verify_integrity=True)
    references = references.set_index("scenario_id", verify_integrity=True)
    if set(references.index.astype(str)) != set(meta["validation_scenario_ids"]):
        raise ValueError("Periodic baseline references do not cover the frozen validation days")
    indexed = daily.set_index(["scenario_id", "draw", "method"], verify_integrity=True)
    for sid in days:
        mc = indexed.loc[(sid, 0, "sac")]
        pe = final.loc[sid]
        for mc_key, pe_key in (("gross_kwh", "gross_energy_kwh"),
                               ("movement_kwh", "movement_cost_kwh"),
                               ("net_kwh", "net_energy_kwh")):
            if not np.isclose(float(mc[mc_key]), float(pe[pe_key]), rtol=1e-8, atol=1e-10):
                raise ValueError(f"{sid}: final periodic SAC and MC draw-zero {mc_key} differ")
        ref = references.loc[sid]
        for method, prefix in (("fixed", "fixed"), ("astronomical", "dual_axis")):
            mc_base = indexed.loc[(sid, 0, method)]
            for mc_key, ref_key in (("gross_kwh", f"{prefix}_gross_energy_kwh"),
                                    ("movement_kwh", f"{prefix}_movement_cost_kwh"),
                                    ("net_kwh", f"{prefix}_net_energy_kwh")):
                if not np.isclose(float(mc_base[mc_key]), float(ref[ref_key]),
                                  rtol=1e-8, atol=1e-10):
                    raise ValueError(f"{sid}: periodic {method} reference and MC draw-zero {mc_key} differ")
    if len(final_aggregate_rows) != 1:
        raise ValueError("Final periodic aggregate row is missing or duplicated")
    marker_path = directory / f"complete_{final_epoch:05d}.json"
    snapshot_path = run_dir / "policy_snapshots" / (
        f"sac_seed{int(meta['seed'])}_epoch{final_epoch:05d}.pt")
    if not marker_path.is_file() or not snapshot_path.is_file():
        raise ValueError("Final periodic completion marker or policy snapshot is missing")
    expected_marker = dict(
        epoch=final_epoch,
        env_steps=int(meta["final_env_steps"]),
        days=digest(final_day_rows),
        aggregate=digest(final_aggregate_rows),
        snapshot_sha256=sha_file(snapshot_path),
    )
    if read_json(marker_path) != expected_marker:
        raise ValueError("Final periodic completion marker does not authenticate the raw rows/snapshot")
    check_snapshot(
        snapshot_path, "sac", int(meta["seed"]), final_epoch,
        int(meta["final_env_steps"]), int(final_aggregate_rows[0]["updates"]),
        meta["config_sha256"], meta["scenario_protocol_sha256"],
        meta["resolved_mdp_sha256"])
    if stage == "validation":
        final_aggregate = aggregate[aggregate.epoch.astype(int) == final_epoch]
        if len(final_aggregate) != 1:
            raise ValueError("Final periodic aggregate row is missing or duplicated")
        periodic_mean = float(final.net_energy_kwh.mean())
        mc_sac = daily[(daily.method == "sac") & (daily.draw.astype(int) == 0)]
        mc_mean = float(mc_sac.net_kwh.mean())
        if (not np.isclose(periodic_mean, float(final_aggregate.iloc[0].mean_net_energy_kwh),
                           rtol=1e-8, atol=1e-10) or
                not np.isclose(periodic_mean, mc_mean, rtol=1e-8, atol=1e-10)):
            raise ValueError("Final periodic aggregate and MC draw-zero aggregate differ")
'''
    s = replace_once(s, "def validate_tables(out, meta, split, stage, draws):",
                     periodic_helper + "\n\ndef validate_tables(out, meta, split, stage, draws, run_dir=None):",
                     "Periodic/MC consistency helper and signature")
    s = replace_once(s, "    return daily, trace\n\n\ndef sealed_data(",
                     "    _validate_periodic_consistency(run_dir, meta, split, daily, stage, days)\n"
                     "    return daily, trace\n\n\ndef sealed_data(",
                     "Periodic/MC consistency invocation")
    s = replace_once(s, "return validate_tables(out,meta,split,stage,count)",
                     "return validate_tables(out,meta,split,stage,count,run_dir=run)",
                     "Sealed-data periodic consistency")
    s = replace_once(s,
        "        if args.mode=='test' and not args.dry_run:\n            sealed_data(cfg,seed,'smoke',root,verified)",
        "        if args.mode=='test' and not args.dry_run:\n"
        "            # A full frozen validation evaluation is mandatory before opening test.\n"
        "            require_full_validation(cfg,seed,root,verified)",
        "Final test requires completed full validation")
    s = replace_once(s,
        "            validate_tables(out,meta,split,args.mode,draws)",
        "            validate_tables(out,meta,split,args.mode,draws,run_dir=run)",
        "Evaluation manager periodic consistency")
    changes[rel] = s

    s = replace_once(s, "def evaluate_managed(args, cfg, seeds, root):",
                     '\ndef require_full_validation(cfg,seed,root,verified,minimum_draws=100):\n    daily,trace=sealed_data(cfg,seed,"validation",root,verified)\n    seal=read_json(evaluation_dir(cfg,"validation",seed,root)/"manager_provenance.json")\n    draws=int(seal["identity"]["draws_per_day"])\n    if draws < int(minimum_draws):\n        raise ValueError(\n            f"Seed {seed}: final test is blocked until full validation has at least "\n            f"{minimum_draws} common weather draws per day; found {draws}")\n    return daily,trace\n\n\ndef evaluate_managed(args, cfg, seeds, root):',
                     "Full-validation gate helper")
    # Cross-seed summary is produced alongside per-seed evaluation figures.
    # This function is replaced below after the standalone trajectory collector
    # is installed; for now it adds the mandatory seed-level aggregation.
    rel = "PV_experiments/standalone_sac.py"
    s = changes[rel]
    # We replace the whole manager function with a multi-seed-aware version.
    manager = r'''
def represent_managed(args,cfg,seeds,root):
    from .representation.common import new_output,collection_session,sha,write_json
    from .representation.training import render_training,render_learning
    from .representation.standalone_statistics import render_multiseed_evaluation
    from .scientific_checks import report_inventory
    from .representation.trajectories import collect_standalone,render_standalone_rich
    validate_name(args.tag)
    validate_name(args.trajectory_tag)
    verified={seed:verify_seed(cfg,seed,root) for seed in seeds}
    if args.stage=="test":
        if not args.confirm_test:
            raise ValueError("Use --confirm-test for held-out reporting")
        for seed in seeds:
            require_full_validation(cfg,seed,root,verified[seed])

    rich=experiment_dir(cfg,root)/"representation_trajectories"/args.stage/f"{args.scope}_{args.trajectory_tag}"
    if args.kind=="collect":
        target=rich
        if args.dry_run:
            print("Standalone Weather-GRU trajectory collection:",target)
            return
        with collection_session(target) as out:
            collect_standalone(cfg,seeds,args.stage,args.scope,root,out)
            atomic_json(out/"representation_manifest.json",dict(
                schema=1,algorithm="standalone_sac",seeds=seeds,stage=args.stage,
                scope=args.scope,kind="collect",
                trajectory_manifest_sha256=sha(out/"trajectory_manifest.json")))
        print("Collection ready:",target)
        return

    allowed=("all","dataset","training","learning","evaluation","trajectories")
    if args.kind not in allowed:
        raise ValueError("Unsupported standalone SAC representation kind")
    kinds=("dataset","training","learning","evaluation") if args.kind=="all" else (args.kind,)
    if args.kind=="all" and args.with_trajectories:
        kinds=tuple(kinds)+("trajectories",)
    elif args.with_trajectories:
        raise ValueError("--with-trajectories is only used with --kind all")
    if "trajectories" in kinds and not (rich/"trajectory_manifest.json").is_file():
        raise FileNotFoundError(f"Rich trajectory collection is missing: {rich}. Run --kind collect first.")

    shared={(v[1]["scenario_protocol_sha256"],v[1]["resolved_mdp_sha256"],
             v[1]["shared_sac_config_sha256"]) for v in verified.values()}
    if len(shared)!=1:
        raise ValueError("SAC seeds differ in protocol, physics or configuration")
    target=experiment_dir(cfg,root)/"representation"/args.stage/f"{args.kind}_{args.tag}"
    if args.dry_run:
        print("Standalone SAC representation:",target,"kinds:",kinds)
        if "trajectories" in kinds:
            print("Rich trajectory source:",rich,"scope:",args.scope)
        return

    with new_output(target) as out:
        sources={}
        all_daily,all_trace=[],[]
        if "dataset" in kinds:
            from .representation.dataset import read_dataset,render_dataset
            from .representation.trajectories import load_physics_config
            frame,profiles,fingerprint=read_dataset(
                load_physics_config(cfg,root),verified[seeds[0]][2])
            for run,_,_ in verified.values():
                resolved=read_json(run/"resolved_mdp.json")
                if any(resolved.get(k)!=v for k,v in fingerprint.items()):
                    raise ValueError("Dataset identity differs from sealed training run")
            d=out/"dataset";d.mkdir()
            render_dataset(frame,profiles,d,fingerprint)
            sources["dataset"]=fingerprint
        if "training" in kinds:
            d=out/"training";d.mkdir()
            sources["training"]=render_training(cfg,seeds,root,d)
        if "learning" in kinds:
            d=out/"learning";d.mkdir()
            sources["learning"]=render_learning(cfg,seeds,root,d)
        if "evaluation" in kinds:
            for seed in seeds:
                daily,trace=sealed_data(cfg,seed,args.stage,root,verified[seed])
                d=out/"evaluation"/f"seed{seed}";d.mkdir(parents=True)
                render_evaluation(daily,trace,d)
                all_daily.append(daily);all_trace.append(trace)
                p=evaluation_dir(cfg,args.stage,seed,root)
                sources[f"seed{seed}_evaluation"]={
                    f:sha(p/f) for f in (*FILES,"manager_provenance.json")}
            d=out/"evaluation"/"multi_seed";d.mkdir(parents=True)
            sources["multi_seed_evaluation"]=render_multiseed_evaluation(
                all_daily,all_trace,seeds,args.stage,d)
        if "trajectories" in kinds:
            # Revalidate the sealed MC inputs even when the report only renders a cached rich collection.
            expected_rich_sources={}
            for seed in seeds:
                sealed_data(cfg,seed,args.stage,root,verified[seed])
                folder=evaluation_dir(cfg,args.stage,seed,root)
                for filename in (*FILES,"manager_provenance.json"):
                    expected_rich_sources[f"seed{seed}/{filename}"]=sha(folder/filename)
            d=out/"trajectories";d.mkdir(parents=True)
            render_standalone_rich(rich,seeds,args.stage,args.scope,d,
                                   expected_sources=expected_rich_sources)
            sources["rich_trajectory_manifest_sha256"]=sha(rich/"trajectory_manifest.json")

        code=[
            "PV_experiments/represent.py","PV_experiments/standalone_sac.py",
            "PV_experiments/core.py","PV_experiments/compatibility.py","PV_experiments/scientific_checks.py",
            "PV_experiments/representation/common.py",
            "PV_experiments/representation/statistics.py",
            "PV_experiments/representation/motion_diagnostics.py",
            "PV_experiments/representation/training.py",
            "PV_experiments/representation/standalone_statistics.py",
            "PV_experiments/representation/dataset.py",
            "PV_experiments/representation/trajectories.py",
            "SB3_workspace/policy.py",
            "SAC_workspace/src/training/experiment_protocol.py",
            "SAC_workspace/src/evaluation/plots.py",
            "SAC_workspace/src/evaluation/time_axis.py",
            "SAC_workspace/src/evaluation/stratified_statistics.py",
        ]
        write_json(out/"representation_manifest.json",dict(
            schema=2,experiment=cfg["name"],stage=args.stage,seeds=seeds,
            kinds=list(kinds),scope=args.scope if "trajectories" in kinds else None,
            sources=sources,
            policy_observation_mode=cfg["policy_observation_mode"],
            policy_encoder=cfg.get("policy_encoder"),
            policy_observation_shape=cfg.get("policy_observation_shape"),
            representation_code_sha256={f:sha(root/f) for f in code},
            output_sha256=report_inventory(out),
            note=("No observation/state/observability changes. Per-seed MC results are retained; "
                  "multi-seed SD is computed over independently trained policies. "
                  "Within-day weather uncertainty is separate from between-day SD.")))
    print("Published:",target)
'''
    s = replace_function(s, "represent_managed", manager)
    changes[rel] = s

    # Optional year-held-out split: the held-out source year is test-only.
    rel = "SAC_workspace/src/training/experiment_protocol.py"
    s = read(root, rel)
    s = replace_once(s,
        '            "protocol_version": PROTOCOL_VERSION,\n'
        '            "scenario_protocol_sha256": protocol["protocol_sha256"],',
        '            "protocol_version": protocol.get("protocol_version", PROTOCOL_VERSION),\n'
        '            "scenario_protocol_sha256": protocol["protocol_sha256"],',
        "Year-held-out protocol label in periodic manifest")
    year_builder = r'''
def build_year_heldout_protocol_from_rows(
    rows: list[dict], *, manifest_sha256: str, heldout_year: int,
    split_seed: int = 2026, validation_days_per_month: int = 1,
    preferred_validation_ids=(), evaluation_interval_episodes: int = 50,
    target_fraction: float = 0.90, sustain_checkpoints: int = 2,
    bootstrap_replicates: int = 2000,
) -> dict:
    # Train/validate on all non-held-out years; test only on the held-out year.
    import datetime as _dt
    if type(heldout_year) is not int:
        raise ValueError("heldout_year must be an integer source year")
    year = heldout_year
    by_id = {}
    for raw in rows:
        row = dict(raw)
        source_year = int(row.get("source_year", row.get("year")))
        month, day = int(row["month"]), int(row["day"])
        _dt.date(source_year, month, day)
        sid = str(row.get("scenario_id") or row.get("id") or
                  f"{source_year:04d}-{month:02d}-{day:02d}")
        if sid in by_id:
            raise ValueError(f"Duplicate scenario ID in year-held-out manifest: {sid}")
        row.update(scenario_id=sid, source_year=source_year, month=month)
        by_id[sid] = row
    if not by_id:
        raise ValueError("Empty scenario manifest")
    heldout = [row for row in by_id.values() if row["source_year"] == year]
    development = [row for row in by_id.values() if row["source_year"] != year]
    if not heldout or not development:
        raise ValueError(f"Held-out year {year} or development years are absent")
    heldout_months = {int(row["month"]) for row in heldout}
    if heldout_months != set(range(1, 13)):
        missing = sorted(set(range(1, 13)) - heldout_months)
        raise ValueError(f"Held-out year {year} lacks calendar-month coverage: {missing}")
    dev_ids = {row["scenario_id"] for row in development}
    preferred = [str(x) for x in preferred_validation_ids if str(x) in dev_ids]
    dev = build_scenario_protocol_from_rows(
        development, manifest_sha256=manifest_sha256, split_seed=split_seed,
        validation_days_per_month=validation_days_per_month,
        test_days_per_month=1, preferred_validation_ids=preferred,
        evaluation_interval_episodes=evaluation_interval_episodes,
        target_fraction=target_fraction, sustain_checkpoints=sustain_checkpoints,
        bootstrap_replicates=bootstrap_replicates)
    train_ids = sorted(list(dev["train_ids"]) + list(dev["test_ids"]))
    validation_ids = list(dev["validation_ids"])
    test_ids = sorted(row["scenario_id"] for row in heldout)
    if any(not any(int(by_id[sid]["month"]) == month for sid in train_ids)
           for month in range(1, 13)):
        raise ValueError("Year-held-out development data must retain at least one TRAIN day in every month")
    if any(not any(int(by_id[sid]["month"]) == month for sid in validation_ids)
           for month in range(1, 13)):
        raise ValueError("Year-held-out development data must retain at least one VALIDATION day in every month")
    all_ids = set(by_id)
    if (set(train_ids) & set(validation_ids) or set(train_ids) & set(test_ids)
            or set(validation_ids) & set(test_ids)
            or set(train_ids) | set(validation_ids) | set(test_ids) != all_ids):
        raise RuntimeError("Year-held-out split is not disjoint and exhaustive")
    try:
        from mbpo.env.nsrdb_weather import scenario_row_weight
        weights = np.asarray([scenario_row_weight(by_id[sid]) for sid in train_ids], dtype=float)
    except ImportError:
        def fallback_weight(row):
            for key in ("probability", "weight", "sample_weight"):
                if row.get(key) is None:
                    continue
                try:
                    value = float(row[key])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value) and value >= 0.0:
                    return value
            return 1.0
        weights = np.asarray([fallback_weight(by_id[sid]) for sid in train_ids], dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Year-held-out training weights must be finite and nonnegative")
    if weights.sum() <= 0:
        weights = np.ones(len(train_ids), dtype=float)
    weights = weights / weights.sum()
    body = {
        "protocol_version": "pv_nsrdb_year_heldout_v1",
        "split_strategy": "year_heldout",
        "heldout_year": year,
        "development_years": sorted({row["source_year"] for row in development}),
        "split_seed": int(split_seed),
        "manifest_sha256": str(manifest_sha256),
        "validation_days_per_month": int(validation_days_per_month),
        "test_days_per_month": 0,
        "preferred_validation_ids": preferred,
        "evaluation_interval_episodes": int(evaluation_interval_episodes),
        "target_fraction": float(target_fraction),
        "sustain_checkpoints": int(sustain_checkpoints),
        "bootstrap_replicates": int(bootstrap_replicates),
        "train_ids": train_ids,
        "validation_ids": validation_ids,
        "test_ids": test_ids,
        "train_source_years": [int(by_id[sid]["source_year"]) for sid in train_ids],
        "validation_source_years": [int(by_id[sid]["source_year"]) for sid in validation_ids],
        "test_source_years": [int(by_id[sid]["source_year"]) for sid in test_ids],
        "train_probabilities": [float(x) for x in weights],
        "month_counts": {
            str(month): {
                "train": sum(int(by_id[sid]["month"]) == month for sid in train_ids),
                "validation": sum(int(by_id[sid]["month"]) == month for sid in validation_ids),
                "test": sum(int(by_id[sid]["month"]) == month for sid in test_ids),
            } for month in range(1, 13)},
        "heldout_year_test_days": len(test_ids),
    }
    body["protocol_sha256"] = canonical_json_sha256(body)
    return body
'''
    s = replace_once(s, "def build_scenario_protocol(manifest_path: str | Path, protocol_config: dict) -> dict:",
                     year_builder + "\n\ndef build_scenario_protocol(manifest_path: str | Path, protocol_config: dict) -> dict:",
                     "Year-held-out protocol builder")
    s = replace_function(s, "build_scenario_protocol", r'''
def build_scenario_protocol(manifest_path: str | Path, protocol_config: dict) -> dict:
    from mbpo.env.nsrdb_weather import load_scenario_manifest
    manifest_path = Path(manifest_path).resolve()
    manifest = load_scenario_manifest(manifest_path)
    common = dict(
        manifest_sha256=file_sha256(manifest_path),
        split_seed=int(protocol_config.get("split_seed", 2026)),
        validation_days_per_month=int(protocol_config.get("validation_days_per_month", 1)),
        preferred_validation_ids=protocol_config.get("preferred_validation_ids", ()),
        evaluation_interval_episodes=int(protocol_config.get("evaluation_interval_episodes", 50)),
        target_fraction=float(protocol_config.get("target_fraction", 0.90)),
        sustain_checkpoints=int(protocol_config.get("sustain_checkpoints", 2)),
        bootstrap_replicates=int(protocol_config.get("bootstrap_replicates", 2000)),
    )
    heldout_env = os.environ.get("PV_YEAR_HELDOUT_YEAR")
    if heldout_env is not None:
        try:
            heldout_year = int(heldout_env)
        except (TypeError, ValueError) as exc:
            raise ValueError("PV_YEAR_HELDOUT_YEAR must be an integer source year") from exc
        if str(heldout_year) != str(heldout_env).strip():
            raise ValueError("PV_YEAR_HELDOUT_YEAR must be a canonical integer")
        body = build_year_heldout_protocol_from_rows(
            manifest["scenarios"], heldout_year=heldout_year, **common)
    else:
        body = build_scenario_protocol_from_rows(
            manifest["scenarios"],
            test_days_per_month=int(protocol_config.get("test_days_per_month", 2)),
            **common)
    return configure_training_blocks(body, protocol_config.get("training_blocks"))
''')
    s = replace_once(s,
        '"evaluation_protocol_version": PROTOCOL_VERSION,',
        '"evaluation_protocol_version": protocol.get("protocol_version", PROTOCOL_VERSION),',
        "Run metadata protocol version")
    changes[rel] = s

    rel = "PV_experiments/core.py"
    s = read(root, rel)
    s = replace_once(s,
        "    cfg=read_json(path)\n    if cfg.get('schema')!=SCHEMA",
        "    cfg=read_json(path)\n"
        "    heldout_year=cfg.get('year_heldout_year')\n"
        "    if heldout_year is not None and type(heldout_year) is not int:\n"
        "        raise ValueError('Frozen held-out year must be an integer')\n"
        "    if heldout_year is None:\n"
        "        os.environ.pop('PV_YEAR_HELDOUT_YEAR',None)\n"
        "    else:\n"
        "        os.environ['PV_YEAR_HELDOUT_YEAR']=str(int(heldout_year))\n"
        "    expected_strategy='year_heldout' if heldout_year is not None else 'month_stratified'\n"
        "    if cfg.get('scenario_split_strategy',expected_strategy)!=expected_strategy:\n"
        "        raise ValueError('Frozen scenario split strategy is inconsistent')\n"
        "    if heldout_year is not None and cfg.get('algorithms',['sac','mbpo'])!=['sac']:\n"
        "        raise ValueError('Year-held-out generalization is currently standalone-SAC only')\n"
        "    if cfg.get('schema')!=SCHEMA",
        "Load frozen year-held-out experiment context")
    s = replace_once(s,
        "    algorithms=None,policy_observation_mode=None):",
        "    algorithms=None,policy_observation_mode=None,year_heldout_year=None):",
        "Initialize experiment year-heldout argument")
    s = replace_once(s,
        "    path=config_path(name,root)\n    requested=sorted(seeds) if seeds is not None else None",
        "    path=config_path(name,root)\n"
        "    if year_heldout_year is not None:\n"
        "        if type(year_heldout_year) is not int or algorithms!=['sac']:\n"
        "            raise ValueError('Year-held-out split requires an integer year and standalone SAC')\n"
        "        os.environ['PV_YEAR_HELDOUT_YEAR']=str(year_heldout_year)\n"
        "    elif not path.exists():\n"
        "        os.environ.pop('PV_YEAR_HELDOUT_YEAR',None)\n"
        "    requested=sorted(seeds) if seeds is not None else None",
        "Initialize year-heldout environment")
    s = replace_once(s,
        "        cfg=load_experiment(name,root)\n        if cfg.get('algorithms',['sac','mbpo'])!=algorithms",
        "        cfg=load_experiment(name,root)\n"
        "        if year_heldout_year is not None and cfg.get('year_heldout_year')!=year_heldout_year:\n"
        "            raise ValueError('Frozen held-out year differs; use the original year or a new experiment name')\n"
        "        if cfg.get('algorithms',['sac','mbpo'])!=algorithms",
        "Existing experiment heldout-year immutability")
    s = replace_once(s,
        "        'seeds':seeds,'epochs':epochs,'device':device or 'cpu',",
        "        'seeds':seeds,'epochs':epochs,'device':device or 'cpu',\n"
        "        'scenario_split_strategy':'year_heldout' if year_heldout_year is not None else 'month_stratified',\n"
        "        'year_heldout_year':year_heldout_year,",
        "Freeze year-heldout split in experiment manifest")
    changes[rel] = s

    rel = "PV_experiments/train.py"
    s = read(root, rel)
    s = replace_once(s,
        "        root=root,dry_run=dry_run,**selection)",
        "        root=root,dry_run=dry_run,\n"
        "        year_heldout_year=getattr(args,'year_heldout',None),**selection)",
        "Pass held-out year to immutable experiment")
    s = replace_once(s,
        "    p.add_argument('--epochs',type=int,default=None,help='Default on first run: 2000; frozen thereafter')",
        "    p.add_argument('--epochs',type=int,default=None,help='Default on first run: 2000; frozen thereafter')\n"
        "    p.add_argument('--year-heldout',type=int,default=None,\n"
        "                   help='Optional standalone-SAC generalization experiment: exclude this NSRDB source year from training/validation and use all its days only for final test')",
        "Training CLI year-heldout option")
    changes[rel] = s

    rel = "PV_experiments/standalone_sac.py"
    s = changes[rel]
    s = replace_once(s,
        "    partitions = [set(split[k+'_ids']) for k in ('train', 'validation', 'test')]\n",
        "    partitions = [set(split[k+'_ids']) for k in ('train','validation','test')]\n"
        "    if cfg.get('year_heldout_year') is not None and (split.get('split_strategy') != 'year_heldout' or int(split.get('heldout_year',-1)) != int(cfg['year_heldout_year'])):\n"
        "        raise ValueError('Frozen experiment and scenario split disagree on held-out year')\n"
        "    if cfg.get('year_heldout_year') is None and split.get('split_strategy') == 'year_heldout':\n"
        "        raise ValueError('Year-held-out scenario split requires a frozen held-out year in experiment config')\n"
        "    if split.get('split_strategy') == 'year_heldout':\n"
        "        heldout_year = int(split['heldout_year'])\n"
        "        for ids_key, years_key in (('train_ids','train_source_years'), ('validation_ids','validation_source_years'), ('test_ids','test_source_years')):\n"
        "            ids, years = split.get(ids_key), split.get(years_key)\n"
        "            if not isinstance(ids, list) or not isinstance(years, list) or len(years) != len(ids):\n"
        "                raise ValueError(f'Missing source-year provenance for {ids_key}')\n"
        "        if any(int(y) == heldout_year for y in split['train_source_years'] + split['validation_source_years']):\n"
        "            raise ValueError('Held-out source year leaked into training or validation')\n"
        "        if not split['test_ids'] or any(int(y) != heldout_year for y in split['test_source_years']):\n"
        "            raise ValueError('Final test partition is not exactly the held-out source year')\n",
        "Verify held-out year leakage")
    changes[rel] = s


    # Rich trajectories: correct the relative-action contract and expose the
    # Weather-GRU temporal evaluation wrapper through Recorder delegation.
    rel = "PV_experiments/representation/trajectories.py"
    s = read(root, rel)
    recorder = r'''
class Recorder:
    # Observation-only adapter; delegates the full Gymnasium interface.
    def __init__(self, env, method):
        self.env = env
        self.method = method
        self.records = []
        self.info = []

    def __getattr__(self, name):
        # TemporalEvaluationEnv/PVEnv need spaces, horizon and reset/step
        # attributes from the physical environment while recording is active.
        return getattr(self.env, name)

    @property
    def unwrapped(self):
        return self.env.unwrapped

    @property
    def horizon(self):
        return self.env.horizon

    def reset(self, *args, **kwargs):
        self.records = []
        self.info = []
        obs = self.env.reset(*args, **kwargs)
        u = self.unwrapped
        self.pose = (float(u.tilt), float(u.azimuth))
        return obs

    def step(self, action):
        u = self.unwrapped
        previous = (float(u.tilt), float(u.azimuth))
        a = finite(action)
        if a.shape != (2,) or (np.abs(a) > 1.0).any():
            raise ValueError("Invalid normalized relative action")
        if self.method in ("fixed_no_motion", "fixed"):
            check_close(a, hold_action(*previous), "Fixed baseline hold action")
        if self.method in ("sun_tracking", "astronomical"):
            sp = u._solar_position(u.current_time)
            if sp.zenith >= 90:
                expected = hold_action(*previous)
            else:
                from mbpo.env.pvlib_physics import dual_axis_tracking_targets
                target_tilt, target_azimuth = dual_axis_tracking_targets(
                    float(sp.zenith), float(sp.azimuth))
                expected = action_for_target_orientation(
                    previous[0], previous[1], float(target_tilt), float(target_azimuth),
                    max_delta_tilt_deg=u.max_delta_tilt,
                    max_delta_azimuth_deg=u.max_delta_azimuth)
            check_close(a, expected, "Astronomical relative target command", atol=1e-6)
        if self.method == "horizontal":
            expected = action_for_target_orientation(
                previous[0], previous[1], 0.0, self.pose[1],
                max_delta_tilt_deg=u.max_delta_tilt,
                max_delta_azimuth_deg=u.max_delta_azimuth)
            check_close(a, expected, "Horizontal relative target command", atol=1e-6)

        obs, reward, done, info = self.env.step(action)
        if info.get("action_semantics") != ACTION_SEMANTICS:
            raise ValueError("Physical transition used an unexpected action contract")
        dt, da = float(info["delta_tilt_deg"]), float(info["delta_azimuth_deg"])
        tilt, az = float(info["tilt"]), float(info["azimuth"])
        if not (0 <= tilt <= 90 and AZIMUTH_MIN_DEG <= az <= AZIMUTH_MAX_DEG):
            raise ValueError("Panel orientation outside valid domain")
        target_tilt, target_azimuth, expected_dt, expected_da = target_orientation_from_action(
            previous[0], previous[1], a,
            max_delta_tilt_deg=u.max_delta_tilt,
            max_delta_azimuth_deg=u.max_delta_azimuth)
        check_close([dt, da], [expected_dt, expected_da], "Executed relative displacement")
        check_close([tilt, az], [target_tilt, target_azimuth],
                    "Relative action-to-pose mapping", atol=1e-5)
        seconds = abs(dt)/u.slew_rate_tilt_deg_s + abs(da)/u.slew_rate_azimuth_deg_s
        if seconds > CLOCK.control_dt_s + 1e-7:
            raise ValueError("Sequential actuator time exceeds interval")
        cost = u.movement_penalty*u.actuator_power_w*seconds/JOULES_PER_KWH
        if u.movement_cost_mode != "geometry":
            raise ValueError("Nonphysical movement cost mode")
        check_close(info["movement_cost"], cost, "Actuator energy", atol=1e-10)
        check_close(info["energy_kwh"], info["interval_mean_power_w"]*CLOCK.kwh_per_w,
                    "Physical power integration", atol=1e-10)
        check_close(reward, info["energy_kwh"]-cost, "Net reward", atol=1e-10)
        if self.method in ("fixed_no_motion", "fixed"):
            check_close([tilt, az, dt, da, cost], [*self.pose, 0, 0, 0],
                        "Fixed pose and cost", atol=3e-6)
        self.records.append([
            info["interval_mean_power_w"], info["energy_kwh"], cost, reward,
            tilt, az, a[0], a[1], dt, da, info["poa_global"],
            info["cell_temperature_c"], info["power_dc_w"], seconds])
        self.info.append(dict(info))
        return obs, reward, done, info
'''
    start = s.find("class Recorder:")
    end = s.find("\n\ndef oracle_from_weather", start)
    if start < 0 or end < 0:
        raise RuntimeError("Recorder class boundaries were not found")
    s = s[:start] + recorder.rstrip() + s[end:]
    s = replace_once(s,
        "phys=load_physics_config(cfg,root); days=data['days'] if scope=='full' else representative_days(data['days']);M=data['draws'];\n"
        "    plan=dict(schema=3,stage=stage,scope=scope,days=days,draws=M,seeds=data['seeds'],fields=list(FIELDS),weather_fields=list(WEATHER),oracle_fields=list(ORACLE_FIELDS),methods=list(METHODS),action_semantics=ACTION_SEMANTICS,clock_contract=CLOCK.contract(),sources=data['sources'],collector_sha256=sha(Path(__file__)))",
        "phys=load_physics_config(cfg,root); days=data['days'] if scope=='full' else representative_days(data['days']);M=data['draws'];\n"
        "    probe=SACEnvironment(phys.sac.eval_env)\n"
        "    try:\n"
        "        action_scales=dict(max_delta_tilt_deg=float(probe.unwrapped.max_delta_tilt),max_delta_azimuth_deg=float(probe.unwrapped.max_delta_azimuth))\n"
        "    finally: probe.close()\n"
        "    initial_pose_deg=[30.0,180.0]\n"
        "    plan=dict(schema=4,stage=stage,scope=scope,days=days,draws=M,seeds=data['seeds'],fields=list(FIELDS),weather_fields=list(WEATHER),oracle_fields=list(ORACLE_FIELDS),methods=list(METHODS),action_semantics=ACTION_SEMANTICS,action_scales=action_scales,initial_pose_deg=initial_pose_deg,clock_contract=CLOCK.contract(),sources=data['sources'],collector_sha256=sha(Path(__file__)))",
        "Paired trajectory action-scale provenance")
    s = replace_once(s,
        "actuator_parameters=dict(power_w=float(u.actuator_power_w),tilt_rate_deg_s=float(u.slew_rate_tilt_deg_s),azimuth_rate_deg_s=float(u.slew_rate_azimuth_deg_s),cost_gain=float(u.movement_penalty)))",
        "actuator_parameters=dict(power_w=float(u.actuator_power_w),tilt_rate_deg_s=float(u.slew_rate_tilt_deg_s),azimuth_rate_deg_s=float(u.slew_rate_azimuth_deg_s),cost_gain=float(u.movement_penalty),max_delta_tilt_deg=float(u.max_delta_tilt),max_delta_azimuth_deg=float(u.max_delta_azimuth)))",
        "Persist actuator and action scales")
    s = replace_once(s,
        "fixed_pose_deg=[30,180],action_semantics=ACTION_SEMANTICS,actuator_parameters=audits[0]['actuator_parameters']",
        "fixed_pose_deg=[30,180],initial_pose_deg=initial_pose_deg,action_semantics=ACTION_SEMANTICS,action_scales=action_scales,actuator_parameters=audits[0]['actuator_parameters']",
        "Persist action scales in baseline audit")
    s = replace_once(s,
        "required={'schema':3,'stage':stage,'scope':scope,'days':days,'draws':M,'seeds':data['seeds'],'fields':list(FIELDS),'weather_fields':list(WEATHER),'oracle_fields':list(ORACLE_FIELDS),'methods':list(METHODS),'action_semantics':ACTION_SEMANTICS,'clock_contract':CLOCK.contract(),'sources':data['sources']}",
        "required={'schema':4,'stage':stage,'scope':scope,'days':days,'draws':M,'seeds':data['seeds'],'fields':list(FIELDS),'weather_fields':list(WEATHER),'oracle_fields':list(ORACLE_FIELDS),'methods':list(METHODS),'action_semantics':ACTION_SEMANTICS,'action_scales':m.get('action_scales'),'initial_pose_deg':m.get('initial_pose_deg'),'clock_contract':CLOCK.contract(),'sources':data['sources']}",
        "Rich representation manifest contract")
    old_action_checks = '''        check_close(raw[...,4],45*(raw[...,6]+1),'Stored absolute tilt target',atol=1e-7)
        check_close(raw[...,5],180+135*raw[...,7],'Stored absolute azimuth target',atol=1e-7)
        start_b=np.concatenate([np.full_like(raw[:,:,:1,4],30.),raw[:,:,:-1,4]],axis=2)
        start_g=np.concatenate([np.full_like(raw[:,:,:1,5],180.),raw[:,:,:-1,5]],axis=2)
        check_close(raw[...,8],raw[...,4]-start_b,'Stored signed tilt displacement',atol=1e-7)
        check_close(raw[...,9],raw[...,5]-start_g,'Stored signed azimuth displacement',atol=1e-7)
'''
    new_action_checks = '''        scales=manifest.get('action_scales') or {}
        if set(scales)!={'max_delta_tilt_deg','max_delta_azimuth_deg'}:
            raise ValueError('Rich trajectory is missing the actual relative-action scales')
        initial=manifest.get('initial_pose_deg')
        if not isinstance(initial,list) or len(initial)!=2:
            raise ValueError('Rich trajectory is missing its initial physical pose')
        start_b=np.concatenate([np.full_like(raw[:,:,:1,4],float(initial[0])),raw[:,:,:-1,4]],axis=2)
        start_g=np.concatenate([np.full_like(raw[:,:,:1,5],float(initial[1])),raw[:,:,:-1,5]],axis=2)
        target_b,target_g,expected_dt,expected_da=target_orientation_from_action(
            start_b,start_g,raw[...,6:8],
            max_delta_tilt_deg=float(scales['max_delta_tilt_deg']),
            max_delta_azimuth_deg=float(scales['max_delta_azimuth_deg']))
        check_close(raw[...,4],target_b,'Stored relative-action tilt target',atol=1e-7)
        check_close(raw[...,5],target_g,'Stored relative-action azimuth target',atol=1e-7)
        check_close(raw[...,8],expected_dt,'Stored executed tilt displacement',atol=1e-7)
        check_close(raw[...,9],expected_da,'Stored executed azimuth displacement',atol=1e-7)
'''
    s = replace_once(s, old_action_checks, new_action_checks, "Replace obsolete absolute-action validation")
    s = replace_once(s,
        "('Absolute normalized tilt coordinate','Absolute normalized azimuth coordinate','Absolute executed tilt (deg)','Absolute executed azimuth (deg)')",
        "('Magnitude of normalized relative tilt command','Magnitude of normalized relative azimuth command','Absolute executed tilt (deg)','Absolute executed azimuth (deg)')",
        "Correct action magnitude plot labels")
    s = replace_once(s, "set_ylabel('Normalized tilt command')",
                     "set_ylabel('Normalized relative tilt command')",
                     "Correct tilt action plot label")
    s = replace_once(s, "ylabel='Normalized azimuth command'",
                     "ylabel='Normalized relative azimuth command'",
                     "Correct azimuth action plot label")
    s = replace_once(s,
        "Commands timestamped at decision time; normalized absolute tilt and azimuth targets, not executed angles.",
        "Commands timestamped at decision time; normalized relative movement requests in [-1,1], scaled by persisted per-step tilt/azimuth limits. They are not absolute orientation targets.",
        "Correct action figure interpretation")
    standalone_trajectory_code = r'''
STANDALONE_METHODS = ("sac", "astronomical", "fixed", "horizontal")
STANDALONE_LABELS = {
    "sac": "SAC",
    "astronomical": "Astronomical",
    "fixed": "Fixed",
    "horizontal": "Horizontal",
}


def collect_standalone(cfg, seeds, stage, scope, root, out):
    """Collect rich SAC/baseline trajectories through the exact Weather-GRU evaluator."""
    from PV_experiments.standalone_sac import verify_seed, sealed_data, evaluation_dir, FILES
    from PV_experiments.core import run_path
    from SAC_workspace.src.environment.environment import SACEnvironment
    from PV_experiments.single_day import evaluate
    mc = importlib.import_module("MBPO_workspace.workflows.09_monte_carlo_evaluate")

    verified = {seed: verify_seed(cfg, seed, root) for seed in seeds}
    splits = [verified[seed][2] for seed in seeds]
    if any(split["protocol_sha256"] != splits[0]["protocol_sha256"] for split in splits[1:]):
        raise ValueError("Standalone trajectory seeds use different frozen partitions")

    data_by_seed = {}
    days_by_seed = []
    draws_by_seed = []
    source_hashes = {}
    for seed in seeds:
        daily, trace = sealed_data(cfg, seed, stage, root, verified[seed])
        data_by_seed[seed] = (daily, trace)
        days_by_seed.append(sorted(daily.scenario_id.astype(str).unique()))
        draws_by_seed.append(sorted(int(x) for x in daily.draw.unique()))
        folder = evaluation_dir(cfg, stage, seed, root)
        for filename in (*FILES, "manager_provenance.json"):
            source_hashes[f"seed{seed}/{filename}"] = sha(folder/filename)
    if any(days != days_by_seed[0] for days in days_by_seed[1:]):
        raise ValueError("Standalone trajectory seeds use different evaluation days")
    if any(draws != draws_by_seed[0] for draws in draws_by_seed[1:]):
        raise ValueError("Standalone trajectory seeds use different Monte Carlo budgets")
    reference_weather = None
    reference_baselines = {}
    for seed in seeds:
        daily, _ = data_by_seed[seed]
        weather = (daily.drop_duplicates(["scenario_id", "draw"])
                   .set_index(["scenario_id", "draw"])["weather_sha256"].sort_index())
        if reference_weather is None:
            reference_weather = weather
        elif not reference_weather.equals(weather):
            raise ValueError(f"Seed {seed}: weather fingerprints differ across rich-trajectory seeds")
        for method in ("astronomical", "fixed", "horizontal"):
            baseline = (daily[daily.method == method].set_index(["scenario_id", "draw"])
                        .sort_index()[["gross_kwh", "movement_kwh", "net_kwh",
                                       "initial_tilt_deg", "initial_azimuth_deg"]])
            if method not in reference_baselines:
                reference_baselines[method] = baseline
            else:
                reference = reference_baselines[method]
                if not reference.index.equals(baseline.index):
                    raise ValueError(f"Seed {seed}: {method} baseline coverage differs")
                for field in baseline.columns:
                    if not np.allclose(reference[field].to_numpy(float),
                                       baseline[field].to_numpy(float), rtol=0.0, atol=1e-10):
                        raise ValueError(f"Seed {seed}: deterministic {method} baseline differs in {field}")
    all_days, draws = days_by_seed[0], draws_by_seed[0]
    if len(draws) < 2:
        raise ValueError("Rich Monte Carlo collection requires at least two draws")
    days = all_days if scope == "full" else representative_days(all_days)

    phys = load_physics_config(cfg, root)
    probe = SACEnvironment(phys.sac.eval_env)
    try:
        action_scales = dict(
            max_delta_tilt_deg=float(probe.unwrapped.max_delta_tilt),
            max_delta_azimuth_deg=float(probe.unwrapped.max_delta_azimuth))
        if probe.horizon != CLOCK.horizon or probe.unwrapped.randomize_initial_orientation:
            raise ValueError("Unexpected horizon or randomized evaluation pose")
    finally:
        probe.close()
    initial_pose_deg = [30.0, 180.0]
    plan = dict(
        schema=1, algorithm="standalone_sac", stage=stage, scope=scope,
        days=days, draws=len(draws), draw_ids=draws, seeds=list(seeds),
        methods=list(STANDALONE_METHODS), fields=list(FIELDS),
        weather_fields=list(WEATHER), oracle_fields=list(ORACLE_FIELDS),
        action_semantics=ACTION_SEMANTICS, action_scales=action_scales,
        initial_pose_deg=initial_pose_deg, clock_contract=CLOCK.contract(),
        sources=source_hashes, collector_sha256=sha(Path(__file__)))
    plan_path, progress_path = out/"collection_plan.json", out/"collection_progress.json"
    if plan_path.exists():
        if read_json(plan_path) != plan:
            raise ValueError("Existing standalone trajectory inputs/code changed; choose a new trajectory tag")
    else:
        if any(out.iterdir()):
            raise ValueError("Unowned standalone trajectory output directory")
        atomic_json(plan_path, plan)

    files = read_json(progress_path) if progress_path.exists() else {}
    expected_files = {f"seed{seed}/{sid}.npz" for seed in seeds for sid in days}
    if not set(files).issubset(expected_files):
        raise ValueError("Unexpected standalone trajectory progress entry")
    for name, record in files.items():
        if sha(out/name) != record["sha256"]:
            raise ValueError(f"Corrupted completed standalone trajectory: {name}")
    if {p.relative_to(out).as_posix() for p in out.rglob("*.npz")} != set(files):
        raise ValueError("Unregistered partial standalone trajectory file")
    if (out/"trajectory_manifest.json").exists():
        final = read_json(out/"trajectory_manifest.json")
        if (set(files) != expected_files or final.get("files") != {k:v["sha256"] for k,v in files.items()}
                or any(final.get(key) != value for key, value in plan.items())
                or final.get("baseline_audit_sha256") != sha(out/"baseline_audit.json")):
            raise ValueError("Completed standalone trajectory manifest mismatch")
        print("Verified completed standalone trajectory collection; no replay needed.")
        return

    for seed in seeds:
        run, meta, split = verified[seed]
        daily, trace = data_by_seed[seed]
        daily_index = daily.set_index(["scenario_id", "draw", "method"], verify_integrity=True)
        agent = mc.load_policy(
            phys, "sac", run_path(cfg, "sac", seed, root)/"latest.pt", cfg["device"],
            expected_protocol_sha256=split["protocol_sha256"],
            expected_seed=seed, expected_epoch=cfg["epochs"],
            expected_sha=meta["final_checkpoint_sha256"])
        env = SACEnvironment(phys.sac.eval_env)
        try:
            if env.horizon != CLOCK.horizon or env.unwrapped.randomize_initial_orientation:
                raise ValueError("Unexpected standalone rich-collection horizon or initial pose")
            for sid in days:
                name = f"seed{seed}/{sid}.npz"
                if name in files:
                    print(f"SKIP verified standalone trajectory seed {seed} {sid}", flush=True)
                    continue
                raw = np.empty((len(draws), len(STANDALONE_METHODS), CLOCK.horizon, len(FIELDS)))
                weather = np.empty((len(draws), CLOCK.horizon, len(WEATHER)))
                oracle = np.empty((len(draws), CLOCK.horizon, len(ORACLE_FIELDS)))
                hashes, timestamps = [], None
                for draw_ix, draw in enumerate(draws):
                    paired_signature, paired_weather = None, None
                    for method_ix, method in enumerate(STANDALONE_METHODS):
                        recorder = Recorder(env, method)
                        summary, trace_rows, _ = evaluate(
                            recorder, agent if method == "sac" else None,
                            sid, draw, method, trace=True)
                        arr = finite(recorder.records)
                        if arr.shape != (CLOCK.horizon, len(FIELDS)):
                            raise ValueError("Incomplete standalone rich trajectory")
                        stamp = pd.DatetimeIndex(pd.to_datetime(
                            [row["timestamp_utc"] for row in trace_rows], utc=True))
                        if not stamp.equals(clock_grid(sid)):
                            raise ValueError("Standalone rich replay UTC grid mismatch")
                        signature = (
                            summary["weather_sha256"],
                            float(summary["initial_tilt_deg"]),
                            float(summary["initial_azimuth_deg"]),
                            tuple(stamp.isoformat()))
                        expected_hash = str(daily_index.loc[(sid, draw, method)]["weather_sha256"])
                        if signature[0] != expected_hash:
                            raise ValueError("Rich replay weather fingerprint differs from sealed MC")
                        check_close(signature[1:3], initial_pose_deg, "Standalone initial pose")
                        weather_rows = finite([[info[k] for k in WEATHER] for info in recorder.info])
                        if method_ix == 0:
                            paired_signature, paired_weather = signature, weather_rows
                            weather[draw_ix] = weather_rows
                            oracle[draw_ix] = oracle_from_weather(env.unwrapped, recorder.info)
                            hashes.append(expected_hash)
                            if timestamps is None:
                                timestamps = [t.isoformat() for t in stamp]
                        elif signature != paired_signature or not np.array_equal(weather_rows, paired_weather):
                            raise ValueError("Standalone controllers do not share identical weather/clock/pose")
                        energy = arr[:, 1:4].sum(axis=0)
                        expected_energy = daily_index.loc[(sid, draw, method)][
                            ["gross_kwh", "movement_kwh", "net_kwh"]].to_numpy(float)
                        check_close(energy, expected_energy, "Rich replay versus sealed daily MC", atol=1e-7)
                        raw[draw_ix, method_ix] = arr
                        if draw == 0:
                            saved = trace[(trace.scenario_id.astype(str) == sid) &
                                          (trace.draw.astype(int) == 0) &
                                          (trace.method == method)].sort_values("step")
                            if len(saved) != CLOCK.horizon:
                                raise ValueError("Sealed draw-zero trajectory trace is incomplete")
                            for raw_col, saved_col in (
                                (0, "interval_mean_power_w"), (1, "gross_kwh"),
                                (2, "movement_kwh"), (3, "net_kwh"),
                                (4, "tilt_deg"), (5, "azimuth_deg"),
                                (6, "action_tilt"), (7, "action_azimuth"),
                                (8, "delta_tilt_deg"), (9, "delta_azimuth_deg")):
                                check_close(arr[:, raw_col], saved[saved_col].to_numpy(float),
                                            f"Draw-zero sealed trace {method}/{saved_col}", atol=1e-8)
                if (oracle[:, None, :, 0] + np.maximum(
                        1e-5, 1e-7*np.abs(raw[:, :, :, 0])) < raw[:, :, :, 0]).any():
                    raise ValueError("Instantaneous gross oracle below feasible DC generation")
                target = out/name
                target.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp = tempfile.mkstemp(prefix=".trajectory-", dir=target.parent)
                try:
                    with os.fdopen(fd, "wb") as stream:
                        np.savez_compressed(
                            stream, raw=raw, weather=weather, oracle=oracle,
                            profile_sha256=np.asarray(hashes, dtype="U64"),
                            timestamps=np.asarray(timestamps, dtype="U40"))
                        stream.flush()
                        os.fsync(stream.fileno())
                    if target.exists():
                        raise FileExistsError(target)
                    os.replace(tmp, target)
                finally:
                    if os.path.exists(tmp):
                        os.unlink(tmp)
                u = env.unwrapped
                audit = dict(
                    max_actuator_seconds=float((
                        np.abs(raw[:, :, :, 8])/u.slew_rate_tilt_deg_s +
                        np.abs(raw[:, :, :, 9])/u.slew_rate_azimuth_deg_s).max()),
                    max_fixed_movement_kwh=float(raw[:, STANDALONE_METHODS.index("fixed"), :, 2].max()),
                    checked_feasible_steps=int(len(draws)*len(STANDALONE_METHODS)*CLOCK.horizon),
                    action_scales=action_scales,
                    actuator_parameters=dict(
                        power_w=float(u.actuator_power_w),
                        tilt_rate_deg_s=float(u.slew_rate_tilt_deg_s),
                        azimuth_rate_deg_s=float(u.slew_rate_azimuth_deg_s),
                        cost_gain=float(u.movement_penalty)))
                files[name] = dict(sha256=sha(target), audit=audit)
                atomic_json(progress_path, files)
                print(f"Collected standalone {stage} seed {seed} {sid} ({len(draws)} paired draws)", flush=True)
        finally:
            env.close()

    if set(files) != expected_files:
        raise ValueError("Incomplete standalone rich trajectory collection")
    audits = [record["audit"] for record in files.values()]
    if any(record["action_scales"] != action_scales for record in audits):
        raise ValueError("Action scales changed across standalone trajectory collection")
    atomic_json(out/"baseline_audit.json", dict(
        algorithm="standalone_sac", stage=stage, scope=scope, days=days,
        seeds=list(seeds), draws=len(draws), methods=list(STANDALONE_METHODS),
        initial_pose_deg=initial_pose_deg, action_semantics=ACTION_SEMANTICS,
        action_scales=action_scales, actuator_parameters=audits[0]["actuator_parameters"],
        max_actuator_seconds=max(x["max_actuator_seconds"] for x in audits),
        checked_feasible_steps=sum(x["checked_feasible_steps"] for x in audits),
        oracle="Instantaneous isotropic-POA/PVWatts gross upper reference; no movement or net-energy claim.",
        note="All SAC actions are normalized relative movement commands, not absolute orientation targets."))
    atomic_json(out/"trajectory_manifest.json", dict(
        **plan, files={k:v["sha256"] for k,v in files.items()},
        baseline_audit_sha256=sha(out/"baseline_audit.json"),
        note="Weather-GRU-aware deterministic policy replay on the original physical simulator."))


def load_standalone_rich_day(directory, manifest, seed, sid):
    name = f"seed{seed}/{sid}.npz"
    path = Path(directory)/name
    if sha(path) != manifest["files"][name]:
        raise ValueError("Standalone rich trajectory content changed")
    with np.load(path, allow_pickle=False) as archive:
        raw = finite(archive["raw"])
        weather = finite(archive["weather"])
        oracle = finite(archive["oracle"])
        hashes = list(archive["profile_sha256"])
        timestamps = list(archive["timestamps"])
    m = int(manifest["draws"])
    if (raw.shape != (m, len(STANDALONE_METHODS), CLOCK.horizon, len(FIELDS)) or
            weather.shape != (m, CLOCK.horizon, len(WEATHER)) or
            oracle.shape != (m, CLOCK.horizon, len(ORACLE_FIELDS))):
        raise ValueError("Standalone rich trajectory shape mismatch")
    if len(hashes) != m or len(timestamps) != CLOCK.horizon:
        raise ValueError("Standalone rich trajectory provenance shape mismatch")
    check_close(raw[:, :, :, 1] - raw[:, :, :, 2], raw[:, :, :, 3],
                "Standalone rich net-energy identity")
    check_close(raw[:, :, :, 0]*CLOCK.kwh_per_w, raw[:, :, :, 1],
                "Standalone rich power integration")
    initial = manifest["initial_pose_deg"]
    scales = manifest["action_scales"]
    start_b = np.concatenate([np.full_like(raw[:, :, :1, 4], float(initial[0])),
                              raw[:, :, :-1, 4]], axis=2)
    start_g = np.concatenate([np.full_like(raw[:, :, :1, 5], float(initial[1])),
                              raw[:, :, :-1, 5]], axis=2)
    target_b, target_g, dt, da = target_orientation_from_action(
        start_b, start_g, raw[:, :, :, 6:8],
        max_delta_tilt_deg=float(scales["max_delta_tilt_deg"]),
        max_delta_azimuth_deg=float(scales["max_delta_azimuth_deg"]))
    check_close(raw[:, :, :, 4], target_b, "Standalone stored relative tilt target", atol=1e-7)
    check_close(raw[:, :, :, 5], target_g, "Standalone stored relative azimuth target", atol=1e-7)
    check_close(raw[:, :, :, 8], dt, "Standalone stored tilt displacement", atol=1e-7)
    check_close(raw[:, :, :, 9], da, "Standalone stored azimuth displacement", atol=1e-7)
    if ((np.abs(raw[:, :, :, 6:8]) > 1.0).any() or
            (raw[:, :, :, 4] < 0).any() or (raw[:, :, :, 4] > 90).any() or
            (raw[:, :, :, 5] < AZIMUTH_MIN_DEG).any() or
            (raw[:, :, :, 5] > AZIMUTH_MAX_DEG).any() or
            (raw[:, :, :, 0] < -1e-10).any() or (raw[:, :, :, 1] < -1e-10).any() or
            (raw[:, :, :, 2] < -1e-10).any()):
        raise ValueError("Standalone trajectory outside bounded relative-action/energy contract")
    if ((weather[:, :, :3] < -1e-10).any() or (weather[:, :, 4] < -1e-10).any() or
            (weather[:, :, 5] < -1e-10).any() or (weather[:, :, 5] > 1.0+1e-8).any()):
        raise ValueError("Standalone trajectory contains invalid irradiance/wind/albedo")
    if (oracle[:, :, 0] + np.maximum(1e-5, 1e-7*np.abs(raw[:, :, :, 0])).max(axis=1)
            < raw[:, :, :, 0].max(axis=1)).any():
        raise ValueError("Stored instantaneous gross oracle is below feasible DC generation")
    return raw, weather, oracle


def render_standalone_rich(directory, seeds, stage, scope, out, *, expected_sources=None):
    directory = Path(directory)
    manifest = read_json(directory/"trajectory_manifest.json")
    plan = read_json(directory/"collection_plan.json")
    progress = read_json(directory/"collection_progress.json")
    if any(manifest.get(key) != value for key, value in plan.items()):
        raise ValueError("Standalone rich manifest differs from its frozen collection plan")
    if manifest.get("collector_sha256") != sha(Path(__file__)):
        raise ValueError("Standalone rich collector code changed; recollect trajectories")
    if expected_sources is not None and manifest.get("sources") != expected_sources:
        raise ValueError("Standalone rich collection no longer matches the sealed MC inputs")
    if manifest.get("files") != {key: value.get("sha256") for key, value in progress.items()}:
        raise ValueError("Standalone rich manifest differs from its committed collection progress")
    audit_path = directory/"baseline_audit.json"
    if not audit_path.is_file() or manifest.get("baseline_audit_sha256") != sha(audit_path):
        raise ValueError("Standalone rich baseline audit is missing or changed")
    baseline_audit = read_json(audit_path)
    for key in ("algorithm", "stage", "scope", "days", "seeds", "draws", "methods",
                "initial_pose_deg", "action_semantics", "action_scales"):
        expected_value = manifest.get(key)
        if baseline_audit.get(key) != expected_value:
            raise ValueError(f"Standalone rich baseline audit mismatch: {key}")
    days = list(manifest["days"])
    if (manifest.get("schema") != 1 or manifest.get("algorithm") != "standalone_sac" or
            manifest.get("stage") != stage or manifest.get("scope") != scope or
            manifest.get("seeds") != list(seeds) or
            manifest.get("methods") != list(STANDALONE_METHODS) or
            manifest.get("action_semantics") != ACTION_SEMANTICS):
        raise ValueError("Standalone rich collection is stale or incompatible")
    expected = {f"seed{seed}/{sid}.npz" for seed in seeds for sid in days}
    if set(manifest.get("files", {})) != expected:
        raise ValueError("Standalone rich collection coverage mismatch")

    out = Path(out)
    figs = Figures(out)
    moments, effort = {}, []
    selected = set(representative_days(days))
    response_clock = trajectory_clock("power_w")[0]
    action_clock = trajectory_clock("action_tilt")[0]
    action_scales = manifest["action_scales"]

    for sid in days:
        raw_by_seed, weather_ref, oracle_ref = [], None, None
        for seed in seeds:
            raw, weather, oracle = load_standalone_rich_day(directory, manifest, seed, sid)
            if weather_ref is None:
                weather_ref, oracle_ref = weather, oracle
            else:
                check_close(weather, weather_ref, "Weather across standalone training seeds")
                check_close(oracle, oracle_ref, "Oracle across standalone training seeds")
                check_close(raw[:, 1:], raw_by_seed[0][:, 1:],
                            "Deterministic physical baselines across training seeds", atol=1e-7)
            raw_by_seed.append(raw)
        raw_all = np.stack(raw_by_seed)  # seed × draw × method × step × field
        for method_ix, method in enumerate(STANDALONE_METHODS):
            p = raw_all[:, :, method_ix]
            values = {
                "power_w": p[:, :, :, 0],
                "cumulative_gross_kwh": np.cumsum(p[:, :, :, 1], axis=2),
                "cumulative_net_kwh": np.cumsum(p[:, :, :, 3], axis=2),
                "tilt_deg": p[:, :, :, 4],
                "azimuth_deg": p[:, :, :, 5],
                "action_tilt": p[:, :, :, 6],
                "action_azimuth": p[:, :, :, 7],
                "abs_action_tilt": np.abs(p[:, :, :, 6]),
                "abs_action_azimuth": np.abs(p[:, :, :, 7]),
            }
            for key, values_by_draw in values.items():
                moments.setdefault((method, key), []).append((
                    values_by_draw.mean(axis=1),
                    values_by_draw.std(axis=1, ddof=1)))
            for seed_ix, seed in enumerate(seeds):
                for draw_ix in range(raw_all.shape[1]):
                    path = raw_all[seed_ix, draw_ix, method_ix]
                    effort.append(dict(
                        seed=int(seed), scenario_id=sid, draw=draw_ix, method=method,
                        gross_kwh=float(path[:, 1].sum()),
                        movement_kwh=float(path[:, 2].sum()),
                        net_kwh=float(path[:, 3].sum()),
                        tilt_travel_deg=float(np.abs(path[:, 8]).sum()),
                        azimuth_travel_deg=float(np.abs(path[:, 9]).sum()),
                        diffuse_fraction=float(weather_ref[draw_ix, :, 2].sum() /
                            weather_ref[draw_ix, :, 1].sum())
                            if weather_ref[draw_ix, :, 1].sum() > 0 else np.nan))

        if sid in selected:
            path = raw_all[0, 0]
            fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
            for method_ix, method in enumerate(STANDALONE_METHODS):
                axes[0].plot(response_clock, path[method_ix, :, 0],
                             label=STANDALONE_LABELS[method])
                axes[1].plot(response_clock, path[method_ix, :, 4],
                             label=STANDALONE_LABELS[method])
                axes[2].plot(response_clock, path[method_ix, :, 5],
                             label=STANDALONE_LABELS[method])
            axes[0].set_ylabel("Interval-mean DC power (W)")
            axes[1].set_ylabel("Panel tilt (deg)")
            axes[2].set(ylabel="Mechanical azimuth (deg)",
                        xlabel="Response UTC hour (unwrapped)",
                        ylim=(AZIMUTH_MIN_DEG-5, AZIMUTH_MAX_DEG+5))
            for ax in axes:
                style(ax)
                ax.legend(ncol=2, fontsize=8)
            figs.save(fig, f"R01_daily_trajectory_{sid}",
                "How do SAC and physical baselines behave under the same weather realization?",
                "Seed-first, draw-zero physical trajectory; policy actions are applied to the original simulator.",
                f"seed{seeds[0]}/{sid}.npz")

            fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
            for method_ix, method in enumerate(STANDALONE_METHODS):
                axes[0].plot(action_clock, path[method_ix, :, 6],
                             label=STANDALONE_LABELS[method])
                axes[1].plot(action_clock, path[method_ix, :, 7],
                             label=STANDALONE_LABELS[method])
            axes[0].set_ylabel("Normalized relative tilt command")
            axes[1].set(ylabel="Normalized relative azimuth command",
                        xlabel="Decision UTC hour (unwrapped)")
            axes[0].set_ylim(-1.05, 1.05)
            axes[1].set_ylim(-1.05, 1.05)
            for ax in axes:
                style(ax)
                ax.legend(ncol=2, fontsize=8)
            figs.save(fig, f"R02_relative_actions_{sid}",
                "What normalized relative movement commands are requested?",
                f"Signed relative actions in [-1,1]; physical scales are {action_scales}. Commands are not absolute tilt/azimuth targets.",
                f"seed{seeds[0]}/{sid}.npz")

    statistic_rows = []
    for (method, key), day_pairs in moments.items():
        mu = np.stack([pair[0] for pair in day_pairs], axis=1)
        sd = np.stack([pair[1] for pair in day_pairs], axis=1)
        stats = from_day_moments(mu, sd, int(manifest["draws"]))
        times, basis = trajectory_clock(key)
        for step in range(CLOCK.horizon):
            statistic_rows.append(dict(
                method=method, quantity=key, step=step+1,
                utc_hour_unwrapped=float(times[step]), clock_basis=basis,
                n_days=len(days), n_seeds=len(seeds),
                **{name: float(value[step]) for name, value in stats.items()}))
    save_csv(out, "rich_curve_statistics.csv", statistic_rows)
    save_csv(out, "daily_effort.csv", pd.DataFrame(effort))

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for method in STANDALONE_METHODS:
        power = next(row for row in statistic_rows
                     if row["method"] == method and row["quantity"] == "power_w")
        block = [row for row in statistic_rows
                 if row["method"] == method and row["quantity"] == "power_w"]
        x = np.asarray([row["utc_hour_unwrapped"] for row in block])
        y = np.asarray([row["mean"] for row in block])
        sd = np.asarray([row["sd_total"] for row in block])
        axes[0].plot(x, y, label=STANDALONE_LABELS[method])
        axes[0].fill_between(x, y-sd, y+sd, alpha=.12)
        block = [row for row in statistic_rows
                 if row["method"] == method and row["quantity"] == "cumulative_net_kwh"]
        x = np.asarray([row["utc_hour_unwrapped"] for row in block])
        y = np.asarray([row["mean"] for row in block])
        sd = np.asarray([row["sd_total"] for row in block])
        axes[1].plot(np.r_[x[0]-CLOCK.control_dt_h, x], np.r_[0., y],
                     label=STANDALONE_LABELS[method])
        axes[1].fill_between(np.r_[x[0]-CLOCK.control_dt_h, x],
                             np.r_[0., y-sd], np.r_[0., y+sd], alpha=.12)
    axes[0].set_ylabel("Mean interval power (W)")
    axes[1].set(xlabel="UTC hour (unwrapped)", ylabel="Cumulative net energy (kWh)")
    for ax in axes:
        style(ax)
        ax.legend(ncol=2, fontsize=8)
    figs.save(fig, "R03_power_and_cumulative_net",
        "How do power and net energy accumulate over the evaluated day?",
        "Mean ± empirical seed/day/weather mixture SD; cumulative energy is integrated before aggregation.",
        "rich_curve_statistics.csv")

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for method in STANDALONE_METHODS:
        for ax, key, label in (
            (axes[0], "action_tilt", "Normalized relative tilt command"),
            (axes[1], "action_azimuth", "Normalized relative azimuth command")):
            block = [row for row in statistic_rows
                     if row["method"] == method and row["quantity"] == key]
            x = np.asarray([row["utc_hour_unwrapped"] for row in block])
            y = np.asarray([row["mean"] for row in block])
            sd = np.asarray([row["sd_total"] for row in block])
            ax.plot(x, y, label=STANDALONE_LABELS[method])
            ax.fill_between(x, y-sd, y+sd, alpha=.12)
            ax.set_ylabel(label)
    axes[1].set_xlabel("Decision UTC hour (unwrapped)")
    for ax in axes:
        ax.set_ylim(-1.05, 1.05)
        style(ax)
        ax.legend(ncol=2, fontsize=8)
    figs.save(fig, "R04_relative_action_statistics",
        "How variable are the signed relative movement commands?",
        "Mean ± empirical mixture SD of normalized relative actions; command coordinates are not absolute orientations.",
        "rich_curve_statistics.csv")
    figs.finish()
    write_json(out/"rich_scope.json", dict(
        algorithm="standalone_sac", stage=stage, scope=scope, days=days,
        seeds=list(seeds), draws=int(manifest["draws"]),
        action_semantics=ACTION_SEMANTICS, action_scales=action_scales,
        note="No changes to observation/state contract. Relative actions are validated with target_orientation_from_action."))

'''
    s = s.rstrip() + "\n\n" + standalone_trajectory_code.strip() + "\n"
    changes[rel] = s

    test_source = r'''
"""Regression tests for the optional year-held-out NSRDB protocol."""
from SAC_workspace.src.training.experiment_protocol import (
    build_year_heldout_protocol_from_rows,
    canonical_json_sha256,
)


def make_rows(years=(2019, 2020, 2021)):
    rows = []
    for year in years:
        for month in range(1, 13):
            for day in (1, 8, 15, 22):
                rows.append({
                    "scenario_id": f"custom-{year}-{month:02d}-{day:02d}",
                    "source_year": year,
                    "year": year,
                    "month": month,
                    "day": day,
                })
    return rows


def test_year_heldout_uses_all_heldout_rows_and_preserves_source_years():
    rows = make_rows()
    protocol = build_year_heldout_protocol_from_rows(
        rows, manifest_sha256="a" * 64, heldout_year=2021,
        split_seed=17, validation_days_per_month=1)
    heldout = {row["scenario_id"] for row in rows if row["source_year"] == 2021}
    assert protocol["split_strategy"] == "year_heldout"
    assert protocol["heldout_year"] == 2021
    assert set(protocol["test_ids"]) == heldout
    assert len(protocol["train_ids"]) == len(protocol["train_source_years"])
    assert len(protocol["validation_ids"]) == len(protocol["validation_source_years"])
    assert len(protocol["test_ids"]) == len(protocol["test_source_years"])
    assert set(protocol["train_source_years"]).isdisjoint({2021})
    assert set(protocol["validation_source_years"]).isdisjoint({2021})
    assert set(protocol["test_source_years"]) == {2021}
    assert set(protocol["train_ids"]).isdisjoint(protocol["validation_ids"])
    assert set(protocol["train_ids"]).isdisjoint(protocol["test_ids"])
    assert set(protocol["validation_ids"]).isdisjoint(protocol["test_ids"])
    assert abs(sum(protocol["train_probabilities"]) - 1.0) < 1e-12
    assert all(protocol["month_counts"][str(m)]["train"] > 0 for m in range(1, 13))
    body = dict(protocol)
    digest = body.pop("protocol_sha256")
    assert canonical_json_sha256(body) == digest
    assert protocol == build_year_heldout_protocol_from_rows(
        rows, manifest_sha256="a" * 64, heldout_year=2021,
        split_seed=17, validation_days_per_month=1)


def test_year_heldout_rejects_missing_calendar_month():
    rows = [row for row in make_rows() if not (row["source_year"] == 2021 and row["month"] == 2)]
    try:
        build_year_heldout_protocol_from_rows(
            rows, manifest_sha256="b" * 64, heldout_year=2021,
            split_seed=17, validation_days_per_month=1)
    except ValueError as exc:
        assert "calendar-month coverage" in str(exc)
    else:
        raise AssertionError("Expected missing held-out month to be rejected")
'''
    test_path = root / "SAC_workspace/tests/test_pv_year_heldout.py"
    if test_path.exists() and test_path.read_text(encoding="utf-8") != test_source:
        raise RuntimeError("test_pv_year_heldout.py already exists with different content")
    changes["SAC_workspace/tests/test_pv_year_heldout.py"] = test_source

    # Backward-compatible provenance: source changes in this patch are either
    # reporting-only or an opt-in split protocol. Existing frozen runs are
    # verified against the pre-patch source backups, not silently reclassified.
    compatibility_source = r'''from __future__ import annotations
from pathlib import Path
from mbpo.audit_support import runtime_identity, sha_file

PATCH_ID = "pv_rnn_pipeline_fix_20261217"
PATCHED_RUNTIME_FILES = (
    "SB3_workspace/policy.py",
    "PV_experiments/core.py",
    "PV_experiments/train.py",
    "SAC_workspace/src/training/experiment_protocol.py",
)


def legacy_file_sha(root, relative_path):
    backup = Path(root)/".pv_pipeline_patch_backups"/PATCH_ID/relative_path
    if not backup.is_file():
        return None
    return sha_file(backup)


def legacy_runtime_identity(root, kind="training"):
    identity = runtime_identity(root, kind)
    sources = identity.get("sources", {})
    for relative_path in PATCHED_RUNTIME_FILES:
        if relative_path in sources:
            digest = legacy_file_sha(root, relative_path)
            if digest is not None:
                sources[relative_path] = digest
    return identity


def runtime_identity_matches(saved, root, kind="training"):
    current = runtime_identity(root, kind)
    if saved == current:
        return "current"
    legacy = legacy_runtime_identity(root, kind)
    if saved == legacy:
        return "legacy"
    raise ValueError(f"Frozen {kind} runtime differs from both current and backed-up pre-patch sources")


def selected_runtime_identity(saved_training_runtime, root, kind="evaluation"):
    current_training = runtime_identity(root, "training")
    if saved_training_runtime == current_training:
        return runtime_identity(root, kind)
    legacy_training = legacy_runtime_identity(root, "training")
    if saved_training_runtime == legacy_training:
        return legacy_runtime_identity(root, kind)
    raise ValueError("Cannot select evaluation runtime for an unrecognized frozen training source")
'''
    compat_path = root / "PV_experiments/compatibility.py"
    if compat_path.exists() and compat_path.read_text(encoding="utf-8") != compatibility_source:
        raise RuntimeError("PV_experiments/compatibility.py already exists with different content")
    compatibility_path = root / "PV_experiments/compatibility.py"
    if compatibility_path.exists() and compatibility_path.read_text(encoding="utf-8") != compatibility_source:
        raise RuntimeError("compatibility.py already exists with different content")
    changes["PV_experiments/compatibility.py"] = compatibility_source

    rel = "PV_experiments/core.py"
    s = changes[rel]
    s = replace_once(s,
        "        if cfg.get('training_runtime')!=runtime_identity(root) or cfg.get('dataset_identity')!=dataset_identity(root):\n"
        "            raise ValueError('Experiment source/dataset changed; use a new experiment name')",
        "        from PV_experiments.compatibility import runtime_identity_matches\n"
        "        runtime_identity_matches(cfg['training_runtime'],root,'training')\n"
        "        if cfg.get('dataset_identity')!=dataset_identity(root):\n"
        "            raise ValueError('Experiment source/dataset changed; use a new experiment name')",
        "Preserve legacy frozen-run runtime verification")
    changes[rel] = s

    rel = "PV_experiments/standalone_sac.py"
    s = changes[rel]
    s = replace_once(s,
        "    from mbpo.audit_support import runtime_identity\n",
        "    from PV_experiments.compatibility import runtime_identity_matches\n",
        "Use backward-compatible training runtime verification")
    s = replace_once(s,
        "    if runtime_identity(root) != cfg['training_runtime']:\n        raise ValueError('Use the exact original training sources and dependencies')",
        "    runtime_identity_matches(cfg['training_runtime'],root,'training')",
        "Verify existing run against original source backup")
    s = replace_once(s,
        "    from mbpo.audit_support import sha_file, runtime_identity\n",
        "    from mbpo.audit_support import sha_file\n"
        "    from PV_experiments.compatibility import selected_runtime_identity\n",
        "Evaluation runtime compatibility import")
    s = replace_once(s,
        "                evaluation_runtime=runtime_identity(root, 'evaluation'),",
        "                evaluation_runtime=selected_runtime_identity(cfg['training_runtime'],root,'evaluation'),",
        "Use frozen-run-specific evaluation runtime identity")
    s = replace_once(s,
        "    expected = identity(cfg,seed,stage,count,root,meta)\n    require_evaluation_seal(out,expected)",
        "    expected = identity(cfg,seed,stage,count,root,meta)\n"
        "    saved_identity = seal.get('identity',{})\n"
        "    if saved_identity.get('adapter_sha256') != expected.get('adapter_sha256'):\n"
        "        from PV_experiments.compatibility import legacy_file_sha\n"
        "        legacy_adapter = legacy_file_sha(root,'PV_experiments/standalone_sac.py')\n"
        "        if legacy_adapter is None or saved_identity.get('adapter_sha256') != legacy_adapter:\n"
        "            raise ValueError('Evaluation adapter provenance is neither current nor the backed-up pre-patch version')\n"
        "        expected['adapter_sha256'] = legacy_adapter\n"
        "    require_evaluation_seal(out,expected)",
        "Accept only the backed-up legacy standalone evaluation adapter hash")
    changes[rel] = s

    return changes


PATCH_TARGET_FILES = (
    "SB3_workspace/policy.py",
    "PV_experiments/representation/training.py",
    "PV_experiments/standalone_sac.py",
    "SAC_workspace/src/training/experiment_protocol.py",
    "PV_experiments/core.py",
    "PV_experiments/train.py",
    "PV_experiments/representation/trajectories.py",
    "PV_experiments/single_day.py",
    "SB3_workspace/features.py",
    "SB3_workspace/env.py",
    "SAC_workspace/src/environment/environment.py",
    "SAC_workspace/src/config/config.py",
    "SAC_workspace/src/agents/sac_agent.py",
    "SAC_workspace/src/training/trainer.py",
    "MBPO_workspace/workflows/08_monte_carlo_train.py",
    "MBPO_workspace/workflows/09_monte_carlo_evaluate.py",
    "thermal6_mode_v2/evaluate_sac.py",
    "mbpo/env/simulation_clock.py",
    "mbpo/geometry10.py",
    "mbpo/env/interval_physics.py",
    "mbpo/env/baseline_contract.py",
    "mbpo/env/pv_tracking.py",
    "mbpo/env/pvlib_physics.py",
    "mbpo/audit_support.py",
    "mbpo/audit_release.py",
    "mbpo/env/nsrdb_weather.py",
    "PV_experiments/scientific_checks.py",
    "PV_experiments/represent.py",
    "PV_experiments/evaluate.py",
    "PV_experiments/representation/common.py",
    "PV_experiments/representation/statistics.py",
    "PV_experiments/representation/motion_diagnostics.py",
)


def _check_repository_pin(root, allow_nonpinned=False, allow_dirty=False):
    git_dir = root / ".git"
    if not git_dir.exists():
        print("Git metadata unavailable; exact source anchors and AST checks will be used.")
        return
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError("Could not determine repository HEAD; refusing an unverified patch target")
    head = result.stdout.strip()
    if head != EXPECTED_COMMIT and not allow_nonpinned:
        raise RuntimeError(
            f"Patch targets {EXPECTED_COMMIT}, but repository HEAD is {head}. "
            "Use --allow-nonpinned only after manually reviewing the branch diff.")
    if not allow_dirty:
        dirty = subprocess.run(
            ["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", *PATCH_TARGET_FILES],
            check=False)
        if dirty.returncode == 1:
            raise RuntimeError(
                "A patch target or required dependency has local changes. Commit/stash them, "
                "or use --allow-dirty only after reviewing the diff.")
        if dirty.returncode != 0:
            raise RuntimeError("Could not verify clean patch dependencies with git diff")


def _apply_transaction(root, changes):
    backup_root = root / ".pv_pipeline_patch_backups" / PATCH_ID
    if backup_root.exists():
        raise FileExistsError(
            f"Backup directory already exists: {backup_root}. Inspect it before retrying; backups are never overwritten.")
    prepared = {}
    original_exists = {}
    replaced = []
    backup_root.mkdir(parents=True, exist_ok=False)
    try:
        # Prepare every new file and every backup before replacing any target.
        for rel, content in changes.items():
            target = root / rel
            if target.is_symlink():
                raise RuntimeError(f"Refusing to replace symlink target: {rel}")
            if target.exists() and not target.is_file():
                raise RuntimeError(f"Expected a regular file at {rel}")
            original_exists[rel] = target.exists()
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                backup = backup_root / rel
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, backup)
                original_bytes = target.read_bytes()
                target_mode = stat.S_IMODE(target.stat().st_mode)
                if b"\r\n" in original_bytes:
                    content = content.replace("\r\n", "\n").replace("\n", "\r\n")
            else:
                target_mode = 0o644
            fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
                    stream.write(content)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.chmod(tmp_name, target_mode)
            except BaseException:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise
            prepared[rel] = Path(tmp_name)

        for rel in changes:
            target = root / rel
            os.replace(prepared[rel], target)
            replaced.append(rel)

        print(f"Applied {len(changes)} file change(s). Backups: {backup_root}")
    except BaseException as exc:
        rollback_errors = []
        for rel in reversed(replaced):
            target = root / rel
            try:
                if original_exists[rel]:
                    backup = backup_root / rel
                    fd, restore_name = tempfile.mkstemp(prefix=f".{target.name}.rollback.", dir=target.parent)
                    os.close(fd)
                    shutil.copy2(backup, restore_name)
                    os.replace(restore_name, target)
                else:
                    target.unlink(missing_ok=True)
            except BaseException as rollback_exc:
                rollback_errors.append(f"{rel}: {rollback_exc}")
        if rollback_errors:
            raise RuntimeError(
                f"Patch failed ({exc}); rollback also failed for: {'; '.join(rollback_errors)}. "
                f"Original backups are retained at {backup_root}.") from exc
        raise RuntimeError(
            f"Patch failed and all replaced files were rolled back. Backups retained at {backup_root}: {exc}") from exc
    finally:
        for tmp in prepared.values():
            if tmp.exists():
                tmp.unlink()


def main():
    parser = argparse.ArgumentParser(description="Apply the guarded PV reporting patch")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--allow-nonpinned", action="store_true",
                        help="Allow a non-pinned Git commit after manually reviewing its changes")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="Allow modified target/dependency files after manually reviewing the diff")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    root = args.repo_root.resolve()
    if not (root / "PV_experiments").is_dir():
        raise SystemExit(f"Not a repository root: {root}")
    _check_repository_pin(root, allow_nonpinned=args.allow_nonpinned, allow_dirty=args.allow_dirty)
    changes = build_changes(root)
    for rel, content in changes.items():
        ast.parse(content, filename=rel)
    if args.check:
        print(f"Preflight passed: {len(changes)} file(s) passed source-anchor and Python-syntax checks; no changes made.")
        return
    _apply_transaction(root, changes)


if __name__ == "__main__":
    main()
