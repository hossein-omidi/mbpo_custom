#!/usr/bin/env python3
"""Outcome-blind training-day quadrature convergence; no policy training or dataset mutation."""
from pathlib import Path
import sys, argparse, json, time
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
from mbpo.env.simulation_clock import CLOCK,SimulationClock
from mbpo.env.interval_physics import prepare_grid,evaluate_nodes,recorded_midpoint_poses
from mbpo.geometry10 import target_orientation_from_action,action_for_target_orientation,hold_action
from mbpo.env.pvlib_physics import actuator_movement_cost_kwh,dual_axis_tracking_targets
from SAC_workspace.src.environment.environment import SACEnvironment
from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol
from MBPO_workspace.src.config import load_config
from mbpo.env.trajectory_uncertainty import normalized_spec, spec_fingerprint
from mbpo.audit_support import (
    runtime_identity, dataset_identity, sha_file, digest, atomic_json,
    MULTIRATE_CONVERGENCE_SCHEMA, MULTIRATE_CONVERGENCE_TOLERANCES,
    MULTIRATE_CANDIDATE_RESOLUTIONS_S, MULTIRATE_REFERENCE_SECONDS,
    MULTIRATE_MIN_SCENARIOS, MULTIRATE_MIN_DAYS_PER_SEASON,
    MULTIRATE_MIN_SOURCE_YEARS, MULTIRATE_MIN_DRAWS,
    MULTIRATE_WEATHER_SAMPLING_SEMANTICS,
)


def actions_and_poses(u,method,seed):
    rng=np.random.default_rng(seed);solar=u.location.get_solarposition(u.times)
    b,g=float(u.tilt),float(u.azimuth); rows=[]
    for k in range(CLOCK.horizon):
        if method=='random':a=rng.uniform(-1,1,2).astype(np.float32)
        elif method=='fixed' or solar.iloc[k].zenith>=90:a=hold_action(b, g)
        else:
            tb,tg=dual_axis_tracking_targets(float(solar.iloc[k].zenith),float(solar.iloc[k].azimuth));a=action_for_target_orientation(b,g,tb,tg)
        b0,g0=b,g;b,g,db,dg=target_orientation_from_action(b,g,a)
        rows.append((b,g,db,dg,b0,g0))
    return np.asarray(rows,float)


def gross(u,clock,nodes,poses):
    b,g=recorded_midpoint_poses(*poses[:,:4].T,u.slew_rate_tilt_deg_s,u.slew_rate_azimuth_deg_s,clock)
    power,_,_=evaluate_nodes(u,nodes.reshape(-1,nodes.shape[-1]),b.ravel(),g.ravel())
    return power.reshape(-1,clock.substeps).mean(axis=1)*clock.kwh_per_w


def costs(u,poses):
    return np.asarray([actuator_movement_cost_kwh(db,dg,actuator_power_w=u.actuator_power_w,
        slew_rate_tilt_deg_s=u.slew_rate_tilt_deg_s,slew_rate_azimuth_deg_s=u.slew_rate_azimuth_deg_s,scale=u.movement_penalty)
        for db,dg in poses[:,2:4]])


def probes(poses):
    indices=np.unique(np.linspace(0,CLOCK.horizon-1,12,dtype=int));rows=[]
    for k in indices:
        b,g=poses[k,4:6]; hold=hold_action(b, g)
        for a in (hold,[hold[0],1.],[hold[0],-1.],[1,hold[1]],[-1,hold[1]],[1,1],[-1,-1]):
            target=target_orientation_from_action(b,g,a);rows.append((*target,b,g))
    return indices,np.asarray(rows)


def season_index(month):
    if month in (12, 1, 2):
        return 0  # winter
    if month in (3, 4, 5):
        return 1  # spring
    if month in (6, 7, 8):
        return 2  # summer
    return 3      # autumn


def selected_days(ids):
    # Six deterministic, evenly spaced training days per meteorological season.
    groups = {i: [] for i in range(4)}
    for sid in sorted(ids):
        groups[season_index(pd.Timestamp(sid).month)].append(sid)
    chosen = []
    for season_id in range(4):
        values = groups[season_id]
        if len(values) < 6:
            raise ValueError(
                f"Need at least six training days in season {season_id}; found {len(values)}")
        positions = np.linspace(0, len(values) - 1, 6, dtype=int)
        chosen.extend(values[int(i)] for i in positions)
    return chosen

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--uncertainty-spec', default='PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json')
    p.add_argument('--scenario-ids', nargs='+')
    p.add_argument('--draw-ids', default='0,1',
                   help='Comma-separated deterministic uncertainty draw IDs; at least two are required')
    p.add_argument('--draw', type=int, default=None,
                   help='Deprecated single-draw option; single-draw reports cannot certify managed training')
    p.add_argument('--resolutions', default=','.join(map(str, MULTIRATE_CANDIDATE_RESOLUTIONS_S)))
    p.add_argument('--daily-relative-tol', type=float,
                   default=MULTIRATE_CONVERGENCE_TOLERANCES['daily_relative'])
    p.add_argument('--min-action-gap-wh', type=float,
                   default=MULTIRATE_CONVERGENCE_TOLERANCES['min_action_gap_wh'])
    p.add_argument('--step-p95-tol-wh', type=float,
                   default=MULTIRATE_CONVERGENCE_TOLERANCES['step_p95_wh'])
    p.add_argument('--out', default='multirate_convergence.json')
    a = p.parse_args(argv)

    if a.draw is not None:
        p.error('--draw is obsolete for managed certification; use --draw-ids with at least two draws')
    try:
        draw_ids = [int(x.strip()) for x in a.draw_ids.split(',') if x.strip()]
        raw_steps = [int(x.strip()) for x in a.resolutions.split(',') if x.strip()]
    except ValueError as exc:
        p.error(f'Invalid draw IDs or integration resolutions: {exc}')
    if (len(draw_ids) < MULTIRATE_MIN_DRAWS or len(draw_ids) != len(set(draw_ids))
            or any(x < 0 for x in draw_ids)):
        p.error(f'At least {MULTIRATE_MIN_DRAWS} distinct nonnegative draw IDs are required')
    if not raw_steps or any(x <= 0 for x in raw_steps):
        p.error('Integration resolutions must be positive integer seconds')
    if (a.daily_relative_tol != MULTIRATE_CONVERGENCE_TOLERANCES['daily_relative']
            or a.min_action_gap_wh != MULTIRATE_CONVERGENCE_TOLERANCES['min_action_gap_wh']
            or a.step_p95_tol_wh != MULTIRATE_CONVERGENCE_TOLERANCES['step_p95_wh']):
        p.error('Managed convergence tolerances are frozen; do not override them')

    steps = sorted(set(raw_steps) | set(MULTIRATE_CANDIDATE_RESOLUTIONS_S) | {CLOCK.integration_dt_s}, reverse=True)
    for h in steps:
        if CLOCK.control_dt_s % h:
            p.error(f'Integration resolution {h}s must divide the {CLOCK.control_dt_s}s control interval')
        # Construct every candidate through the same validated clock class.
        SimulationClock(integration_dt_s=h)
    ref = min(steps)
    if ref != MULTIRATE_REFERENCE_SECONDS or ref >= CLOCK.integration_dt_s:
        p.error(f'The managed protocol requires a {MULTIRATE_REFERENCE_SECONDS}s reference finer than the installed clock')

    spec = normalized_spec(json.loads(Path(a.uncertainty_spec).read_text(encoding='utf-8')))
    if not spec['enabled']:
        p.error('Convergence certification requires enabled weather uncertainty')
    cfg = load_config(weather_uncertainty=spec)
    protocol = build_scenario_protocol(cfg.sac.manifest, cfg.sac.protocol)
    train = set(protocol['train_ids'])

    raw_days = list(a.scenario_ids or selected_days(train))
    if len(raw_days) != len(set(raw_days)):
        p.error('Scenario IDs must be unique; duplicates are not silently removed')
    days = sorted(str(x) for x in raw_days)
    if len(days) < MULTIRATE_MIN_SCENARIOS:
        p.error(f'Convergence requires at least {MULTIRATE_MIN_SCENARIOS} distinct TRAIN days')
    if not set(days) <= train:
        p.error('Convergence must use TRAIN partition days only')
    try:
        dates = [pd.Timestamp(x).date() for x in days]
    except Exception as exc:
        p.error(f'Invalid ISO scenario date: {exc}')
    if any(pd.Timestamp(x).strftime('%Y-%m-%d') != x for x in days):
        p.error('Scenario IDs must use canonical YYYY-MM-DD dates')
    season_counts = {
        str(q): sum(season_index(d.month) == q for d in dates)
        for q in range(4)
    }
    years = sorted({d.year for d in dates})
    if any(v < MULTIRATE_MIN_DAYS_PER_SEASON for v in season_counts.values()):
        p.error(f'Need at least {MULTIRATE_MIN_DAYS_PER_SEASON} TRAIN days in every meteorological season')
    if len(years) < MULTIRATE_MIN_SOURCE_YEARS:
        p.error(f'Need at least {MULTIRATE_MIN_SOURCE_YEARS} distinct TRAIN source years')

    e = SACEnvironment(cfg.sac.eval_env)
    report = []
    weather_rows = []
    try:
        for i, sid in enumerate(days):
            poses = None
            for draw_id in sorted(draw_ids):
                e.reset(scenario_id=sid, realization_id=draw_id)
                u = e.unwrapped
                weather = u.weather_profile
                ghi = np.asarray(weather['ghi'], dtype=float)
                dhi = np.asarray(weather['dhi'], dtype=float)
                if (not np.isfinite(ghi).all() or not np.isfinite(dhi).all()
                        or (ghi < 0).any() or (dhi < 0).any()
                        or (dhi > ghi + 1e-8).any()):
                    raise ValueError(f'Invalid native/reconstructed GHI/DHI support for {sid}, draw {draw_id}')
                diffuse = float(np.sum(dhi) / max(np.sum(ghi), 1e-12))
                if not np.isfinite(diffuse) or not 0 <= diffuse <= 1 + 1e-8:
                    raise ValueError(f'Invalid diffuse fraction for {sid}, draw {draw_id}')
                weather_rows.append({
                    'scenario_id': sid,
                    'draw_id': draw_id,
                    'year': int(pd.Timestamp(sid).year),
                    'season': season_index(pd.Timestamp(sid).month),
                    'diffuse_fraction': diffuse,
                })
                if poses is None:
                    poses = {
                        method: actions_and_poses(u, method, 803 + i)
                        for method in ('fixed', 'astronomical', 'random')
                    }
                    idx, pr = probes(poses['random'])
                    cp = costs(u, pr)

                result = {}
                for h in steps:
                    c = SimulationClock(integration_dt_s=h)
                    start = time.perf_counter()
                    grid = prepare_grid(u, c)
                    gen = {method: gross(u, c, grid, ps) for method, ps in poses.items()}
                    cg = gross(u, c, np.repeat(grid[idx], 7, axis=0), pr) - cp
                    result[h] = (gen, cg.reshape(len(idx), 7), time.perf_counter() - start)

                rg, rr, _ = result[ref]
                for h, (gen, reward, seconds) in result.items():
                    delta = []
                    daily = []
                    net = []
                    for method in poses:
                        err = gen[method] - rg[method]
                        delta.extend(np.abs(err) * 1000.0)
                        daily.append(abs(err.sum()) / max(float(rg[method].sum()), 1e-12))
                        net.append(abs(err.sum()) * 1000.0)
                    true_gap = rr[:, :, None] - rr[:, None, :]
                    pred_gap = reward[:, :, None] - reward[:, None, :]
                    upper = np.triu(np.ones((7, 7), dtype=bool), k=1)[None]
                    meaningful = (np.abs(true_gap) * 1000.0 >= a.min_action_gap_wh) & upper
                    wrong = int((meaningful & (np.sign(true_gap) != np.sign(pred_gap))).sum())
                    n_meaningful = int(meaningful.sum())
                    row = {
                        'scenario_id': sid,
                        'draw_id': int(draw_id),
                        'step_seconds': int(h),
                        'reference_seconds': int(ref),
                        'cpu_seconds': float(seconds),
                        'max_daily_relative_gross_error': float(max(daily)),
                        'max_daily_net_error_wh': float(max(net)),
                        'step_p95_abs_error_wh': float(np.quantile(delta, 0.95)),
                        'step_max_abs_error_wh': float(max(delta)),
                        'action_gap_rmse_wh': float(np.sqrt(np.mean((pred_gap - true_gap) ** 2)) * 1000.0),
                        'meaningful_pairs': n_meaningful,
                        'wrong_order_pairs': wrong,
                    }
                    row['pass'] = bool(
                        row['max_daily_relative_gross_error'] <= a.daily_relative_tol
                        and row['step_p95_abs_error_wh'] <= a.step_p95_tol_wh
                        and wrong == 0
                    )
                    report.append(row)
            print('Convergence checked', sid, 'draws=', len(draw_ids), flush=True)
    finally:
        e.close()

    eligible = [
        h for h in steps if h != ref
        and all(row['pass'] for row in report if row['step_seconds'] == h)
    ]
    root = Path(__file__).resolve().parents[1]
    diffuse_values = [float(x['diffuse_fraction']) for x in weather_rows]
    coverage = {
        'n_scenarios': len(days),
        'season_counts': season_counts,
        'years': years,
        'n_years': len(years),
        'diffuse_fraction_min': float(min(diffuse_values)),
        'diffuse_fraction_max': float(max(diffuse_values)),
        'diffuse_fraction_range': float(max(diffuse_values) - min(diffuse_values)),
        'n_draws': len(draw_ids),
    }
    status = {
        'convergence_schema': MULTIRATE_CONVERGENCE_SCHEMA,
        'clock': CLOCK.contract(),
        'weather_reconstruction': CLOCK.contract().get('weather_reconstruction'),
        'weather_sampling_semantics': MULTIRATE_WEATHER_SAMPLING_SEMANTICS,
        'source_identity': runtime_identity(root, 'physical'),
        'dataset_identity': dataset_identity(root),
        'uncertainty_spec_sha256': spec_fingerprint(spec),
        'convergence_script_sha256': sha_file(Path(__file__)),
        'audit_support_sha256': sha_file(root / 'mbpo' / 'audit_support.py'),
        'scenario_ids': days,
        'scenario_coverage': coverage,
        'draw_ids': sorted(draw_ids),
        'tolerances': dict(MULTIRATE_CONVERGENCE_TOLERANCES),
        'reference_seconds': int(ref),
        'recommended_seconds': max(eligible) if eligible else None,
        'installed_resolution_pass': bool(CLOCK.integration_dt_s in eligible),
        'results': report,
        'note': (
            'Outcome-blind engineering quadrature check; 1 s is a numerical reference, '
            'not exact physics. Weather interpolation uses the point-sample assumption. '
            'No controller performance or field-accuracy claim.'
        ),
    }
    status['certificate_sha256'] = digest(status)
    atomic_json(a.out, status)
    print(json.dumps({k: v for k, v in status.items() if k != 'results'}, indent=2))
    return 0 if status['installed_resolution_pass'] else 2
if __name__=='__main__':raise SystemExit(main())
