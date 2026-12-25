#!/usr/bin/env python3
# POSTPROCESSING_MC_CURVE_STATS_AND_VERIFY_FIX_V1
"""Real-data Monte Carlo environment integration test (NO training required).

Run from the root of the PostProcessing repo after applying the patch:

  python PostProcessing_MC_patch/tools/verify_mc_environment.py \
      --uncertainty-spec PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json \
      --out outputs/monte_carlo_environment_audit.json

Requires the local 2018–2024 NSRDB files, pvlib, Gym, PyTorch dependencies
and existing valid Stage-A environment. Never downloads or modifies sources.
"""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path

REPO_ROOT=Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0,str(REPO_ROOT))

from mbpo.geometry10 import MODE, STATE_DIM
from mbpo.env.simulation_clock import CLOCK
from datetime import timedelta
import numpy as np


def validate_convergence_certificate(
    report, *, clock_contract, train_ids, uncertainty_spec_sha256,
    source_identity, dataset_identity, convergence_script_sha256,
    audit_support_sha256,
):
    """Validate a complete, self-consistent schema-3 numerical certificate.

    This function intentionally performs no filesystem or NSRDB access. The
    caller supplies freshly computed source/data/spec identities; this makes
    the contract independently unit-testable and keeps all provenance checks
    fail-closed.
    """
    import math
    from datetime import date
    from mbpo.audit_support import (
        digest, MULTIRATE_CONVERGENCE_SCHEMA,
        MULTIRATE_CONVERGENCE_TOLERANCES, MULTIRATE_REFERENCE_SECONDS,
        MULTIRATE_CANDIDATE_RESOLUTIONS_S,
        MULTIRATE_MIN_SCENARIOS, MULTIRATE_MIN_DAYS_PER_SEASON,
        MULTIRATE_MIN_SOURCE_YEARS, MULTIRATE_MIN_DRAWS,
        MULTIRATE_WEATHER_SAMPLING_SEMANTICS,
    )

    def fail(message):
        raise ValueError('Invalid multirate convergence certificate: ' + message)

    if not isinstance(report, dict):
        fail('report must be a JSON object')
    if report.get('convergence_schema') != MULTIRATE_CONVERGENCE_SCHEMA:
        fail('unsupported convergence schema')
    if report.get('clock') != clock_contract:
        fail('clock differs from active production clock')
    if report.get('weather_reconstruction') != clock_contract.get('weather_reconstruction'):
        fail('weather reconstruction contract differs')
    if report.get('weather_sampling_semantics') != MULTIRATE_WEATHER_SAMPLING_SEMANTICS:
        fail('weather sampling semantics assumption differs')
    if report.get('tolerances') != MULTIRATE_CONVERGENCE_TOLERANCES:
        fail('tolerances differ from the frozen protocol')
    if report.get('reference_seconds') != MULTIRATE_REFERENCE_SECONDS:
        fail('reference resolution differs from the frozen protocol')
    if report.get('source_identity') != source_identity:
        fail('physical source/runtime identity is stale')
    if report.get('dataset_identity') != dataset_identity:
        fail('NSRDB dataset identity is stale')
    if report.get('uncertainty_spec_sha256') != uncertainty_spec_sha256:
        fail('uncertainty specification identity differs')
    if report.get('convergence_script_sha256') != convergence_script_sha256:
        fail('convergence script identity is stale')
    if report.get('audit_support_sha256') != audit_support_sha256:
        fail('shared audit-support source identity is stale')

    claimed_digest = report.get('certificate_sha256')
    body = {key: value for key, value in report.items() if key != 'certificate_sha256'}
    if not isinstance(claimed_digest, str) or digest(body) != claimed_digest:
        fail('certificate digest mismatch')

    scenario_ids = report.get('scenario_ids')
    if (not isinstance(scenario_ids, list)
            or any(not isinstance(sid, str) for sid in scenario_ids)
            or len(scenario_ids) < MULTIRATE_MIN_SCENARIOS
            or len(scenario_ids) != len(set(scenario_ids))):
        fail('scenario IDs are missing, duplicated, or insufficient')
    try:
        dates = [date.fromisoformat(sid) for sid in scenario_ids]
    except Exception:
        fail('scenario IDs must be canonical ISO dates')
    if any(d.isoformat() != sid for d, sid in zip(dates, scenario_ids)):
        fail('scenario IDs must use canonical YYYY-MM-DD representation')
    if not set(scenario_ids).issubset({str(x) for x in train_ids}):
        fail('convergence scenarios include a non-TRAIN day')

    def season(month):
        if month in (12, 1, 2):
            return 0
        if month in (3, 4, 5):
            return 1
        if month in (6, 7, 8):
            return 2
        return 3

    season_counts = {
        str(q): sum(season(d.month) == q for d in dates)
        for q in range(4)
    }
    years = sorted({d.year for d in dates})
    coverage = report.get('scenario_coverage')
    if not isinstance(coverage, dict):
        fail('scenario coverage metadata is missing')
    if (coverage.get('n_scenarios') != len(scenario_ids)
            or coverage.get('season_counts') != season_counts
            or coverage.get('years') != years
            or coverage.get('n_years') != len(years)):
        fail('scenario coverage metadata does not match the listed dates')
    if (len(years) < MULTIRATE_MIN_SOURCE_YEARS
            or any(season_counts[str(q)] < MULTIRATE_MIN_DAYS_PER_SEASON for q in range(4))):
        fail('insufficient year/season coverage')
    diffuse_min = coverage.get('diffuse_fraction_min')
    diffuse_max = coverage.get('diffuse_fraction_max')
    diffuse_range = coverage.get('diffuse_fraction_range')
    if (not all(isinstance(x, (int, float)) and math.isfinite(float(x))
                for x in (diffuse_min, diffuse_max, diffuse_range))
            or diffuse_min < 0 or diffuse_max > 1 + 1e-8
            or diffuse_min > diffuse_max
            or not math.isclose(float(diffuse_range), float(diffuse_max) - float(diffuse_min),
                                rel_tol=0.0, abs_tol=1e-9)):
        fail('invalid diffuse-fraction coverage summary')

    draw_ids = report.get('draw_ids')
    if (not isinstance(draw_ids, list)
            or len(draw_ids) < MULTIRATE_MIN_DRAWS
            or any(type(x) is not int or x < 0 for x in draw_ids)
            or len(draw_ids) != len(set(draw_ids))):
        fail('at least two distinct nonnegative uncertainty draws are required')
    if coverage.get('n_draws') != len(draw_ids):
        fail('draw coverage count differs from draw IDs')

    integration_seconds = clock_contract.get('integration_dt_s')
    if type(integration_seconds) is not int or integration_seconds <= MULTIRATE_REFERENCE_SECONDS:
        fail('active integration resolution is not coarser than the reference')
    rows = report.get('results')
    if not isinstance(rows, list) or not rows:
        fail('per-scenario convergence results are missing')

    steps = set()
    keyed = {}
    metric_names = (
        'cpu_seconds', 'max_daily_relative_gross_error',
        'max_daily_net_error_wh', 'step_p95_abs_error_wh',
        'step_max_abs_error_wh', 'action_gap_rmse_wh',
    )
    for row in rows:
        if not isinstance(row, dict):
            fail('malformed result row')
        sid = row.get('scenario_id')
        draw_id = row.get('draw_id')
        h = row.get('step_seconds')
        if sid not in scenario_ids or draw_id not in draw_ids or type(h) is not int or h <= 0:
            fail('result row has an unknown scenario/draw/resolution')
        if row.get('reference_seconds') != MULTIRATE_REFERENCE_SECONDS:
            fail('result row uses a different reference resolution')
        key = (sid, draw_id, h)
        if key in keyed:
            fail('duplicate scenario/draw/resolution result')
        keyed[key] = row
        steps.add(h)
        for name in metric_names:
            value = row.get(name)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) < 0:
                fail('invalid or nonfinite metric ' + name)
        meaningful = row.get('meaningful_pairs')
        wrong = row.get('wrong_order_pairs')
        if (type(meaningful) is not int or type(wrong) is not int
                or meaningful < 0 or wrong < 0 or wrong > meaningful):
            fail('invalid action-ordering counts')
        expected_pass = bool(
            row['max_daily_relative_gross_error'] <= MULTIRATE_CONVERGENCE_TOLERANCES['daily_relative']
            and row['step_p95_abs_error_wh'] <= MULTIRATE_CONVERGENCE_TOLERANCES['step_p95_wh']
            and wrong == 0
        )
        if type(row.get('pass')) is not bool or row['pass'] != expected_pass:
            fail('result pass flag does not match its numerical metrics')

    expected_resolutions = set(MULTIRATE_CANDIDATE_RESOLUTIONS_S) | {integration_seconds}
    if not expected_resolutions.issubset(steps) or MULTIRATE_REFERENCE_SECONDS not in steps:
        fail('result grid omits a canonical candidate, reference, or active resolution')
    control_seconds = clock_contract.get('control_dt_s')
    if type(control_seconds) is not int or any(control_seconds % h for h in steps):
        fail('result grid contains a resolution that does not divide the control interval')
    expected_keys = {
        (sid, draw_id, h)
        for sid in scenario_ids for draw_id in draw_ids for h in steps
    }
    if set(keyed) != expected_keys:
        fail('incomplete scenario × draw × resolution result grid')

    # The reference is compared with itself and must have zero numerical error.
    for sid in scenario_ids:
        for draw_id in draw_ids:
            reference = keyed[(sid, draw_id, MULTIRATE_REFERENCE_SECONDS)]
            for name in ('max_daily_relative_gross_error', 'max_daily_net_error_wh',
                         'step_p95_abs_error_wh', 'step_max_abs_error_wh',
                         'action_gap_rmse_wh'):
                if float(reference[name]) > 1e-12:
                    fail('reference-resolution row is not a zero-error identity')
            if reference['wrong_order_pairs'] != 0 or reference['pass'] is not True:
                fail('reference-resolution row failed its identity check')

    eligible = [
        h for h in steps if h != MULTIRATE_REFERENCE_SECONDS
        and all(keyed[(sid, draw_id, h)]['pass']
                for sid in scenario_ids for draw_id in draw_ids)
    ]
    recommended = max(eligible) if eligible else None
    if report.get('recommended_seconds') != recommended:
        fail('recommended resolution is inconsistent with per-row results')
    installed_pass = integration_seconds in eligible
    if report.get('installed_resolution_pass') is not installed_pass:
        fail('installed-resolution status is inconsistent with per-row results')
    if not installed_pass:
        fail('installed integration resolution failed numerical convergence')

    return {
        'scenario_count': len(scenario_ids),
        'draw_count': len(draw_ids),
        'resolutions_seconds': sorted(steps, reverse=True),
        'recommended_seconds': recommended,
        'installed_resolution_pass': installed_pass,
    }

def expected_actuator_motion(env, action):
    """Compute actuator expectations from the simulator's full-precision pose.

    Geometry10 observations are float32 encodings. They are appropriate for the
    policy transition contract, but must not be decoded to audit sub-microsecond
    physical movement durations.
    """
    from mbpo.geometry10 import target_orientation_from_action
    from mbpo.env.pvlib_physics import actuator_movement_cost_kwh
    from mbpo.env.simulation_clock import CLOCK

    if getattr(env, 'movement_cost_mode', None) != 'geometry':
        raise AssertionError('Geometry10 physical audit requires geometry movement cost')

    start_tilt = float(env.tilt)
    start_azimuth = float(env.azimuth)
    target_tilt, target_azimuth, delta_tilt, delta_azimuth = (
        target_orientation_from_action(
            start_tilt, start_azimuth, action,
            max_delta_tilt_deg=env.max_delta_tilt,
            max_delta_azimuth_deg=env.max_delta_azimuth,
        )
    )
    movement_seconds = (
        abs(float(delta_tilt)) / float(env.slew_rate_tilt_deg_s)
        + abs(float(delta_azimuth)) / float(env.slew_rate_azimuth_deg_s)
    )
    movement_cost = actuator_movement_cost_kwh(
        float(delta_tilt),
        float(delta_azimuth),
        actuator_power_w=float(env.actuator_power_w),
        slew_rate_tilt_deg_s=float(env.slew_rate_tilt_deg_s),
        slew_rate_azimuth_deg_s=float(env.slew_rate_azimuth_deg_s),
        scale=float(env.movement_penalty),
    )
    if not np.isfinite([start_tilt, start_azimuth, target_tilt, target_azimuth,
                        delta_tilt, delta_azimuth, movement_seconds, movement_cost]).all():
        raise AssertionError('Nonfinite actuator expectation')
    if movement_seconds > CLOCK.control_dt_s + 1e-8:
        raise AssertionError('Actuator movement exceeds the canonical control interval')

    return {
        'start_tilt_deg': start_tilt,
        'start_azimuth_deg': start_azimuth,
        'target_tilt_deg': float(target_tilt),
        'target_azimuth_deg': float(target_azimuth),
        'delta_tilt_deg': float(delta_tilt),
        'delta_azimuth_deg': float(delta_azimuth),
        'movement_seconds': float(movement_seconds),
        'movement_cost_kwh': float(movement_cost),
    }

def one_episode(env, sid, rid):
    import pandas as pd
    from mbpo.geometry10 import (
        STATE_DIM, POWER_NORM, IRRADIANCE_NORM, check_batch,
        SOLAR, solar_features, pose_transition,
    )
    from mbpo.env.interval_physics import NODE_FIELDS, evaluate_nodes
    from mbpo.env.simulation_clock import CLOCK, JOULES_PER_KWH
    from mbpo.audit_support import envelope_counts

    env.seed(819)
    obs = env.reset(scenario_id=sid, realization_id=rid)
    u = env.unwrapped
    if not bool(getattr(u, 'multirate_enabled', False)):
        raise AssertionError('Physical preflight did not activate multirate integration')
    if env.resolved_mdp.get('interval_physics') != CLOCK.contract():
        raise AssertionError('Resolved MDP clock contract differs from the shared clock')
    if env.horizon != CLOCK.horizon or obs.shape != (STATE_DIM,) or env.action_space.shape != (2,):
        raise AssertionError('Wrong Geometry10 dimensions or canonical episode horizon')

    signature = str(u._weather_profile_sha256)
    if not signature or signature == 'None':
        raise AssertionError('Missing weather fingerprint')
    baseline = u.weather_profile.copy(deep=True)
    boundary_power = []
    interval_mean_power = []
    gross = []
    cost = []
    clock = []
    albedo = []
    checked = violations = saturated = 0
    moving_steps = 0
    max_power_gap = 0.0
    max_direct_energy_error = 0.0

    for t in range(CLOCK.horizon):
        before = np.asarray(obs, dtype=np.float32).copy()
        action = np.array(
            [1., 1.] if t % 4 == 0 else [-1., -1.] if t % 4 == 1 else [0., 0.],
            dtype=np.float32,
        )
        tilt, panel_azimuth, tau, state_delta_tilt, state_delta_azimuth, terminal = pose_transition(
            before[None, :], action[None, :], CLOCK.horizon,
            max_delta_tilt_deg=u.max_delta_tilt,
            max_delta_azimuth_deg=u.max_delta_azimuth,
        )

        # The policy observation is float32. Preserve the simulator's exact
        # physical pose for actuator timing, motor cost and midpoint quadrature.
        physical_motion = expected_actuator_motion(u, action)
        physical_start_tilt = physical_motion['start_tilt_deg']
        physical_start_azimuth = physical_motion['start_azimuth_deg']
        physical_delta_tilt = physical_motion['delta_tilt_deg']
        physical_delta_azimuth = physical_motion['delta_azimuth_deg']
        if not np.allclose(
            [float(state_delta_tilt[0]), float(state_delta_azimuth[0])],
            [physical_delta_tilt, physical_delta_azimuth],
            rtol=0.0, atol=2e-5,
        ):
            raise AssertionError('Geometry10 float32 state and physical actuator deltas disagree')

        obs, reward, done, info = env.step(action)

        nodes = np.asarray(info.get('integration_weather_nodes'), dtype=float)
        if (info.get('integration_dt_s') != CLOCK.integration_dt_s
                or info.get('control_dt_s') != CLOCK.control_dt_s
                or nodes.shape != (CLOCK.substeps, len(NODE_FIELDS))
                or not np.isfinite(nodes).all()):
            raise AssertionError('Step info does not match the exact midpoint-weather schema/clock')

        # NODE_FIELDS: zenith, solar azimuth, DNI, GHI, DHI, air temperature,
        # wind speed, and recorded albedo.
        zenith, sun_azimuth, dni, ghi, dhi, air, wind, rho = nodes.T
        if ((zenith < 0).any() or (zenith > 180).any()
                or (sun_azimuth < 0).any() or (sun_azimuth > 360).any()
                or (dni < 0).any() or (ghi < 0).any() or (dhi < 0).any()
                or (wind < 0).any() or (rho < 0).any() or (rho > 1).any()
                or (ghi + 1e-8 < dhi).any()):
            raise AssertionError('Midpoint weather nodes violate physical support')

        expected_azimuth_rad = np.deg2rad(physical_motion['target_azimuth_deg'])
        expected_pose = np.array([
            physical_motion['target_tilt_deg'] / 90.0,
            np.sin(expected_azimuth_rad),
            np.cos(expected_azimuth_rad),
        ], dtype=np.float64)
        transition_pose = np.r_[tilt, panel_azimuth[0]]
        if not np.allclose(transition_pose, expected_pose, rtol=0.0, atol=4e-5):
            raise AssertionError(
                'Geometry10 transition target differs from the slew-limited physical target: '
                f'transition={transition_pose.tolist()}, expected={expected_pose.tolist()}'
            )
        if not np.allclose(obs[3:6], expected_pose, rtol=0.0, atol=4e-5):
            raise AssertionError(
                'Post-action Geometry10 pose differs from the slew-limited physical target: '
                f'observed={obs[3:6].tolist()}, expected={expected_pose.tolist()}'
            )

        expected_tau = (CLOCK.horizon - (t + 1)) / float(CLOCK.horizon)
        if not np.isclose(float(tau[0]), expected_tau, rtol=0.0, atol=1e-7):
            raise AssertionError(
                f'Geometry10 transition horizon mismatch: '
                f'observed={float(tau[0])}, expected={expected_tau}'
            )
        if not np.isclose(float(obs[-1]), expected_tau, rtol=0.0, atol=1e-7):
            raise AssertionError(
                f'Post-action Geometry10 horizon mismatch: '
                f'observed={float(obs[-1])}, expected={expected_tau}'
            )
        expected_done = (t + 1) == CLOCK.horizon
        if bool(terminal[0]) != expected_done:
            raise AssertionError(
                f'Geometry10 transition terminal mismatch: '
                f'terminal={bool(terminal[0])}, expected={expected_done}'
            )
        if bool(done) != expected_done:
            raise AssertionError(
                f'Post-action terminal mismatch: done={bool(done)}, expected={expected_done}'
            )

        expected_cost = physical_motion['movement_cost_kwh']
        expected_movement_seconds = physical_motion['movement_seconds']
        if (not np.isclose(float(info['delta_tilt_deg']), physical_delta_tilt, rtol=0, atol=1e-10)
                or not np.isclose(float(info['delta_azimuth_deg']), physical_delta_azimuth, rtol=0, atol=1e-10)
                or not np.isclose(float(info['movement_cost']), expected_cost, rtol=0, atol=1e-10)
                or not np.isclose(float(info['movement_seconds']), expected_movement_seconds,
                                  rtol=0, atol=1e-9)
                or not np.isclose(float(u.tilt), physical_motion['target_tilt_deg'], rtol=0, atol=1e-10)
                or not np.isclose(float(u.azimuth), physical_motion['target_azimuth_deg'], rtol=0, atol=1e-10)):
            raise AssertionError('Analytical actuator target/cost/duration mismatch')
        moving_steps += int(abs(physical_delta_tilt) + abs(physical_delta_azimuth) > 1e-6)

        expected_decision = u.times[t]
        expected_response = u.times[t + 1]
        decision = pd.Timestamp(info['decision_timestamp_utc'])
        response = pd.Timestamp(info['response_timestamp_utc'])
        actual = pd.Timestamp(info['timestamp_utc_iso'])
        for stamp in (decision, response, actual):
            if stamp.utcoffset() is None or stamp.utcoffset().total_seconds() != 0:
                raise AssertionError('Decision/response timestamp must be explicitly UTC')
        if (decision != expected_decision or response != expected_response
                or actual != expected_response
                or (response - decision).total_seconds() != CLOCK.control_dt_s):
            raise AssertionError('Decision/response timestamps do not align with the canonical five-minute grid')
        if t and (actual - clock[-1]).total_seconds() != CLOCK.control_dt_s:
            raise AssertionError('Wrong five-minute response-time interval')
        if bool(done) != (t == CLOCK.horizon - 1):
            raise AssertionError('Wrong terminal signal')
        if info['weather_profile_sha256'] != signature:
            raise AssertionError('Weather realization changed within an episode')

        boundary = float(info['power_dc_w'])
        reported_boundary = float(info['boundary_power_w'])
        mean_power = float(info['interval_mean_power_w'])
        energy = float(info['energy_kwh'])
        movement = float(info['movement_cost'])
        if not all(np.isfinite(v) for v in (boundary, reported_boundary, mean_power, energy, movement, float(reward))):
            raise AssertionError('Nonfinite endpoint power, interval power, energy, or reward')
        if boundary < 0 or mean_power < 0 or energy < 0 or movement < 0:
            raise AssertionError('Negative physical power or energy')
        if not np.isclose(boundary, reported_boundary, rtol=0, atol=1e-9):
            raise AssertionError('Boundary power and endpoint power fields disagree')

        # Reconstruct the exact sequential tilt-first actuator path independently
        # from the saved action and pre-action Geometry10 pose, then integrate
        # the saved midpoint weather nodes. This checks the interval-energy
        # label; it does not substitute endpoint power for interval-average power.
        initial_tilt = physical_start_tilt
        initial_azimuth = physical_start_azimuth
        midpoints = (np.arange(CLOCK.substeps, dtype=float) + 0.5) * CLOCK.integration_dt_s
        tilt_motion_seconds = abs(physical_delta_tilt) / u.slew_rate_tilt_deg_s
        midpoint_tilt = (
            initial_tilt
            + np.sign(physical_delta_tilt)
            * np.minimum(u.slew_rate_tilt_deg_s * midpoints, abs(physical_delta_tilt))
        )
        midpoint_azimuth = (
            initial_azimuth
            + np.sign(physical_delta_azimuth)
            * np.minimum(
                u.slew_rate_azimuth_deg_s * np.maximum(midpoints - tilt_motion_seconds, 0.0),
                abs(physical_delta_azimuth),
            )
        ) % 360.0
        midpoint_power, _, _ = evaluate_nodes(u, nodes, midpoint_tilt, midpoint_azimuth)
        direct_energy = float(
            np.sum(midpoint_power, dtype=np.float64) * CLOCK.integration_dt_s / JOULES_PER_KWH
        )
        direct_mean = float(np.mean(midpoint_power))
        if (not np.isclose(energy, direct_energy, rtol=2e-8, atol=1e-10)
                or not np.isclose(mean_power, direct_mean, rtol=2e-8, atol=1e-8)):
            raise AssertionError('Integrated midpoint PV power does not reproduce interval energy/mean-power labels')
        if not np.isclose(energy, mean_power * CLOCK.kwh_per_w, rtol=0, atol=1e-10):
            raise AssertionError('Interval-average power to five-minute energy conversion is incorrect')
        if not np.isclose(float(reward), energy - movement, rtol=0, atol=1e-10):
            raise AssertionError('Net-energy reward identity failed')
        max_direct_energy_error = max(max_direct_energy_error, abs(energy - direct_energy))
        max_power_gap = max(max_power_gap, abs(boundary - mean_power))

        if getattr(u, 'observation_noise_std', 0.0) == 0.0:
            if (not np.isclose(float(obs[0]) * IRRADIANCE_NORM, float(info['dni_wm2']), rtol=0, atol=2e-3)
                    or not np.isclose(float(obs[1]) * IRRADIANCE_NORM, float(info['dhi_wm2']), rtol=0, atol=2e-3)
                    or not np.isclose(float(obs[2]) * POWER_NORM, boundary, rtol=0, atol=2e-3)):
                raise AssertionError('Geometry10 boundary weather/power features disagree with physical telemetry')

        if float(info['dhi_wm2']) > float(info['ghi_wm2']) + 1e-8:
            raise AssertionError('Physical GHI>=DHI bound violated')
        if not 0 <= float(info['surface_albedo']) <= 1:
            raise AssertionError('Albedo out of physical bounds')
        if any(float(info[x]) < 0 for x in ('dni_wm2', 'dhi_wm2', 'ghi_wm2', 'wind_speed_m_s')):
            raise AssertionError('Negative irradiance or wind after perturbation')
        check_batch(obs)
        if not np.allclose(
            obs[SOLAR],
            solar_features(info['solar_zenith_deg'], info['solar_azimuth_deg']),
            atol=1e-6, rtol=0,
        ):
            raise AssertionError('Observed solar geometry disagrees with physical timestamp')

        boundary_power.append(boundary)
        interval_mean_power.append(mean_power)
        gross.append(energy)
        cost.append(movement)
        clock.append(actual)
        albedo.append(float(info['surface_albedo']))
        if max(float(info['dni_wm2']), float(info['dhi_wm2'])) >= 2000.0:
            saturated += 1
        else:
            counts = envelope_counts(obs[None, :], u)
            checked += counts['envelope_checked']
            violations += counts['envelope_violations']

    if len(clock) != CLOCK.horizon or str(clock[-1].date()) == str(clock[0].date()):
        raise AssertionError('Canonical full-day midnight rollover was not observed')
    if not baseline.equals(u.weather_profile):
        raise AssertionError('Weather changed after reset during episode; expected a frozen exogenous trajectory')

    return {
        'scenario_id': sid,
        'realization_id': rid,
        'weather_profile_sha256': signature,
        'weather_realization_seed': None if u._weather_realization_seed is None else int(u._weather_realization_seed),
        'first_post_action_utc': clock[0].isoformat(),
        'last_post_action_utc': clock[-1].isoformat(),
        'total_gross_kwh': float(sum(gross)),
        'total_move_kwh': float(sum(cost)),
        'total_net_kwh': float(sum(gross) - sum(cost)),
        'boundary_power_sha256': hashlib.sha256(np.asarray(boundary_power, dtype='<f8').tobytes()).hexdigest(),
        'interval_mean_power_sha256': hashlib.sha256(np.asarray(interval_mean_power, dtype='<f8').tobytes()).hexdigest(),
        'max_boundary_interval_power_gap_w': float(max_power_gap),
        'max_direct_energy_error_kwh': float(max_direct_energy_error),
        'scripted_moving_steps': moving_steps,
        'sample_count': len(gross),
        'real_envelope_checked': checked,
        'real_envelope_violations': violations,
        'real_irradiance_saturated': saturated,
        'max_closure_residual_wm2': float(u._weather_uncertainty_diagnostics.get('max_post_closure_residual_wm2', 0)),
        'projection_count': int(u._weather_uncertainty_diagnostics.get('clip_count', 0)),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--uncertainty-spec', required=True)
    parser.add_argument('--scenario-id', default=None,
                        help='Optional TRAIN-only historical day for the physical simulator audit')
    parser.add_argument('--out', default='outputs/monte_carlo_environment_audit.json')
    parser.add_argument('--convergence-report', default='multirate_convergence.json')
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[2]
    if not (repo_root / 'mbpo' / 'env').is_dir() or not (repo_root / 'SAC_workspace' / 'src').is_dir():
        raise RuntimeError(f'This verifier must be placed inside a complete repository checkout: {repo_root}')
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from mbpo.env.trajectory_uncertainty import normalized_spec, spec_fingerprint
    from mbpo.env.simulation_clock import CLOCK, SimulationClock, JOULES_PER_KWH
    from mbpo.audit_support import (
        runtime_identity, dataset_identity, sha_file, atomic_json,
        physical_preflight_identity,
    )
    from PV_experiments.core import canonical, sha256
    from SAC_workspace.src.config.config import load_config
    from SAC_workspace.src.environment.environment import SACEnvironment
    from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol

    spec_path = Path(args.uncertainty_spec)
    if not spec_path.is_absolute():
        spec_path = repo_root / spec_path
    spec = normalized_spec(json.loads(spec_path.read_text(encoding='utf-8')))

    # Verify that the class default, singleton, environment configuration and
    # energy conversion all describe one and the same multirate protocol.
    if (SimulationClock().contract() != CLOCK.contract()
            or CLOCK.weather_dt_s != CLOCK.control_dt_s
            or CLOCK.control_dt_s % CLOCK.integration_dt_s
            or CLOCK.periods != CLOCK.horizon + 1
            or CLOCK.horizon * CLOCK.control_dt_s != CLOCK.episode_duration_s
            or not np.isclose(CLOCK.kwh_per_w, CLOCK.control_dt_s / JOULES_PER_KWH,
                              rtol=0.0, atol=1e-15)):
        raise RuntimeError('Canonical SimulationClock/default/energy identities are inconsistent')

    cfg = load_config(weather_uncertainty=spec, require_data=True)
    for label, env_config in (('train', cfg.train_env), ('evaluation', cfg.eval_env)):
        if (int(env_config.get('periods', -1)) != CLOCK.periods
                or str(env_config.get('freq')) != CLOCK.freq
                or str(env_config.get('start_time')) != CLOCK.episode_start_utc):
            raise RuntimeError(f'{label} environment time-grid configuration differs from CLOCK')

    convergence_path = Path(args.convergence_report)
    if not convergence_path.is_absolute():
        convergence_path = repo_root / convergence_path
    if not convergence_path.is_file():
        raise RuntimeError('Missing multirate convergence certificate; run geometry10_multirate_v1/verify_convergence.py first')
    convergence = json.loads(convergence_path.read_text(encoding='utf-8'))

    split = build_scenario_protocol(cfg.manifest, cfg.protocol)
    certificate_status = validate_convergence_certificate(
        convergence,
        clock_contract=CLOCK.contract(),
        train_ids=set(split['train_ids']),
        uncertainty_spec_sha256=spec_fingerprint(spec),
        source_identity=runtime_identity(repo_root, 'physical'),
        dataset_identity=dataset_identity(repo_root),
        convergence_script_sha256=sha_file(repo_root / 'geometry10_multirate_v1' / 'verify_convergence.py'),
        audit_support_sha256=sha_file(repo_root / 'mbpo' / 'audit_support.py'),
    )

    sid = args.scenario_id or split['train_ids'][len(split['train_ids']) // 2]
    if sid not in split['train_ids']:
        parser.error('Use a training-only historical day for the preliminary simulator audit')

    kwargs = dict(cfg.train_env)
    kwargs.update(randomize_initial_orientation=False, randomize_scenario=False)
    env = SACEnvironment(kwargs)
    try:
        first = one_episode(env, sid, 0)
        second = one_episode(env, sid, 0)
        other = one_episode(env, sid, 1)
    finally:
        env.close()
    if first['scripted_moving_steps'] <= 0:
        raise AssertionError('No nonzero movement exercised')
    for field in (
        'weather_profile_sha256', 'boundary_power_sha256',
        'interval_mean_power_sha256', 'total_gross_kwh', 'total_net_kwh',
        'scripted_moving_steps', 'max_direct_energy_error_kwh',
    ):
        if first[field] != second[field]:
            raise AssertionError('Fixed-day fixed-draw physical replay is not deterministic: ' + field)
    if (first['weather_profile_sha256'] != other['weather_profile_sha256']) != spec['enabled']:
        raise AssertionError('Weather profile identity contradicts frozen perturbation setting')

    # Independently obtain the nominal unperturbed profile. This checks that the
    # perturbation mechanism does not mutate or overwrite the NSRDB source.
    nominal_kwargs = dict(cfg.train_env)
    nominal_kwargs.pop('weather_uncertainty', None)
    nominal_kwargs.update(randomize_initial_orientation=False, randomize_scenario=False)
    baseline = SACEnvironment(nominal_kwargs)
    try:
        baseline.seed(819)
        baseline.reset(scenario_id=sid)
        raw = baseline.unwrapped.weather_profile.copy(deep=True)
        if not spec['enabled'] and baseline.unwrapped._weather_profile_sha256 != first['weather_profile_sha256']:
            raise AssertionError('Historical profile differs from nominal source')
        physical = baseline.unwrapped
        from mbpo.geometry10 import hold_action
        nominal_energy = 0.0
        for _ in range(CLOCK.horizon):
            _obs, _reward, _done, info = baseline.step(hold_action(physical.tilt, physical.azimuth))
            nominal_energy += float(info['energy_kwh'])
        if not raw.equals(physical.weather_profile):
            raise AssertionError('Unperturbed NSRDB weather changed during nominal episode')
        baseline_profile = {
            'nominal_gross_kwh': float(nominal_energy),
            'nominal_input_count': len(raw),
            'nominal_input_columns': list(raw.columns),
        }
    finally:
        baseline.close()

    report = {
        'status': 'passed',
        'observation_mode': MODE,
        'state_dim': STATE_DIM,
        'clock_contract': CLOCK.contract(),
        'multirate_active': True,
        'multirate_convergence_report_sha256': sha_file(convergence_path),
        'convergence_certificate_sha256': convergence['certificate_sha256'],
        'convergence_scenario_coverage': convergence['scenario_coverage'],
        'convergence_validation': certificate_status,
        'source': 'real historical TRAIN day plus hypothetical uncertainty realizations' if spec['enabled'] else 'original historical TRAIN day; repeated numerical checks',
        'unperturbed_baseline': baseline_profile,
        'scenario_id': sid,
        'fixed_draw_replay': True,
        'distinct_uncertainty_draws': spec['enabled'],
        'draw_zero': first,
        'draw_one': other,
        'limitations': (
            'This checks physical simulator wiring and the numerical quadrature contract; '
            'it does not establish field accuracy or SAC/MBPO learning performance. '
            'Weather reconstruction remains conditional on the point-sample assumption.'
        ),
    }
    out = Path(args.out)
    if not out.is_absolute():
        out = repo_root / out
    report['audit_identity'] = physical_preflight_identity(
        repo_root,
        sha256(canonical(json.loads(spec_path.read_text(encoding='utf-8')))),
        convergence_path,
    )
    atomic_json(out, report)
    print(
        f'PASS: {CLOCK.horizon} post-action transitions; {CLOCK.substeps} physical midpoint nodes per decision; '
        'two-draw convergence certificate and physical energy reconstruction validated'
    )
    print('Audit:', out.resolve())
    return 0

if __name__=='__main__':main()
