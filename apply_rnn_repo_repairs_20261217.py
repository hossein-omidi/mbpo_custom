
#!/usr/bin/env python3
# Guarded repair for the RNN branch of mbpo_custom.
# Reviewed base: branch RNN, commit d62ad7754a337af33698878a4a97400c2a3ab2ad.
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone

BASE_COMMIT = "d62ad7754a337af33698878a4a97400c2a3ab2ad"
BACKUP_ROOT = Path(".pv_rnn_repair_backups") / "20261217"
ROOT = Path.cwd()

BOUNDED_RELATIVE_TEST = r'''
# Geometry10 relative-action contract tests; no NSRDB weather required.
from types import SimpleNamespace
import importlib
import numpy as np
import pandas as pd
import pytest

from mbpo.geometry10 import (
    ACTION_SEMANTICS, AZIMUTH_MIN_DEG, AZIMUTH_MAX_DEG,
    target_orientation_from_action, action_for_target_orientation,
    hold_action, validate_target_actuation, validate_daylight_azimuth,
    decode_panel_azimuth, pose_transition, build,
)
from mbpo.env.interval_physics import pose_at_time, recorded_midpoint_poses
from mbpo.env.simulation_clock import CLOCK


def test_relative_action_inverse_and_hold():
    rng = np.random.default_rng(20261217)
    n = 2048
    tilt = rng.uniform(10.0, 80.0, n)
    azimuth = rng.uniform(60.0, 300.0, n)
    actions = rng.uniform(-1.0, 1.0, (n, 2)).astype(np.float32)
    target_tilt, target_azimuth, delta_tilt, delta_azimuth = (
        target_orientation_from_action(tilt, azimuth, actions)
    )
    np.testing.assert_allclose(delta_tilt, 5.0 * actions[:, 0], atol=1e-12)
    np.testing.assert_allclose(delta_azimuth, 10.0 * actions[:, 1], atol=1e-12)
    np.testing.assert_allclose(target_tilt, tilt + delta_tilt, atol=1e-12)
    np.testing.assert_allclose(target_azimuth, azimuth + delta_azimuth, atol=1e-12)
    np.testing.assert_allclose(
        action_for_target_orientation(tilt, azimuth, target_tilt, target_azimuth),
        actions, atol=1e-6, rtol=0,
    )
    assert "relative" in ACTION_SEMANTICS and "bounded" in ACTION_SEMANTICS
    for b, g in ((30.0, 180.0), (0.0, 45.0), (90.0, 315.0)):
        np.testing.assert_allclose(
            target_orientation_from_action(b, g, hold_action(b, g)),
            [b, g, 0.0, 0.0], atol=1e-12, rtol=0,
        )
    for bad in ([1.00001, 0.0], [0.0, -1.00001], [np.nan, 0.0]):
        with pytest.raises(ValueError):
            target_orientation_from_action(30.0, 180.0, bad)
    with pytest.raises(ValueError):
        target_orientation_from_action(30.0, 359.0, [0.0, 0.0])
    with pytest.raises(ValueError):
        action_for_target_orientation(30.0, 180.0, 30.0, 0.0)


def test_end_stops_and_full_range_are_reached_by_repeated_actions():
    upper = target_orientation_from_action(89.0, 310.0, [1.0, 1.0])
    lower = target_orientation_from_action(1.0, 50.0, [-1.0, -1.0])
    np.testing.assert_allclose(upper, [90.0, 315.0, 1.0, 5.0])
    np.testing.assert_allclose(lower, [0.0, 45.0, -1.0, -5.0])

    tilt, azimuth = 0.0, 45.0
    for _ in range(27):
        tilt, azimuth, dt, da = target_orientation_from_action(
            tilt, azimuth, [1.0, 1.0]
        )
        assert 0.0 <= tilt <= 90.0
        assert AZIMUTH_MIN_DEG <= azimuth <= AZIMUTH_MAX_DEG
        assert abs(dt) <= 5.0 and abs(da) <= 10.0
    assert tilt == pytest.approx(90.0)
    assert azimuth == pytest.approx(315.0)

    for _ in range(27):
        tilt, azimuth, dt, da = target_orientation_from_action(
            tilt, azimuth, [-1.0, -1.0]
        )
        assert 0.0 <= tilt <= 90.0
        assert AZIMUTH_MIN_DEG <= azimuth <= AZIMUTH_MAX_DEG
        assert abs(dt) <= 5.0 and abs(da) <= 10.0
    assert tilt == pytest.approx(0.0)
    assert azimuth == pytest.approx(45.0)

    seconds = validate_target_actuation(
        "geometry", 1.0, 30.0, 1.5, 2.0, CLOCK.control_dt_h
    )
    assert seconds == pytest.approx(5.0 / 1.5 + 10.0 / 2.0)


def test_real_fake_geometry_parity_at_edges():
    rng = np.random.default_rng(17)
    n = 4096
    tilt = rng.uniform(0.0, 90.0, n)
    azimuth = rng.uniform(45.0, 315.0, n)
    tilt[:4] = [0.0, 90.0, 0.0, 90.0]
    azimuth[:4] = [45.0, 315.0, 315.0, 45.0]
    remaining = rng.integers(1, CLOCK.horizon + 1, n)
    actions = rng.uniform(-1.0, 1.0, (n, 2)).astype(np.float32)
    actions[:4] = [[1, 1], [-1, -1], [1, -1], [-1, 1]]
    states = np.stack([
        build(120.0, 40.0, 20.0, b, g, 60.0, 100.0, r / CLOCK.horizon)
        for b, g, r in zip(tilt, azimuth, remaining)
    ])
    expected_tilt, expected_azimuth, expected_dt, expected_da = (
        target_orientation_from_action(tilt, azimuth, actions)
    )
    new_tilt, new_azimuth, tau, dt, da, done = pose_transition(
        states, actions, CLOCK.horizon
    )
    np.testing.assert_allclose(new_tilt * 90.0, expected_tilt, atol=2e-5, rtol=0)
    np.testing.assert_allclose(
        decode_panel_azimuth(new_azimuth), expected_azimuth, atol=2e-5, rtol=0
    )
    np.testing.assert_allclose(dt, expected_dt, atol=2e-5, rtol=0)
    np.testing.assert_allclose(da, expected_da, atol=2e-5, rtol=0)
    np.testing.assert_array_equal(done, remaining == 1)
    np.testing.assert_allclose(tau, (remaining - 1) / CLOCK.horizon)
    real_cost = 30.0 * (np.abs(expected_dt) / 1.5 + np.abs(expected_da) / 2.0) / 3.6e6
    fake_cost = 30.0 * (np.abs(dt) / 1.5 + np.abs(da) / 2.0) / 3.6e6
    np.testing.assert_allclose(real_cost, fake_cost, atol=1e-10, rtol=0)


def test_mechanical_path_and_full_range_duration():
    start = (30.0, 180.0)
    forward = target_orientation_from_action(*start, [1.0, 1.0])
    reverse = target_orientation_from_action(forward[0], forward[1], [-1.0, -1.0])
    np.testing.assert_allclose(forward, [35.0, 190.0, 5.0, 10.0])
    np.testing.assert_allclose(reverse, [30.0, 180.0, -5.0, -10.0])
    assert validate_target_actuation(
        "geometry", 1.0, 30.0, 1.5, 2.0, CLOCK.control_dt_h
    ) == pytest.approx(5.0 / 1.5 + 10.0 / 2.0)
    t = (np.arange(CLOCK.substeps) + 0.5) * CLOCK.integration_dt_s
    beta, az = pose_at_time(*start, *forward[2:], t, 1.5, 2.0)
    beta_back, az_back = pose_at_time(
        forward[0], forward[1], *reverse[2:], t, 1.5, 2.0
    )
    assert (np.diff(az) >= 0).all() and (np.diff(az_back) <= 0).all()
    assert az.min() >= 45.0 and az.max() <= 315.0
    assert az_back.min() >= 45.0 and az_back.max() <= 315.0
    rb, rg = recorded_midpoint_poses(
        [forward[0], reverse[0]], [forward[1], reverse[1]],
        [forward[2], reverse[2]], [forward[3], reverse[3]], 1.5, 2.0,
    )
    np.testing.assert_allclose(rg, [az, az_back], atol=1e-10)
    np.testing.assert_allclose(rb, [beta, beta_back], atol=1e-10)
    with pytest.raises(ValueError):
        pose_at_time(30.0, 315.0, 0.0, 90.0, t, 1.5, 2.0)
    with pytest.raises(ValueError):
        recorded_midpoint_poses(30.0, 45.0, 0.0, 90.0, 1.5, 2.0)


def test_bounded_telemetry_never_unwraps():
    from PV_experiments.representation.motion_diagnostics import bounded_azimuth_path
    path = np.array([45.0, 55.0, 65.0, 75.0])
    travel = np.diff(np.r_[45.0, path])
    np.testing.assert_array_equal(bounded_azimuth_path(path, travel, 45.0), path)
    with pytest.raises(ValueError):
        bounded_azimuth_path(path + 360.0, travel, 45.0)
    with pytest.raises(ValueError):
        bounded_azimuth_path([45.0, 316.0], [0.0, 271.0], 45.0)


def test_daylight_contract_is_not_an_action_filter():
    validate_daylight_azimuth([60.0, 91.0, 89.0], [180.0, 0.0, 58.0])
    with pytest.raises(ValueError):
        validate_daylight_azimuth([60.0], [350.0])
    assert target_orientation_from_action(30.0, 180.0, [1.0, -1.0])[1] == 170.0


def test_pvlib_site_daylight_coverage_and_monofacial_beam():
    import pvlib
    loc = pvlib.location.Location(40.72, -74.01, tz="UTC")
    ts = pd.date_range(
        "2024-01-01", "2025-01-01", freq="5min", tz="UTC", inclusive="left"
    )
    sp = loc.get_solarposition(ts)
    validate_daylight_azimuth(sp.zenith, sp.azimuth)
    day = sp.loc[sp.zenith < 90.0, "azimuth"]
    assert day.size > 0
    assert day.min() > AZIMUTH_MIN_DEG and day.max() < AZIMUTH_MAX_DEG
    front = pvlib.irradiance.get_total_irradiance(
        90, 90, 80, 90, 800, 250, 100, albedo=0.2, model="isotropic"
    )
    rear = pvlib.irradiance.get_total_irradiance(
        90, 270, 80, 90, 800, 250, 100, albedo=0.2, model="isotropic"
    )
    assert front["poa_direct"] == pytest.approx(800 * np.sin(np.deg2rad(80)))
    assert rear["poa_direct"] == 0.0
    assert front["poa_global"] > rear["poa_global"] >= 0.0


def test_counterfactual_catalog_and_astronomical_command_are_one_step_feasible():
    from mbpo.env.baseline_contract import astronomical_action
    from PV_experiments.scientific_checks import ACTIONS

    module = importlib.import_module("MBPO_workspace.workflows.06_model_validation")
    state = build(300.0, 100.0, 60.0, 37.0, 251.0, 55.0, 247.0, 1.0)
    probes = dict(module._counterfactual_actions(np.asarray([0.1, 0.2], np.float32), state))
    assert tuple(probes) == ACTIONS
    for action in probes.values():
        assert np.asarray(action).shape == (2,)
        assert np.isfinite(action).all()
        assert np.max(np.abs(action)) <= 1.0
    hold = probes["hold"]
    np.testing.assert_allclose(
        target_orientation_from_action(37.0, 251.0, hold),
        [37.0, 251.0, 0.0, 0.0], atol=1e-5, rtol=0,
    )
    for name in ("tilt_positive", "tilt_negative"):
        assert probes[name][1] == hold[1]
    for name in ("azimuth_positive", "azimuth_negative", "azimuth_upper_bound", "azimuth_lower_bound"):
        assert probes[name][0] == hold[0]
    assert probes["azimuth_upper_bound"][1] == 1.0
    assert probes["azimuth_lower_bound"][1] == -1.0

    for zenith, sun_azimuth in (
        (89.0, 60.0), (40.0, 180.0), (89.0, 300.0), (110.0, 15.0)
    ):
        env = SimpleNamespace(
            tilt=37.0, azimuth=251.0, current_time=None,
            _solar_position=lambda _t, z=zenith, a=sun_azimuth:
                SimpleNamespace(zenith=z, azimuth=a),
        )
        action = astronomical_action(env)
        target = target_orientation_from_action(env.tilt, env.azimuth, action)
        if zenith >= 90.0:
            np.testing.assert_allclose(target, [37.0, 251.0, 0.0, 0.0])
        else:
            _, _, dt, da = target
            assert abs(dt) <= 5.0 and abs(da) <= 10.0
            assert (zenith - env.tilt) * dt >= -1e-10
            assert (sun_azimuth - env.azimuth) * da >= -1e-10
'''


STAGE4_TEST = r'''
# Regression tests for full-precision relative-action actuator auditing.
from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from PostProcessing_MC_patch.tools.verify_mc_environment import (
    expected_actuator_motion, one_episode,
)
from mbpo.env.pvlib_physics import actuator_movement_cost_kwh


def _physical_env(**overrides):
    values = dict(
        tilt=45.0 * (1.0 + float(np.float32(0.7))),
        azimuth=180.0 + 135.0 * float(np.float32(0.8)),
        movement_cost_mode="geometry",
        movement_penalty=0.01,
        actuator_power_w=30.0,
        slew_rate_tilt_deg_s=1.5,
        slew_rate_azimuth_deg_s=2.0,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_actuator_audit_uses_full_precision_pose_and_relative_action():
    env = _physical_env()
    action = np.asarray([-0.5, -0.6], dtype=np.float32)
    result = expected_actuator_motion(env, action)

    expected_target_tilt = float(np.clip(env.tilt + 5.0 * float(action[0]), 0.0, 90.0))
    expected_target_azimuth = float(np.clip(env.azimuth + 10.0 * float(action[1]), 45.0, 315.0))
    expected_delta_tilt = expected_target_tilt - env.tilt
    expected_delta_azimuth = expected_target_azimuth - env.azimuth
    assert result["start_tilt_deg"] == env.tilt
    assert result["start_azimuth_deg"] == env.azimuth
    assert result["target_tilt_deg"] == pytest.approx(expected_target_tilt, abs=1e-12)
    assert result["target_azimuth_deg"] == pytest.approx(expected_target_azimuth, abs=1e-12)
    assert result["delta_tilt_deg"] == pytest.approx(expected_delta_tilt, abs=1e-12)
    assert result["delta_azimuth_deg"] == pytest.approx(expected_delta_azimuth, abs=1e-12)
    expected_seconds = abs(expected_delta_tilt) / 1.5 + abs(expected_delta_azimuth) / 2.0
    assert result["movement_seconds"] == pytest.approx(expected_seconds, abs=1e-12)
    assert result["movement_cost_kwh"] == pytest.approx(
        actuator_movement_cost_kwh(
            expected_delta_tilt, expected_delta_azimuth,
            actuator_power_w=30.0, slew_rate_tilt_deg_s=1.5,
            slew_rate_azimuth_deg_s=2.0, scale=0.01,
        ),
        rel=0.0, abs=1e-15,
    )

    encoded_tilt = np.float32(env.tilt / 90.0)
    decoded_tilt = float(encoded_tilt) * 90.0
    lossy_delta_tilt = expected_target_tilt - decoded_tilt
    lossy_seconds = abs(lossy_delta_tilt) / 1.5 + abs(expected_delta_azimuth) / 2.0
    lossy_cost = actuator_movement_cost_kwh(
        lossy_delta_tilt, expected_delta_azimuth,
        actuator_power_w=30.0, slew_rate_tilt_deg_s=1.5,
        slew_rate_azimuth_deg_s=2.0, scale=0.01,
    )
    assert abs(lossy_cost - result["movement_cost_kwh"]) < 1e-10
    assert abs(lossy_seconds - result["movement_seconds"]) > 1e-9


def test_actuator_audit_rejects_legacy_movement_cost_mode():
    env = _physical_env(movement_cost_mode="legacy")
    with pytest.raises(AssertionError, match="requires geometry movement cost"):
        expected_actuator_motion(env, np.asarray([0.0, 0.0], dtype=np.float32))


def test_actuator_audit_keeps_duration_when_energy_penalty_is_zero():
    env = _physical_env(movement_penalty=0.0)
    result = expected_actuator_motion(env, np.asarray([-0.5, -0.6], dtype=np.float32))
    expected_target_tilt = float(np.clip(env.tilt - 2.5, 0.0, 90.0))
    expected_target_azimuth = float(np.clip(env.azimuth - 6.0, 45.0, 315.0))
    expected_seconds = abs(expected_target_tilt - env.tilt) / 1.5 + abs(expected_target_azimuth - env.azimuth) / 2.0
    assert result["movement_seconds"] == pytest.approx(expected_seconds, abs=1e-12)
    assert result["movement_cost_kwh"] == 0.0


def test_episode_audit_uses_exact_pose_for_cost_and_midpoint_reconstruction():
    source = inspect.getsource(one_episode)
    assert "physical_motion = expected_actuator_motion(u, action)" in source
    assert "initial_tilt = physical_start_tilt" in source
    assert "initial_azimuth = physical_start_azimuth" in source
    assert "float(before[3] * 90.0)" not in source
'''


MULTIRATE_FIRST_TEST = r'''def test_bounded_full_slew_actual_geometry_and_pvlib_path_energy():
    # One normalized action is a bounded relative increment. Full mechanical
    # travel is reached only by repeated control intervals.
    start = (30.0, 180.0)
    p = target_orientation_from_action(*start, [1.0, 1.0])
    m = target_orientation_from_action(p[0], p[1], [-1.0, -1.0])
    np.testing.assert_allclose(p, [35.0, 190.0, 5.0, 10.0])
    np.testing.assert_allclose(m, [30.0, 180.0, -5.0, -10.0])
    expected_seconds = 5.0 / 1.5 + 10.0 / 2.0
    assert actuator_movement_cost_kwh(*p[2:]) == pytest.approx(30.0 * expected_seconds / 3.6e6)
    assert actuator_movement_cost_kwh(*p[2:]) == pytest.approx(
        actuator_movement_cost_kwh(*m[2:])
    )

    t = (np.arange(CLOCK.substeps) + 0.5) * CLOCK.integration_dt_s
    bp, gp = pose_at_time(*start, *p[2:], t, 1.5, 2.0)
    bm, gm = pose_at_time(p[0], p[1], *m[2:], t, 1.5, 2.0)
    assert (np.diff(gp) >= 0).all() and (np.diff(gm) <= 0).all()
    assert gp.min() >= 45.0 and gp.max() <= 315.0
    assert gm.min() >= 45.0 and gm.max() <= 315.0

    rb, rg = recorded_midpoint_poses(
        [p[0], m[0]], [p[1], m[1]], [p[2], m[2]], [p[3], m[3]], 1.5, 2.0
    )
    np.testing.assert_allclose(rg, [gp, gm], atol=1e-10)
    np.testing.assert_allclose(rb, [bp, bm], atol=1e-10)

    kw = dict(
        area=1.0, efficiency=0.18, power_model="pvwatts_sapm",
        temp_air_c=20.0, wind_speed_ms=2.0, wind_reference_height_m=2.0,
        gamma_pdc=-0.004, sapm_mount="open_rack_glass_polymer",
        wind_powerlaw_exponent=0.14, surface_albedo=0.2,
    )
    pp, *_ = compute_pv_power_batch(bp, gp, 60.0, 90.0, 800.0, 500.0, 100.0, **kw)
    pm, *_ = compute_pv_power_batch(bm, gm, 60.0, 90.0, 800.0, 500.0, 100.0, **kw)
    for betas, azimuths, powers in ((bp, gp, pp), (bm, gm, pm)):
        scalar = [
            compute_pv_power(b, g, 60.0, 90.0, 800.0, 500.0, 100.0, **kw).power_w
            for b, g in zip(betas, azimuths)
        ]
        np.testing.assert_allclose(powers, scalar, atol=1e-9, rtol=0)
        assert integrate_power(powers, CLOCK.integration_dt_s) == pytest.approx(
            sum(scalar) * CLOCK.integration_dt_s / 3.6e6
        )
'''


def _git_output(args: list[str], cwd: Path) -> str:
    p = subprocess.run(["git", *args], cwd=cwd, text=True, capture_output=True)
    if p.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed: {p.stderr.strip()}")
    return p.stdout.strip()


def _replace_once(files: dict[Path, str], rel: str, old: str, new: str) -> None:
    path = Path(rel)
    if path not in files:
        files[path] = (ROOT / path).read_text(encoding="utf-8")
    source = files[path]
    if new in source:
        return
    if old in source:
        count = source.count(old)
        if count != 1:
            raise RuntimeError(f"{rel}: expected one anchor occurrence, found {count}")
        files[path] = source.replace(old, new, 1)
    else:
        raise RuntimeError(f"{rel}: expected source anchor not found; no files written")


def _replace_regex_once(files: dict[Path, str], rel: str, pattern: str, replacement: str) -> None:
    path = Path(rel)
    if path not in files:
        files[path] = (ROOT / path).read_text(encoding="utf-8")
    source = files[path]
    updated, count = re.subn(pattern, replacement, source, count=1, flags=re.S)
    if count == 1:
        files[path] = updated
    elif replacement in source:
        return
    else:
        raise RuntimeError(f"{rel}: regex source anchor not found; no files written")


def _replace_entire_file(files: dict[Path, str], rel: str, marker: str, content: str) -> None:
    path = Path(rel)
    if path not in files:
        files[path] = (ROOT / path).read_text(encoding="utf-8")
    source = files[path]
    if marker in source:
        files[path] = content.rstrip() + "\n"
    elif content.strip() == source.strip():
        return
    else:
        raise RuntimeError(f"{rel}: expected legacy marker not found; no files written")


def build_changes(root: Path) -> dict[Path, str]:
    global ROOT
    ROOT = root
    files: dict[Path, str] = {}

    # Pytest defaults must match the repository's documented canonical suite.
    _replace_once(
        files, "pytest.ini", "testpaths = .",
        "testpaths =\n    SAC_workspace/tests\n    SB3_workspace/tests\n    MBPO_workspace/tests",
    )
    _replace_once(
        files, "pytest.ini",
        "# Collect only the active root/workspace test suites; never recurse into old copies.",
        "# Default collection is the current RNN/Geometry10 release suite. Historical\n"
        "# root tests/ and geometry10_tests/ contain Stage-A/Stage-2 contracts and are\n"
        "# run only when explicitly selected. The managed runner adds the current\n"
        "# scientific representation test with --scientific-tests.",
    )

    # Standalone SAC's Weather-GRU default must not leak into MBPO or other modes.
    _replace_once(
        files, "SAC_workspace/src/config/config.py",
        "POLICY_ENCODER = os.environ.get('PV_POLICY_ENCODER', 'weather_gru')\n"
        "WEATHER_GRU = dict(type='weather_gru', window_size=8, hidden_size=8, padding_type='reset')\n\n\n"
        "def configured_policy_encoder(mode):\n"
        "    if POLICY_ENCODER == 'mlp':\n"
        "        return None\n"
        "    if POLICY_ENCODER != 'weather_gru':\n"
        "        raise ValueError(f'Unknown PV_POLICY_ENCODER: {POLICY_ENCODER!r}')\n"
        "    from SB3_workspace.features import normalize_encoder\n"
        "    return normalize_encoder(mode, WEATHER_GRU)",
        "POLICY_ENCODER = os.environ.get('PV_POLICY_ENCODER', 'auto')\n"
        "WEATHER_GRU = dict(type='weather_gru', window_size=8, hidden_size=8, padding_type='reset')\n"
        "_POLICY_ENCODER_UNSET = object()\n\n\n"
        "def configured_policy_encoder(mode):\n"
        "    # Weather-GRU is the standalone solar-relative SAC default, not a\n"
        "    # global encoder for every learner or observation mode.\n"
        "    if POLICY_ENCODER == 'auto':\n"
        "        if mode != 'thermal6_solar_relative':\n"
        "            return None\n"
        "        selected = WEATHER_GRU\n"
        "    elif POLICY_ENCODER == 'mlp':\n"
        "        return None\n"
        "    elif POLICY_ENCODER == 'weather_gru':\n"
        "        selected = WEATHER_GRU\n"
        "    else:\n"
        "        raise ValueError(f'Unknown PV_POLICY_ENCODER: {POLICY_ENCODER!r}')\n"
        "    from SB3_workspace.features import normalize_encoder\n"
        "    return normalize_encoder(mode, selected)",
    )
    _replace_once(
        files, "SAC_workspace/src/config/config.py",
        "def load_config(require_data: bool = True, *, power_model='pvwatts_sapm',\n"
        "                wind_reference_height_m=2.0, gamma_pdc=-0.004,\n"
        "                sapm_mount='open_rack_glass_polymer',\n"
        "                wind_powerlaw_exponent=0.14, weather_uncertainty=None) -> SACConfig:",
        "def load_config(require_data: bool = True, *, power_model='pvwatts_sapm',\n"
        "                wind_reference_height_m=2.0, gamma_pdc=-0.004,\n"
        "                sapm_mount='open_rack_glass_polymer',\n"
        "                wind_powerlaw_exponent=0.14, weather_uncertainty=None,\n"
        "                policy_observation_mode=None,\n"
        "                policy_encoder=_POLICY_ENCODER_UNSET) -> SACConfig:",
    )
    _replace_once(
        files, "SAC_workspace/src/config/config.py",
        "    nsrdb = _named_function_dict(_BASE, 'nsrdb_environment_kwargs', 'kw')",
        "    policy_mode = (POLICY_OBSERVATION_MODE if policy_observation_mode is None\n"
        "                   else str(policy_observation_mode))\n"
        "    nsrdb = _named_function_dict(_BASE, 'nsrdb_environment_kwargs', 'kw')",
    )
    _replace_once(
        files, "SAC_workspace/src/config/config.py",
        "    if POLICY_OBSERVATION_MODE not in ('geometry10', 'thermal6', 'thermal6_ghi', 'thermal6_diffuse', 'thermal6_solar_relative'):\n"
        "        raise ValueError('Unknown policy observation mode')\n"
        "    if POLICY_OBSERVATION_MODE in ('thermal6', 'thermal6_ghi', 'thermal6_diffuse', 'thermal6_solar_relative'):\n"
        "        if power_model != 'pvwatts_sapm':\n"
        "            raise ValueError('Thermal6-family modes require PVWatts/SAPM')\n"
        "        algo['policy_observation_mode'] = POLICY_OBSERVATION_MODE\n"
        "    encoder = configured_policy_encoder(POLICY_OBSERVATION_MODE)\n"
        "    if encoder is not None:\n"
        "        algo['policy_encoder'] = encoder\n"
        "    if POLICY_OBSERVATION_MODE in ('thermal6_ghi', 'thermal6_diffuse', 'thermal6_solar_relative'):",
        "    if policy_mode not in ('geometry10', 'thermal6', 'thermal6_ghi', 'thermal6_diffuse', 'thermal6_solar_relative'):\n"
        "        raise ValueError('Unknown policy observation mode')\n"
        "    if policy_mode in ('thermal6', 'thermal6_ghi', 'thermal6_diffuse', 'thermal6_solar_relative'):\n"
        "        if power_model != 'pvwatts_sapm':\n"
        "            raise ValueError('Thermal6-family modes require PVWatts/SAPM')\n"
        "        algo['policy_observation_mode'] = policy_mode\n"
        "    if policy_encoder is _POLICY_ENCODER_UNSET:\n"
        "        encoder = configured_policy_encoder(policy_mode)\n"
        "    elif policy_encoder is None or policy_encoder == 'mlp':\n"
        "        encoder = None\n"
        "    elif policy_encoder == 'weather_gru':\n"
        "        from SB3_workspace.features import normalize_encoder\n"
        "        encoder = normalize_encoder(policy_mode, WEATHER_GRU)\n"
        "    else:\n"
        "        from SB3_workspace.features import normalize_encoder\n"
        "        encoder = normalize_encoder(policy_mode, policy_encoder)\n"
        "    if encoder is not None:\n"
        "        algo['policy_encoder'] = encoder\n"
        "    if policy_mode in ('thermal6_ghi', 'thermal6_diffuse', 'thermal6_solar_relative'):",
    )

    # MBPO is physically paired with Geometry10, not the standalone SAC RNN input.
    _replace_once(
        files, "MBPO_workspace/src/config.py",
        "        weather_uncertainty=weather_uncertainty)",
        "        weather_uncertainty=weather_uncertainty,\n"
        "        policy_observation_mode='geometry10', policy_encoder=None)",
    )

    # Capture native optimizer metrics for both standalone SAC and MBPO.
    _replace_once(
        files, "SB3_workspace/workflow.py",
        "    if mbpo:\n"
        "        model.learn(total_timesteps=horizon, reset_num_timesteps=False,\n"
        "                    callback=callback, progress_bar=False)\n"
        "    else:\n"
        "        with instrument_sac_training(model):\n"
        "            model.learn(total_timesteps=horizon, reset_num_timesteps=False,\n"
        "                        callback=callback, progress_bar=False)",
        "    with instrument_sac_training(model):\n"
        "        model.learn(total_timesteps=horizon, reset_num_timesteps=False,\n"
        "                    callback=callback, progress_bar=False)",
    )

    # Keep fake-environment actuator feasibility identical to the real environment.
    _replace_once(
        files, "MBPO_workspace/src/dynamics.py",
        "        self.max_delta_tilt_deg = getattr(e, 'max_delta_tilt', None)\n"
        "        self.max_delta_azimuth_deg = getattr(e, 'max_delta_azimuth', None)",
        "        self.max_delta_tilt_deg = getattr(\n"
        "            e, 'max_delta_tilt', getattr(e, 'max_delta_tilt_deg', None))\n"
        "        self.max_delta_azimuth_deg = getattr(\n"
        "            e, 'max_delta_azimuth', getattr(e, 'max_delta_azimuth_deg', None))",
    )
    _replace_once(
        files, "MBPO_workspace/src/dynamics.py",
        "        validate_target_actuation(\n"
        "            self.movement_cost_mode, self.movement_penalty, self.actuator_power_w,\n"
        "            self.slew_rate_tilt_deg_s, self.slew_rate_azimuth_deg_s, self.interval_hours)",
        "        validate_target_actuation(\n"
        "            self.movement_cost_mode, self.movement_penalty, self.actuator_power_w,\n"
        "            self.slew_rate_tilt_deg_s, self.slew_rate_azimuth_deg_s, self.interval_hours,\n"
        "            max_delta_tilt_deg=self.max_delta_tilt_deg,\n"
        "            max_delta_azimuth_deg=self.max_delta_azimuth_deg)",
    )
    _replace_once(
        files, "MBPO_workspace/src/dynamics.py",
        "raise ValueError('Fake and real environment must share the canonical Geometry10 clock')",
        "raise ValueError('Fake and real environment horizon/periods/interval must share the canonical Geometry10 clock')",
    )

    _replace_once(
        files, "mbpo/env/baseline_contract.py",
        "        max_delta_tilt_deg=env.max_delta_tilt,\n"
        "        max_delta_azimuth_deg=env.max_delta_azimuth)",
        "        max_delta_tilt_deg=getattr(env, 'max_delta_tilt',\n"
        "                                  getattr(env, 'max_delta_tilt_deg', None)),\n"
        "        max_delta_azimuth_deg=getattr(env, 'max_delta_azimuth',\n"
        "                                      getattr(env, 'max_delta_azimuth_deg', None)))",
    )
    _replace_once(
        files, "mbpo/env/baseline_contract.py",
        "raise ValueError('Fixed-mount hold command or movement mismatch')",
        "raise ValueError('Fixed-mount action or movement mismatch')",
    )
    _replace_once(
        files, "PostProcessing_MC_patch/tools/verify_mc_environment.py",
        "            max_delta_tilt_deg=env.max_delta_tilt,\n"
        "            max_delta_azimuth_deg=env.max_delta_azimuth,",
        "            max_delta_tilt_deg=getattr(env, 'max_delta_tilt',\n"
        "                                      getattr(env, 'max_delta_tilt_deg', None)),\n"
        "            max_delta_azimuth_deg=getattr(env, 'max_delta_azimuth',\n"
        "                                          getattr(env, 'max_delta_azimuth_deg', None)),",
    )

    # Migrate active tests from the retired absolute-action contract.
    _replace_entire_file(
        files, "MBPO_workspace/tests/test_bounded_absolute_mdp.py",
        "Regression tests for the new joint-position MDP",
        BOUNDED_RELATIVE_TEST,
    )
    _replace_entire_file(
        files, "MBPO_workspace/tests/test_stage4_actuator_audit.py",
        "expected_target_tilt = 45.0 * (1.0 + float(action[0]))",
        STAGE4_TEST,
    )
    _replace_regex_once(
        files, "SB3_workspace/tests/test_multirate_physics.py",
        r"def test_bounded_full_slew_actual_geometry_and_pvlib_path_energy\(\):.*?(?=\n\n@pytest\.mark\.parametrize)",
        MULTIRATE_FIRST_TEST.rstrip(),
    )
    _replace_once(
        files, "MBPO_workspace/tests/test_model_math.py",
        "np.testing.assert_allclose(ns[:,3],[1.,0.],atol=1e-6)",
        "np.testing.assert_allclose(ns[:,3],[1.,4.0/90.0],atol=1e-6)",
    )
    _replace_once(
        files, "MBPO_workspace/tests/test_replay_isolation_and_mixing.py",
        "return np.asarray([dni,.4,.4,.5,0.,1.,.5,0.,1.,tau],dtype=np.float32)",
        "return np.asarray([dni,.4,.4,.5,0.,-1.,.5,0.,1.,tau],dtype=np.float32)",
    )
    _replace_once(
        files, "MBPO_workspace/tests/test_replay_isolation_and_mixing.py",
        "1.-(t+1)/24.",
        "1.-(t+1)/195.",
    )
    _replace_once(
        files, "MBPO_workspace/tests/test_replay_isolation_and_mixing.py",
        "next_state[-1]-=1./24.",
        "next_state[-1]-=1./195.",
    )
    _replace_once(
        files, "SAC_workspace/tests/test_sac_math.py",
        "return np.asarray([.1,.2,.05,.3,0.,1.,.5,0.,1.,tau],dtype=np.float32)",
        "return np.asarray([.1,.2,.05,.3,0.,-1.,.5,0.,1.,tau],dtype=np.float32)",
    )
    _replace_once(
        files, "SAC_workspace/tests/test_sac_math.py",
        "(117-(i+1))/117.",
        "(195-(i+1))/195.",
    )
    _replace_once(
        files, "SAC_workspace/tests/test_sac_math.py",
        "1./117.",
        "1./195.",
    )
    _replace_once(
        files, "SAC_workspace/tests/test_contract.py",
        "self.assertEqual(cfg.algo['hidden_sizes'], (64,64))",
        "self.assertEqual(cfg.algo['hidden_sizes'], (128,128))",
    )
    _replace_once(
        files, "SB3_workspace/tests/test_thermal6_ghi_mode.py",
        "assert critic_grid(agent, [(state, action, 0.2)])\n"
        "    assert critic_grid(agent, [(state, action, 0.8)]) == []",
        "assert critic_grid(agent, [(state, action, 0.2, 30.0, 180.0, 5.0, 10.0)])\n"
        "    assert critic_grid(agent, [(state, action, 0.8, 30.0, 180.0, 5.0, 10.0)]) == []",
    )

    for rel, content in files.items():
        if rel.suffix == ".py":
            compile(content, str(rel), "exec")
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description="Guarded RNN branch source and test repair.")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--check", action="store_true", help="check anchors only; do not write")
    parser.add_argument("--apply", action="store_true", help="apply guarded changes with backups")
    parser.add_argument("--verify", action="store_true", help="run canonical pytest and scientific check")
    args = parser.parse_args()
    if sum((args.check, args.apply, args.verify)) != 1:
        parser.error("choose exactly one of --check, --apply, or --verify")

    root = args.root.resolve()
    if not (root / ".git").exists():
        raise SystemExit(f"Not a Git repository: {root}")
    branch = _git_output(["rev-parse", "--abbrev-ref", "HEAD"], root)
    head = _git_output(["rev-parse", "HEAD"], root)
    if branch != "RNN":
        raise SystemExit(f"Expected updated RNN branch; found branch {branch!r}")
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", BASE_COMMIT, "HEAD"],
        cwd=root, text=True, capture_output=True,
    )
    if ancestor.returncode != 0:
        raise SystemExit(
            f"HEAD {head} is not based on reviewed RNN commit {BASE_COMMIT}; "
            "inspect the updated source before applying."
        )

    global ROOT
    ROOT = root
    changes = build_changes(root)
    if args.check:
        print(f"Preflight passed: {len(changes)} files match the reviewed RNN source anchors.")
        print(f"Branch: {branch}; HEAD: {head}")
        print("No files changed.")
        return 0

    if args.apply:
        dirty = _git_output(["status", "--porcelain"], root)
        changed_targets = []
        targets = {str(p) for p in changes}
        for line in dirty.splitlines():
            rel = line[3:].strip()
            if rel in targets:
                changed_targets.append(rel)
        if changed_targets:
            raise SystemExit(
                "Refusing to overwrite locally modified target files: "
                + ", ".join(changed_targets)
            )
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup = root / BACKUP_ROOT / stamp
        backup.mkdir(parents=True, exist_ok=False)
        originals = {}
        for rel in changes:
            path = root / rel
            originals[rel] = path.read_bytes()
            target = backup / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        written = []
        try:
            for rel, content in changes.items():
                path = root / rel
                temp = path.with_suffix(path.suffix + ".rnn-repair-tmp")
                temp.write_text(content, encoding="utf-8")
                os.replace(temp, path)
                written.append(rel)
            compile_targets = [str(p) for p in changes if p.suffix == ".py"]
            p = subprocess.run(
                [sys.executable, "-m", "compileall", "-q", *compile_targets],
                cwd=root, text=True, capture_output=True,
            )
            if p.returncode:
                raise RuntimeError(p.stderr or p.stdout or "compileall failed")
        except Exception:
            for rel in written:
                (root / rel).write_bytes(originals[rel])
            raise
        print(f"Applied {len(changes)} guarded changes.")
        print(f"Backups: {backup.relative_to(root)}")
        print("No checkpoints, datasets, experiment outputs, or trained policies were changed.")
        print("Next: python -m pytest -q")
        print("Then: bash pv_experiment_runner_v2/run_pv_experiment.sh --phase check --scientific-tests")
        return 0

    if args.verify:
        commands = [
            [sys.executable, "-m", "pytest", "-q", "-ra"],
            ["bash", "pv_experiment_runner_v2/run_pv_experiment.sh",
             "--phase", "check", "--scientific-tests"],
        ]
        for command in commands:
            print("+", " ".join(command), flush=True)
            p = subprocess.run(command, cwd=root)
            if p.returncode:
                return p.returncode
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
