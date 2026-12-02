"""Regression tests for full-precision actuator auditing in Stage 4."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from PostProcessing_MC_patch.tools.verify_mc_environment import expected_actuator_motion, one_episode
import inspect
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


def test_actuator_audit_uses_full_precision_pose_not_float32_observation():
    env = _physical_env()
    action = np.asarray([-0.5, -0.6], dtype=np.float32)

    result = expected_actuator_motion(env, action)

    assert result["start_tilt_deg"] == env.tilt
    expected_target_tilt = 45.0 * (1.0 + float(action[0]))
    expected_delta_tilt = expected_target_tilt - env.tilt
    assert result["target_tilt_deg"] == pytest.approx(expected_target_tilt, abs=1e-12)
    assert result["delta_tilt_deg"] == pytest.approx(expected_delta_tilt, abs=1e-12)
    expected_target_azimuth = 180.0 + 135.0 * float(action[1])
    expected_delta_azimuth = expected_target_azimuth - env.azimuth
    assert result["delta_azimuth_deg"] == expected_delta_azimuth
    assert result["target_azimuth_deg"] == pytest.approx(expected_target_azimuth, abs=1e-12)
    expected_seconds = abs(expected_delta_tilt) / 1.5 + abs(expected_delta_azimuth) / 2.0
    assert result["movement_seconds"] == pytest.approx(expected_seconds, abs=1e-12)
    assert result["movement_cost_kwh"] == pytest.approx(
        actuator_movement_cost_kwh(
            expected_delta_tilt, expected_delta_azimuth,
            actuator_power_w=30.0,
            slew_rate_tilt_deg_s=1.5,
            slew_rate_azimuth_deg_s=2.0,
            scale=0.01,
        ),
        rel=0.0, abs=1e-15,
    )

    # Reproduce the old bug: float32 state encoding introduces a duration
    # discrepancy larger than the previous 1 ns audit tolerance.
    encoded_tilt = np.float32(env.tilt / 90.0)
    # pose_transition casts the float32 state to float64 before decoding degrees.
    decoded_tilt = float(encoded_tilt) * 90.0
    lossy_delta_tilt = expected_target_tilt - decoded_tilt
    lossy_seconds = abs(lossy_delta_tilt) / 1.5 + abs(expected_delta_azimuth) / 2.0
    lossy_cost = actuator_movement_cost_kwh(
        lossy_delta_tilt, expected_delta_azimuth,
        actuator_power_w=30.0,
        slew_rate_tilt_deg_s=1.5,
        slew_rate_azimuth_deg_s=2.0,
        scale=0.01,
    )
    # The old energy-cost comparison still fits its loose 1e-10 kWh
    # tolerance; the old duration comparison fails its 1 ns tolerance.
    assert abs(lossy_cost - result["movement_cost_kwh"]) < 1e-10
    assert abs(lossy_seconds - result["movement_seconds"]) > 1e-9


def test_actuator_audit_rejects_legacy_movement_cost_mode():
    env = _physical_env(movement_cost_mode="legacy")
    with pytest.raises(AssertionError, match="requires geometry movement cost"):
        expected_actuator_motion(env, np.asarray([0.0, 0.0], dtype=np.float32))


def test_actuator_audit_keeps_duration_when_energy_penalty_is_zero():
    env = _physical_env(movement_penalty=0.0)
    result = expected_actuator_motion(env, np.asarray([-0.5, -0.6], dtype=np.float32))
    expected_target_tilt = 45.0 * (1.0 + float(np.float32(-0.5)))
    expected_delta_tilt = expected_target_tilt - env.tilt
    expected_seconds = abs(expected_delta_tilt) / 1.5 + abs(180.0 + 135.0 * float(np.float32(-0.6)) - env.azimuth) / 2.0
    assert result["movement_seconds"] == pytest.approx(expected_seconds, abs=1e-12)
    assert result["movement_cost_kwh"] == 0.0


def test_episode_audit_uses_exact_pose_for_cost_and_midpoint_reconstruction():
    source = inspect.getsource(one_episode)
    assert "physical_motion = expected_actuator_motion(u, action)" in source
    assert "initial_tilt = physical_start_tilt" in source
    assert "initial_azimuth = physical_start_azimuth" in source
    assert "float(before[3] * 90.0)" not in source
