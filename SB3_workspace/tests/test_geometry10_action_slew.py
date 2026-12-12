import numpy as np
import pytest

from mbpo.geometry10 import build, pose_transition, target_orientation_from_action


def test_absolute_target_is_limited_by_current_pose_without_wraparound():
    pose = target_orientation_from_action(
        30.0, 180.0, np.array([1.0, 1.0]),
        max_delta_tilt_deg=5.0, max_delta_azimuth_deg=10.0)
    assert pose == pytest.approx((35.0, 190.0, 5.0, 10.0))

    pose = target_orientation_from_action(
        89.0, 310.0, np.array([-1.0, -1.0]),
        max_delta_tilt_deg=5.0, max_delta_azimuth_deg=10.0)
    assert pose == pytest.approx((84.0, 300.0, -5.0, -10.0))


def test_target_slew_saturates_at_mechanical_end_stops():
    pose = target_orientation_from_action(
        89.0, 314.0, np.array([1.0, 1.0]),
        max_delta_tilt_deg=5.0, max_delta_azimuth_deg=10.0)
    assert pose == pytest.approx((90.0, 315.0, 1.0, 1.0))


def test_pose_transition_uses_same_optional_command_limits():
    state = build(100.0, 40.0, 20.0, 30.0, 180.0, 60.0, 100.0, 1.0)
    result = pose_transition(
        state[None, :], np.array([[1.0, 1.0]], dtype=np.float32), 195,
        max_delta_tilt_deg=5.0, max_delta_azimuth_deg=10.0)
    new_tilt, new_azimuth, _tau, d_tilt, d_azimuth, _done = result
    assert float(new_tilt[0]) * 90.0 == pytest.approx(35.0)
    assert float(d_tilt[0]) == pytest.approx(5.0)
    assert float(d_azimuth[0]) == pytest.approx(10.0)
    decoded = np.rad2deg(np.arctan2(new_azimuth[0, 0], new_azimuth[0, 1])) % 360.0
    assert decoded == pytest.approx(190.0)


def test_invalid_command_limit_is_rejected():
    with pytest.raises(ValueError, match='max_delta_tilt_deg'):
        target_orientation_from_action(
            30.0, 180.0, np.array([0.0, 0.0]), max_delta_tilt_deg=0.0)


def test_reversal_diagnostic_ignores_subthreshold_steps_without_losing_direction():
    from mbpo.env.tracking_diagnostics import motion_diagnostics

    base = {
        "solar_zenith_deg": 45.0,
        "solar_azimuth_deg": 180.0,
        "tilt": 30.0,
        "azimuth": 180.0,
        "dni_wm2": 0.0,
        "delta_azimuth_deg": 0.0,
    }
    infos = [
        {**base, "delta_tilt_deg": 2.0},
        {**base, "delta_tilt_deg": 0.2},
        {**base, "delta_tilt_deg": -2.0},
    ]
    metrics = motion_diagnostics(infos, reversal_threshold_deg=1.0)
    assert metrics["tilt_direction_reversals"] == 1
    assert metrics["azimuth_direction_reversals"] == 0
    assert metrics["tilt_travel_deg"] == pytest.approx(4.2)
