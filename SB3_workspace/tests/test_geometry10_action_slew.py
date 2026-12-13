import numpy as np
import pytest

from mbpo.geometry10 import (
    action_for_target_orientation,
    build,
    pose_transition,
    requested_delta_from_action,
    decode_panel_azimuth,
    target_orientation_from_action,
)


def test_normalized_relative_action_maps_directly_to_physical_increment():
    pose = target_orientation_from_action(
        30.0, 180.0, np.array([0.5, -0.25], dtype=np.float32),
        max_delta_tilt_deg=5.0, max_delta_azimuth_deg=10.0)
    assert pose == pytest.approx((32.5, 177.5, 2.5, -2.5))


def test_zero_action_is_a_pose_independent_hold_command():
    for tilt, azimuth in ((30.0, 180.0), (89.0, 314.0), (1.0, 46.0), (45.0, 45.0)):
        pose = target_orientation_from_action(tilt, azimuth, np.zeros(2))
        assert pose == pytest.approx((tilt, azimuth, 0.0, 0.0))


def test_relative_action_clips_only_motion_blocked_by_mechanical_end_stops():
    pose = target_orientation_from_action(
        89.0, 314.0, np.array([1.0, 1.0]),
        max_delta_tilt_deg=5.0, max_delta_azimuth_deg=10.0)
    assert pose == pytest.approx((90.0, 315.0, 1.0, 1.0))

    pose = target_orientation_from_action(
        1.0, 46.0, np.array([-1.0, -1.0]),
        max_delta_tilt_deg=5.0, max_delta_azimuth_deg=10.0)
    assert pose == pytest.approx((0.0, 45.0, -1.0, -1.0))


def test_target_encoder_returns_normalized_reachable_movement():
    action = action_for_target_orientation(
        30.0, 180.0, 32.5, 185.0,
        max_delta_tilt_deg=5.0, max_delta_azimuth_deg=10.0)
    np.testing.assert_allclose(action, [0.5, 0.5], atol=1e-12)

    pose = target_orientation_from_action(
        30.0, 180.0, action,
        max_delta_tilt_deg=5.0, max_delta_azimuth_deg=10.0)
    assert pose == pytest.approx((32.5, 185.0, 2.5, 5.0))

    distant = action_for_target_orientation(
        30.0, 180.0, 72.0, 315.0,
        max_delta_tilt_deg=5.0, max_delta_azimuth_deg=10.0)
    np.testing.assert_allclose(distant, [1.0, 1.0], atol=1e-12)


def test_requested_increment_is_distinct_from_executed_increment_at_end_stop():
    requested = requested_delta_from_action(
        np.array([1.0, 1.0]),
        max_delta_tilt_deg=5.0, max_delta_azimuth_deg=10.0)
    np.testing.assert_allclose(requested, [5.0, 10.0], atol=1e-12)

    executed = target_orientation_from_action(
        89.0, 314.0, [1.0, 1.0],
        max_delta_tilt_deg=5.0, max_delta_azimuth_deg=10.0)
    assert executed == pytest.approx((90.0, 315.0, 1.0, 1.0))


def test_pose_transition_uses_the_same_relative_action_mapping():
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


def test_relative_parameterization_preserves_the_old_reachable_pose_set():
    rng = np.random.default_rng(20261213)
    for current_tilt, current_azimuth in ((30.0, 180.0), (89.0, 314.0), (1.0, 46.0), (45.0, 315.0)):
        for old_action in rng.uniform(-1.0, 1.0, size=(100, 2)):
            old_requested_tilt = 45.0 * (old_action[0] + 1.0)
            old_requested_azimuth = 180.0 + 135.0 * old_action[1]
            old_next_tilt = np.clip(
                current_tilt + np.clip(old_requested_tilt - current_tilt, -5.0, 5.0),
                0.0, 90.0)
            old_next_azimuth = np.clip(
                current_azimuth + np.clip(old_requested_azimuth - current_azimuth, -10.0, 10.0),
                45.0, 315.0)
            relative_action = np.array([
                (old_next_tilt - current_tilt) / 5.0,
                (old_next_azimuth - current_azimuth) / 10.0,
            ])
            new_pose = target_orientation_from_action(
                current_tilt, current_azimuth, relative_action)
            np.testing.assert_allclose(
                new_pose[:2], [old_next_tilt, old_next_azimuth], atol=1e-10, rtol=0.0)


def test_interior_action_grid_has_no_redundant_executed_poses():
    values = np.linspace(-1.0, 1.0, 25)
    actions = np.stack(np.meshgrid(values, values, indexing="ij"), axis=-1).reshape(-1, 2)
    next_tilt, next_azimuth, _, _ = target_orientation_from_action(30.0, 180.0, actions)
    poses = np.column_stack((next_tilt, next_azimuth))
    assert np.unique(np.round(poses, decimals=8), axis=0).shape[0] == len(actions)


def test_custom_action_scales_are_respected():
    action = action_for_target_orientation(30.0, 180.0, 32.0, 176.0,
        max_delta_tilt_deg=4.0, max_delta_azimuth_deg=8.0)
    np.testing.assert_allclose(action, [0.5, -0.5], atol=1e-12)
    pose = target_orientation_from_action(30.0, 180.0, action,
        max_delta_tilt_deg=4.0, max_delta_azimuth_deg=8.0)
    assert pose == pytest.approx((32.0, 176.0, 2.0, -4.0))


def test_geometry10_build_rejects_panel_azimuth_outside_mechanical_bounds():
    with pytest.raises(ValueError, match='panel pose outside bounded mechanical domain'):
        build(100.0, 40.0, 20.0, 30.0, 359.0, 60.0, 100.0, 1.0)
    for panel_azimuth in (45.0, 315.0):
        state = build(100.0, 40.0, 20.0, 30.0, panel_azimuth, 60.0, 100.0, 1.0)
        assert float(decode_panel_azimuth(state[4:6])) == pytest.approx(panel_azimuth, abs=2e-5)


def test_invalid_command_scale_is_rejected():
    with pytest.raises(ValueError, match="max_delta_tilt_deg"):
        target_orientation_from_action(
            30.0, 180.0, [0.0, 0.0], max_delta_tilt_deg=0.0)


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
