from __future__ import annotations

import unittest
import numpy as np

from mbpo.geometry10 import (
    ACTION_SEMANTICS,
    action_for_target_orientation,
    build,
    hold_action,
    pose_transition,
    target_orientation_from_action,
)


class RelativeActionContractTests(unittest.TestCase):
    def test_action_contract_identifier(self):
        self.assertEqual(
            ACTION_SEMANTICS,
            "geometry10_normalized_relative_increment_bounded_v1",
        )

    def test_zero_action_is_a_hold_at_any_pose(self):
        for tilt, azimuth in ((30.0, 180.0), (89.0, 314.0), (1.0, 46.0)):
            next_tilt, next_azimuth, dtilt, dazimuth = target_orientation_from_action(
                tilt, azimuth, [0.0, 0.0]
            )
            self.assertAlmostEqual(next_tilt, tilt)
            self.assertAlmostEqual(next_azimuth, azimuth)
            self.assertAlmostEqual(dtilt, 0.0)
            self.assertAlmostEqual(dazimuth, 0.0)

    def test_hold_action_is_zero_and_pose_independent(self):
        np.testing.assert_allclose(hold_action(30.0, 180.0), [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(hold_action(89.0, 314.0), [0.0, 0.0], atol=1e-12)

    def test_signed_relative_movement_and_no_azimuth_wrap(self):
        pose = target_orientation_from_action(30.0, 180.0, [0.5, -0.25])
        self.assertAlmostEqual(pose[0], 32.5)
        self.assertAlmostEqual(pose[1], 177.5)
        self.assertAlmostEqual(pose[2], 2.5)
        self.assertAlmostEqual(pose[3], -2.5)

        upper = target_orientation_from_action(30.0, 314.0, [0.0, 1.0])
        self.assertAlmostEqual(upper[1], 315.0)
        self.assertAlmostEqual(upper[3], 1.0)

    def test_target_encoder_is_inverse_on_the_reachable_interior(self):
        action = action_for_target_orientation(30.0, 180.0, 32.5, 185.0)
        np.testing.assert_allclose(action, [0.5, 0.5], atol=1e-12)
        tilt, azimuth, dtilt, dazimuth = target_orientation_from_action(
            30.0, 180.0, action
        )
        self.assertAlmostEqual(tilt, 32.5)
        self.assertAlmostEqual(azimuth, 185.0)
        self.assertAlmostEqual(dtilt, 2.5)
        self.assertAlmostEqual(dazimuth, 5.0)

    def test_geometry10_pose_transition_uses_relative_mapping(self):
        state = build(500.0, 100.0, 100.0, 30.0, 180.0, 40.0, 100.0, 1.0)
        result = pose_transition(state[None, :], [[0.0, 0.0]], 195)
        self.assertAlmostEqual(float(result[0][0]), 30.0 / 90.0, places=6)
        self.assertAlmostEqual(float(result[2][0]), 194.0 / 195.0, places=8)
        self.assertFalse(bool(result[5][0]))

    def test_terminal_clock_is_unchanged(self):
        state = build(500.0, 100.0, 100.0, 30.0, 180.0, 40.0, 100.0, 1.0 / 195.0)
        result = pose_transition(state[None, :], [[-1.0, 1.0]], 195)
        self.assertTrue(bool(result[5][0]))
        self.assertAlmostEqual(float(result[2][0]), 0.0)

    def test_invalid_actions_are_rejected_not_clipped(self):
        for action in ([1.0001, 0.0], [0.0, float("nan")]):
            with self.assertRaises(ValueError):
                target_orientation_from_action(30.0, 180.0, action)

    def test_irradiance_normalization_is_unchanged(self):
        state = build(2001.0, 100.0, 100.0, 30.0, 180.0, 40.0, 100.0, 1.0)
        self.assertEqual(float(state[0]), 1.0)
        with self.assertRaises(ValueError):
            build(100.0, 100.0, 2001.0, 30.0, 180.0, 40.0, 100.0, 1.0)


if __name__ == "__main__":
    unittest.main()
