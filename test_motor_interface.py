"""Regression tests for M06 residual target composition."""
import unittest
import numpy as np
from motor_interface import compose_targets, goal_vector, INTENTS


class MotorTests(unittest.TestCase):
    def setUp(self):
        self.base = np.array([0., .9, 2., 3.])
        self.indices = np.array([1, 2])
        self.limits = np.array([[-1., 1.], [-1., 1.]])
        self.limited = np.array([True, True])

    def compose(self, action):
        return compose_targets(self.base, self.indices, action,
                               self.limits, self.limited)

    def test_zero_preserves_original_even_beyond_limit(self):
        self.assertIs(self.compose([0, 0]), self.base)

    def test_joint_limit_cap_and_untouched_targets(self):
        np.testing.assert_allclose(self.compose([10, -10]), [0, 1, 1.76, 3])
        np.testing.assert_allclose(self.compose([10, 0]), [0, 1, 2, 3])
        np.testing.assert_allclose(self.base, [0, .9, 2, 3])

    def test_out_of_range_base_does_not_amplify_small_correction(self):
        np.testing.assert_allclose(self.compose([0, -.01]), [0, .9, 1.99, 3])
        np.testing.assert_allclose(self.compose([0, .01]), self.base)

    def test_rejects_bad_shape_and_nonfinite_actions(self):
        for action in ([0], [0, float("nan")]):
            with self.subTest(action=action), self.assertRaises(ValueError):
                self.compose(action)

    def test_goal_uses_heading_coordinates_and_masks_target(self):
        heading = np.array([[0, -1], [1, 0]])
        perception = dict(intent="BRACE", confidence=.9, direction=[0, 1],
                          target=[3, 5, 3])
        root = np.array([2, 2, 2])
        goal = goal_vector(perception, root, heading)
        self.assertEqual(goal[INTENTS.index("BRACE")], 1)
        np.testing.assert_allclose(goal[-6:], [1, 0, 3, -1, 1, 1])
        perception["intent"] = "RETREAT_REQUEST"
        np.testing.assert_array_equal(goal_vector(perception, root, heading)[-4:], 0)
