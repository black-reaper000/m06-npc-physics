import unittest

import numpy as np

from getup_controller import GetupReward, RecoveryLatch, STAND_FRAMES, standing
from motor_interface import RECOVERY_CAP_RAD, compose_targets


class GetupTests(unittest.TestCase):
    def test_recovery_persists_until_sustained_standing(self):
        latch = RecoveryLatch()
        self.assertFalse(latch.update(.85, .99))
        self.assertTrue(latch.update(.35, .15))
        self.assertTrue(latch.update(.75, .30))
        for _ in range(STAND_FRAMES - 1):
            self.assertTrue(latch.update(.76, .90))
        self.assertTrue(latch.update(.71, .25))
        for _ in range(STAND_FRAMES - 1):
            self.assertTrue(latch.update(.76, .90))
        self.assertFalse(latch.update(.76, .90))
        self.assertTrue(latch.update(.40, .30))

    def test_prone_or_low_postures_do_not_count_as_standing(self):
        self.assertFalse(standing(.85, .2))
        self.assertFalse(standing(.32, .95))
        self.assertTrue(standing(.8, .85))

    def test_recovery_reward_prefers_rise_and_sustained_stand(self):
        reward = GetupReward()
        stand = np.array([0., 0., .9, 1., 0., 0., 0.])
        down = np.array([0., 0., .15, 0., 1., 0., 0.])
        zero = np.zeros(52)
        self.assertEqual(reward.step(stand, stand, zero, False), 0.)
        self.assertLess(reward.step(down, down, zero, True), 0.)
        self.assertGreater(reward.step(down, stand, zero, True), 2.)
        previous = [reward.step(stand, stand, zero, True) for _ in range(STAND_FRAMES - 2)]
        self.assertGreater(reward.step(stand, stand, zero, True), max(previous) + 1.)

    def test_full_body_commands_keep_caps_and_limits(self):
        base = np.array([0., .9, 1.1])
        result = compose_targets(base, np.arange(3), [1., 1., .2],
                                 np.array([[-2., 2.], [-1., 1.], [-1., 1.]]),
                                 np.ones(3, dtype=bool), RECOVERY_CAP_RAD)
        np.testing.assert_allclose(result, [.8, 1., 1.1])
