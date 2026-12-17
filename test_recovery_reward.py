import json
from pathlib import Path
import unittest

import numpy as np
import torch

from recovery_milestone import check_split
from recovery_reward import ImpactReward, upright_score
from train_residual import discounted_returns


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.stand = np.array([0., 0., .86, 1., 0., 0., 0.])
        self.down = np.array([0., 0., .3, 0., 1., 0., 0.])
        self.impact = [{"other": "player", "normal_N": 30.}]
        self.zero = np.zeros(14)

    def test_height_alone_does_not_reward_an_inverted_root(self):
        pose = self.down.copy()
        pose[2] = self.stand[2]
        self.assertEqual(upright_score(self.stand), 1.)
        self.assertEqual(upright_score(pose), 0.)

    def test_impact_activates_progress_and_low_height_penalty(self):
        reward = ImpactReward()
        self.assertEqual(reward.step(self.stand, self.down, self.zero, [], .24), 0.)
        self.assertLess(reward.step(self.stand, self.down, self.zero, self.impact, .24), -2.)
        self.assertLess(reward.step(self.down, self.down, self.zero, [], .24), 0.)
        self.assertGreater(reward.step(self.down, self.stand, self.zero, [], .24),
                           reward.step(self.stand, self.stand, self.zero, [], .24))

    def test_reference_returns_stop_at_episode_boundaries(self):
        returns = discounted_returns([1., 1., 10.], [0, 0, 1])
        torch.testing.assert_close(returns, torch.tensor([1.99, 1., 10.]))

    def test_rejects_clip_leakage(self):
        plan = json.loads(Path(__file__).with_name("recovery_plan.json")
                          .read_text(encoding="utf-8-sig"))
        check_split(plan)
        plan["evaluation"][0][3] = plan["training"][0][3]
        with self.assertRaisesRegex(ValueError, "clips overlap"):
            check_split(plan)
