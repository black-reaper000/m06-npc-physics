"""Regression tests for explicit reference assignment and the trial split."""

from pathlib import Path
from types import SimpleNamespace
import json
import unittest

import torch

from phase_trial import evaluate_trial
from run_m05 import TrialTerminated


class PhaseTests(unittest.TestCase):
    def make_evaluator(self):
        self.assignments = (torch.zeros(1, dtype=torch.long), torch.zeros(1))
        self.resets = []
        self.steps = 0
        manager = SimpleNamespace(
            motion_lib=SimpleNamespace(motion_lengths=torch.tensor([4.0, 8.0])),
            get_assignment=lambda: tuple(value.clone() for value in self.assignments),
            set_assignment=self.set_assignment,
        )
        env = SimpleNamespace(_motion=SimpleNamespace(motion_manager=manager),
                              reset=self.reset, step=self.step, dt=1 / 30)
        agent = SimpleNamespace(eval=lambda: None, pre_collect_step=lambda step: None,
                                add_agent_info_to_obs=lambda obs: obs,
                                obs_dict_to_tensordict=lambda obs: obs)
        return SimpleNamespace(env=env, agent=agent, _policy_action=lambda obs: obs)

    def set_assignment(self, ids, times):
        self.assignments = ids, times

    def reset(self, **kwargs):
        self.resets.append(kwargs)
        return {}, {}

    def step(self, action):
        self.steps += 1
        return {}, None, torch.tensor([self.steps == 2]), None, None

    def test_pins_reference_and_exits_on_first_terminal_without_reset(self):
        evaluator = self.make_evaluator()
        meta = {}
        with self.assertRaises(TrialTerminated):
            evaluate_trial(evaluator, SimpleNamespace(motion_id=1, motion_phase=.25, steps=40), meta)
        self.assertEqual(self.resets, [{"sample_flat": True, "disable_motion_resample": True}])
        self.assertEqual(self.steps, 2)
        self.assertEqual(meta["motion_id"], 1)
        self.assertEqual(meta["start_time_s"], 2.0)

    def test_rejects_short_clip_before_reset(self):
        evaluator = self.make_evaluator()
        with self.assertRaisesRegex(ValueError, "too short"):
            evaluate_trial(evaluator, SimpleNamespace(motion_id=0, motion_phase=.9, steps=40), {})
        self.assertEqual(self.resets, [])

    def test_plan_has_disjoint_seeds_and_phases(self):
        plan = json.loads(Path(__file__).with_name("phase_plan.json").read_text(encoding="utf-8-sig"))
        for column in (1, 2):
            self.assertFalse({case[column] for case in plan["training"]}
                             & {case[column] for case in plan["evaluation"]})
