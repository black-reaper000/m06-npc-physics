"""Latched full-body recovery that preserves the existing brace actor."""

from pathlib import Path

import numpy as np
import torch

from motor_interface import ARM_CAP_RAD, RECOVERY_CAP_RAD, RecoveryCommand
from phase_worker import load_model
from train_residual import ActorCritic, encode, is_brace

STAND_HEIGHT = .70
STAND_ALIGNMENT = .75
STAND_FRAMES = 15
ACTION_HOLD = 3


def root_alignment(root_pose):
    return 1.0 - 2.0 * (root_pose[4] ** 2 + root_pose[5] ** 2)


def standing(height, alignment):
    return bool(height >= STAND_HEIGHT and alignment >= STAND_ALIGNMENT)


class RecoveryLatch:
    def __init__(self):
        self.active = False
        self.upright_frames = 0

    def update(self, height, alignment):
        if height < .48:
            self.active = True
        if self.active:
            self.upright_frames = self.upright_frames + 1 if standing(height, alignment) else 0
            if self.upright_frames >= STAND_FRAMES:
                self.active = False
                self.upright_frames = 0
        return self.active


def encode_recovery(observation, active, upright_frames):
    if observation.support is None:
        raise ValueError("Recovery requires current native support geometry")
    return np.concatenate((
        encode(observation), observation.support,
        [active, upright_frames / STAND_FRAMES],
    )).astype(np.float32)


def quality(pose):
    height = float(np.clip((pose[2] - .11) / .66, 0., 1.))
    orientation = float(np.clip((root_alignment(pose) + .10) / 1.10, 0., 1.))
    return height * (.35 + .65 * orientation)


class GetupReward:
    def __init__(self):
        self.fell = False
        self.stand_frames = 0

    def step(self, before, after, applied, recovering):
        if before[2] < .48 or after[2] < .48:
            self.fell = True
        if not self.fell:
            return 0.0
        was = self.stand_frames
        self.stand_frames = (was + 1 if standing(after[2], root_alignment(after)) else 0)
        regained = float(self.stand_frames == STAND_FRAMES)
        effort = float(np.mean(np.square(applied / RECOVERY_CAP_RAD))) if recovering else 0.
        return float(.7 * quality(after) + 3.0 * (quality(after) - quality(before))
                     - .8 * (after[2] < .48) + 2.0 * regained - .04 * effort)


def load_recovery(path):
    bundle = torch.load(Path(path), map_location="cpu", weights_only=True)
    if bundle["controller"] != "getup_v1":
        raise ValueError("Expected a full-body recovery checkpoint")
    model = ActorCritic(*bundle["dimensions"])
    model.load_state_dict(bundle["state"])
    return model.eval()


class GetupPolicy:
    uses_recovery = True

    def __init__(self, brace_path, model, collect=False, seed=0):
        self.brace, self.arm_indices = load_model(brace_path)
        self.model = model
        self.collect = collect
        self.generator = torch.Generator().manual_seed(seed)
        self.rows = []
        self.reset()

    def reset(self):
        self.latch = RecoveryLatch()
        self.reward = GetupReward()
        self.pending = None
        self.remaining = 0
        self.held_action = None

    @torch.no_grad()
    def __call__(self, observation):
        if observation.arm_dof_indices.tolist() != self.arm_indices:
            raise ValueError("Brace joint order changed")
        if len(observation.tracker_targets) != self.model.actor.out_features:
            raise ValueError("Recovery joint dimensions changed")
        active = self.latch.update(observation.root_height, -observation.gravity_local[2])
        state = torch.from_numpy(encode_recovery(observation, active, self.latch.upright_frames))
        distribution, value = self.model(state)
        sample = distribution.mean
        decision = active and self.remaining == 0
        if active and decision:
            if self.collect:
                sample = sample + distribution.stddev * torch.randn(
                    sample.shape, generator=self.generator,
                )
            self.held_action = RECOVERY_CAP_RAD * sample.tanh().numpy()
            self.remaining = ACTION_HOLD
        if self.collect:
            if self.pending is not None:
                raise RuntimeError("Only one action is supported per native control step")
            self.pending = (state, sample, distribution.log_prob(sample).sum(), value, decision, active)

        if active:
            self.remaining -= 1
            return RecoveryCommand(self.held_action)

        self.remaining = 0
        if is_brace(observation):
            brace_distribution, _ = self.brace(torch.from_numpy(encode(observation)))
            return ARM_CAP_RAD * brace_distribution.mean.tanh().numpy()
        return np.zeros(len(self.arm_indices))

    def after_step(self, reset_count, height, joint_position, applied, contacts,
                   *, before_root, after_root):
        if self.collect:
            state, action, log_prob, value, decision, active = self.pending
            self.pending = None
            reward = self.reward.step(before_root, after_root, applied, active)
            self.rows.append((state, action, log_prob, value, reward, reset_count, decision))
