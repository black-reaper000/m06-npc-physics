"""One bounded PPO update on native MuJoCo rollouts of the frozen tracker.

This pilot verifies the training path. Its reward and single scenario do not
measure generalization or establish useful learned behavior.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from motor_interface import ARM_CAP_RAD, INTENTS, SCHEMA_VERSION
import run_m05


def is_brace(observation):
    return observation.goal[INTENTS.index("BRACE")] == 1


def encode(observation):
    return np.concatenate((
        observation.environment, observation.joint_position / np.pi,
        np.clip(observation.joint_velocity / 20, -3, 3),
        observation.gravity_local, observation.root_velocity_local / 4,
        observation.root_angular_velocity_local / 10, [observation.root_height],
        observation.previous_residual / ARM_CAP_RAD,
        observation.tracker_targets / np.pi, observation.goal,
    )).astype(np.float32)


class ActorCritic(nn.Module):
    def __init__(self, inputs, arms):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(inputs, 128), nn.Tanh(),
                                  nn.Linear(128, 128), nn.Tanh())
        self.actor = nn.Linear(128, arms)
        self.critic = nn.Linear(128, 1)
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)
        self.log_std = nn.Parameter(torch.full((arms,), -2.0))

    def forward(self, obs):
        features = self.body(obs)
        return Normal(self.actor(features), self.log_std.exp()), self.critic(features).squeeze(-1)


class Rollout:
    def __init__(self, seed, brace_only, model=None, indices=None, reward=None):
        self.brace_only = brace_only
        self.rng = torch.Generator().manual_seed(seed)
        self.model = model
        self.indices = indices
        self.rows = []
        self.pending = None
        self.reward = reward

    @torch.no_grad()
    def __call__(self, observation):
        state = torch.from_numpy(encode(observation))
        if self.model is None:
            self.indices = observation.arm_dof_indices.tolist()
            self.model = ActorCritic(state.numel(), len(self.indices))
        elif observation.arm_dof_indices.tolist() != self.indices:
            raise ValueError('Arm DOF order differs from rollout policy')
        if self.pending is not None:
            raise RuntimeError("More than one motor decision in the current control interval")
        distribution, value = self.model(state)
        raw = distribution.mean + distribution.stddev * torch.randn(
            distribution.mean.shape, generator=self.rng,
        )
        active = not self.brace_only or bool(is_brace(observation))
        self.pending = (state, raw, distribution.log_prob(raw).sum(), value,
                        observation.tracker_targets, active)
        return (ARM_CAP_RAD * raw.tanh() * active).numpy()

    def after_step(self, reset_count, height, joint_position, applied, contacts,
                   *, before_root, after_root):
        state, raw, log_probability, value, targets, active = self.pending
        self.pending = None
        if self.reward is not None:
            reward = self.reward.step(before_root, after_root, applied, contacts, ARM_CAP_RAD)
            self.rows.append((state, raw, log_probability, value, reward, reset_count, active))
            return
        # Position-target error is a posture proxy. It is not motion tracking
        # error against the reference clip. Contact sums are control-step samples.
        posture_error = np.mean((joint_position - targets) ** 2)
        effort = np.mean((applied[self.indices] / ARM_CAP_RAD) ** 2)
        contact = sum(event["normal_N"] for event in contacts)
        reward = (min(height / .8, 1.0) - 0.25 * posture_error
                  - .05 * effort - .05 * min(contact / 1000, 3)
                  - float(height < .48))
        self.rows.append((state, raw, log_probability, value, float(reward), reset_count, active))


def discounted_returns(rewards, resets):
    returns = torch.empty(len(rewards), dtype=torch.float32)
    future = 0.0
    for i in reversed(range(len(rewards))):
        if i + 1 == len(rewards) or resets[i] != resets[i + 1]:
            future = 0.0
        future = rewards[i] + .99 * future
        returns[i] = future
    return returns


def update(rollout, matched_returns=None, optimizer=None, learning_rate=3e-4):
    device = next(rollout.model.parameters()).device
    states, actions, old_log_probs, values = (
        torch.stack(column).to(device) for column in zip(*(row[:4] for row in rollout.rows))
    )
    rewards = [row[4] for row in rollout.rows]
    resets = [row[5] for row in rollout.rows]
    returns = discounted_returns(rewards, resets).to(device)

    active = torch.tensor([bool(row[6]) for row in rollout.rows], device=device)
    if active.count_nonzero() < 2:
        raise RuntimeError("Too few active motor decisions to update the actor")
    reference = values if matched_returns is None else matched_returns.to(device)
    if reference.shape != returns.shape:
        raise ValueError("Advantage reference does not match the rollout")
    advantages = (returns - reference)[active]
    advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-6)
    if optimizer is None:
        optimizer = torch.optim.Adam(rollout.model.parameters(), lr=learning_rate)
    before = rollout.model.actor.weight.detach().clone()
    losses = []
    for _ in range(4):
        distribution, predicted = rollout.model(states)
        ratio = (distribution.log_prob(actions).sum(-1) - old_log_probs).exp()[active]
        policy = -torch.minimum(ratio * advantages, ratio.clamp(.8, 1.2) * advantages).mean()
        critic = .5 * (predicted - returns).square().mean()
        loss = policy + critic
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite PPO loss")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rollout.model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
    delta = (rollout.model.actor.weight.detach() - before).abs().max().item()
    if delta == 0:
        raise RuntimeError("Actor weights did not change")
    return states, rewards, losses, delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--brace-only", action="store_true")
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("At least two control intervals are required")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    rollout = Rollout(args.seed, args.brace_only)
    sys.argv = [sys.argv[0], "--headless", "--scenario", "front", "--seed",
                str(args.seed), "--steps", str(args.steps), "--out", str(out / "rollouts")]
    run_m05.main(rollout)
    if len(rollout.rows) != args.steps or rollout.pending is not None:
        raise RuntimeError("Native rollout ended before all transitions were recorded")

    states, rewards, losses, delta = update(rollout)
    checkpoint = out / "actor_critic.pt"
    dimensions = (states.shape[1], len(rollout.indices))
    torch.save(dict(schema=SCHEMA_VERSION, dimensions=dimensions,
                    arm_dof_indices=rollout.indices, brace_only=args.brace_only, state=rollout.model.state_dict()), checkpoint)
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
    restored = ActorCritic(*bundle["dimensions"])
    restored.load_state_dict(bundle["state"])
    with torch.no_grad():
        expected = rollout.model(states)[0].mean
        restored_action = ARM_CAP_RAD * restored(states)[0].mean.tanh()
        torch.testing.assert_close(restored_action, ARM_CAP_RAD * expected.tanh(), rtol=0, atol=0)
        if not torch.isfinite(restored_action).all() or restored_action.abs().max() > ARM_CAP_RAD:
            raise RuntimeError("Invalid actions after reloading checkpoint")

    report = dict(transitions=len(rewards), seed=args.seed, scenario="front",
                  rewards_mean=float(np.mean(rewards)), losses=losses,
                  brace_only=args.brace_only, active_motor_decisions=sum(bool(row[6]) for row in rollout.rows),
                  actor_max_weight_change=delta, checkpoint_reload_exact=True)
    (out / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
