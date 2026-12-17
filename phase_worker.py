"""Run one controlled-phase trial in an isolated native process."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from motor_interface import ARM_CAP_RAD, SCHEMA_VERSION
import run_m05
from recovery_reward import ImpactReward, REWARD_NAME
from train_residual import ActorCritic, Rollout, encode, is_brace


def load_model(path):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle["schema"] != SCHEMA_VERSION or not bundle["brace_only"]:
        raise ValueError("Expected an M06 brace-only checkpoint")
    model = ActorCritic(*bundle["dimensions"])
    model.load_state_dict(bundle["state"])
    model.eval()
    return model, bundle["arm_dof_indices"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("collect", "baseline", "actor"))
    parser.add_argument("--residual-checkpoint", type=Path)
    parser.add_argument("--rollout", type=Path)
    parser.add_argument("--reward", choices=(REWARD_NAME,))
    parser.add_argument("--sample-seed", type=int)
    args, native = parser.parse_known_args()
    torch.set_num_threads(2)
    policy = None
    if args.mode != "baseline":
        model, indices = load_model(args.residual_checkpoint)

    if args.mode == "collect":
        reward = ImpactReward() if args.reward == REWARD_NAME else None
        policy = Rollout(args.sample_seed, True, model, indices, reward)
    elif args.mode == "actor":
        @torch.no_grad()
        def policy(observation):
            if observation.arm_dof_indices.tolist() != indices:
                raise ValueError("Native arm order changed")
            if not is_brace(observation):
                return np.zeros(len(indices))
            distribution, _ = model(torch.from_numpy(encode(observation)))
            return (ARM_CAP_RAD * distribution.mean.tanh()).numpy()

    sys.argv = [sys.argv[0], *native]
    run_m05.main(policy)
    if args.mode == "collect":
        if not policy.rows or policy.pending is not None:
            raise RuntimeError("Rollout did not finish a control interval")
        torch.save(policy.rows, args.rollout)


if __name__ == "__main__":
    main()
