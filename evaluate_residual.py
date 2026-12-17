"""Run a saved M06 actor using its deterministic mean action."""
from pathlib import Path
import sys

import numpy as np
import torch

from motor_interface import ARM_CAP_RAD, SCHEMA_VERSION
import run_m05
from train_residual import ActorCritic, encode, is_brace


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python evaluate_residual.py CHECKPOINT [run_m05 options]")
    checkpoint = Path(sys.argv.pop(1)).resolve()
    torch.set_num_threads(4)
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if bundle["schema"] != SCHEMA_VERSION:
        raise ValueError("Checkpoint observation schema differs from runtime")
    model = ActorCritic(*bundle["dimensions"])
    model.load_state_dict(bundle["state"])
    model.eval()

    @torch.no_grad()
    def policy(observation):
        if observation.arm_dof_indices.tolist() != bundle["arm_dof_indices"]:
            raise ValueError("Checkpoint arm DOF order differs from runtime")
        if bundle.get("brace_only", False) and not is_brace(observation):
            return np.zeros(observation.arm_dof_indices.shape)
        state = torch.from_numpy(encode(observation))
        distribution, _ = model(state)
        return (ARM_CAP_RAD * distribution.mean.tanh()).numpy()

    run_m05.main(policy)


if __name__ == "__main__":
    main()
