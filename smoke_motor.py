"""Run a deterministic residual through the native inference path."""
import sys

import numpy as np

import run_m05
from motor_interface import ARM_CAP_RAD, INTENTS


def main():
    mode = sys.argv.pop(1)
    if mode not in ("zero", "brace"):
        raise SystemExit("Usage: python smoke_motor.py {zero|brace} [run_m05 options]")
    samples = 0
    brace_requests = 0

    def residual(observation):
        nonlocal samples, brace_requests
        samples += 1
        action = np.zeros(observation.arm_dof_indices.shape)
        if mode == "brace" and observation.goal[INTENTS.index("BRACE")] == 1:
            action[0] = ARM_CAP_RAD / 4
            brace_requests += 1
        return action

    run_m05.main(residual)
    if not samples or (mode == "brace" and not brace_requests):
        raise SystemExit("Expected motor observations were not reached")
    print(f"Motor observations: {samples}; brace requests: {brace_requests}")


if __name__ == "__main__":
    main()
