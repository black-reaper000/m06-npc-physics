"""Run a native trial with the full-body recovery controller."""

import argparse
from pathlib import Path
import sys

import torch

from getup_controller import GetupPolicy, load_recovery
import run_m05


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("getup_collect", "getup"))
    parser.add_argument("--brace-checkpoint", type=Path, required=True)
    parser.add_argument("--residual-checkpoint", type=Path, required=True)
    parser.add_argument("--rollout", type=Path)
    parser.add_argument("--sample-seed", type=int)
    args, native = parser.parse_known_args()
    torch.set_num_threads(2)
    collect = args.mode == "getup_collect"
    model = load_recovery(args.residual_checkpoint)
    policy = GetupPolicy(args.brace_checkpoint, model, collect, args.sample_seed or 0)
    sys.argv = [sys.argv[0], *native]
    run_m05.main(policy)
    if collect:
        if not policy.rows or policy.pending is not None:
            raise RuntimeError("Incomplete native recovery rollout")
        torch.save(policy.rows, args.rollout)


if __name__ == "__main__":
    main()
