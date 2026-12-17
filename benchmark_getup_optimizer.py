"""Compare CPU and CUDA PPO updates on the same recorded recovery batch."""

import argparse
from pathlib import Path
import statistics
from time import perf_counter
from types import SimpleNamespace

import torch

from getup_controller import load_recovery
from getup_milestone import reference_returns
from phase_milestone import read_trial, write_json
from train_residual import update


def load_batch(root, plan):
    rows, matched = [], []
    for episode, (scenario, seed, phase, clip) in enumerate(plan["training"]):
        case = scenario, seed, phase
        metadata = {"steps": plan["steps"], "motion_id": clip}
        trial = read_trial("getup_collect", case, metadata,
                           root / "batch_1" / f"getup_collect_{scenario}_{seed}", None)
        reference = read_trial("actor", case, metadata,
                               root / "training_brace" / f"actor_{scenario}_{seed}", None)
        returns = reference_returns(reference)
        samples = torch.load(trial["rollout"], weights_only=True, map_location="cpu")
        for i, (state, action, log_prob, value, reward, _, decision) in enumerate(samples):
            if i == len(samples) - 1 and trial["metrics"]["terminal"]:
                reward -= 1.0
            rows.append((state, action, log_prob, value, reward, episode, decision))
            matched.append(float(returns[i]) if i < len(returns) else 0.)
    return rows, torch.tensor(matched)


def measure(checkpoint, rows, matched, device):
    model = load_recovery(checkpoint).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.0015)
    if device == "cuda":
        torch.cuda.synchronize()
    begin = perf_counter()
    _, _, losses, change = update(SimpleNamespace(model=model, rows=rows),
                                  matched_returns=matched, optimizer=optimizer)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = perf_counter() - begin
    return elapsed, losses, change


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).parent / "getup_milestone")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("This benchmark requires CUDA PyTorch")
    torch.set_num_threads(2)
    plan = json.loads((args.source / "plan.json").read_text(encoding="utf-8-sig"))
    rows, matched = load_batch(args.source, plan)
    devices = ("cpu", "cuda")
    checkpoint = args.source / "initial.pt"
    timings = {device: [] for device in devices}
    final_losses = {}
    for repeat in range(24):
        order = devices if repeat % 2 == 0 else devices[::-1]
        for device in order:
            elapsed, losses, change = measure(checkpoint, rows, matched, device)
            if repeat >= 4:
                timings[device].append(elapsed)
            final_losses[device] = losses
    medians = {device: statistics.median(timings[device]) for device in devices}
    report = dict(torch_version=torch.__version__, gpu_name=torch.cuda.get_device_name(),
                  rows=len(rows), active_decisions=sum(row[6] for row in rows),
                  repeats_per_device=20, warmups_per_device=4, cpu_threads=2,
                  median_seconds=medians, samples_seconds=timings,
                  cpu_over_cuda=medians["cpu"] / medians["cuda"], final_losses=final_losses)
    write_json(args.out, report)
    print(f"Median PPO update: CPU {medians['cpu']*1000:.3f} ms, CUDA {medians['cuda']*1000:.3f} ms")


if __name__ == "__main__":
    main()
