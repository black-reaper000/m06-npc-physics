"""Train a latched get-up controller and compare three matched conditions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from getup_controller import GetupReward, STAND_FRAMES, load_recovery, root_alignment, standing
from phase_milestone import compare, read_trial, run_trial, write_json
from recovery_milestone import check_split
from train_residual import ActorCritic, discounted_returns, update

HERE = Path(__file__).resolve().parent


def launch(pool, mode, case, plan, folder, brace, checkpoint=None, batch=0):
    scenario, seed, phase, clip = case
    recovery = mode in ("getup", "getup_collect")
    if mode == "actor":
        checkpoint = brace
    return pool.submit(
        run_trial, mode, (scenario, seed, phase), {"steps": plan["steps"], "motion_id": clip},
        folder, checkpoint, batch=batch, resume=plan["resume"],
        worker="getup_worker.py" if recovery else "phase_worker.py",
        extra=("--brace-checkpoint", str(brace)) if recovery else (),
        native_python=plan["native_python"],
    )


def read_frames(trial):
    path = Path(trial["summary"]).with_name("frames.jsonl")
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def reference_returns(trial):
    reward = GetupReward()
    frames = read_frames(trial)
    rewards = [
        reward.step(row["pre_body"]["root_qpos"], row["root_qpos"],
                    np.asarray(row["arm_target_delta"]), False)
        for row in frames
    ]
    if trial["metrics"]["terminal"]:
        rewards[-1] -= 1.0
    return discounted_returns(rewards, [0] * len(rewards))


def outcome(trial):
    rows = read_frames(trial)
    fell = next((i for i, row in enumerate(rows) if row["root_qpos"][2] < .48), None)
    current = 0
    sustained = None
    if fell is not None:
        for i in range(fell + 1, len(rows)):
            pose = rows[i]["root_qpos"]
            current = current + 1 if standing(pose[2], root_alignment(pose)) else 0
            if current >= STAND_FRAMES and sustained is None:
                sustained = i
    recovery = [
        row for row in rows
        if row["motor_mode"] == "recovery" and any(abs(a) > 1e-6 for a in row["arm_target_delta"])
    ]
    return dict(
        **trial["metrics"], fall_step=fell, held_stand_step=sustained,
        upright_at_end=current >= STAND_FRAMES,
        post_brace_correction_steps=sum(
            row["perception"]["intent"] != "BRACE" for row in recovery
        ),
    )


def train_batch(model, optimizer, references, trials):
    rows = []
    matched = []
    device = next(model.parameters()).device
    for episode, (base, trial) in enumerate(zip(references, trials, strict=True)):
        compare(base, trial)
        returns = reference_returns(base)
        samples = torch.load(trial["rollout"], map_location="cpu", weights_only=True)
        if len(samples) != trial["metrics"]["steps"]:
            raise RuntimeError("Missing recovery rollout steps")
        with torch.no_grad():
            obs, actions, old_log = (
                torch.stack(column).to(device) for column in zip(*(row[:3] for row in samples))
            )
            log = model(obs)[0].log_prob(actions).sum(-1)
            torch.testing.assert_close(log, old_log, atol=1e-4, rtol=1e-5)
        for i, (state, action, log_prob, value, reward, _, decision) in enumerate(samples):
            if i == len(samples) - 1 and trial["metrics"]["terminal"]:
                reward -= 1
            rows.append((state, action, log_prob, value, reward, episode, decision))
            matched.append(float(returns[i]) if i < len(returns) else 0.)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    update_start = perf_counter()
    _, rewards, losses, changed = update(SimpleNamespace(model=model, rows=rows),
                                         matched_returns=torch.tensor(matched), optimizer=optimizer)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    update_seconds = perf_counter() - update_start
    report = dict(optimizer_seconds=update_seconds,
                  optimizer_device=str(device),
                  optimizer_gpu_peak_bytes=(torch.cuda.max_memory_allocated(device)
                                            if device.type == "cuda" else None),
                  transitions=len(rows), decisions=sum(row[6] for row in rows),
                  mean_reward=float(np.mean(rewards)), losses=losses,
                  actor_max_weight_change=changed,
                  cases=[dict(clip=t["reference"]["motion_id"], scenario=t["scenario"],
                              seed=t["seed"], summary=t["summary"], **outcome(t)) for t in trials])
    if sum(case["fall_step"] is not None for case in report["cases"]) < 2:
        raise RuntimeError("Recovery training did not include multiple physical falls")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=HERE / "getup_plan.json")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--native-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--references", type=Path, help="Reuse existing brace rollouts for this plan")
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    check_split(plan)
    torch.set_num_threads(2)
    torch.manual_seed(plan["optimizer_seed"])
    brace = HERE / "recovery_milestone" / "actor_batch_2.pt"
    root = args.out.resolve()
    if args.resume:
        if plan != json.loads((root / "plan.json").read_text(encoding="utf-8-sig")):
            raise ValueError("Resume requires the recorded trial split")
    else:
        root.mkdir(parents=True)
        shutil.copyfile(args.plan, root / "plan.json")
    plan["resume"] = args.resume
    plan["native_python"] = args.native_python.resolve()
    device = torch.device(args.device)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA optimizer requested but CUDA is unavailable")
    run_start = perf_counter()
    reference_start = perf_counter()

    brace_bundle = torch.load(brace, weights_only=True, map_location="cpu")
    inputs, _ = brace_bundle["dimensions"]
    # Previous residual slots correspond one-to-one with the 52 target DOFs.
    dimensions = (inputs + 18, 52)
    model = ActorCritic(*dimensions)
    with torch.no_grad():
        model.log_std.fill_(-1.2)
    checkpoint = root / "initial.pt"
    bundle = dict(controller="getup_v1", dimensions=dimensions, state=model.state_dict())
    if args.resume:
        old = load_recovery(checkpoint)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, old.state_dict()[name], rtol=0, atol=0)
    else:
        torch.save(bundle, checkpoint)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.0015)
    reports = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        brace_folder, first = root / "training_brace", root / "batch_1"
        for folder in (brace_folder, first):
            folder.mkdir(exist_ok=args.resume)
        if args.references:
            references = [
                read_trial("actor", (scenario, seed, phase),
                           {"motion_id": clip, "steps": plan["steps"]},
                           args.references.resolve() / f"actor_{scenario}_{seed}", None)
                for scenario, seed, phase, clip in plan["training"]
            ]
        else:
            tasks = [launch(pool, "actor", case, plan, brace_folder, brace)
                     for case in plan["training"]]
            references = [task.result() for task in tasks]
        reference_seconds = perf_counter() - reference_start
        for batch in range(1, plan["updates"] + 1):
            folder = first if batch == 1 else root / f"batch_{batch}"
            if batch > 1:
                folder.mkdir(exist_ok=args.resume)
            rollout_start = perf_counter()
            tasks = [launch(pool, "getup_collect", case, plan, folder, brace, checkpoint, batch)
                     for case in plan["training"]]
            trials = [task.result() for task in tasks]
            rollout_seconds = perf_counter() - rollout_start
            report = train_batch(model, optimizer, references, trials)
            report["rollout_wall_seconds"] = rollout_seconds
            reports.append(report)
            checkpoint = root / f"getup_batch_{batch}.pt"
            bundle["state"] = {name: value.detach().cpu() for name, value in model.state_dict().items()}
            torch.save(bundle, checkpoint)
            restored = load_recovery(checkpoint)
            for name, value in model.state_dict().items():
                torch.testing.assert_close(value.detach().cpu(), restored.state_dict()[name], rtol=0, atol=0)
            write_json(root / "training_report.json",
                       dict(batches=reports, brace_checkpoint=str(brace), checkpoint=str(checkpoint),
                            checkpoint_reload_exact=True, training_wall_seconds=perf_counter() - run_start,
                            reference_seconds=reference_seconds, optimizer_device=str(device),
                            native_python=str(plan["native_python"]), torch_version=torch.__version__,
                            gpu_name=(torch.cuda.get_device_name(device)
                                      if device.type == "cuda" else None)))
            print(f"Batch {batch}: {report['transitions']} steps, {report['decisions']} recovery decisions",
                  flush=True)

        if args.train_only:
            return

        held_out = root / "held_out"
        held_out.mkdir(exist_ok=args.resume)
        triple = [
            (launch(pool, "baseline", case, plan, held_out, brace),
             launch(pool, "actor", case, plan, held_out, brace),
             launch(pool, "getup", case, plan, held_out, brace, checkpoint))
            for case in plan["evaluation"]
        ]
        comparisons = []
        for group in triple:
            base, braced, getup = [future.result() for future in group]
            compare(base, braced)
            compare(base, getup)
            comparison = {k: base[k] for k in ("scenario", "seed", "reference")}
            comparison["initial_states_match"] = True
            for label, trial in (("zero", base), ("brace", braced), ("getup", getup)):
                comparison[label] = outcome(trial) | {"summary": trial["summary"]}
            comparisons.append(comparison)
            write_json(root / "evaluation_report.json", comparisons)
    print(f"Completed {len(comparisons)} matched triples", flush=True)


if __name__ == "__main__":
    main()
