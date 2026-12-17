"""Train and compare an M06 brace policy on disjoint native trial sets."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
import subprocess
import sys
import time

import numpy as np
import torch

from motor_interface import ARM_CAP_RAD, RECOVERY_CAP_RAD
from phase_worker import load_model
from scenarios import CONTACT_SCENARIOS
from train_residual import update

HERE = Path(__file__).resolve().parent


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")


def run_trial(mode, case, plan, root, checkpoint=None, *, reward=None, batch=0, resume=False, worker='phase_worker.py', extra=(), native_python=None):
    scenario, seed, phase = case
    original = root / f"{mode}_{scenario}_{seed}"
    folder = original
    attempt = 0
    while resume and folder.exists():
        try:
            return read_trial(mode, case, plan, folder, None)
        except (OSError, RuntimeError, ValueError):
            attempt += 1
            folder = original.with_name(f"{original.name}_retry_{attempt}")
    folder.mkdir()
    command = [
        str(native_python or sys.executable), str(HERE / worker), mode,
        "--headless", "--steps", str(plan["steps"]), "--seed", str(seed),
        "--scenario", scenario, "--motion-id", str(plan["motion_id"]),
        "--motion-phase", str(phase), "--close-contact", "--out", str(folder),
    ]
    if checkpoint is not None:
        command += ["--residual-checkpoint", str(checkpoint)]
    rollout = folder / "rollout.pt"
    if mode in ("collect", "getup_collect"):
        command += ["--rollout", str(rollout), "--sample-seed", str(seed + 5000 + 10000 * batch)]
        if reward is not None:
            command += ["--reward", reward]
    command += list(extra)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", TEMP=r"E:\AI_cache\temp",
               TMP=r"E:\AI_cache\temp", TORCH_HOME=r"E:\AI_cache\torch")
    start = time.monotonic()
    with (folder / "console.txt").open("w", encoding="utf8") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                env=env, timeout=240)
    if result.returncode:
        raise RuntimeError(f"Native {mode} trial failed. See {folder / 'console.txt'}")
    return read_trial(mode, case, plan, folder, time.monotonic() - start)


def read_trial(mode, case, plan, folder, wall_seconds):
    scenario, seed, phase = case
    rollout = folder / "rollout.pt"
    if mode in ("collect", "getup_collect") and not rollout.is_file():
        raise RuntimeError(f"Missing rollout: {rollout}")
    summary_file, = folder.glob("*/summary.json")
    summary = json.loads(summary_file.read_text(encoding="utf8"))
    data, = summary["instances"]
    status = summary["status"]
    steps = data["control_steps"]
    valid = ((status == "step_limit" and steps == plan["steps"])
             or (status == "terminal" and 0 < steps < plan["steps"]))
    if (not valid or data["reset_count"] or data["spawn_fallback"]
            or summary["scenario"] != scenario or summary["seed"] != seed
            or summary["reference"].get("motion_id") != plan["motion_id"]
            or summary["reference"].get("requested_phase") != phase):
        raise RuntimeError(f"Invalid controlled trial in {summary_file}")

    frames = [json.loads(line) for line in
              summary_file.with_name("frames.jsonl").read_text(encoding="utf8").splitlines()]
    if len(frames) != steps:
        raise RuntimeError(f"Incorrect frame count in {summary_file}")
    delta = np.asarray([frame["arm_target_delta"] for frame in frames])
    active = np.any(np.abs(delta) > 1e-6, axis=1)
    recovering = np.asarray([frame.get("motor_mode") == "recovery" for frame in frames])
    outside = sum(bool(action) and frame["perception"]["intent"] != "BRACE" and not recovery
                  for action, frame, recovery in zip(active, frames, recovering))
    bounds = np.where(recovering, RECOVERY_CAP_RAD, ARM_CAP_RAD)
    if (outside or not np.isfinite(delta).all() or (np.max(np.abs(delta), axis=1) > bounds + 1e-6).any()
            or (mode == "baseline" and active.any()) or (mode in ("baseline", "actor", "collect") and recovering.any())):
        raise RuntimeError(f"Residual violated the motor contract in {summary_file}")

    print(f"{mode} {scenario}/{seed}: {steps} steps, contact={data['first_player_contact_step']}",
          flush=True)
    return dict(scenario=scenario, seed=seed, summary=str(summary_file), rollout=str(rollout),
                revision=summary["revision"], reference=summary["reference"],
                initial_robot=data["initial_robot"], initial_scene=data["initial_scene"],
                metrics=dict(steps=steps, terminal=status == "terminal",
                             low_frames=data["down_frames"], min_height=data["min_root_height"],
                             contact_step=data["first_player_contact_step"],
                             residual_frames=int(active.sum()), outside_brace_frames=outside,
                             recovery_frames=int(recovering.sum()),
                             max_residual_rad=float(np.abs(delta).max()),
                             wall_seconds=wall_seconds))


def train(trials, checkpoint, root):
    model, indices = load_model(checkpoint)
    rows = []
    for episode, trial in enumerate(trials):
        source = torch.load(trial["rollout"], map_location="cpu", weights_only=True)
        assert len(source) == trial["metrics"]["steps"]
        for state, action, log_prob, value, reward, _, active in source:
            rows.append((state, action, log_prob, value, reward, episode, active))
        if trial["metrics"]["terminal"]:
            state, action, log_prob, value, reward, index, active = rows[-1]
            rows[-1] = (state, action, log_prob, value, reward - 1.0, index, active)

    states, rewards, losses, delta = update(SimpleNamespace(model=model, rows=rows))
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
    bundle["state"] = model.state_dict()
    output = root / "actor_critic.pt"
    torch.save(bundle, output)
    restored, restored_indices = load_model(output)
    assert restored_indices == indices
    with torch.no_grad():
        torch.testing.assert_close(model(states)[0].mean, restored(states)[0].mean, rtol=0, atol=0)
    write_json(root / "training_report.json", dict(
        starting_checkpoint=str(checkpoint), checkpoint=str(output),
        transitions=len(rows), active_motor_decisions=sum(row[6] for row in rows),
        rewards_mean=float(np.mean(rewards)), losses=losses, actor_max_weight_change=delta,
        checkpoint_reload_exact=True, trials=trials,
    ))
    return output


def compare(baseline, candidate):
    for name in ("scenario", "seed", "revision", "reference"):
        if baseline[name] != candidate[name]:
            raise RuntimeError(f"Unmatched {name}")
    for name in ("initial_robot", "initial_scene"):
        left, right = baseline[name], candidate[name]
        if left.keys() != right.keys() or any(
            not np.allclose(left[key], right[key], atol=1e-5, rtol=0) for key in left
        ):
            raise RuntimeError(f"Unmatched {name}: {baseline['scenario']}/{baseline['seed']}")
    return dict(scenario=baseline["scenario"], seed=baseline["seed"],
                reference=baseline["reference"], initial_states_match=True,
                baseline=baseline["metrics"], actor=candidate["metrics"],
                baseline_summary=baseline["summary"], actor_summary=candidate["summary"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=HERE / "phase_plan.json")
    parser.add_argument("--start", type=Path, default=HERE / "ppo_brace" / "actor_critic.pt")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    torch.set_num_threads(2)
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    training, evaluation = plan["training"], plan["evaluation"]
    for column in (1, 2):
        if {case[column] for case in training} & {case[column] for case in evaluation}:
            parser.error("Training and evaluation seeds and phases must be disjoint")
    root = args.out.resolve()
    root.mkdir(parents=True)
    shutil.copyfile(args.plan, root / "plan.json")
    checkpoint = args.start.resolve()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(run_trial, "collect", case, plan, root, checkpoint) for case in training]
        trials = [task.result() for task in tasks]
        contacts = {trial["scenario"] for trial in trials if trial["metrics"]["contact_step"] is not None}
        if len(contacts.intersection(CONTACT_SCENARIOS)) < 2:
            raise RuntimeError("Training rollout recorded player contact in fewer than two directions")
        trained = train(trials, checkpoint, root)
        print(f"Updated actor on {len(trials)} native rollouts: {trained}", flush=True)
        futures = [
            (pool.submit(run_trial, "baseline", case, plan, root),
             pool.submit(run_trial, "actor", case, plan, root, trained))
            for case in evaluation
        ]
        report = []
        for base, actor in futures:
            report.append(compare(base.result(), actor.result()))
            write_json(root / "evaluation_report.json", report)
    print(f"Completed {len(report)} matched evaluations", flush=True)


if __name__ == "__main__":
    main()
