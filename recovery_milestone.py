"""Train the M06 brace actor with impact-focused rewards and held-out clips."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import torch

from motor_interface import ARM_CAP_RAD
from phase_milestone import compare, run_trial, write_json
from phase_worker import load_model
from recovery_reward import ImpactReward, REWARD_NAME
from scenarios import CONTACT_SCENARIOS
from train_residual import ActorCritic, discounted_returns, update

HERE = Path(__file__).resolve().parent


def check_split(plan):
    for column, name in ((1, "seeds"), (2, "phases"), (3, "clips")):
        train = {case[column] for case in plan["training"]}
        test = {case[column] for case in plan["evaluation"]}
        if train & test:
            raise ValueError(f"Training and evaluation {name} overlap")
    if len({case[3] for case in plan["training"]}) < 2:
        raise ValueError("Multi-clip training requires at least two clips")


def launch(pool, mode, case, plan, folder, checkpoint=None, batch=0):
    scenario, seed, phase, clip = case
    return pool.submit(run_trial, mode, (scenario, seed, phase),
                       {"steps": plan["steps"], "motion_id": clip}, folder, checkpoint,
                       reward=REWARD_NAME if mode == "collect" else None, batch=batch, resume=plan.get('resume', False))


def baseline_returns(trial):
    path = Path(trial["summary"]).with_name("frames.jsonl")
    reward = ImpactReward()
    with path.open(encoding="utf8") as file:
        frames = (json.loads(line) for line in file)
        values = [reward.step(row["pre_body"]["root_qpos"], row["root_qpos"],
                              np.asarray(row["arm_target_delta"]), row["contacts"], ARM_CAP_RAD)
                  for row in frames]
    if trial["metrics"]["terminal"]:
        values[-1] -= 1.0
    return discounted_returns(values, [0] * len(values))


def training_batch(model, optimizer, baselines, trials):
    rows = []
    references = []
    for episode, (base, trial) in enumerate(zip(baselines, trials, strict=True)):
        compare(base, trial)
        reference = baseline_returns(base)
        source = torch.load(trial["rollout"], map_location="cpu", weights_only=True)
        # PPO scores the sampled action under the exact policy used to generate it.
        if len(source) != trial["metrics"]["steps"]:
            raise RuntimeError("Incomplete trajectory")
        with torch.no_grad():
            states, actions, old_log_probs = (
                torch.stack(column) for column in zip(*(row[:3] for row in source))
            )
            log_probs = model(states)[0].log_prob(actions).sum(-1)
            torch.testing.assert_close(log_probs, old_log_probs, atol=1e-4, rtol=1e-5)
        for index, (state, action, log_prob, value, reward, _, active) in enumerate(source):
            if index == len(source) - 1 and trial["metrics"]["terminal"]:
                reward -= 1.0
            rows.append((state, action, log_prob, value, reward, episode, active))
            references.append(float(reference[index]) if index < len(reference) else 0.0)

    states, rewards, losses, delta = update(
        SimpleNamespace(model=model, rows=rows),
        matched_returns=torch.tensor(references), optimizer=optimizer,
    )
    report = dict(transitions=len(rows), active_motor_decisions=sum(row[6] for row in rows),
                  losses=losses, mean_reward=float(np.mean(rewards)),
                  actor_max_weight_change=delta, trials=trials)
    return states, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=HERE / "recovery_plan.json")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    check_split(plan)
    torch.set_num_threads(2)
    torch.manual_seed(plan["optimizer_seed"])
    root = args.out.resolve()
    if args.resume:
        saved = json.loads((root / "plan.json").read_text(encoding="utf-8-sig"))
        if saved != plan:
            raise ValueError("Resume requires the original plan")
    else:
        root.mkdir(parents=True)
        shutil.copyfile(args.plan, root / "plan.json")
    plan["resume"] = args.resume

    # Carry over only the observation dimensions, schema and native joint order.
    # Earlier residual weights have no provenance on the legacy starting clips.
    bundle = torch.load(HERE / "phase_milestone" / "actor_critic.pt",
                        map_location="cpu", weights_only=True)
    model = ActorCritic(*bundle["dimensions"])
    optimizer = torch.optim.Adam(model.parameters(), lr=.0015)
    bundle["state"] = model.state_dict()
    checkpoint = root / "initial_actor.pt"
    if args.resume:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        for name, parameter in bundle["state"].items():
            torch.testing.assert_close(parameter, saved["state"][name], rtol=0, atol=0)
    else:
        torch.save(bundle, checkpoint)
    reports = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        folders = [root / "training_baseline", root / "batch_1"]
        for folder in folders:
            folder.mkdir(exist_ok=args.resume)
        scheduled = [
            (launch(pool, "baseline", case, plan, folders[0]),
             launch(pool, "collect", case, plan, folders[1], checkpoint, 1))
            for case in plan["training"]
        ]
        baselines = [base.result() for base, _ in scheduled]
        trials = [rollout.result() for _, rollout in scheduled]
        for batch in range(1, plan["updates"] + 1):
            if batch > 1:
                folder = root / f"batch_{batch}"
                folder.mkdir(exist_ok=args.resume)
                tasks = [launch(pool, "collect", case, plan, folder, checkpoint, batch)
                         for case in plan["training"]]
                trials = [task.result() for task in tasks]
            contact_trials = [trial for trial in trials if trial["metrics"]["contact_step"] is not None]
            if (len({trial["reference"]["motion_id"] for trial in contact_trials}) < 2
                    or len({trial["scenario"] for trial in contact_trials}
                           .intersection(CONTACT_SCENARIOS)) < 2):
                raise RuntimeError("On-policy rollouts did not include contact across clips and directions")
            states, batch_report = training_batch(model, optimizer, baselines, trials)
            reports.append(batch_report)
            bundle["state"] = model.state_dict()
            checkpoint = root / f"actor_batch_{batch}.pt"
            torch.save(bundle, checkpoint)
            restored, _ = load_model(checkpoint)
            with torch.no_grad():
                actual = restored(states)[0].mean.tanh() * ARM_CAP_RAD
                expected = model(states)[0].mean.tanh() * ARM_CAP_RAD
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                if not torch.isfinite(actual).all() or actual.abs().max() > ARM_CAP_RAD:
                    raise RuntimeError("Invalid reloaded policy output")
            write_json(root / "training_report.json",
                       dict(reward=REWARD_NAME, batches=reports, training_baseline=baselines,
                            checkpoint=str(checkpoint), checkpoint_reload_exact=True))
            print(f"Batch {batch}: {batch_report['transitions']} transitions, "
                  f"{len(contact_trials)} physically measured contact trials", flush=True)

        folder = root / "held_out"
        folder.mkdir(exist_ok=args.resume)
        scheduled = [
            (launch(pool, "baseline", case, plan, folder),
             launch(pool, "actor", case, plan, folder, checkpoint))
            for case in plan["evaluation"]
        ]
        report = []
        for baseline, actor in scheduled:
            report.append(compare(baseline.result(), actor.result()))
            write_json(root / "evaluation_report.json", report)
    print(f"Completed {len(report)} matched evaluations using {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
