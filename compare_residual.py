"""Compare native baseline and residual runs with matched recorded starts."""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmark import compare, validate


def load(folder):
    summaries = list(folder.rglob("summary.json"))
    if len(summaries) != 1:
        raise ValueError(f"Expected one summary.json under {folder}")
    path = summaries[0]
    data = json.loads(path.read_text(encoding="utf8"))
    with path.with_name("frames.jsonl").open(encoding="utf8") as file:
        rows = [json.loads(line) for line in file]
    if validate(data, len(rows)) != "complete" or not rows:
        raise ValueError(f"Incomplete or invalid trial under {folder}")
    return data, rows


def metrics(data, rows):
    summary = data["instances"][0]
    arm = np.asarray([row["arm_target_delta"] for row in rows])
    return {
        "steps": len(rows),
        "player_contact_step": summary["first_player_contact_step"],
        "min_root_height": summary["min_root_height"],
        "frames_below_0_48_m": summary["down_frames"],
        "reset_count": summary["reset_count"],
        "max_abs_residual_rad": float(np.abs(arm).max()),
        "residual_frames_without_brace_intent": sum(
            bool(np.any(np.abs(delta) > 1e-6)) and row["perception"]["intent"] != "BRACE"
            for delta, row in zip(arm, rows)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    baseline, baseline_rows = load(args.baseline)
    candidate, candidate_rows = load(args.candidate)
    for field in ("scenario", "seed", "revision"):
        if baseline[field] != candidate[field]:
            parser.error(f"Unmatched {field}")
    if len(baseline_rows) != len(candidate_rows):
        parser.error("Unmatched step counts")
    paired = compare(
        {"status": "complete", "metrics": baseline["instances"][0]},
        {"status": "complete", "metrics": candidate["instances"][0]},
    )
    if paired["status"] != "initial_states_match":
        parser.error("Recorded initial states differ")
    result = {
        "scenario": baseline["scenario"], "seed": baseline["seed"],
        "status": paired["status"], "baseline": metrics(baseline, baseline_rows),
        "candidate": metrics(candidate, candidate_rows),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
