"""Replay the recorded drive at camera speed and measure the live pipeline.

Three versions: every frame in order, newest frame without overlap, and newest
frame with overlapping model and map threads. Plug the laptop in and close
other programs first.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from costmap.live import run_live
from costmap.pipeline import Pipeline
from tools.common import GRID, add_replay_options, load_replay

VERSIONS = {
    "in order": dict(newest_only=False, overlap=False),
    "newest, one worker": dict(newest_only=True, overlap=False),
    "newest, overlapping": dict(newest_only=True, overlap=True),
}


def summary(report, deadline_ms):
    ages = np.array(report.ages) * 1000
    span = report.finished[-1] - report.finished[0]
    return {
        "updates_per_second": (len(ages) - 1) / span,
        "age_median_ms": float(np.median(ages)),
        "age_p95_ms": float(np.percentile(ages, 95)),
        "missed_deadline_percent": float((ages > deadline_ms).mean() * 100),
        "dropped_percent": report.dropped / report.arrived * 100,
        "replay_late_p95_ms": float(np.percentile(report.late_arrivals, 95) * 1000),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_replay_options(parser)
    parser.add_argument("--versions", nargs="+", choices=VERSIONS, default=list(VERSIONS))
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--deadline-ms", type=float, default=100)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    model, camera, frames = load_replay(args)
    results = []
    print(f"{args.model}, {args.threads} model threads, {len(frames)} frames, load {os.getloadavg()[0]:.2f}"
          + ("" if args.checkpoint else ", UNTRAINED: speed only"))
    for round_number in range(args.rounds):
        # Reverse every other round, so a laptop that heats up is fair to all versions.
        for name in args.versions[::-1 if round_number % 2 else 1]:
            options = VERSIONS[name]
            row = summary(run_live(Pipeline(model, camera, GRID), frames, **options), args.deadline_ms)
            results.append({"round": round_number, "version": name, **row})
            print(f"{name:20s}", "  ".join(f"{k} {v:.1f}" for k, v in row.items()), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"settings": {k: str(v) for k, v in vars(args).items()},
                                        "results": results}, indent=1))


if __name__ == "__main__":
    main()
