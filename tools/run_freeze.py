"""Freeze the model in the middle of a live replay and check that the watchdog notices.

Each round plays the drive twice: once normally, to look for false alarms, and once
with a freeze. The freeze is simulated: the model thread sleeps.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from costmap.live import run_live  # noqa: E402
from costmap.mapping import Grid  # noqa: E402
from costmap.models import MODELS  # noqa: E402
from costmap.pipeline import Camera, Pipeline  # noqa: E402
from costmap.watchdog import Watchdog  # noqa: E402
from tools.run_live import load_drive  # noqa: E402


class FreezingPipeline(Pipeline):
    """Sleeps once, in the first model call after `at` seconds."""

    def freeze(self, at, seconds):
        self.at, self.seconds, self.began, self.frozen = at, seconds, None, None

    def segment(self, image):
        self.began = self.began or time.perf_counter()
        if self.seconds and not self.frozen and time.perf_counter() - self.began > self.at:
            self.frozen = time.perf_counter()
            time.sleep(self.seconds)
        return super().segment(image)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, default="large")
    parser.add_argument("--checkpoint", type=Path, help="leave out to use untrained weights")
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--stale-ms", type=float, default=300)
    parser.add_argument("--freeze-at", type=float, default=8, help="seconds into the drive")
    parser.add_argument("--freeze-for", type=float, default=2, help="seconds")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    camera = Camera.from_a2d2(json.loads(args.calibration.read_text())["cameras"]["front_center"])
    model = MODELS[args.model]()
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["weights"])
    frames = load_drive(args.drive, args.poses, args.frames)
    grid, limit, results = Grid(-50, 150, -100, 100), args.stale_ms / 1000, []
    warm = Pipeline(model, camera, grid)
    for frame in frames[:10]:
        warm.process(frame.image, frame.points, frame.pose, frame.timestamp)

    for number in range(args.rounds):
        for seconds in (0, args.freeze_for):
            pipeline = FreezingPipeline(model, camera, grid)
            pipeline.freeze(args.freeze_at, seconds)
            with Watchdog(limit) as dog:
                report = run_live(pipeline, frames, watchdog=dog)
            finished = np.array(report.finished)
            arrived = finished - np.array(report.ages)
            row = {"round": number, "frozen_s": seconds, "changes": [fresh for _, fresh in dog.events]}
            # The oldest a map got: just before the next one replaced it.
            oldest = finished[1:] - arrived[:-1]
            if pipeline.frozen:
                stale = next((t for t, fresh in dog.events if not fresh and t > pipeline.frozen), None)
                back = next((t for t, fresh in dog.events if fresh and stale and t > stale), None)
                if stale:
                    last = arrived[finished <= stale].max()
                    row["alarm_after_freeze_ms"] = (stale - pipeline.frozen) * 1000
                    row["alarm_after_limit_ms"] = (stale - last - limit) * 1000
                if back:
                    row["fresh_after_unfreeze_ms"] = (back - pipeline.frozen - seconds) * 1000
            else:
                row["oldest_map_ms"] = float(oldest.max() * 1000)
                row["p95_map_age_ms"] = float(np.percentile(report.ages, 95) * 1000)
                row["stale_s"] = float(np.maximum(0, oldest - limit).sum())
                row["alarms_at_s"] = [round(t - arrived[0], 1) for t, fresh in dog.events if not fresh]
            results.append(row)
            print("  ".join(f"{k} {v:.1f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()),
                  flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"settings": {k: str(v) for k, v in vars(args).items()},
                                        "results": results}, indent=1))


if __name__ == "__main__":
    main()
