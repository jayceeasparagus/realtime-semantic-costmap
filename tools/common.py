"""Options and setup shared by the replay tools."""

from pathlib import Path

import torch

from costmap.datasets.a2d2 import load_camera, load_drive
from costmap.mapping import Grid
from costmap.models import MODELS, load_model
from costmap.pipeline import Pipeline

GRID = Grid(-50, 150, -100, 100)  # fits the recorded A2D2 drive


def add_replay_options(parser, required=True):
    parser.add_argument("--drive", type=Path, required=required)
    parser.add_argument("--poses", type=Path, required=required)
    parser.add_argument("--calibration", type=Path, required=required)
    parser.add_argument("--model", choices=MODELS, default="large")
    parser.add_argument("--checkpoint", type=Path, help="leave out to use untrained weights")
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--threads", type=int, default=4)


def load_network(args):
    torch.set_num_threads(args.threads)
    return load_model(args.model, args.checkpoint)


def load_replay(args):
    """(model, camera, frames), warmed up."""
    model, camera = load_network(args), load_camera(args.calibration)
    frames = load_drive(args.drive, args.poses, args.frames)
    warm_up(Pipeline(model, camera, GRID), frames)
    return model, camera, frames


def warm_up(pipeline, frames):
    """The first calls are slow, so make them before timing starts."""
    for frame in frames[:10]:
        pipeline.process(frame.image, frame.points, frame.pose, frame.timestamp)
