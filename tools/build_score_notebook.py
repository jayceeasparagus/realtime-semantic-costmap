"""Write the private Kaggle notebook that scores trained models on images and the map."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "src/costmap/__init__.py", "src/costmap/classes.py", "src/costmap/models.py",
    "src/costmap/projection.py", "src/costmap/lookup.py", "src/costmap/mapping.py",
    "src/costmap/pipeline.py", "training/data.py", "training/metrics.py",
    "training/train.py", "training/evaluate.py", "splits/a2d2.json",
]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--owner", required=True)
parser.add_argument("--split", choices=("validation", "test"), required=True)
parser.add_argument("--models", required=True, help="comma-separated names")
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

RUN = f'''import glob, os, subprocess, sys
found = glob.glob("/kaggle/input/**/*", recursive=True)
data = os.path.dirname(next(f for f in found if f.endswith("/manifest.json")))
paths = [next(f for f in found if f.endswith(f"/{{m}}_best.pt")) for m in {args.models.split(",")!r}]
run = subprocess.Popen([sys.executable, "/kaggle/temp/repo/training/evaluate.py", "--data", data,
    "--checkpoints", *paths, "--split", "{args.split}", "--out", "/kaggle/working/{args.split}.json"],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in run.stdout:
    print(line, end="", flush=True)
assert run.wait() == 0, "scoring failed"'''


def cell(kind, text):
    data = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        data.update(execution_count=None, outputs=[])
    return data


folders = sorted({str(Path(f).parent) for f in FILES})
name = "4 Validation Scores" if args.split == "validation" else "5 Test Scores"
cells = [cell("markdown", f"# Real-Time Semantic Costmap: {name}\n\nImage and map scores on the {args.split} drives."),
         cell("code", "!mkdir -p " + " ".join(f"/kaggle/temp/repo/{f}" for f in folders))]
cells += [cell("code", f"%%writefile /kaggle/temp/repo/{f}\n" + ((ROOT / f).read_text() or "\n")) for f in FILES]
cells.append(cell("code", RUN))
args.out.mkdir(parents=True, exist_ok=True)
(args.out / "score.ipynb").write_text(json.dumps({
    "cells": cells,
    "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
    "nbformat": 4, "nbformat_minor": 4}, indent=1))
base = f"{args.owner}/realtime-semantic-costmap-"
(args.out / "kernel-metadata.json").write_text(json.dumps({
    "id": base + name.lower().replace(" ", "-"), "title": f"Realtime Semantic Costmap {name}",
    "code_file": "score.ipynb", "language": "python", "kernel_type": "notebook",
    "is_private": True, "enable_gpu": True, "enable_internet": False,
    "dataset_sources": [], "competition_sources": [], "model_sources": [],
    "kernel_sources": [base + "1-data", base + "2-training", base + "3-small-networks"]}, indent=1))
