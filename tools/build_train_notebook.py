"""Write the shared Kaggle training notebook. Every model uses the same one.

The code is copied from this repo, so there is one source for it.
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "src/costmap/__init__.py", "src/costmap/classes.py", "src/costmap/models.py",
    "training/data.py", "training/metrics.py", "training/train.py", "splits/a2d2.json",
]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--owner", required=True)
parser.add_argument("--out", type=Path, default=ROOT / "outputs/kaggle_train")
parser.add_argument("--models", required=True, help="comma-separated names from costmap.models")
parser.add_argument("--name", default="2 Training", help="ending of the notebook title")
parser.add_argument("command", nargs="+", help="options for training/train.py, after --")
args = parser.parse_args()

INTRO = """# Real-Time Semantic Costmap: 2. Training

Trains one segmentation network from scratch on A2D2. The U-Net baseline and the small network use this same notebook, data, loss and schedule, so the comparison is fair.

- **Split:** whole days stay together. Only train and validation frames are used here.
- **Sampling:** every drive is picked equally often, so long open roads do not hide city streets.
- **Best model:** chosen by validation navigation mIoU."""

RUN = '''import glob, os, queue, subprocess, sys, threading

data = os.path.dirname(glob.glob("/kaggle/input/**/manifest.json", recursive=True)[0])
waiting = queue.Queue()
for name in MODELS:
    waiting.put(name)
failed = []

def use_gpu(gpu):
    """Train one model after another on one GPU."""
    while True:
        try:
            name = waiting.get_nowait()
        except queue.Empty:
            return
        run = subprocess.Popen(
            [sys.executable, "/kaggle/temp/repo/training/train.py", "--data", data, "--model", name,
             "--out", "/kaggle/working/models", *OPTIONS],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})
        for line in run.stdout:
            print(f"[{name}] {line}", end="", flush=True)
        if run.wait():
            failed.append(name)

threads = [threading.Thread(target=use_gpu, args=(gpu,)) for gpu in range(2)]
for t in threads: t.start()
for t in threads: t.join()
assert not failed, f"training failed: {failed}"'''

PLOT = '''import glob, json
import matplotlib.pyplot as plt

for path in glob.glob("/kaggle/working/models/*_history.json"):
    history = json.load(open(path))["history"]
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].plot(epochs, [h["loss"] for h in history])
    axes[0].set(title="training loss", xlabel="epoch")
    for name in history[0]["validation"]["iou"]:
        axes[1].plot(epochs, [h["validation"]["iou"][name] for h in history], label=name)
    axes[1].set(title="validation IoU", xlabel="epoch", ylim=(0, 1))
    axes[1].legend()
    plt.show()'''


def cell(kind, text):
    data = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        data.update(execution_count=None, outputs=[])
    return data


# The repo copy lives in /kaggle/temp, so the saved output holds only results.
folders = sorted({str(Path(f).parent) for f in FILES})
cells = [cell("markdown", INTRO),
         cell("code", "!mkdir -p " + " ".join(f"/kaggle/temp/repo/{f}" for f in folders) + "\n!nvidia-smi -L")]
cells += [cell("code", f"%%writefile /kaggle/temp/repo/{f}\n" + ((ROOT / f).read_text() or "\n")) for f in FILES]
cells += [
    cell("code", f"MODELS = {args.models.split(',')!r}\nOPTIONS = {args.command!r}\n" + RUN),
    cell("code", PLOT),
]
notebook = {
    "cells": cells,
    "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
    "nbformat": 4, "nbformat_minor": 4,
}
args.out.mkdir(parents=True, exist_ok=True)
(args.out / "train.ipynb").write_text(json.dumps(notebook, indent=1))
(args.out / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{args.owner}/realtime-semantic-costmap-{args.name.lower().replace(' ', '-')}",
    "title": f"Realtime Semantic Costmap {args.name}",
    "code_file": "train.ipynb", "language": "python", "kernel_type": "notebook",
    "is_private": True, "enable_gpu": True, "enable_internet": False,
    "dataset_sources": [], "competition_sources": [], "model_sources": [],
    "kernel_sources": [f"{args.owner}/realtime-semantic-costmap-1-data"],
}, indent=1))
