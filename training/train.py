"""Train one model. Every model uses this same recipe.

Only the train and validation sets are read here. The test set has its own step,
so it cannot influence a choice by accident.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from costmap.classes import CLASSES, IGNORE  # noqa: E402
from costmap.models import MODELS  # noqa: E402
from training.data import Frames, scene_sampler  # noqa: E402
from training.metrics import count_matches, loss_function, scores_from  # noqa: E402


def class_weights(dataset, seed, count=560):
    """Rare classes get more weight: square root of how rare, limited to 0.25-4."""
    counts = np.zeros(len(CLASSES))
    for index in scene_sampler(dataset, count, seed):
        mask = dataset.read(index)[1]
        counts += np.bincount(mask[mask != IGNORE], minlength=len(CLASSES))
    share = counts / counts.sum()
    weights = np.clip(np.sqrt(np.median(share) / share), 0.25, 4)
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


def learning_rate_at(step, total, warmup):
    """Rise quickly, then fall smoothly to almost zero."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def full_size(scores, target):
    """Enlarge smaller answers, so every model is judged on the same pixels."""
    if scores.shape[2:] == target.shape[1:]:
        return scores
    return F.interpolate(scores.float(), size=target.shape[1:], mode="bilinear")


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    matches = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.long, device=device)
    for images, target in loader:
        target = target.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            scores = model(images.to(device, non_blocking=True))
        matches += count_matches(full_size(scores, target).argmax(1), target)
    return scores_from(matches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--frames-per-epoch", type=int, default=6000)
    parser.add_argument("--validate-every", type=int, default=1, help="use every Nth validation frame")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    split = json.loads((ROOT / "splits/a2d2.json").read_text())
    train_set = Frames(args.data, split["train"], training=True)
    val_set = Frames(args.data, split["validation"], every=args.validate_every)
    options = dict(num_workers=args.workers, pin_memory=device.type == "cuda",
                   persistent_workers=args.workers > 0)
    train_loader = DataLoader(
        train_set, args.batch, drop_last=True,
        sampler=scene_sampler(train_set, args.frames_per_epoch, args.seed), **options)
    val_loader = DataLoader(val_set, args.batch * 2, **options)

    model = MODELS[args.model]().to(device)
    weights = class_weights(Frames(args.data, split["train"]), args.seed).to(device)
    print(f"{args.model}: {sum(p.numel() for p in model.parameters()):,} parameters on {device}, "
          f"{len(train_set)} training and {len(val_set)} validation frames")
    print("class weights", [round(w, 2) for w in weights.tolist()], flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    steps = args.epochs * len(train_loader)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate_at(step, steps, min(500, steps // 10 + 1)))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    best, history = -1.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, waiting, running = time.time(), 0.0, torch.zeros((), device=device)
        mark = time.time()
        for images, target in train_loader:
            waiting += time.time() - mark
            images, target = images.to(device, non_blocking=True), target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                scores = model(images)
            loss = loss_function(full_size(scores, target), target, weights)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            running += loss.detach()
            mark = time.time()
        loss = (running / len(train_loader)).item()
        train_seconds = time.time() - start
        start = time.time()
        result = evaluate(model, val_loader, device)
        if not math.isfinite(loss):
            raise RuntimeError("training loss is not a number")
        history.append({"epoch": epoch, "loss": loss, "train_seconds": train_seconds,
                        "data_wait_seconds": waiting, "validation_seconds": time.time() - start,
                        "validation": result})
        print(f"epoch {epoch}/{args.epochs} loss {loss:.3f} "
              f"val nav mIoU {result['navigation_miou']:.4f} "
              f"IoU {[round(v, 3) for v in result['iou'].values()]} "
              f"train {train_seconds:.0f}s (waiting for data {waiting:.0f}s) "
              f"val {time.time() - start:.0f}s", flush=True)
        state = {"model": args.model, "weights": model.state_dict(), "epoch": epoch,
                 "validation": result, "classes": CLASSES}
        if result["navigation_miou"] > best:
            best = result["navigation_miou"]
            torch.save(state, args.out / f"{args.model}_best.pt")
        (args.out / f"{args.model}_history.json").write_text(json.dumps(
            {"settings": {k: str(v) for k, v in vars(args).items()}, "history": history}, indent=1))
    print(f"DONE best validation navigation mIoU {best:.4f}")


if __name__ == "__main__":
    main()
