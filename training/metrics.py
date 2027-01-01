"""Loss and accuracy scores."""

import torch
from torch.nn import functional as F

from costmap.classes import CLASSES, IGNORE, NAVIGATION


def loss_function(scores, target, class_weights, dice_weight=0.5):
    """Weighted cross entropy, plus Dice, which rewards overlap on small classes."""
    scores = scores.float()
    cross_entropy = F.cross_entropy(scores, target, weight=class_weights, ignore_index=IGNORE)
    valid = (target != IGNORE).unsqueeze(1)
    truth = F.one_hot(target.clamp(max=scores.shape[1] - 1), scores.shape[1])
    truth = truth.permute(0, 3, 1, 2) * valid
    chance = scores.softmax(1) * valid
    overlap = (chance * truth).sum((0, 2, 3))
    total = chance.sum((0, 2, 3)) + truth.sum((0, 2, 3))
    present = truth.sum((0, 2, 3)) > 0
    dice = ((2 * overlap + 1) / (total + 1))[present].mean()
    return cross_entropy + dice_weight * (1 - dice)


def count_matches(predicted, target):
    """Table of pixel counts: rows are true classes, columns are predictions."""
    valid = target != IGNORE
    pairs = target[valid] * len(CLASSES) + predicted[valid]
    return torch.bincount(pairs, minlength=len(CLASSES) ** 2).reshape(len(CLASSES), -1)


def scores_from(matches):
    matches = matches.double().cpu()
    right = matches.diag()
    union = matches.sum(0) + matches.sum(1) - right
    iou = right / union  # NaN if a class never appears
    obstacles = matches[2:4]
    return {
        "navigation_miou": iou[list(NAVIGATION)].nanmean().item(),
        "all_miou": iou.nanmean().item(),
        "iou": dict(zip(CLASSES, iou.tolist())),
        # The most dangerous mistake: a real obstacle called drivable.
        "obstacle_called_drivable": (obstacles[:, 0].sum() / obstacles.sum()).item(),
    }
