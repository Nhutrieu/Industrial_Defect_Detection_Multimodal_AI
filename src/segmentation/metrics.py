import numpy as np

def iou_score(pred, target, eps=1e-7):
    pred = pred.astype(bool)
    target = target.astype(bool)
    inter = np.logical_and(pred, target).sum()
    union = np.logical_or(pred, target).sum()
    return (inter + eps) / (union + eps)

def dice_score(pred, target, eps=1e-7):
    pred = pred.astype(bool)
    target = target.astype(bool)
    inter = 2 * np.logical_and(pred, target).sum()
    denom = pred.sum() + target.sum()
    return (inter + eps) / (denom + eps)

def pixel_accuracy(pred, target):
    return (pred.flatten() == target.flatten()).mean()
