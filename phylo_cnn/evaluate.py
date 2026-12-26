"""Probability filtering and evaluation, following Kraft et al. (2022).

The paper smooths softmax probabilities by scaling the pre-softmax logits
with ln(1.3):  p = softmax(logits * ln(1.3)).

Class-specific decision thresholds are determined on the validation set by
sweeping candidate thresholds and picking, per class, the value that
maximizes F1. Images whose highest (smoothed) probability for a class falls
below that class's threshold are rejected (not classified).

Evaluation metrics: per-class precision/recall/F1 and the weighted-average
F1 across classes (the paper's headline metric), plus overall accuracy on
classified images.
"""

import math

import numpy as np
import torch
from sklearn.metrics import (
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

LOGIT_SCALE = math.log(1.3)


def smoothed_probs(logits):
    """Softmax with logits scaled by ln(1.3), per the paper."""
    return torch.softmax(logits * LOGIT_SCALE, dim=1)


@torch.no_grad()
def predict_probs(net, loader, device):
    """Run inference and return (probs, true_labels) as numpy arrays."""
    net.eval()
    all_probs = []
    all_labels = []
    for batch in loader:
        if len(batch) == 2:
            x, y = batch
        else:
            x = batch[0]
            y = batch[1]
        logits = net(x.to(device))
        all_probs.append(smoothed_probs(logits).cpu().numpy())
        all_labels.append(np.asarray(y))
    return np.concatenate(all_probs), np.concatenate(all_labels)


def find_thresholds(probs, labels, num_classes, num_candidates=100):
    """Per-class F1-maximizing thresholds on a set of probabilities.

    For each class, candidate thresholds are percentiles of the predicted
    probabilities for that class; the threshold maximizing binary F1
    (one-vs-rest) for the class is selected.
    """
    thresholds = np.zeros(num_classes)
    for c in range(num_classes):
        class_probs = probs[:, c]
        # Candidates: percentiles of predicted probabilities for this class
        candidates = np.unique(np.percentile(class_probs,
                                             np.linspace(1, 99, num_candidates)))
        best_f1 = -1.0
        best_t = 0.0
        y_true = (labels == c).astype(int)
        for t in candidates:
            y_pred = (class_probs >= t).astype(int)
            prec, rec, f1, _ = precision_recall_fscore_support(
                y_true, y_pred, average="binary", zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_t = t
        thresholds[c] = best_t
    return thresholds


def apply_thresholds(probs, labels, thresholds):
    """Apply per-class thresholds; reject images below threshold.

    Returns (kept_mask, predicted_classes) where kept_mask marks images
    whose top probability passes its class threshold.
    """
    pred = probs.argmax(axis=1)
    top_prob = probs[np.arange(len(probs)), pred]
    kept = top_prob >= thresholds[pred]
    return kept, pred


def evaluate_with_thresholds(probs, labels, thresholds, classes):
    """Compute the paper's evaluation metrics.

    Returns a dict with per-class report, weighted-average F1, accuracy on
    kept images, and rejection rate.
    """
    kept, pred = apply_thresholds(probs, labels, thresholds)
    kept_labels = labels[kept]
    kept_pred = pred[kept]
    rejection_rate = 1.0 - kept.mean()

    prec, rec, f1, support = precision_recall_fscore_support(
        kept_labels, kept_pred, labels=range(len(classes)), zero_division=0)
    weighted_f1 = np.average(f1, weights=support) if support.sum() > 0 else 0.0
    accuracy = (kept_labels == kept_pred).mean() if len(kept_labels) else 0.0

    report = classification_report(
        kept_labels, kept_pred, target_names=classes, zero_division=0)
    cm = confusion_matrix(kept_labels, kept_pred,
                          labels=range(len(classes)))
    return {
        "report": report,
        "per_class": {
            classes[c]: {"precision": prec[c], "recall": rec[c],
                         "f1": f1[c], "support": int(support[c])}
            for c in range(len(classes))
        },
        "weighted_f1": float(weighted_f1),
        "accuracy_kept": float(accuracy),
        "rejection_rate": float(rejection_rate),
        "kept": int(kept.sum()),
        "total": len(labels),
        "confusion_matrix": cm,
    }