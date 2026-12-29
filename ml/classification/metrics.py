"""Binary research metrics with malignant=1; no invented values."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             precision_score, recall_score, f1_score, roc_auc_score)


def calculate_metrics(labels, scores):
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if labels.ndim != 1 or scores.shape != labels.shape or not len(labels):
        raise ValueError("Expected nonempty aligned 1D arrays.")
    if set(labels.tolist()) != {0, 1} or not np.isfinite(scores).all() or not ((0 <= scores) & (scores <= 1)).all():
        raise ValueError("Both binary labels and finite scores in [0,1] are required.")
    predictions = (scores > 0.5).astype(int)  # ties map to class 0, matching argmax
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "samples": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision_malignant": float(precision_score(labels, predictions, zero_division=0)),
        "recall_malignant": float(recall_score(labels, predictions, zero_division=0)),
        "specificity": float(tn / (tn + fp)),
        "f1_malignant": float(f1_score(labels, predictions, zero_division=0)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", labels=[0, 1], zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def group_predictions(frame):
    if (frame.groupby("patient_group").label.nunique() != 1).any():
        raise ValueError("Mixed labels in patient group.")
    return frame.groupby("patient_group", as_index=False).agg(
        label=("label", "first"), malignant_score=("malignant_score", "mean"), images=("label", "size"))
