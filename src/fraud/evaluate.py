"""Imbalance-aware evaluation: metrics at a chosen threshold, and plots.

The key habit this module enforces: never report a single accuracy number for an
imbalanced problem. We always report precision, recall and F1 *for the positive
(fraud) class*, plus the full confusion matrix, evaluated at an explicit
threshold.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


def threshold_metrics(y_true, proba, threshold: float) -> dict[str, float]:
    """Precision/recall/F1 for the fraud class at a specific threshold,
    plus the confusion-matrix counts."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def classification_report_at(y_true, proba, threshold: float) -> str:
    """Human-readable one-paragraph summary at a threshold."""
    m = threshold_metrics(y_true, proba, threshold)
    return (
        f"@ threshold {m['threshold']:.3f}: "
        f"precision={m['precision']:.3f}  recall={m['recall']:.3f}  "
        f"f1={m['f1']:.3f}  "
        f"(TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']})"
    )


def plot_pr_curve(y_true, proba, path: Path) -> float:
    """Precision-recall curve; returns the average precision (PR-AUC)."""
    precision, recall, _ = precision_recall_curve(y_true, proba)
    ap = average_precision_score(y_true, proba)
    base_rate = np.mean(y_true)  # PR-AUC of a random classifier = positive rate
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.plot(recall, precision, label=f"model (AP={ap:.3f})")
    ax.axhline(base_rate, ls="--", color="grey",
               label=f"random ({base_rate:.3f})")
    ax.set_xlabel("Recall (fraction of fraud caught)")
    ax.set_ylabel("Precision (fraction of alerts that are real)")
    ax.set_title("Precision-Recall curve")
    ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
    return float(ap)


def plot_cost_curve(thresholds, costs, best_threshold, default_cost, path: Path):
    """Plot expected dollar cost vs threshold, marking the optimum and 0.5."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(thresholds, costs, color="steelblue")
    best_cost = costs[np.argmin(costs)]
    ax.scatter([best_threshold], [best_cost], color="green", zorder=5,
               label=f"optimum t={best_threshold:.3f} (${best_cost:,.0f})")
    ax.scatter([0.5], [default_cost], color="crimson", zorder=5,
               label=f"default t=0.5 (${default_cost:,.0f})")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Expected cost ($)")
    ax.set_title("Cost vs threshold — 0.5 is not the cheapest choice")
    ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def plot_confusion(y_true, proba, threshold: float, path: Path) -> None:
    """Save a labelled confusion matrix at the chosen threshold."""
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["legit", "fraud"]); ax.set_yticklabels(["legit", "fraud"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix @ t={threshold:.3f}")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
