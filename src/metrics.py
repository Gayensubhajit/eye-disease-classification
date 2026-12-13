"""Comprehensive evaluation metrics for multi-class retinal disease classification."""

from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute comprehensive medical evaluation metrics.

    Args:
        y_true: Ground truth labels (N,).
        y_pred: Predicted class labels (N,).
        y_prob: Predicted probability matrix of shape (N, num_classes).
        class_names: List of class labels.

    Returns:
        Dictionary containing aggregate metrics and per-class breakdown.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if class_names is not None:
        num_classes = len(class_names)
    elif y_prob is not None and np.asarray(y_prob).ndim == 2:
        num_classes = int(np.asarray(y_prob).shape[1])
    else:
        unique_labels = np.unique(np.concatenate([y_true, y_pred])) if len(y_true) > 0 else np.array([])
        num_classes = int(np.max(unique_labels) + 1) if len(unique_labels) > 0 else 0

    label_indices = list(range(num_classes))

    acc = accuracy_score(y_true, y_pred) if len(y_true) > 0 else 0.0
    macro_f1 = f1_score(y_true, y_pred, labels=label_indices, average="macro", zero_division=0) if num_classes > 0 else 0.0
    weighted_f1 = f1_score(y_true, y_pred, labels=label_indices, average="weighted", zero_division=0) if num_classes > 0 else 0.0
    kappa = cohen_kappa_score(y_true, y_pred, weights="quadratic") if len(y_true) > 0 else 0.0
    nominal_kappa = cohen_kappa_score(y_true, y_pred, weights=None) if len(y_true) > 0 else 0.0

    # ROC-AUC and Macro-AUPRC calculation (One-vs-Rest across classes with positive support)
    macro_auc = float("nan")
    macro_auprc = float("nan")
    per_class_auprc: List[float] = [float("nan")] * num_classes

    if y_prob is not None:
        y_prob_arr = np.asarray(y_prob, dtype=np.float64)
        if y_prob_arr.ndim == 2 and y_prob_arr.shape[0] == len(y_true) and y_prob_arr.shape[1] == num_classes and len(y_true) > 0:
            valid_aucs = []
            valid_aps = []
            for c in label_indices:
                y_bin = (y_true == c).astype(int)
                pos_count = int(np.sum(y_bin))
                if 0 < pos_count < len(y_true):
                    valid_aucs.append(float(roc_auc_score(y_bin, y_prob_arr[:, c])))
                if pos_count > 0:
                    ap_c = float(average_precision_score(y_bin, y_prob_arr[:, c]))
                    per_class_auprc[c] = ap_c
                    valid_aps.append(ap_c)
            if valid_aucs:
                macro_auc = float(np.mean(valid_aucs))
            if valid_aps:
                macro_auprc = float(np.mean(valid_aps))

    # Per-class Sensitivity (Recall), Specificity, Precision, and Support calculation
    cm = confusion_matrix(y_true, y_pred, labels=label_indices) if num_classes > 0 else np.zeros((0, 0), dtype=int)

    sensitivities = []
    specificities = []
    precisions = []
    supports = []

    for i in range(num_classes):
        tp = int(cm[i, i])
        fn = int(np.sum(cm[i, :]) - tp)
        fp = int(np.sum(cm[:, i]) - tp)
        tn = int(np.sum(cm) - (tp + fn + fp))

        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0

        sensitivities.append(float(sens))
        specificities.append(float(spec))
        precisions.append(float(prec))
        supports.append(int(tp + fn))

    macro_sensitivity = float(np.mean(sensitivities)) if sensitivities else 0.0
    macro_specificity = float(np.mean(specificities)) if specificities else 0.0
    balanced_acc = float(balanced_accuracy_score(y_true, y_pred)) if len(y_true) > 0 else 0.0

    metrics = {
        "accuracy": float(acc),
        "balanced_accuracy": float(balanced_acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "macro_auc": float(macro_auc),
        "macro_auprc": float(macro_auprc),
        "nominal_cohen_kappa": float(nominal_kappa),
        "kappa": float(kappa),
        "macro_sensitivity": float(macro_sensitivity),
        "macro_specificity": float(macro_specificity),
    }

    if class_names is not None:
        per_class_f1 = f1_score(y_true, y_pred, average=None, labels=label_indices, zero_division=0)
        per_class_df = pd.DataFrame({
            "class_name": class_names,
            "support": supports,
            "sensitivity": sensitivities,
            "recall": sensitivities,
            "specificity": specificities,
            "precision": precisions,
            "f1_score": per_class_f1,
            "auprc": per_class_auprc,
        })
        metrics["per_class"] = per_class_df.to_dict(orient="records")

    return metrics


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    output_path: str,
    title: str = "Confusion Matrix",
) -> None:
    """Plot and save confusion matrix figure."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="True Label",
        xlabel="Predicted Label",
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    fmt = "d"
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], fmt),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
