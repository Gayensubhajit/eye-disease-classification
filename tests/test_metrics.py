"""Unit tests for src/metrics.py including Macro-AUPRC, nominal Cohen's Kappa, and edge cases."""

import math
import numpy as np
from sklearn.metrics import average_precision_score, cohen_kappa_score
from src.metrics import compute_metrics


def test_compute_metrics_historical_and_new_keys():
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 1, 0, 1, 2])
    y_prob = np.eye(3)[y_pred]

    metrics = compute_metrics(y_true, y_pred, y_prob, class_names=["C1", "C2", "C3"])

    for key in [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "weighted_f1",
        "macro_auc",
        "macro_auprc",
        "nominal_cohen_kappa",
        "kappa",
        "macro_sensitivity",
        "macro_specificity",
        "per_class",
    ]:
        assert key in metrics, f"Missing key: {key}"

    assert len(metrics["per_class"]) == 3
    for pc in metrics["per_class"]:
        for field in ["class_name", "support", "sensitivity", "recall", "specificity", "precision", "f1_score", "auprc"]:
            assert field in pc, f"Missing per_class field: {field}"


def test_nominal_vs_quadratic_cohen_kappa():
    # Far-index errors penalize quadratic kappa more heavily than nominal kappa
    y_true = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    y_pred = np.array([0, 3, 1, 1, 2, 2, 3, 0])
    metrics = compute_metrics(y_true, y_pred, class_names=["A", "B", "C", "D"])

    expected_nominal = cohen_kappa_score(y_true, y_pred, weights=None)
    expected_quad = cohen_kappa_score(y_true, y_pred, weights="quadratic")

    assert np.isclose(metrics["nominal_cohen_kappa"], expected_nominal)
    assert np.isclose(metrics["kappa"], expected_quad)
    assert metrics["nominal_cohen_kappa"] != metrics["kappa"]


def test_nine_class_multiclass_probabilities_auprc():
    rng = np.random.default_rng(42)
    class_names = [f"Class_{i}" for i in range(9)]
    y_true = np.repeat(np.arange(9), 10)  # 90 samples, 10 per class
    logits = rng.normal(0, 1, size=(90, 9))
    logits[np.arange(90), y_true] += 2.0  # Boost true class
    exp_logits = np.exp(logits - logits.max(axis=1, keepdims=True))
    y_prob = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    y_pred = np.argmax(y_prob, axis=1)

    metrics = compute_metrics(y_true, y_pred, y_prob, class_names=class_names)

    expected_aps = [
        average_precision_score((y_true == c).astype(int), y_prob[:, c])
        for c in range(9)
    ]
    assert np.isclose(metrics["macro_auprc"], np.mean(expected_aps))
    for c in range(9):
        assert np.isclose(metrics["per_class"][c]["auprc"], expected_aps[c])
        assert metrics["per_class"][c]["support"] == 10


def test_edge_cases_missing_probs_and_missing_class_support():
    class_names = [f"Class_{i}" for i in range(9)]
    # Only classes 0, 1, 2 present in y_true (classes 3..8 have 0 support)
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 1, 1, 1, 2, 0])
    y_prob = np.zeros((6, 9), dtype=np.float64)
    for idx, p in enumerate(y_pred):
        y_prob[idx, p] = 0.8
        y_prob[idx, (p + 1) % 9] = 0.2

    # 1. With probabilities but missing classes 3..8
    m_with_prob = compute_metrics(y_true, y_pred, y_prob, class_names=class_names)
    assert not math.isnan(m_with_prob["macro_auprc"])
    assert not math.isnan(m_with_prob["macro_auc"])
    assert math.isnan(m_with_prob["per_class"][8]["auprc"])
    assert m_with_prob["per_class"][8]["support"] == 0

    # 2. Without probabilities (y_prob=None)
    m_no_prob = compute_metrics(y_true, y_pred, y_prob=None, class_names=class_names)
    assert math.isnan(m_no_prob["macro_auprc"])
    assert math.isnan(m_no_prob["macro_auc"])

    # 3. Malformed 1D probability input
    m_1d_prob = compute_metrics(y_true, y_pred, y_prob=np.ones(6), class_names=class_names)
    assert math.isnan(m_1d_prob["macro_auprc"])
