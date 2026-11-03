"""Model evaluation and cost-optimal classification threshold tuning."""

import logging
from typing import Any, Dict, List, Tuple
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger("churn.evaluator")


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Computes comprehensive classification metrics at a given decision threshold.

    Calculates ROC-AUC, PR-AUC, accuracy, precision, recall, F1 score, confusion matrix,
    and downsampled curve points for UI visualization.

    Args:
        y_true: Ground truth binary labels (0 or 1).
        y_prob: Predicted probabilities for the positive class (Churn = 1).
        threshold: Classification decision cutoff.

    Returns:
        Dict[str, Any]: Dictionary of scalar metrics and curve coordinates.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    # Scalar classification metrics
    acc = float(accuracy_score(y_true, y_pred))

    # ROC-AUC calculation (handle edge cases like dummy classifier with uniform probabilities)
    try:
        roc_auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        roc_auc = 0.5

    # PR-AUC calculation
    try:
        pr_auc = float(average_precision_score(y_true, y_prob))
    except ValueError:
        pr_auc = float(np.mean(y_true))

    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

    # ROC curve points (downsample to ~50 points for clean UI transmission)
    try:
        fpr_arr, tpr_arr, _ = roc_curve(y_true, y_prob)
        step = max(1, len(fpr_arr) // 50)
        roc_pts = [
            {"fpr": round(float(fpr_arr[i]), 4), "tpr": round(float(tpr_arr[i]), 4)}
            for i in range(0, len(fpr_arr), step)
        ]
        if roc_pts[-1] != {"fpr": 1.0, "tpr": 1.0}:
            roc_pts.append({"fpr": 1.0, "tpr": 1.0})
    except Exception:
        roc_pts = [{"fpr": 0.0, "tpr": 0.0}, {"fpr": 1.0, "tpr": 1.0}]

    # PR curve points
    try:
        prec_arr, rec_arr, _ = precision_recall_curve(y_true, y_prob)
        step_pr = max(1, len(prec_arr) // 50)
        pr_pts = [
            {"precision": round(float(prec_arr[i]), 4), "recall": round(float(rec_arr[i]), 4)}
            for i in range(0, len(prec_arr), step_pr)
        ]
    except Exception:
        pr_pts = [{"precision": float(np.mean(y_true)), "recall": 1.0}]

    return {
        "accuracy": round(acc, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "threshold": round(threshold, 3),
        "confusion_matrix": cm,
        "roc_curve": roc_pts,
        "pr_curve": pr_pts,
    }


def evaluate_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    cost_missed_churner: float = 300.0,
    cost_false_alarm: float = 50.0,
) -> Dict[str, Any]:
    """Evaluates business cost and performance metrics for a specific decision threshold.

    Cost calculation formula:
        Expected Cost = (False Negatives * cost_missed_churner) + (False Positives * cost_false_alarm)

    Args:
        y_true: Ground truth binary labels.
        y_prob: Predicted positive class probabilities.
        threshold: Decision threshold in range (0, 1).
        cost_missed_churner: Economic penalty per undetected churner ($300).
        cost_false_alarm: Incentive/operational cost per false alert ($50).

    Returns:
        Dict[str, Any]: Precision, recall, F1, flagged count, expected cost, and confusion matrix.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    expected_cost = float((fn * cost_missed_churner) + (fp * cost_false_alarm))

    flagged_count = int(tp + fp)
    prec = float(tp / flagged_count) if flagged_count > 0 else 0.0
    actual_pos = int(tp + fn)
    rec = float(tp / actual_pos) if actual_pos > 0 else 0.0
    f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    return {
        "threshold": round(float(threshold), 3),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "flagged_count": flagged_count,
        "expected_cost": round(expected_cost, 2),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def tune_threshold(
    y_val_true: np.ndarray,
    y_val_prob: np.ndarray,
    cost_missed_churner: float = 300.0,
    cost_false_alarm: float = 50.0,
    grid_size: int = 100,
) -> Tuple[float, Dict[str, Any]]:
    """Identifies the cost-minimizing decision threshold on an independent validation set.

    Evaluates candidate thresholds across a linear grid to find the global cost minimum.

    Args:
        y_val_true: Ground truth binary labels from the validation split.
        y_val_prob: Predicted positive probabilities from the validation split.
        cost_missed_churner: Cost per false negative.
        cost_false_alarm: Cost per false positive.
        grid_size: Number of threshold evaluation points.

    Returns:
        Tuple[float, Dict[str, Any]]: (best_threshold, metrics_at_best_threshold).
    """
    candidate_thresholds = np.linspace(0.05, 0.95, grid_size)
    best_threshold = 0.5
    min_cost = float("inf")
    best_metrics: Dict[str, Any] = {}

    for t in candidate_thresholds:
        metrics = evaluate_threshold(
            y_val_true,
            y_val_prob,
            threshold=float(t),
            cost_missed_churner=cost_missed_churner,
            cost_false_alarm=cost_false_alarm,
        )
        if metrics["expected_cost"] < min_cost:
            min_cost = metrics["expected_cost"]
            best_threshold = float(t)
            best_metrics = metrics

    logger.info(
        f"Optimal threshold found: {best_threshold:.3f} with expected cost ${min_cost:,.2f} "
        f"(Recall: {best_metrics['recall']:.2%}, Precision: {best_metrics['precision']:.2%})"
    )
    return round(best_threshold, 3), best_metrics
