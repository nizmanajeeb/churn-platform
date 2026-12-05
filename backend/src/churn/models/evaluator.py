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


def verify_test_metrics_match(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    expected_roc_auc: float,
    expected_pr_auc: float,
    tolerance: float = 1e-4,
) -> Tuple[float, float]:
    """Recomputes ROC-AUC and PR-AUC on held-out test scores and asserts match.

    Ensures the split function and saved model reproduce the exact benchmarks
    stored in reports/metrics.json before serving lift or backtest insights.

    Args:
        y_true: Ground truth binary test labels.
        y_prob: Predicted positive probabilities on the test set.
        expected_roc_auc: Reported ROC-AUC from metrics.json.
        expected_pr_auc: Reported PR-AUC from metrics.json.
        tolerance: Maximum allowed absolute difference.

    Returns:
        Tuple[float, float]: (recomputed_roc_auc, recomputed_pr_auc).

    Raises:
        ValueError: If either metric differs by more than tolerance.
    """
    roc = float(roc_auc_score(y_true, y_prob))
    pr = float(average_precision_score(y_true, y_prob))

    if abs(roc - expected_roc_auc) > tolerance or abs(pr - expected_pr_auc) > tolerance:
        raise ValueError(
            f"Test metric mismatch! Recomputed ROC-AUC={roc:.6f} (expected {expected_roc_auc:.6f}), "
            f"PR-AUC={pr:.6f} (expected {expected_pr_auc:.6f}) exceeds tolerance {tolerance}."
        )
    return roc, pr


def compute_lift_and_gain(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_deciles: int = 10,
) -> Dict[str, Any]:
    """Computes decile lift and cumulative gain on the held-out test set.

    Customers are sorted descending by predicted churn probability (Decile 1 =
    highest predicted risk) and partitioned into 10 near-equal deciles.

    Args:
        y_true: Held-out test set ground truth labels (0 or 1).
        y_prob: Held-out test set predicted churn probabilities.
        n_deciles: Number of quantiles (default 10 for deciles).

    Returns:
        Dict matching the /api/insights/lift response schema.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    n_test = len(y_true_arr)
    total_churners = int(y_true_arr.sum())
    baseline_rate = float(total_churners / n_test) if n_test > 0 else 0.0

    # Sort descending by risk probability with deterministic mergesort
    order = np.argsort(-y_prob_arr, kind="mergesort")
    chunks = np.array_split(order, n_deciles)

    deciles: List[Dict[str, Any]] = []
    cum_customers = 0
    cum_churners = 0
    top20_customers = 0
    top20_churners = 0

    for idx, chunk in enumerate(chunks, start=1):
        customers = int(len(chunk))
        churners = int(y_true_arr[chunk].sum()) if customers > 0 else 0
        churn_rate = (churners / customers) if customers > 0 else 0.0
        lift = (churn_rate / baseline_rate) if baseline_rate > 0 else 0.0

        cum_customers += customers
        cum_churners += churners
        if idx <= 2:
            top20_customers += customers
            top20_churners += churners

        cum_customers_pct = (cum_customers / n_test * 100.0) if n_test > 0 else 0.0
        cum_churners_pct = (cum_churners / total_churners * 100.0) if total_churners > 0 else 0.0

        deciles.append(
            {
                "decile": idx,
                "customers": customers,
                "churners": churners,
                "churn_rate": round(churn_rate, 4),
                "lift": round(lift, 4),
                "cumulative_customers_pct": round(cum_customers_pct, 2),
                "cumulative_churners_pct": round(cum_churners_pct, 2),
            }
        )

    top20_capture_pct = round((top20_churners / total_churners * 100.0), 2) if total_churners > 0 else 0.0
    top20_rate = (top20_churners / top20_customers) if top20_customers > 0 else 0.0
    top20_lift = round((top20_rate / baseline_rate), 2) if baseline_rate > 0 else 0.0

    return {
        "n_test": n_test,
        "baseline_churn_rate": round(baseline_rate, 4),
        "deciles": deciles,
        "summary": {
            "top20_capture_pct": top20_capture_pct,
            "top20_lift": top20_lift,
        },
    }
