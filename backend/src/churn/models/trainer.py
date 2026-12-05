"""Pipeline training engine executing stratified cross-validation and threshold optimization."""

import hashlib
import json
import logging
from datetime import datetime
from typing import Any, Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from churn.config import PipelineConfig
from churn.features.preprocess import CATEGORICAL_FEATURES, NUMERIC_FEATURES, get_feature_names
from churn.models.evaluator import evaluate_predictions, evaluate_threshold, tune_threshold
from churn.models.registry import MODEL_REGISTRY, get_model_pipeline
from churn.utils.atomic import atomic_write
from churn.utils.decorators import timed

logger = logging.getLogger("churn.trainer")


def split_train_test(
    df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Reproduces the exact stratified train/test split used during training.

    Exposed as a single shared function so training, held-out lift analysis,
    retention planner backtesting, and upload drift baselines all partition
    the dataset identically. Never includes 'customerID' or 'Churn' in X.

    Args:
        df: Cleaned and feature-engineered DataFrame containing 'Churn'.
        test_size: Fraction allocated to the held-out test set.
        seed: Random state for reproducible stratification.

    Returns:
        Tuple[X_train, X_test, y_train, y_test]
    """
    cols_to_drop = [c for c in ["customerID", "Churn"] if c in df.columns]
    X = df.drop(columns=cols_to_drop)
    if df["Churn"].dtype == object:
        y = (df["Churn"] == "Yes").astype(int).to_numpy()
    else:
        y = df["Churn"].to_numpy().astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    return X_train, X_test, y_train, y_test


def compute_training_statistics(X_train: pd.DataFrame) -> Dict[str, Any]:
    """Computes median for numeric and mode for categorical features from training data.

    These values serve as baseline counterfactuals for model-agnostic feature driver
    attributions during individual customer inference.
    """
    stats: Dict[str, Any] = {}
    for col in NUMERIC_FEATURES:
        if col in X_train.columns:
            stats[col] = float(X_train[col].median())

    for col in CATEGORICAL_FEATURES:
        if col in X_train.columns:
            stats[col] = str(X_train[col].mode().iloc[0])

    return stats


@timed
def train_pipeline(
    df: pd.DataFrame,
    config: PipelineConfig,
    data_source: str = "real",
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Runs the full model training and validation lifecycle.

    Lifecycle steps:
    1. Stratified train/test split (fixed seed, test_size=0.2).
    2. Stratified 5-fold CV across training set for every registered model.
    3. Model selection based on cross-validated PR-AUC (not accuracy, not test set).
    4. Business cost threshold tuning on an independent validation carve.
    5. Final training of all models on full training set and one-time evaluation on test set.
    6. Permutation importance computation on test set for the chosen champion model.
    7. Atomic serialization of model.joblib and metadata.json.

    Args:
        df: Fully cleaned and feature-engineered DataFrame.
        config: Loaded PipelineConfig.
        data_source: Ingestion source ('real' or 'synthetic').

    Returns:
        Tuple[Pipeline, Dict[str, Any]]: Trained champion pipeline and complete metadata dictionary.
    """
    seed = config.split.seed
    test_size = config.split.test_size
    cv_folds = config.split.cv_folds
    val_size = config.split.val_size

    # 1. Stratified Train / Test Split (shared canonical function)
    X_train_full, X_test, y_train_full, y_test = split_train_test(
        df, test_size=test_size, seed=seed
    )
    logger.info(f"Dataset partitioned: {len(X_train_full) + len(X_test)} samples, {X_train_full.shape[1]} raw feature columns.")
    logger.info(f"Train set: {len(X_train_full)} rows. Test set: {len(X_test)} rows.")

    # Compute baseline feature statistics on training data
    train_stats = compute_training_statistics(X_train_full)

    # 2. Stratified 5-Fold Cross Validation on Training Data
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    cv_results: Dict[str, Dict[str, Any]] = {}

    for model_name in MODEL_REGISTRY.keys():
        model_params = getattr(config.model_params, model_name, {})
        logger.info(f"Evaluating {model_name} with {cv_folds}-fold Stratified CV...")

        fold_pr_aucs: List[float] = []
        fold_roc_aucs: List[float] = []
        fold_accuracies: List[float] = []

        for fold, (train_idx, val_idx) in enumerate(skf.split(X_train_full, y_train_full), 1):
            X_tr, y_tr = X_train_full.iloc[train_idx], y_train_full[train_idx]
            X_v, y_v = X_train_full.iloc[val_idx], y_train_full[val_idx]

            pipe = get_model_pipeline(model_name, model_params, seed=seed + fold)
            pipe.fit(X_tr, y_tr)

            # Probabilities for class 1
            if hasattr(pipe, "predict_proba"):
                y_v_prob = pipe.predict_proba(X_v)[:, 1]
            else:
                y_v_prob = pipe.predict(X_v).astype(float)

            fold_metrics = evaluate_predictions(y_v, y_v_prob, threshold=0.5)
            fold_pr_aucs.append(fold_metrics["pr_auc"])
            fold_roc_aucs.append(fold_metrics["roc_auc"])
            fold_accuracies.append(fold_metrics["accuracy"])

        cv_results[model_name] = {
            "cv_pr_auc_mean": round(float(np.mean(fold_pr_aucs)), 4),
            "cv_pr_auc_std": round(float(np.std(fold_pr_aucs)), 4),
            "cv_roc_auc_mean": round(float(np.mean(fold_roc_aucs)), 4),
            "cv_roc_auc_std": round(float(np.std(fold_roc_aucs)), 4),
            "cv_accuracy_mean": round(float(np.mean(fold_accuracies)), 4),
        }
        logger.info(
            f"[{model_name}] CV PR-AUC: {cv_results[model_name]['cv_pr_auc_mean']:.4f} "
            f"(+/- {cv_results[model_name]['cv_pr_auc_std']:.4f}), "
            f"ROC-AUC: {cv_results[model_name]['cv_roc_auc_mean']:.4f}"
        )

    # 3. Model Selection: Best model determined by mean PR-AUC across CV folds
    # (Exclude dummy from champion selection)
    candidate_names = [m for m in MODEL_REGISTRY.keys() if m != "dummy"]
    best_model_name = max(candidate_names, key=lambda m: cv_results[m]["cv_pr_auc_mean"])
    logger.info(f"Selected champion model by CV PR-AUC: '{best_model_name}'")

    # 4. Threshold Optimization on validation split carved from training data
    # (Never touch the test set for threshold selection)
    X_sub_tr, X_val, y_sub_tr, y_val = train_test_split(
        X_train_full, y_train_full, test_size=val_size, random_state=seed, stratify=y_train_full
    )
    val_model_params = getattr(config.model_params, best_model_name, {})
    val_pipe = get_model_pipeline(best_model_name, val_model_params, seed=seed)
    val_pipe.fit(X_sub_tr, y_sub_tr)
    y_val_prob = val_pipe.predict_proba(X_val)[:, 1]

    optimal_threshold, threshold_tuning_metrics = tune_threshold(
        y_val_true=y_val,
        y_val_prob=y_val_prob,
        cost_missed_churner=config.business_costs.cost_missed_churner,
        cost_false_alarm=config.business_costs.cost_false_alarm,
    )

    # 5. Final Model Training on Full Training Set and One-Time Test Set Evaluation
    fitted_models: Dict[str, Pipeline] = {}
    test_evaluations: Dict[str, Dict[str, Any]] = {}

    for model_name in MODEL_REGISTRY.keys():
        model_params = getattr(config.model_params, model_name, {})
        pipe = get_model_pipeline(model_name, model_params, seed=seed)
        pipe.fit(X_train_full, y_train_full)
        fitted_models[model_name] = pipe

        if hasattr(pipe, "predict_proba"):
            y_test_prob = pipe.predict_proba(X_test)[:, 1]
        else:
            y_test_prob = pipe.predict(X_test).astype(float)

        # Evaluate at default 0.5 threshold
        eval_50 = evaluate_predictions(y_test, y_test_prob, threshold=0.5)

        # If this is the chosen model, also evaluate at optimal tuned threshold
        eval_tuned = evaluate_threshold(
            y_test,
            y_test_prob,
            threshold=optimal_threshold,
            cost_missed_churner=config.business_costs.cost_missed_churner,
            cost_false_alarm=config.business_costs.cost_false_alarm,
        )

        test_evaluations[model_name] = {
            **eval_50,
            "metrics_at_tuned_threshold": eval_tuned,
            "imbalance_handling": "balanced" if "balanced" in str(model_params) else "none",
        }

    champion_pipe = fitted_models[best_model_name]

    # 6. Global Feature Importance via Permutation Importance on Test Set
    logger.info("Computing test-set permutation importance for champion model...")
    perm_result = permutation_importance(
        champion_pipe,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=5,
        random_state=seed,
        n_jobs=-1,
    )

    perm_importances: List[Dict[str, Any]] = []
    for col_idx, col_name in enumerate(X_train_full.columns):
        mean_imp = float(perm_result.importances_mean[col_idx])
        perm_importances.append(
            {
                "feature": col_name,
                "importance": round(max(0.0, mean_imp), 4),
            }
        )
    perm_importances.sort(key=lambda x: x["importance"], reverse=True)

    # Extracted feature names from preprocessor
    feature_names = get_feature_names(champion_pipe)

    # Config hash for provenance
    config_dict = {
        "seed": seed,
        "test_size": test_size,
        "cv_folds": cv_folds,
        "costs": {
            "missed": config.business_costs.cost_missed_churner,
            "false_alarm": config.business_costs.cost_false_alarm,
        },
    }
    config_hash = hashlib.sha256(json.dumps(config_dict, sort_keys=True).encode()).hexdigest()[:12]

    # Assembled metadata package
    metadata: Dict[str, Any] = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "data_source": data_source,
        "sklearn_version": sklearn.__version__,
        "seed": seed,
        "config_hash": config_hash,
        "active_model": best_model_name,
        "threshold": optimal_threshold,
        "business_costs": {
            "cost_missed_churner": config.business_costs.cost_missed_churner,
            "cost_false_alarm": config.business_costs.cost_false_alarm,
        },
        "cv_results": cv_results,
        "test_results": test_evaluations,
        "permutation_importance": perm_importances,
        "training_statistics": train_stats,
        "raw_features": list(X_train_full.columns),
        "encoded_features": feature_names,
    }

    # 7. Atomic Write of Artifacts
    config.paths.models_dir.mkdir(parents=True, exist_ok=True)
    config.paths.reports_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Atomically writing champion model to {config.paths.model_path}")
    with atomic_write(config.paths.model_path, mode="wb") as temp_file:
        joblib.dump(champion_pipe, temp_file)

    logger.info(f"Atomically writing metadata to {config.paths.metadata_path}")
    with atomic_write(config.paths.metadata_path, mode="w", encoding="utf-8") as temp_file:
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    with atomic_write(config.paths.metrics_path, mode="w", encoding="utf-8") as temp_file:
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    logger.info("Model training pipeline completed successfully.")
    return champion_pipe, metadata
