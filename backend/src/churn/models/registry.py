"""Model registry providing candidate classifiers and imbalance-handling configurations."""

import logging
from typing import Any, Callable, Dict
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from churn.config import ModelParamsConfig
from churn.features.preprocess import build_pipeline

logger = logging.getLogger("churn.models")

ModelFactory = Callable[[Dict[str, Any], int], Pipeline]


def create_dummy(params: Dict[str, Any], seed: int) -> Pipeline:
    """Creates a baseline DummyClassifier predicting the majority class."""
    clf = DummyClassifier(strategy=params.get("strategy", "most_frequent"), random_state=seed)
    return build_pipeline(clf)


def create_logistic_regression(params: Dict[str, Any], seed: int) -> Pipeline:
    """Creates Logistic Regression with balanced class weights."""
    clf = LogisticRegression(
        max_iter=params.get("max_iter", 1000),
        class_weight=params.get("class_weight", "balanced"),
        solver=params.get("solver", "lbfgs"),
        random_state=seed,
    )
    return build_pipeline(clf)


def create_logistic_regression_no_weights(params: Dict[str, Any], seed: int) -> Pipeline:
    """Creates Logistic Regression without class weighting to demonstrate the imbalance effect."""
    clf = LogisticRegression(
        max_iter=params.get("max_iter", 1000),
        class_weight=None,
        solver=params.get("solver", "lbfgs"),
        random_state=seed,
    )
    return build_pipeline(clf)


def create_random_forest(params: Dict[str, Any], seed: int) -> Pipeline:
    """Creates Random Forest with balanced class weights."""
    clf = RandomForestClassifier(
        n_estimators=params.get("n_estimators", 100),
        max_depth=params.get("max_depth", 8),
        min_samples_split=params.get("min_samples_split", 10),
        class_weight=params.get("class_weight", "balanced"),
        random_state=seed,
        n_jobs=-1,
    )
    return build_pipeline(clf)


def create_gradient_boosting(params: Dict[str, Any], seed: int) -> Pipeline:
    """Creates HistGradientBoostingClassifier with balanced class weights."""
    clf = HistGradientBoostingClassifier(
        max_iter=params.get("max_iter", 100),
        max_depth=params.get("max_depth", 5),
        min_samples_leaf=params.get("min_samples_leaf", 20),
        class_weight=params.get("class_weight", "balanced"),
        random_state=seed,
    )
    return build_pipeline(clf)


MODEL_REGISTRY: Dict[str, ModelFactory] = {
    "dummy": create_dummy,
    "logistic_regression": create_logistic_regression,
    "logistic_regression_no_weights": create_logistic_regression_no_weights,
    "random_forest": create_random_forest,
    "gradient_boosting": create_gradient_boosting,
}


def get_model_pipeline(name: str, params: Dict[str, Any], seed: int = 42) -> Pipeline:
    """Instantiates a configured pipeline for a given model key.

    Args:
        name: Name of model in registry.
        params: Hyperparameter dictionary.
        seed: Random seed for reproducibility.

    Returns:
        Pipeline: Preprocessing + Classifier pipeline.
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model name '{name}'. Registered: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[name](params, seed)


def get_all_model_pipelines(params_config: ModelParamsConfig, seed: int = 42) -> Dict[str, Pipeline]:
    """Builds a dictionary of all candidate model pipelines.

    Args:
        params_config: ModelParamsConfig dataclass instance.
        seed: Random seed.

    Returns:
        Dict[str, Pipeline]: Model name to instantiated pipeline mapping.
    """
    return {
        "dummy": get_model_pipeline("dummy", params_config.dummy, seed),
        "logistic_regression": get_model_pipeline("logistic_regression", params_config.logistic_regression, seed),
        "logistic_regression_no_weights": get_model_pipeline("logistic_regression_no_weights", params_config.logistic_regression_no_weights, seed),
        "random_forest": get_model_pipeline("random_forest", params_config.random_forest, seed),
        "gradient_boosting": get_model_pipeline("gradient_boosting", params_config.gradient_boosting, seed),
    }
