"""Configuration loader and immutable frozen dataclass schema."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional
import yaml


@dataclass(frozen=True)
class PathsConfig:
    """Configured file and directory paths across the platform."""

    raw_data_path: Path
    models_dir: Path
    model_path: Path
    metadata_path: Path
    reports_dir: Path
    metrics_path: Path
    watchlist_path: Path


@dataclass(frozen=True)
class SplitConfig:
    """Dataset splitting and cross-validation parameters."""

    seed: int
    test_size: float
    cv_folds: int
    val_size: float


@dataclass(frozen=True)
class BusinessCostsConfig:
    """Business economics used for threshold optimization.
    
    cost_missed_churner: Financial loss when an at-risk customer churns without intervention.
    cost_false_alarm: Retention incentive/marketing expense incurred when flagging a retained customer.
    """

    cost_missed_churner: float
    cost_false_alarm: float


@dataclass(frozen=True)
class ModelParamsConfig:
    """Hyperparameter configurations for candidate estimators."""

    dummy: Dict[str, Any]
    logistic_regression: Dict[str, Any]
    logistic_regression_no_weights: Dict[str, Any]
    random_forest: Dict[str, Any]
    gradient_boosting: Dict[str, Any]


@dataclass(frozen=True)
class PipelineConfig:
    """Root configuration holding all sub-configurations."""

    paths: PathsConfig
    split: SplitConfig
    business_costs: BusinessCostsConfig
    model_params: ModelParamsConfig


def load_config(config_path: Optional[Path | str] = None) -> PipelineConfig:
    """Loads YAML configuration file and parses it into frozen dataclasses.

    Args:
        config_path: Path to configuration YAML. Defaults to 'configs/config.yaml'.

    Returns:
        PipelineConfig: Immutable configuration object.
    """
    if config_path is None:
        # Default relative to repository root or caller working directory
        target_path = Path("configs/config.yaml")
        if not target_path.exists():
            # Try finding configs relative to this file's root
            repo_root = Path(__file__).resolve().parents[3]
            target_path = repo_root / "configs" / "config.yaml"
    else:
        target_path = Path(config_path)

    if not target_path.exists():
        raise FileNotFoundError(f"Configuration file not found at: {target_path}")

    with open(target_path, "r", encoding="utf-8") as f:
        raw_dict = yaml.safe_load(f)

    paths_raw = raw_dict.get("paths", {})
    split_raw = raw_dict.get("split", {})
    costs_raw = raw_dict.get("business_costs", {})
    models_raw = raw_dict.get("model_params", {})

    paths_cfg = PathsConfig(
        raw_data_path=Path(paths_raw.get("raw_data_path", "data/raw/telco_churn.csv")),
        models_dir=Path(paths_raw.get("models_dir", "models")),
        model_path=Path(paths_raw.get("model_path", "models/model.joblib")),
        metadata_path=Path(paths_raw.get("metadata_path", "models/metadata.json")),
        reports_dir=Path(paths_raw.get("reports_dir", "reports")),
        metrics_path=Path(paths_raw.get("metrics_path", "reports/metrics.json")),
        watchlist_path=Path(paths_raw.get("watchlist_path", "data/watchlist.json")),
    )

    split_cfg = SplitConfig(
        seed=int(split_raw.get("seed", 42)),
        test_size=float(split_raw.get("test_size", 0.2)),
        cv_folds=int(split_raw.get("cv_folds", 5)),
        val_size=float(split_raw.get("val_size", 0.2)),
    )

    costs_cfg = BusinessCostsConfig(
        cost_missed_churner=float(costs_raw.get("cost_missed_churner", 300.0)),
        cost_false_alarm=float(costs_raw.get("cost_false_alarm", 50.0)),
    )

    models_cfg = ModelParamsConfig(
        dummy=models_raw.get("dummy", {"strategy": "most_frequent"}),
        logistic_regression=models_raw.get("logistic_regression", {}),
        logistic_regression_no_weights=models_raw.get("logistic_regression_no_weights", {}),
        random_forest=models_raw.get("random_forest", {}),
        gradient_boosting=models_raw.get("gradient_boosting", {}),
    )

    return PipelineConfig(
        paths=paths_cfg,
        split=split_cfg,
        business_costs=costs_cfg,
        model_params=models_cfg,
    )
