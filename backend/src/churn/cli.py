"""Command-line interface for training, evaluating, and predicting customer churn."""

import argparse
import json
import logging
import sys
from pathlib import Path
import pandas as pd

from churn.config import load_config
from churn.data.cleaner import clean_data
from churn.data.loader import load_data
from churn.data.validator import validate_dataframe
from churn.features.engineering import engineer_features
from churn.logging_setup import setup_logging
from churn.models.predictor import ChurnPredictor
from churn.models.trainer import train_pipeline

logger = logging.getLogger("churn.cli")


def run_train(args: argparse.Namespace) -> None:
    """Executes the complete training workflow from data ingestion to artifact generation."""
    config = load_config(args.config)
    setup_logging()
    logger.info("==========================================")
    logger.info("   STARTING CHURN MODEL TRAINING PIPELINE")
    logger.info("==========================================")

    # 1. Ingestion
    df_raw, data_source = load_data(
        config.paths.raw_data_path,
        fallback_to_synthetic=True,
        seed=config.split.seed,
    )

    # 2. Validation
    validate_dataframe(df_raw, require_target=True, require_customer_id=True)

    # 3. Cleaning
    df_clean = clean_data(df_raw)

    # 4. Feature Engineering
    df_feat = engineer_features(df_clean)

    # 5. Training, CV, Threshold Tuning, Artifact Serialization
    champion_pipe, metadata = train_pipeline(df_feat, config, data_source=data_source)

    # Print summary table
    print("\n" + "=" * 80)
    print("                     MODEL TRAINING & EVALUATION REPORT")
    print("=" * 80)
    print(f"Data Source       : {metadata['data_source']}")
    print(f"Active Champion   : {metadata['active_model']}")
    print(f"Optimal Threshold : {metadata['threshold']:.3f} (min expected business cost)")
    print("-" * 80)
    print(f"{'Model Name':<30} {'CV PR-AUC':<12} {'Test ROC-AUC':<14} {'Test PR-AUC':<12} {'Test F1'}")
    print("-" * 80)

    for m_name, cv_info in metadata["cv_results"].items():
        test_info = metadata["test_results"].get(m_name, {})
        pr_cv = f"{cv_info['cv_pr_auc_mean']:.4f}"
        roc_test = f"{test_info.get('roc_auc', 0.0):.4f}"
        pr_test = f"{test_info.get('pr_auc', 0.0):.4f}"
        f1_test = f"{test_info.get('f1', 0.0):.4f}"
        champion_flag = "  <-- (CHAMPION)" if m_name == metadata["active_model"] else ""
        print(f"{m_name:<30} {pr_cv:<12} {roc_test:<14} {pr_test:<12} {f1_test}{champion_flag}")

    print("=" * 80)
    print(f"Artifacts successfully saved to: {config.paths.models_dir.resolve()}\n")


def run_evaluate(args: argparse.Namespace) -> None:
    """Displays evaluation report and metrics of the currently active model artifacts."""
    config = load_config(args.config)
    setup_logging()

    if not config.paths.metadata_path.exists():
        logger.error(f"Metadata file not found at {config.paths.metadata_path}. Please train first.")
        sys.exit(1)

    with open(config.paths.metadata_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    active = meta["active_model"]
    test_res = meta["test_results"].get(active, {})
    tuned_res = test_res.get("metrics_at_tuned_threshold", {})

    print("\n" + "=" * 70)
    print("                  ACTIVE MODEL PERFORMANCE EVALUATION")
    print("=" * 70)
    print(f"Model Architecture : {active}")
    print(f"Data Source        : {meta.get('data_source')}")
    print(f"Optimal Threshold  : {meta.get('threshold')}")
    print("-" * 70)
    print("Standard Threshold (0.50):")
    print(f"  Accuracy         : {test_res.get('accuracy', 0):.4f}")
    print(f"  ROC-AUC          : {test_res.get('roc_auc', 0):.4f}")
    print(f"  PR-AUC           : {test_res.get('pr_auc', 0):.4f}")
    print(f"  Precision        : {test_res.get('precision', 0):.4f}")
    print(f"  Recall           : {test_res.get('recall', 0):.4f}")
    print(f"  F1 Score         : {test_res.get('f1', 0):.4f}")
    print(f"  Confusion Matrix : {test_res.get('confusion_matrix')}")
    print("-" * 70)
    print(f"Business Cost-Tuned Threshold ({meta.get('threshold')}):")
    print(f"  Expected Cost    : ${tuned_res.get('expected_cost', 0):,.2f}")
    print(f"  Flagged Count    : {tuned_res.get('flagged_count', 0)}")
    print(f"  Precision        : {tuned_res.get('precision', 0):.4f}")
    print(f"  Recall           : {tuned_res.get('recall', 0):.4f}")
    print(f"  F1 Score         : {tuned_res.get('f1', 0):.4f}")
    print(f"  Confusion Matrix : {tuned_res.get('confusion_matrix')}")
    print("=" * 70 + "\n")


def run_predict(args: argparse.Namespace) -> None:
    """Scores customer records from an input CSV and writes predictions to an output CSV."""
    config = load_config(args.config)
    setup_logging()

    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"Input file not found: {input_path}")
        sys.exit(1)

    predictor = ChurnPredictor(config.paths.model_path, config.paths.metadata_path)

    df_in = pd.read_csv(input_path, encoding="utf-8")
    logger.info(f"Read {len(df_in)} rows from {input_path}")

    # Validate schema
    validate_dataframe(df_in, require_target=False, require_customer_id=False)

    df_out = predictor.predict_batch(df_in)

    output_path = Path(args.output) if args.output else Path("predictions.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(output_path, index=False, encoding="utf-8")

    logger.info(f"Predictions saved to {output_path.resolve()}")
    print(f"\nSuccessfully scored {len(df_out)} customers. Output written to: {output_path}")


def main() -> None:
    """Parses command line arguments and routes execution."""
    parser = argparse.ArgumentParser(
        prog="churn.cli",
        description="Telco Customer Churn ML Pipeline CLI",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")

    subparsers = parser.add_subparsers(dest="command", required=True)

    # train
    subparsers.add_parser("train", help="Run data cleaning, training, CV, and threshold tuning")

    # evaluate
    subparsers.add_parser("evaluate", help="Print performance metrics of the active model")

    # predict
    predict_parser = subparsers.add_parser("predict", help="Generate predictions for a CSV dataset")
    predict_parser.add_argument("--input", type=str, required=True, help="Path to input customer CSV")
    predict_parser.add_argument("--output", type=str, default="predictions.csv", help="Output path")

    args = parser.parse_args()

    if args.command == "train":
        run_train(args)
    elif args.command == "evaluate":
        run_evaluate(args)
    elif args.command == "predict":
        run_predict(args)


if __name__ == "__main__":
    main()
