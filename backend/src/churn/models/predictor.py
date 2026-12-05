"""Inference and model-agnostic feature driver explainability engine."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from churn.data.cleaner import clean_data
from churn.exceptions import ModelNotFoundError, PredictionInputError
from churn.features.engineering import engineer_features

logger = logging.getLogger("churn.predictor")


class ChurnPredictor:
    """Manages loaded pipeline inference, risk categorization, and driver attributions."""

    def __init__(self, model_path: Path | str, metadata_path: Path | str) -> None:
        """Loads serialized model pipeline and metadata.

        Args:
            model_path: Path to serialized joblib Pipeline.
            metadata_path: Path to metadata JSON.

        Raises:
            ModelNotFoundError: If artifacts do not exist on disk.
        """
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)

        if not self.model_path.exists() or not self.metadata_path.exists():
            raise ModelNotFoundError(
                f"Model or metadata not found at {self.model_path} / {self.metadata_path}. "
                "Please train the model first using `python -m churn.cli train`."
            )

        self.pipeline: Pipeline = joblib.load(self.model_path)
        # Force single-threaded inference at prediction time to avoid joblib pool spawn
        # overhead and CPU contention across concurrent FastAPI requests.
        clf = self.pipeline.named_steps.get("classifier")
        if clf is not None and hasattr(clf, "n_jobs"):
            clf.n_jobs = 1

        with open(self.metadata_path, "r", encoding="utf-8") as f:
            self.metadata: Dict[str, Any] = json.load(f)

        self.threshold: float = float(self.metadata.get("threshold", 0.5))
        self.training_stats: Dict[str, Any] = self.metadata.get("training_statistics", {})
        self.data_source: str = self.metadata.get("data_source", "real")
        self.active_model: str = self.metadata.get("active_model", "logistic_regression")
        logger.info(
            f"Initialized ChurnPredictor: active_model='{self.active_model}', "
            f"threshold={self.threshold:.3f}, data_source='{self.data_source}'"
        )

    def assign_risk_band(self, probability: float) -> str:
        """Categorizes churn probability into risk bands.

        Rule (documented across backend, tests, and documentation):
        - High:   probability >= threshold
        - Medium: probability >= threshold * 0.5 and < threshold
        - Low:    probability < threshold * 0.5
        """
        if probability >= self.threshold:
            return "High"
        elif probability >= (self.threshold * 0.5):
            return "Medium"
        return "Low"

    def _score_dataframe(self, df_raw: pd.DataFrame) -> np.ndarray:
        """Runs cleaning, feature engineering, and predict_proba once on a DataFrame."""
        df_cleaned = clean_data(df_raw, drop_duplicates=False)
        df_featured = engineer_features(df_cleaned)
        cols_to_drop = [c for c in ["customerID", "Churn"] if c in df_featured.columns]
        X = df_featured.drop(columns=cols_to_drop)
        return self.pipeline.predict_proba(X)[:, 1]

    def predict_single(self, raw_input: Dict[str, Any]) -> Dict[str, Any]:
        """Predicts churn risk and computes top drivers for a single customer.

        Builds ONE DataFrame containing the customer row plus all feature-replaced
        counterfactual variants so clean_data, engineer_features, and predict_proba
        execute once per request.

        Args:
            raw_input: Dictionary matching the customer schema.

        Returns:
            Dict[str, Any]: Prediction result containing probability, risk band,
                            top drivers, detailed contributions, and recommended action.
        """
        customer_series = pd.Series(raw_input)
        variant_meta, variant_dicts = self._build_driver_variants(customer_series)

        all_rows = [raw_input] + variant_dicts
        probs = self._score_dataframe(pd.DataFrame(all_rows))

        base_prob = float(probs[0])
        cf_probs = probs[1:]
        risk_band = self.assign_risk_band(base_prob)

        top_drivers, contributions, action = self._format_driver_outputs(
            customer_series, base_prob, variant_meta, cf_probs
        )

        return {
            "churn_probability": round(base_prob, 4),
            "risk_band": risk_band,
            "threshold": self.threshold,
            "top_drivers": top_drivers,
            "contributions": contributions,
            "recommended_action": action,
        }

    def predict_batch(self, df_raw: pd.DataFrame) -> pd.DataFrame:
        """Batch scores customer records in a single vectorized pipeline pass.

        Args:
            df_raw: Raw DataFrame of valid customer records.

        Returns:
            pd.DataFrame: DataFrame augmented with churn_probability and risk_band.
        """
        if df_raw.empty:
            results = df_raw.copy()
            results["churn_probability"] = pd.Series(dtype=float)
            results["risk_band"] = pd.Series(dtype=object)
            return results

        probs = self._score_dataframe(df_raw)
        bands = [self.assign_risk_band(float(p)) for p in probs]

        results = df_raw.copy()
        results["churn_probability"] = np.round(probs.astype(float), 4)
        results["risk_band"] = bands

        return results

    def _build_driver_variants(
        self, customer_series: pd.Series
    ) -> Tuple[List[Tuple[str, str, str]], List[Dict[str, Any]]]:
        """Builds counterfactual row dicts replacing each differing key feature with baseline."""
        inspect_cols = [
            "Contract",
            "InternetService",
            "tenure",
            "MonthlyCharges",
            "PaymentMethod",
            "OnlineSecurity",
            "TechSupport",
            "PaperlessBilling",
        ]

        base_dict = customer_series.to_dict()
        variant_meta: List[Tuple[str, str, str]] = []
        variant_dicts: List[Dict[str, Any]] = []

        for col in inspect_cols:
            if col not in customer_series.index or col not in self.training_stats:
                continue

            current_val = customer_series[col]
            baseline_val = self.training_stats[col]
            if str(current_val) == str(baseline_val):
                continue

            counterfactual = dict(base_dict)
            counterfactual[col] = baseline_val
            variant_meta.append((col, str(current_val), str(baseline_val)))
            variant_dicts.append(counterfactual)

        return variant_meta, variant_dicts

    def _format_driver_outputs(
        self,
        customer_series: pd.Series,
        base_prob: float,
        variant_meta: List[Tuple[str, str, str]],
        cf_probs: np.ndarray,
    ) -> Tuple[List[str], List[Dict[str, Any]], str]:
        """Formats counterfactual deltas into top-3 driver strings, contributions, and action."""
        contributions: List[Dict[str, Any]] = []
        for (col, obs_str, base_str), cf_prob in zip(variant_meta, cf_probs):
            delta = base_prob - float(cf_prob)
            contributions.append(
                {
                    "feature": col,
                    "value": round(delta, 4),
                    "observed": obs_str,
                    "baseline": base_str,
                }
            )

        # Sort by positive risk contribution (highest risk drivers first)
        contributions.sort(key=lambda x: x["value"], reverse=True)

        top_driver_strings: List[str] = []
        for item in contributions[:3]:
            pct = int(round(item["value"] * 100))
            sign = "+" if pct >= 0 else ""
            feat_name = item["feature"]
            obs_val = item["observed"]

            if feat_name == "Contract":
                label = f"{obs_val} contract ({sign}{pct}%)"
            elif feat_name == "InternetService":
                label = f"{obs_val} internet ({sign}{pct}%)"
            elif feat_name == "tenure":
                label = f"Tenure of {obs_val} mos ({sign}{pct}%)"
            elif feat_name == "MonthlyCharges":
                label = f"Monthly charges ${obs_val} ({sign}{pct}%)"
            elif feat_name == "PaymentMethod":
                label = f"{obs_val} payment ({sign}{pct}%)"
            elif feat_name in ["OnlineSecurity", "TechSupport"]:
                label = f"No {feat_name} ({sign}{pct}%)" if obs_val == "No" else f"{feat_name} active ({sign}{pct}%)"
            else:
                label = f"{feat_name}: {obs_val} ({sign}{pct}%)"
            top_driver_strings.append(label)

        if not top_driver_strings:
            top_driver_strings.append("Standard tenure and service profile")

        action = self._recommend_action(customer_series, contributions)
        return top_driver_strings, contributions, action

    def _compute_customer_drivers(
        self,
        customer_series: pd.Series,
        base_prob: float,
    ) -> Tuple[List[str], List[Dict[str, Any]], str]:
        """Computes top feature drivers using a single batched predict_proba call.

        For each candidate feature differing from the training cohort baseline
        (median for numeric, mode for categorical), replaces it in a single variant
        DataFrame and calls predict_proba once.
        """
        variant_meta, variant_dicts = self._build_driver_variants(customer_series)
        if variant_dicts:
            cf_probs = self._score_dataframe(pd.DataFrame(variant_dicts))
        else:
            cf_probs = np.array([], dtype=float)

        return self._format_driver_outputs(customer_series, base_prob, variant_meta, cf_probs)

    def _recommend_action(
        self,
        customer_series: pd.Series,
        contributions: List[Dict[str, Any]],
    ) -> str:
        """Generates a rule-based retention recommendation from the customer's top risk drivers."""
        top_driver = contributions[0]["feature"] if contributions else ""

        contract = str(customer_series.get("Contract", ""))
        internet = str(customer_series.get("InternetService", ""))
        pm = str(customer_series.get("PaymentMethod", ""))
        tenure = int(customer_series.get("tenure", 12))

        if contract == "Month-to-month":
            return "Offer a 15% discount incentive on an annual contract to secure multi-month commitment."
        elif internet == "Fiber optic" and customer_series.get("TechSupport") == "No":
            return "Provide a complimentary 6-month Premium Tech Support bundle and line quality inspection."
        elif pm == "Electronic check":
            return "Incentivize enrollment in automatic bank/credit billing with a $10 monthly bill credit."
        elif tenure <= 6:
            return "Schedule an onboarding check-in call and provide dedicated 30-day VIP support."
        elif customer_series.get("OnlineSecurity") == "No":
            return "Activate a free 90-day cyber protection trial to increase customer service stickiness."

        return "Standard proactive customer satisfaction outreach."
