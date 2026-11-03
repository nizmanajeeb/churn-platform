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

    def predict_single(self, raw_input: Dict[str, Any]) -> Dict[str, Any]:
        """Predicts churn risk and computes top drivers for a single customer.

        Args:
            raw_input: Dictionary matching the customer schema.

        Returns:
            Dict[str, Any]: Prediction result containing probability, risk band,
                            top drivers, detailed contributions, and recommended action.
        """
        df_raw = pd.DataFrame([raw_input])
        df_cleaned = clean_data(df_raw)
        df_featured = engineer_features(df_cleaned)

        cols_to_drop = [c for c in ["customerID", "Churn"] if c in df_featured.columns]
        X = df_featured.drop(columns=cols_to_drop)

        # Baseline churn probability for this customer
        base_prob = float(self.pipeline.predict_proba(X)[0, 1])
        risk_band = self.assign_risk_band(base_prob)

        # Model-agnostic feature driver attributions
        top_drivers, contributions, action = self._compute_customer_drivers(df_raw.iloc[0], base_prob)

        return {
            "churn_probability": round(base_prob, 4),
            "risk_band": risk_band,
            "threshold": self.threshold,
            "top_drivers": top_drivers,
            "contributions": contributions,
            "recommended_action": action,
        }

    def predict_batch(self, df_raw: pd.DataFrame) -> pd.DataFrame:
        """Batch scores customer records.

        Args:
            df_raw: Raw DataFrame of customer records.

        Returns:
            pd.DataFrame: DataFrame augmented with churn_probability, risk_band, and top_drivers.
        """
        df_cleaned = clean_data(df_raw)
        df_featured = engineer_features(df_cleaned)

        cols_to_drop = [c for c in ["customerID", "Churn"] if c in df_featured.columns]
        X = df_featured.drop(columns=cols_to_drop)

        probs = self.pipeline.predict_proba(X)[:, 1]
        bands = [self.assign_risk_band(p) for p in probs]

        results = df_raw.copy()
        results["churn_probability"] = [round(float(p), 4) for p in probs]
        results["risk_band"] = bands

        return results

    def _compute_customer_drivers(
        self,
        customer_series: pd.Series,
        base_prob: float,
    ) -> Tuple[List[str], List[Dict[str, Any]], str]:
        """Computes top feature drivers using model-agnostic counterfactual replacement.

        For each candidate feature, replaces the customer's observed value with the
        training cohort's median (numeric) or mode (categorical). The resulting delta
        in predicted churn probability (base_prob - counterfactual_prob) indicates how
        much this feature specifically contributed to shifting the customer's risk.
        """
        # Key driver candidates to inspect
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

        contributions: List[Dict[str, Any]] = []

        for col in inspect_cols:
            if col not in customer_series.index or col not in self.training_stats:
                continue

            current_val = customer_series[col]
            baseline_val = self.training_stats[col]

            # If customer already has the baseline value, delta is 0
            if str(current_val) == str(baseline_val):
                continue

            # Create counterfactual record
            counterfactual = customer_series.to_dict()
            counterfactual[col] = baseline_val

            df_cf = pd.DataFrame([counterfactual])
            df_cf_clean = clean_data(df_cf)
            df_cf_feat = engineer_features(df_cf_clean)
            cols_to_drop = [c for c in ["customerID", "Churn"] if c in df_cf_feat.columns]
            X_cf = df_cf_feat.drop(columns=cols_to_drop)

            try:
                cf_prob = float(self.pipeline.predict_proba(X_cf)[0, 1])
                # Delta > 0 means current customer value increased risk compared to baseline
                delta = base_prob - cf_prob
                contributions.append(
                    {
                        "feature": col,
                        "value": round(delta, 4),
                        "observed": str(current_val),
                        "baseline": str(baseline_val),
                    }
                )
            except Exception:
                continue

        # Sort by positive risk contribution (highest risk drivers first)
        contributions.sort(key=lambda x: x["value"], reverse=True)

        # Build readable driver strings for top 3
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

        # Fallback if few drivers were generated
        if not top_driver_strings:
            top_driver_strings.append("Standard tenure and service profile")

        # Recommended action based on the top risk driver
        action = self._recommend_action(customer_series, contributions)

        return top_driver_strings, contributions, action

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
