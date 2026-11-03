"""Tests for feature engineering correctness and absence of data leakage."""

import numpy as np
import pandas as pd
import pytest

from churn.features.engineering import engineer_features


@pytest.fixture
def base_customer_df() -> pd.DataFrame:
    """Fixture providing cleaned customer records."""
    return pd.DataFrame(
        {
            "gender": ["Male", "Female"],
            "SeniorCitizen": ["No", "Yes"],
            "Partner": ["Yes", "No"],
            "Dependents": ["No", "No"],
            "tenure": [0, 36],
            "PhoneService": ["Yes", "Yes"],
            "MultipleLines": ["No", "Yes"],
            "InternetService": ["Fiber optic", "DSL"],
            "OnlineSecurity": ["Yes", "No"],
            "OnlineBackup": ["Yes", "Yes"],
            "DeviceProtection": ["No", "No"],
            "TechSupport": ["No", "No"],
            "StreamingTV": ["No", "Yes"],
            "StreamingMovies": ["No", "Yes"],
            "Contract": ["Month-to-month", "Two year"],
            "PaperlessBilling": ["Yes", "No"],
            "PaymentMethod": ["Electronic check", "Bank transfer (automatic)"],
            "MonthlyCharges": [70.0, 65.0],
            "TotalCharges": [0.0, 2340.0],
            "Churn": [1, 0],
        }
    )


def test_engineered_features_contain_no_target_info(base_customer_df: pd.DataFrame) -> None:
    """Verifies engineered features do not leak any target information."""
    # Run engineering with Churn present
    with_target = engineer_features(base_customer_df)

    # Run engineering with Churn completely dropped
    without_target_df = base_customer_df.drop(columns=["Churn"])
    without_target = engineer_features(without_target_df)

    # Verify identical feature values regardless of target presence
    engineered_cols = [
        "tenure_group",
        "num_addon_services",
        "avg_charge_per_tenure_month",
        "high_risk_combo",
    ]
    for col in engineered_cols:
        assert (with_target[col] == without_target[col]).all(), f"Feature {col} differs when target is absent!"


def test_avg_charge_is_safe_for_tenure_zero(base_customer_df: pd.DataFrame) -> None:
    """Verifies avg_charge_per_tenure_month safely falls back to MonthlyCharges at tenure 0."""
    featured = engineer_features(base_customer_df)

    # Row 0 has tenure = 0 and MonthlyCharges = 70.0
    val_zero = featured.loc[0, "avg_charge_per_tenure_month"]
    assert val_zero == 70.0
    assert not np.isnan(val_zero)
    assert not np.isinf(val_zero)

    # Row 1 has tenure = 36 and TotalCharges = 2340.0 -> 2340 / 36 = 65.0
    val_nonzero = featured.loc[1, "avg_charge_per_tenure_month"]
    assert val_nonzero == 65.0


def test_high_risk_combo_flag(base_customer_df: pd.DataFrame) -> None:
    """Verifies high_risk_combo is 1 only when Month-to-month AND Fiber optic."""
    featured = engineer_features(base_customer_df)

    # Row 0: Month-to-month + Fiber optic -> 1
    assert featured.loc[0, "high_risk_combo"] == 1

    # Row 1: Two year + DSL -> 0
    assert featured.loc[1, "high_risk_combo"] == 0


def test_num_addon_services_count(base_customer_df: pd.DataFrame) -> None:
    """Verifies counting of active 'Yes' responses across add-on services."""
    featured = engineer_features(base_customer_df)

    # Row 0: OnlineSecurity=Yes, OnlineBackup=Yes -> 2
    assert featured.loc[0, "num_addon_services"] == 2

    # Row 1: OnlineBackup=Yes, StreamingTV=Yes, StreamingMovies=Yes -> 3
    assert featured.loc[1, "num_addon_services"] == 3
