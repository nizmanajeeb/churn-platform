"""Tests verifying preprocessor isolation and handling of unseen categorical categories."""

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from churn.features.preprocess import build_pipeline, create_preprocessor


@pytest.fixture
def train_df() -> pd.DataFrame:
    """Provides sample training records."""
    return pd.DataFrame(
        {
            "tenure": [10, 20, 30],
            "MonthlyCharges": [50.0, 70.0, 90.0],
            "TotalCharges": [500.0, 1400.0, 2700.0],
            "num_addon_services": [1, 2, 3],
            "avg_charge_per_tenure_month": [50.0, 70.0, 90.0],
            "high_risk_combo": [0, 1, 0],
            "gender": ["Male", "Female", "Male"],
            "SeniorCitizen": ["No", "Yes", "No"],
            "Partner": ["Yes", "No", "Yes"],
            "Dependents": ["No", "No", "Yes"],
            "PhoneService": ["Yes", "Yes", "Yes"],
            "MultipleLines": ["No", "Yes", "No"],
            "InternetService": ["DSL", "Fiber optic", "DSL"],
            "OnlineSecurity": ["Yes", "No", "Yes"],
            "OnlineBackup": ["No", "Yes", "No"],
            "DeviceProtection": ["No", "No", "Yes"],
            "TechSupport": ["No", "No", "No"],
            "StreamingTV": ["No", "Yes", "No"],
            "StreamingMovies": ["No", "No", "Yes"],
            "Contract": ["Month-to-month", "One year", "Two year"],
            "PaperlessBilling": ["Yes", "No", "Yes"],
            "PaymentMethod": ["Electronic check", "Mailed check", "Credit card (automatic)"],
            "tenure_group": ["0-12", "12-24", "24-48"],
        }
    )


def test_preprocessor_is_fit_on_train_only(train_df: pd.DataFrame) -> None:
    """Verifies that preprocessor parameters (means, scales) are unaffected by test data."""
    preprocessor = create_preprocessor()
    preprocessor.fit(train_df)

    # Extract learned scaler means on training data
    scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
    train_learned_means = np.copy(scaler.mean_)

    # Construct test data with vastly different values (mean = 10,000)
    test_df = train_df.copy()
    test_df["MonthlyCharges"] = [9999.0, 10000.0, 10001.0]

    # Transform test data (never calling fit or fit_transform on test data)
    transformed_test = preprocessor.transform(test_df)

    # Verify scaler parameters did NOT change
    np.testing.assert_array_equal(scaler.mean_, train_learned_means)
    assert transformed_test.shape[0] == 3


def test_preprocessor_handles_unseen_categories(train_df: pd.DataFrame) -> None:
    """Verifies OneHotEncoder(handle_unknown='ignore') silently ignores novel categories."""
    preprocessor = create_preprocessor()
    preprocessor.fit(train_df)

    # Introduce unseen categories not present in train_df
    novel_test_df = train_df.copy()
    novel_test_df.loc[0, "Contract"] = "Unseen Five-Year Contract"
    novel_test_df.loc[0, "PaymentMethod"] = "Cryptocurrency"
    novel_test_df.loc[0, "InternetService"] = "Satellite Quantum"

    # Must transform without throwing ValueError
    transformed = preprocessor.transform(novel_test_df)
    assert transformed.shape[0] == len(novel_test_df)
    assert not np.isnan(transformed).any()
