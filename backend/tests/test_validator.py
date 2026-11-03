"""Tests for schema and domain value validation."""

import pandas as pd
import pytest

from churn.data.validator import validate_dataframe
from churn.exceptions import DataValidationError


@pytest.fixture
def valid_customer_df() -> pd.DataFrame:
    """Provides a minimal valid DataFrame matching IBM Telco schema."""
    return pd.DataFrame(
        {
            "customerID": ["VALID-001"],
            "gender": ["Male"],
            "SeniorCitizen": [0],
            "Partner": ["Yes"],
            "Dependents": ["No"],
            "tenure": [24],
            "PhoneService": ["Yes"],
            "MultipleLines": ["Yes"],
            "InternetService": ["Fiber optic"],
            "OnlineSecurity": ["No"],
            "OnlineBackup": ["Yes"],
            "DeviceProtection": ["No"],
            "TechSupport": ["No"],
            "StreamingTV": ["Yes"],
            "StreamingMovies": ["Yes"],
            "Contract": ["Month-to-month"],
            "PaperlessBilling": ["Yes"],
            "PaymentMethod": ["Electronic check"],
            "MonthlyCharges": [89.5],
            "TotalCharges": ["2148.0"],
            "Churn": ["Yes"],
        }
    )


def test_validator_accepts_valid_data(valid_customer_df: pd.DataFrame) -> None:
    """Verifies that fully conforming data passes validation without error."""
    validate_dataframe(valid_customer_df, require_target=True, require_customer_id=True)


def test_validator_rejects_missing_column(valid_customer_df: pd.DataFrame) -> None:
    """Verifies that missing columns trigger DataValidationError."""
    invalid_df = valid_customer_df.drop(columns=["Contract", "tenure"])

    with pytest.raises(DataValidationError) as exc_info:
        validate_dataframe(invalid_df)

    errors = exc_info.value.errors
    assert any("Missing required feature column: 'Contract'" in e for e in errors)
    assert any("Missing required feature column: 'tenure'" in e for e in errors)


def test_validator_rejects_bad_categorical_value(valid_customer_df: pd.DataFrame) -> None:
    """Verifies that illegal category values trigger DataValidationError."""
    invalid_df = valid_customer_df.copy()
    invalid_df.loc[0, "InternetService"] = "Satellite"
    invalid_df.loc[0, "Contract"] = "Five year"

    with pytest.raises(DataValidationError) as exc_info:
        validate_dataframe(invalid_df)

    errors = exc_info.value.errors
    assert any("InternetService" in e for e in errors)
    assert any("Contract" in e for e in errors)


def test_validator_aggregates_all_errors_simultaneously(valid_customer_df: pd.DataFrame) -> None:
    """Verifies that ALL validation errors are accumulated and reported at once."""
    invalid_df = valid_customer_df.copy()
    invalid_df = invalid_df.drop(columns=["PaymentMethod"])
    invalid_df.loc[0, "gender"] = "Other"
    invalid_df.loc[0, "tenure"] = 999  # Out of range [0, 72]
    invalid_df.loc[0, "Churn"] = "Maybe"

    with pytest.raises(DataValidationError) as exc_info:
        validate_dataframe(invalid_df)

    errors = exc_info.value.errors
    assert len(errors) >= 4
    error_text = str(exc_info.value)
    assert "PaymentMethod" in error_text
    assert "gender" in error_text
    assert "tenure" in error_text
    assert "Churn" in error_text
