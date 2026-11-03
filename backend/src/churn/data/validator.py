"""Data schema and value validator raising DataValidationError with all detected issues."""

import logging
from typing import Dict, List, Optional, Set
import pandas as pd

from churn.exceptions import DataValidationError

logger = logging.getLogger("churn.validator")

# Exact schema definitions based on IBM Telco Churn specification
REQUIRED_FEATURE_COLUMNS: List[str] = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

ALLOWED_CATEGORICAL_VALUES: Dict[str, Set[str]] = {
    "gender": {"Male", "Female"},
    "SeniorCitizen": {"0", "1", 0, 1},
    "Partner": {"Yes", "No"},
    "Dependents": {"Yes", "No"},
    "PhoneService": {"Yes", "No"},
    "MultipleLines": {"Yes", "No", "No phone service"},
    "InternetService": {"Fiber optic", "DSL", "No"},
    "OnlineSecurity": {"Yes", "No", "No internet service"},
    "OnlineBackup": {"Yes", "No", "No internet service"},
    "DeviceProtection": {"Yes", "No", "No internet service"},
    "TechSupport": {"Yes", "No", "No internet service"},
    "StreamingTV": {"Yes", "No", "No internet service"},
    "StreamingMovies": {"Yes", "No", "No internet service"},
    "Contract": {"Month-to-month", "One year", "Two year"},
    "PaperlessBilling": {"Yes", "No"},
    "PaymentMethod": {
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    },
}

ALLOWED_TARGET_VALUES: Set[str] = {"Yes", "No"}


def validate_dataframe(
    df: pd.DataFrame,
    require_target: bool = True,
    require_customer_id: bool = True,
) -> None:
    """Validates schema structure, categorical domains, and numeric ranges.

    Collects all errors before failing, providing a comprehensive report
    rather than stopping at the first encountered error.

    Args:
        df: Input DataFrame to validate.
        require_target: Whether the 'Churn' target column must be present.
        require_customer_id: Whether 'customerID' must be present.

    Raises:
        DataValidationError: If any column is missing or contains invalid values.
    """
    errors: List[str] = []

    # 1. Check Customer ID column if required
    if require_customer_id and "customerID" not in df.columns:
        errors.append("Missing required column: 'customerID'")

    # 2. Check Feature columns existence
    for col in REQUIRED_FEATURE_COLUMNS:
        if col not in df.columns:
            errors.append(f"Missing required feature column: '{col}'")

    # 3. Check Target column if required
    if require_target:
        if "Churn" not in df.columns:
            errors.append("Missing required target column: 'Churn'")
        else:
            invalid_target = set(df["Churn"].dropna().unique()) - ALLOWED_TARGET_VALUES
            if invalid_target:
                errors.append(
                    f"Invalid values in 'Churn' target column: {invalid_target}. Allowed: {ALLOWED_TARGET_VALUES}"
                )

    # If basic columns are missing, don't attempt deep value checks on missing columns
    present_cols = set(df.columns)

    # 4. Check Categorical Values
    for col, allowed_vals in ALLOWED_CATEGORICAL_VALUES.items():
        if col in present_cols:
            unique_vals = set(df[col].dropna().unique())
            # Convert string representations for safe comparison (e.g. SeniorCitizen 0 vs "0")
            allowed_str = {str(v) for v in allowed_vals}
            invalid_vals = {v for v in unique_vals if str(v) not in allowed_str}
            if invalid_vals:
                errors.append(
                    f"Invalid categorical values in column '{col}': {invalid_vals}. Allowed: {sorted(list(allowed_str))}"
                )

    # 5. Check Numeric Ranges
    if "tenure" in present_cols:
        try:
            tenure_numeric = pd.to_numeric(df["tenure"], errors="coerce")
            if tenure_numeric.isna().any():
                errors.append("Column 'tenure' contains non-numeric values.")
            else:
                out_of_range = (tenure_numeric < 0) | (tenure_numeric > 72)
                if out_of_range.any():
                    errors.append(
                        f"Column 'tenure' has {out_of_range.sum()} values out of range [0, 72]."
                    )
        except Exception as e:
            errors.append(f"Error checking numeric bounds for 'tenure': {e}")

    if "MonthlyCharges" in present_cols:
        try:
            mc_numeric = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
            if mc_numeric.isna().any():
                errors.append("Column 'MonthlyCharges' contains non-numeric values.")
            else:
                out_of_range = (mc_numeric < 0) | (mc_numeric > 200)
                if out_of_range.any():
                    errors.append(
                        f"Column 'MonthlyCharges' has {out_of_range.sum()} values out of reasonable range [0, 200]."
                    )
        except Exception as e:
            errors.append(f"Error checking numeric bounds for 'MonthlyCharges': {e}")

    # 6. Check TotalCharges format
    if "TotalCharges" in present_cols:
        # Should be parseable as float or blank string
        cleaned_tc = df["TotalCharges"].astype(str).str.strip()
        non_blank = cleaned_tc[cleaned_tc != ""]
        tc_numeric = pd.to_numeric(non_blank, errors="coerce")
        if tc_numeric.isna().any():
            errors.append("Column 'TotalCharges' contains non-empty values that cannot be parsed as numbers.")

    if errors:
        logger.error(f"Validation failed with {len(errors)} error(s).")
        raise DataValidationError(errors)

    logger.info("Data validation passed successfully.")
