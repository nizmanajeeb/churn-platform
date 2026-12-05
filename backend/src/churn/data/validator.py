"""Data schema and value validator raising DataValidationError with all detected issues."""

import logging
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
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


def validate_batch_rows(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, List[int], List[Dict[str, Any]]]:
    """Performs vectorized row-level validation on an uploaded batch DataFrame.

    Uses column-wise boolean masks instead of per-row loops so 5,000+ rows
    validate in milliseconds. Only failing row indices are inspected to build
    human-readable error messages. Ignores 'Churn' and 'customerID' as model inputs.

    Args:
        df: Raw batch DataFrame parsed from CSV.

    Returns:
        Tuple[valid_df, valid_row_numbers, row_errors]:
            - valid_df: Copy of rows that passed all schema and range checks.
            - valid_row_numbers: 1-based CSV row numbers corresponding to valid_df.
            - row_errors: List of {"row": int, "message": str} dicts for bad rows.
    """
    n_rows = len(df)
    missing_cols = [col for col in REQUIRED_FEATURE_COLUMNS if col not in df.columns]
    if missing_cols:
        msg = f"Missing required column(s): {', '.join(missing_cols)}"
        if n_rows == 0:
            return df.iloc[0:0].copy(), [], [{"row": 0, "message": msg}]
        row_errors = [{"row": i + 1, "message": msg} for i in range(n_rows)]
        return df.iloc[0:0].copy(), [], row_errors

    if n_rows == 0:
        return df.copy(), [], []

    # Collect (boolean_mask, error_description) for each vectorized column check
    checks: List[Tuple[np.ndarray, str]] = []

    for col, allowed_vals in ALLOWED_CATEGORICAL_VALUES.items():
        series = df[col]
        stripped = series.astype(str).str.strip()
        if col == "SeniorCitizen":
            # Accept 0/1 whether parsed as int, float (when column has NaNs), or string
            invalid = (series.isna() | ~stripped.isin({"0", "1", "0.0", "1.0"})).to_numpy()
            checks.append((invalid, "SeniorCitizen must be 0 or 1"))
        else:
            allowed_str = {str(v) for v in allowed_vals}
            invalid = (series.isna() | ~stripped.isin(allowed_str)).to_numpy()
            checks.append((invalid, f"{col} must be one of {sorted(list(allowed_str))}"))

    # Numeric checks: tenure (int 0..72), MonthlyCharges (float 0..200), TotalCharges (blank or >= 0)
    tenure_num = pd.to_numeric(df["tenure"], errors="coerce")
    tenure_bad = (
        df["tenure"].isna()
        | tenure_num.isna()
        | ~np.isfinite(tenure_num.fillna(0))
        | (tenure_num < 0)
        | (tenure_num > 72)
        | (tenure_num % 1 != 0)
    ).to_numpy()
    checks.append((tenure_bad, "tenure must be an integer between 0 and 72"))

    mc_num = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    mc_bad = (
        df["MonthlyCharges"].isna()
        | mc_num.isna()
        | ~np.isfinite(mc_num.fillna(0))
        | (mc_num < 0.0)
        | (mc_num > 200.0)
    ).to_numpy()
    checks.append((mc_bad, "MonthlyCharges must be a number between 0 and 200"))

    tc_str = df["TotalCharges"].fillna("").astype(str).str.strip()
    tc_non_blank = tc_str != ""
    tc_num = pd.to_numeric(tc_str, errors="coerce")
    tc_bad = (
        tc_non_blank & (tc_num.isna() | ~np.isfinite(tc_num.fillna(0)) | (tc_num < 0.0))
    ).to_numpy()
    checks.append((tc_bad, "TotalCharges must be blank or a non-negative number"))

    # Combine all column masks into a single per-row bad mask
    bad_mask = np.zeros(n_rows, dtype=bool)
    for mask, _ in checks:
        bad_mask |= mask

    bad_indices = np.flatnonzero(bad_mask)
    row_errors: List[Dict[str, Any]] = []
    for idx in bad_indices:
        row_msgs = [msg for mask, msg in checks if mask[idx]]
        row_errors.append({"row": int(idx) + 1, "message": "; ".join(row_msgs)})

    valid_mask = ~bad_mask
    valid_df = df.loc[valid_mask].copy()
    valid_row_numbers = (np.flatnonzero(valid_mask) + 1).tolist()
    return valid_df, valid_row_numbers, row_errors
