"""Data cleaner handling blank values, category normalization, and target mapping."""

import logging
from typing import Tuple
import pandas as pd

logger = logging.getLogger("churn.cleaner")

# Service columns where 'No internet service' is normalized to 'No'
INTERNET_ADDON_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def clean_data(df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    """Cleans and standardizes the customer churn dataset.

    Key cleaning decisions:
    1. TotalCharges: 11 customers in the dataset have tenure = 0 and blank TotalCharges (' ').
       These represent brand-new customers who enrolled recently and have not completed
       their first monthly billing cycle. Therefore, their accumulated billed charges to date
       are legitimately 0.0, avoiding arbitrary deletion or mean-imputation leakage.
    2. Duplicates: Removes any duplicate records when `drop_duplicates=True`.
    3. Normalization: Replaces 'No internet service' and 'No phone service' with 'No'.
       This eliminates redundant levels since InternetService and PhoneService already
       capture service availability.
    4. SeniorCitizen: Converted from binary integer (0/1) to categorical string ('No'/'Yes')
       to prevent standard scaling and ensure one-hot categorical encoding.
    5. Churn: Mapped to binary integer 1 ('Yes') and 0 ('No') if present.

    Args:
        df: Raw input DataFrame.
        drop_duplicates: Whether to drop duplicate rows. Set to False during batch
            inference so valid input rows stay aligned 1-to-1 with output scores.

    Returns:
        pd.DataFrame: Cleaned DataFrame.
    """
    df_clean = df.copy()

    # 1. Drop duplicates when requested (disabled for batch scoring to keep row alignment)
    if drop_duplicates:
        initial_len = len(df_clean)
        if "customerID" in df_clean.columns:
            df_clean = df_clean.drop_duplicates(subset=["customerID"])
        else:
            df_clean = df_clean.drop_duplicates()
        dropped_dupes = initial_len - len(df_clean)
        if dropped_dupes > 0:
            logger.debug(f"Dropped {dropped_dupes} duplicate rows.")

    # 2. TotalCharges: convert to numeric and impute blank tenure-0 entries with 0.0
    if "TotalCharges" in df_clean.columns:
        # Convert whitespace to NaN then to float
        df_clean["TotalCharges"] = pd.to_numeric(df_clean["TotalCharges"].astype(str).str.strip(), errors="coerce")
        imputed_count = df_clean["TotalCharges"].isna().sum()
        if imputed_count > 0:
            logger.debug(
                f"Imputing {imputed_count} missing/blank TotalCharges with 0.0 "
                "(all belong to newly enrolled tenure-0 customers without a completed billing cycle)."
            )
            df_clean["TotalCharges"] = df_clean["TotalCharges"].fillna(0.0)

    # 3. Normalize redundant categorical levels
    if "MultipleLines" in df_clean.columns:
        df_clean["MultipleLines"] = df_clean["MultipleLines"].replace({"No phone service": "No"})

    for col in INTERNET_ADDON_COLUMNS:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].replace({"No internet service": "No"})

    # 4. SeniorCitizen to categorical ('Yes' / 'No')
    if "SeniorCitizen" in df_clean.columns:
        df_clean["SeniorCitizen"] = df_clean["SeniorCitizen"].map({1: "Yes", 0: "No", "1": "Yes", "0": "No"}).fillna("No")

    # 5. Target column mapping if present
    if "Churn" in df_clean.columns:
        if df_clean["Churn"].dtype == object:
            df_clean["Churn"] = df_clean["Churn"].map({"Yes": 1, "No": 0})

    # Ensure numeric types
    if "tenure" in df_clean.columns:
        df_clean["tenure"] = pd.to_numeric(df_clean["tenure"], errors="coerce").astype(int)
    if "MonthlyCharges" in df_clean.columns:
        df_clean["MonthlyCharges"] = pd.to_numeric(df_clean["MonthlyCharges"], errors="coerce").astype(float)

    return df_clean


def separate_features_target(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series | None, pd.Series | None]:
    """Separates features X, target y (if present), and customer IDs (if present).

    Args:
        df: Cleaned DataFrame.

    Returns:
        Tuple[X, y, customer_ids]:
            - X: DataFrame of features excluding customerID and Churn.
            - y: Series of target Churn (or None if absent).
            - customer_ids: Series of customerID (or None if absent).
    """
    customer_ids = df["customerID"] if "customerID" in df.columns else None
    y = df["Churn"] if "Churn" in df.columns else None

    cols_to_drop = [c for c in ["customerID", "Churn"] if c in df.columns]
    X = df.drop(columns=cols_to_drop)

    return X, y, customer_ids
