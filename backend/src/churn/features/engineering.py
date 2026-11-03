"""Feature engineering module creating domain-specific signals without data leakage."""

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger("churn.features")

ADDON_SERVICES = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def create_tenure_group(tenure_series: pd.Series) -> pd.Series:
    """Discretizes tenure into meaningful life-cycle stages.

    Bins:
    - '0-12': High initial onboarding churn risk
    - '12-24': Developing customer loyalty
    - '24-48': Established relationship
    - '48+': Long-term loyal accounts
    """
    bins = [-1, 12, 24, 48, 100]
    labels = ["0-12", "12-24", "24-48", "48+"]
    return pd.cut(tenure_series, bins=bins, labels=labels).astype(str)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Applies domain feature engineering to customer records.

    Features created:
    1. tenure_group: Categorical life-cycle cohort ('0-12', '12-24', '24-48', '48+').
    2. num_addon_services: Count of active security and streaming subscriptions (0 to 6).
       Customers with more add-ons have higher switching costs and churn less.
    3. avg_charge_per_tenure_month: Safe ratio of TotalCharges to tenure.
       For tenure 0, defaults safely to MonthlyCharges to prevent division by zero.
    4. high_risk_combo: Binary indicator (1/0) for customers with both 'Month-to-month'
       contracts and 'Fiber optic' internet — historically the highest churn cohort.

    Only attributes known at prediction time are used (no future leakage).

    Args:
        df: Cleaned DataFrame of customer records.

    Returns:
        pd.DataFrame: DataFrame augmented with engineered features.
    """
    df_feat = df.copy()

    # 1. tenure_group
    if "tenure" in df_feat.columns:
        df_feat["tenure_group"] = create_tenure_group(df_feat["tenure"])

    # 2. num_addon_services
    available_addons = [col for col in ADDON_SERVICES if col in df_feat.columns]
    if available_addons:
        df_feat["num_addon_services"] = (df_feat[available_addons] == "Yes").sum(axis=1)
    else:
        df_feat["num_addon_services"] = 0

    # 3. avg_charge_per_tenure_month (safe for tenure 0)
    if "TotalCharges" in df_feat.columns and "tenure" in df_feat.columns:
        # If tenure == 0, safe fallback to MonthlyCharges (if available) or TotalCharges
        fallback = df_feat["MonthlyCharges"] if "MonthlyCharges" in df_feat.columns else df_feat["TotalCharges"]
        safe_tenure = df_feat["tenure"].replace(0, np.nan)
        ratio = df_feat["TotalCharges"] / safe_tenure
        df_feat["avg_charge_per_tenure_month"] = ratio.fillna(fallback).round(2)
    elif "MonthlyCharges" in df_feat.columns:
        df_feat["avg_charge_per_tenure_month"] = df_feat["MonthlyCharges"].round(2)

    # 4. high_risk_combo
    if "Contract" in df_feat.columns and "InternetService" in df_feat.columns:
        is_m2m = df_feat["Contract"] == "Month-to-month"
        is_fiber = df_feat["InternetService"] == "Fiber optic"
        df_feat["high_risk_combo"] = (is_m2m & is_fiber).astype(int)
    else:
        df_feat["high_risk_combo"] = 0

    return df_feat
