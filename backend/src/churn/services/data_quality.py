"""Data quality and Population Stability Index (PSI) drift report for batch uploads."""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from churn.data.cleaner import clean_data
from churn.data.validator import ALLOWED_CATEGORICAL_VALUES, REQUIRED_FEATURE_COLUMNS

NUMERIC_DRIFT_FEATURES = ("tenure", "MonthlyCharges", "TotalCharges")
CATEGORICAL_DRIFT_FEATURES = tuple(
    col for col in REQUIRED_FEATURE_COLUMNS if col not in NUMERIC_DRIFT_FEATURES
)

MIN_ROWS_FOR_PSI = 30
PSI_EPSILON = 1e-6


def _psi_status(psi_value: float) -> str:
    """Maps a PSI score to its stability status threshold."""
    if psi_value < 0.1:
        return "stable"
    if psi_value <= 0.25:
        return "moderate"
    return "significant"


def compute_numeric_psi(
    reference: pd.Series,
    current: pd.Series,
    n_bins: int = 10,
    eps: float = PSI_EPSILON,
) -> float:
    """Computes Population Stability Index for a numeric feature using reference decile bins."""
    ref_vals = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(dtype=float)
    cur_vals = pd.to_numeric(current, errors="coerce").dropna().to_numpy(dtype=float)

    if len(ref_vals) == 0 or len(cur_vals) == 0:
        return 0.0

    # Derive bin edges from reference deciles; deduplicate in case of tied values
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref_vals, quantiles))
    if len(edges) < 2:
        return 0.0

    # Open outer edges to capture shifted values outside reference min/max
    edges = edges.astype(float)
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref_vals, bins=edges)
    cur_counts, _ = np.histogram(cur_vals, bins=edges)

    ref_props = (ref_counts / len(ref_vals)) + eps
    cur_props = (cur_counts / len(cur_vals)) + eps
    ref_props = ref_props / ref_props.sum()
    cur_props = cur_props / cur_props.sum()

    psi = float(np.sum((cur_props - ref_props) * np.log(cur_props / ref_props)))
    return round(max(0.0, psi), 4)


def compute_categorical_psi(
    reference: pd.Series,
    current: pd.Series,
    eps: float = PSI_EPSILON,
) -> float:
    """Computes Population Stability Index for a categorical feature with epsilon smoothing."""
    ref_s = reference.dropna().astype(str).str.strip()
    cur_s = current.dropna().astype(str).str.strip()

    if len(ref_s) == 0 or len(cur_s) == 0:
        return 0.0

    ref_counts = ref_s.value_counts()
    cur_counts = cur_s.value_counts()
    categories = sorted(set(ref_counts.index).union(set(cur_counts.index)))

    ref_vec = np.array([ref_counts.get(cat, 0) for cat in categories], dtype=float)
    cur_vec = np.array([cur_counts.get(cat, 0) for cat in categories], dtype=float)

    ref_props = (ref_vec / len(ref_s)) + eps
    cur_props = (cur_vec / len(cur_s)) + eps
    ref_props = ref_props / ref_props.sum()
    cur_props = cur_props / cur_props.sum()

    psi = float(np.sum((cur_props - ref_props) * np.log(cur_props / ref_props)))
    return round(max(0.0, psi), 4)


def build_data_quality_report(
    df_raw_upload: pd.DataFrame,
    valid_df: pd.DataFrame,
    ref_raw_train: Optional[pd.DataFrame],
    ref_clean_train: Optional[pd.DataFrame],
) -> Dict[str, Any]:
    """Builds a comprehensive data quality and PSI drift report for an uploaded CSV.

    Inspects raw upload columns for missing columns, null counts, numeric out-of-range
    values, and unseen categories compared against the training split. When at least
    30 valid rows are present, computes PSI per feature against the training split.
    """
    n_rows = int(len(df_raw_upload))
    present_cols = set(df_raw_upload.columns)
    missing_columns = [col for col in REQUIRED_FEATURE_COLUMNS if col not in present_cols]

    # 1. Null counts across required feature columns present in upload
    null_counts: Dict[str, int] = {}
    for col in REQUIRED_FEATURE_COLUMNS:
        if col in present_cols:
            n_null = int(df_raw_upload[col].isna().sum())
            if n_null > 0:
                null_counts[col] = n_null

    # 2. Out-of-range / unparseable numeric counts
    out_of_range_counts: Dict[str, int] = {}
    if "tenure" in present_cols and n_rows > 0:
        t_num = pd.to_numeric(df_raw_upload["tenure"], errors="coerce")
        bad_t = int(
            (
                ~df_raw_upload["tenure"].isna()
                & (t_num.isna() | (t_num < 0) | (t_num > 72) | (t_num % 1 != 0))
            ).sum()
        )
        if bad_t > 0:
            out_of_range_counts["tenure"] = bad_t

    if "MonthlyCharges" in present_cols and n_rows > 0:
        mc_num = pd.to_numeric(df_raw_upload["MonthlyCharges"], errors="coerce")
        bad_mc = int(
            (
                ~df_raw_upload["MonthlyCharges"].isna()
                & (mc_num.isna() | (mc_num < 0.0) | (mc_num > 200.0))
            ).sum()
        )
        if bad_mc > 0:
            out_of_range_counts["MonthlyCharges"] = bad_mc

    if "TotalCharges" in present_cols and n_rows > 0:
        tc_str = df_raw_upload["TotalCharges"].fillna("").astype(str).str.strip()
        non_blank = tc_str != ""
        tc_num = pd.to_numeric(tc_str, errors="coerce")
        bad_tc = int((non_blank & (tc_num.isna() | (tc_num < 0.0))).sum())
        if bad_tc > 0:
            out_of_range_counts["TotalCharges"] = bad_tc

    # 3. Unseen categories compared against training reference categories
    unseen_categories: Dict[str, List[str]] = {}
    for col, allowed_vals in ALLOWED_CATEGORICAL_VALUES.items():
        if col not in present_cols or n_rows == 0:
            continue

        if ref_raw_train is not None and col in ref_raw_train.columns:
            ref_vals = {str(v).strip() for v in ref_raw_train[col].dropna().unique()}
        else:
            ref_vals = {str(v) for v in allowed_vals}

        if col == "SeniorCitizen":
            ref_vals = ref_vals | {"0", "1", "0.0", "1.0"}

        observed_vals = {
            str(v).strip() for v in df_raw_upload[col].dropna().unique() if str(v).strip() != ""
        }
        unseen = sorted(observed_vals - ref_vals)
        if unseen:
            unseen_categories[col] = unseen

    # 4. Feature-level PSI drift (skip customerID and Churn; require >= 30 valid rows)
    drift_items: List[Dict[str, Any]] = []
    if ref_clean_train is None:
        note = "Training reference split unavailable; PSI drift skipped."
    elif len(valid_df) < MIN_ROWS_FOR_PSI:
        note = (
            f"Too few valid rows ({len(valid_df)} < {MIN_ROWS_FOR_PSI}) "
            "for reliable drift estimates; PSI skipped."
        )
    else:
        clean_valid = clean_data(valid_df, drop_duplicates=False)
        for col in REQUIRED_FEATURE_COLUMNS:
            if col not in clean_valid.columns or col not in ref_clean_train.columns:
                continue
            if col in NUMERIC_DRIFT_FEATURES:
                psi_val = compute_numeric_psi(ref_clean_train[col], clean_valid[col])
                feat_type = "numeric"
            else:
                psi_val = compute_categorical_psi(ref_clean_train[col], clean_valid[col])
                feat_type = "categorical"
            drift_items.append(
                {
                    "feature": col,
                    "type": feat_type,
                    "psi": psi_val,
                    "status": _psi_status(psi_val),
                }
            )
        # Sort highest drift first for readability
        drift_items.sort(key=lambda item: -item["psi"])
        note = f"PSI computed on {len(valid_df):,} valid rows against training reference split."

    # 5. Overall data quality status
    has_significant_drift = any(d["status"] == "significant" for d in drift_items)
    has_moderate_drift = any(d["status"] == "moderate" for d in drift_items)
    has_schema_issues = bool(null_counts or out_of_range_counts or unseen_categories)

    if missing_columns or has_significant_drift:
        overall_status = "alert"
    elif has_schema_issues or has_moderate_drift:
        overall_status = "warning"
    else:
        overall_status = "ok"

    return {
        "rows": n_rows,
        "status": overall_status,
        "missing_columns": missing_columns,
        "null_counts": null_counts,
        "out_of_range_counts": out_of_range_counts,
        "unseen_categories": unseen_categories,
        "drift": drift_items,
        "note": note,
    }
