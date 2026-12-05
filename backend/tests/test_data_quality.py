"""Tests for Stage 4 Data Quality and PSI Drift diagnostics on batch uploads."""

import io
from pathlib import Path
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Fixture providing initialized TestClient."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def reference_sample_df() -> pd.DataFrame:
    """Samples 200 rows from the training split of telco_churn.csv."""
    from churn.config import load_config
    from churn.data.cleaner import clean_data
    from churn.data.loader import load_data
    from churn.features.engineering import engineer_features
    from churn.models.trainer import split_train_test

    cfg = load_config()
    df_raw, _ = load_data(cfg.paths.raw_data_path, fallback_to_synthetic=False, seed=cfg.split.seed)
    df_feat = engineer_features(clean_data(df_raw))
    X_train, _, _, _ = split_train_test(df_feat, test_size=cfg.split.test_size, seed=cfg.split.seed)
    return df_raw.loc[X_train.index].sample(n=200, random_state=42).copy()


def _post_df_as_csv(client: TestClient, df: pd.DataFrame, filename: str = "upload.csv"):
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    return client.post(
        "/api/predict/batch",
        files={"file": (filename, io.BytesIO(csv_bytes), "text/csv")},
    )


def test_reference_sample_gives_status_ok(client: TestClient, reference_sample_df: pd.DataFrame) -> None:
    """A 200-row sample drawn from the training reference split returns status='ok'."""
    resp = _post_df_as_csv(client, reference_sample_df, "ref_sample.csv")
    assert resp.status_code == 200
    dq = resp.json()["data_quality"]
    assert dq["rows"] == 200
    assert dq["status"] == "ok"
    assert dq["missing_columns"] == []
    assert dq["null_counts"] == {}
    assert dq["out_of_range_counts"] == {}
    assert dq["unseen_categories"] == {}
    assert len(dq["drift"]) == 19
    assert all(d["status"] == "stable" for d in dq["drift"])


def test_shifted_monthly_charges_flags_drift(client: TestClient, reference_sample_df: pd.DataFrame) -> None:
    """Shifting MonthlyCharges dramatically flags significant PSI drift."""
    shifted = reference_sample_df.copy()
    shifted["MonthlyCharges"] = 185.0
    resp = _post_df_as_csv(client, shifted, "shifted.csv")
    assert resp.status_code == 200
    dq = resp.json()["data_quality"]
    assert dq["status"] == "alert"
    mc_drift = next(d for d in dq["drift"] if d["feature"] == "MonthlyCharges")
    assert mc_drift["psi"] > 0.25
    assert mc_drift["status"] == "significant"


def test_unseen_payment_method_is_listed(client: TestClient, reference_sample_df: pd.DataFrame) -> None:
    """An unseen PaymentMethod value is captured in data_quality.unseen_categories."""
    modified = reference_sample_df.copy()
    modified.iloc[0, modified.columns.get_loc("PaymentMethod")] = "CryptoPay"
    resp = _post_df_as_csv(client, modified, "unseen_pm.csv")
    assert resp.status_code == 200
    data = resp.json()
    dq = data["data_quality"]
    assert "PaymentMethod" in dq["unseen_categories"]
    assert "CryptoPay" in dq["unseen_categories"]["PaymentMethod"]
    assert dq["status"] in ("warning", "alert")
    assert len(data["errors"]) == 1
    assert len(data["results"]) == 199


def test_fewer_than_30_rows_skips_psi(client: TestClient, reference_sample_df: pd.DataFrame) -> None:
    """Uploads with fewer than 30 valid rows skip PSI and state why in note."""
    small = reference_sample_df.head(15).copy()
    resp = _post_df_as_csv(client, small, "small.csv")
    assert resp.status_code == 200
    dq = resp.json()["data_quality"]
    assert dq["rows"] == 15
    assert dq["drift"] == []
    assert "30" in dq["note"]


def test_missing_column_is_reported_clearly(client: TestClient, reference_sample_df: pd.DataFrame) -> None:
    """Uploads missing a required column report it in missing_columns without crashing."""
    missing = reference_sample_df.head(5).drop(columns=["Contract"]).copy()
    resp = _post_df_as_csv(client, missing, "missing_col.csv")
    assert resp.status_code == 200
    data = resp.json()
    dq = data["data_quality"]
    assert "Contract" in dq["missing_columns"]
    assert dq["status"] == "alert"
    assert len(data["errors"]) == 5
