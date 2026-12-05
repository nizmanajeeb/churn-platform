"""FastAPI endpoint integration tests using TestClient."""

import hashlib
import io
from pathlib import Path
import time
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Fixture providing initialized TestClient."""
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    """Verifies /api/health returns status ok."""
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "version" in data


def test_overview_endpoint(client: TestClient) -> None:
    """Verifies /api/overview returns all business metrics, breakdowns, and data_source."""
    response = client.get("/api/overview")
    assert response.status_code == 200
    data = response.json()

    assert "total_customers" in data
    assert data["total_customers"] > 0
    assert "churn_rate" in data
    assert 0.0 <= data["churn_rate"] <= 1.0
    assert "high_risk_count" in data
    assert "revenue_at_risk" in data
    assert data["revenue_at_risk"] > 0
    assert "churn_by_contract" in data
    assert len(data["churn_by_contract"]) >= 3
    assert "churn_by_tenure" in data
    assert len(data["churn_by_tenure"]) == 4
    assert "risk_distribution" in data
    assert len(data["risk_distribution"]) == 10
    assert "monthly_charge_distribution" in data
    assert "data_source" in data
    assert data["data_source"] in ["real", "synthetic"]


def test_customers_filtering_and_pagination(client: TestClient) -> None:
    """Verifies /api/customers filtering by risk band, contract, search query, and pagination."""
    # 1. Base list
    resp = client.get("/api/customers?page=1&page_size=10")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["items"]) == 10
    assert data["total"] > 10
    assert data["page"] == 1

    # 2. Filter by risk = High
    resp_high = client.get("/api/customers?risk=High&page=1&page_size=10")
    assert resp_high.status_code == 200
    high_items = resp_high.json()["items"]
    for item in high_items:
        assert item["risk_band"] == "High"

    # 3. Filter by contract = Month-to-month
    resp_contract = client.get("/api/customers?contract=Month-to-month&page_size=5")
    assert resp_contract.status_code == 200
    for item in resp_contract.json()["items"]:
        assert item["contract"] == "Month-to-month"

    # 4. Search query
    first_id = data["items"][0]["customer_id"]
    resp_search = client.get(f"/api/customers?q={first_id}")
    assert resp_search.status_code == 200
    assert len(resp_search.json()["items"]) >= 1
    assert resp_search.json()["items"][0]["customer_id"] == first_id


def test_customer_detail_and_watchlist(client: TestClient) -> None:
    """Verifies single customer detail and watchlist toggle."""
    # Get a customer ID from list
    resp_list = client.get("/api/customers?page_size=1")
    cid = resp_list.json()["items"][0]["customer_id"]

    # 1. Detail report
    resp_detail = client.get(f"/api/customers/{cid}")
    assert resp_detail.status_code == 200
    detail = resp_detail.json()
    assert "probability" in detail
    assert "band" in detail
    assert "contributions" in detail
    assert "recommended_action" in detail
    assert "attributes" in detail

    # 2. Add to watchlist
    resp_add = client.post(f"/api/watchlist/{cid}")
    assert resp_add.status_code == 200
    assert resp_add.json()["watchlisted"] is True

    # Check watchlist filter includes this customer
    resp_watch = client.get("/api/customers?risk=Watchlist")
    assert any(c["customer_id"] == cid for c in resp_watch.json()["items"])

    # 3. Remove from watchlist
    resp_del = client.delete(f"/api/watchlist/{cid}")
    assert resp_del.status_code == 200
    assert resp_del.json()["watchlisted"] is False


def test_predict_valid_customer(client: TestClient) -> None:
    """Verifies /api/predict succeeds with valid payload."""
    payload = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "No",
        "MultipleLines": "No phone service",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 29.85,
        "TotalCharges": "29.85",
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "churn_probability" in data
    assert 0.0 <= data["churn_probability"] <= 1.0
    assert data["risk_band"] in ["High", "Medium", "Low"]
    assert "top_drivers" in data
    assert len(data["top_drivers"]) <= 3
    assert "recommended_action" in data


def test_predict_invalid_customer_returns_422(client: TestClient) -> None:
    """Verifies /api/predict returns HTTP 422 with per-field error messages for invalid input."""
    bad_payload = {
        "gender": "InvalidGender",  # Invalid categorical
        "SeniorCitizen": 0,
        "Partner": "Maybe",         # Invalid binary
        "Dependents": "No",
        "tenure": -5,               # Out of range (< 0)
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Invalid Contract",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Cryptocurrency",  # Invalid payment
        "MonthlyCharges": -100.0,           # Negative charge
        "TotalCharges": "0.0",
    }
    response = client.post("/api/predict", json=bad_payload)
    assert response.status_code == 422
    data = response.json()
    assert "errors" in data
    assert len(data["errors"]) >= 3
    fields = [err["field"] for err in data["errors"]]
    assert any("gender" in f for f in fields)
    assert any("tenure" in f for f in fields)


def test_predict_batch_csv_with_one_bad_row(client: TestClient) -> None:
    """Verifies /api/predict/batch processes CSV: scoring good rows while isolating bad rows."""
    csv_data = (
        "customerID,gender,SeniorCitizen,Partner,Dependents,tenure,PhoneService,MultipleLines,"
        "InternetService,OnlineSecurity,OnlineBackup,DeviceProtection,TechSupport,StreamingTV,"
        "StreamingMovies,Contract,PaperlessBilling,PaymentMethod,MonthlyCharges,TotalCharges\n"
        "GOOD-001,Female,0,Yes,No,12,Yes,No,DSL,Yes,No,No,No,No,No,One year,Yes,Mailed check,55.0,660.0\n"
        "BAD-002,UnknownGender,0,No,No,-10,Yes,No,DSL,No,No,No,No,No,No,InvalidContract,No,Mailed check,-50.0,0.0\n"
    )

    files = {"file": ("test_batch.csv", io.BytesIO(csv_data.encode("utf-8")), "text/csv")}
    response = client.post("/api/predict/batch", files=files)

    assert response.status_code == 200
    data = response.json()
    assert len(data["results"]) == 1
    assert data["results"][0]["customer_id"] == "GOOD-001"
    assert "churn_probability" in data["results"][0]

    assert len(data["errors"]) == 1
    assert data["errors"][0]["row"] == 2
    assert "top_drivers" not in data["results"][0]


def test_predict_single_under_two_seconds(client: TestClient) -> None:
    """Verifies /api/predict completes well under 2 seconds."""
    payload = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "No",
        "MultipleLines": "No phone service",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 29.85,
        "TotalCharges": "29.85",
    }
    start = time.perf_counter()
    response = client.post("/api/predict", json=payload)
    elapsed = time.perf_counter() - start
    assert response.status_code == 200
    assert elapsed < 2.0


def test_predict_batch_5000_rows_under_ten_seconds(client: TestClient) -> None:
    """Verifies a 5,000-row batch scores cleanly in under 10 seconds and ignores Churn."""
    raw_lines = Path("data/raw/telco_churn.csv").read_text(encoding="utf-8").splitlines()
    header = raw_lines[0]
    data_lines = raw_lines[1:5001]
    assert len(data_lines) == 5000
    csv_5000 = "\n".join([header] + data_lines)

    files = {"file": ("batch_5000.csv", io.BytesIO(csv_5000.encode("utf-8")), "text/csv")}
    start = time.perf_counter()
    response = client.post("/api/predict/batch", files=files)
    elapsed = time.perf_counter() - start

    assert response.status_code == 200
    assert elapsed < 10.0
    data = response.json()
    assert len(data["results"]) == 5000
    assert data["errors"] == []
    first = data["results"][0]
    assert set(first.keys()) == {"customer_id", "churn_probability", "risk_band"}


def test_predict_batch_rejects_over_5000_rows(client: TestClient) -> None:
    """Verifies batch uploads exceeding 5,000 rows return a clear error."""
    raw_lines = Path("data/raw/telco_churn.csv").read_text(encoding="utf-8").splitlines()
    header = raw_lines[0]
    csv_5001 = "\n".join([header] + raw_lines[1:5002])

    files = {"file": ("batch_5001.csv", io.BytesIO(csv_5001.encode("utf-8")), "text/csv")}
    response = client.post("/api/predict/batch", files=files)
    assert response.status_code == 400
    assert "5,000" in response.json()["detail"]


def test_prediction_endpoints_do_not_modify_models_or_reports(client: TestClient) -> None:
    """Verifies prediction endpoints are read-only for models/ and reports/."""
    watched_files = [
        Path("models/model.joblib"),
        Path("models/metadata.json"),
        Path("reports/metrics.json"),
    ]
    before_hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in watched_files}

    payload = {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "One year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Mailed check",
        "MonthlyCharges": 55.0,
        "TotalCharges": "660.0",
    }
    assert client.post("/api/predict", json=payload).status_code == 200
    assert client.get("/api/health").status_code == 200

    after_hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in watched_files}
    assert before_hashes == after_hashes


def test_lift_insights_endpoint_and_sanity_check(client: TestClient) -> None:
    """Verifies /api/insights/lift math and exact test-split match with reports/metrics.json."""
    import json
    from sklearn.metrics import average_precision_score, roc_auc_score
    from churn.config import load_config
    from churn.data.cleaner import clean_data
    from churn.data.loader import load_data
    from churn.features.engineering import engineer_features
    from churn.models.predictor import ChurnPredictor
    from churn.models.trainer import split_train_test

    # 1. Sanity check: reproduce test split and verify ROC-AUC / PR-AUC match reports/metrics.json
    cfg = load_config()
    df_raw, data_source = load_data(cfg.paths.raw_data_path, fallback_to_synthetic=False, seed=cfg.split.seed)
    assert data_source == "real"
    df_feat = engineer_features(clean_data(df_raw))
    _, X_test, _, y_test = split_train_test(
        df_feat, test_size=cfg.split.test_size, seed=cfg.split.seed
    )
    predictor = ChurnPredictor(cfg.paths.model_path, cfg.paths.metadata_path)
    y_prob = predictor.pipeline.predict_proba(X_test)[:, 1]

    metrics = json.loads(Path("reports/metrics.json").read_text(encoding="utf-8"))
    active_metrics = metrics["test_results"][metrics["active_model"]]
    assert abs(roc_auc_score(y_test, y_prob) - active_metrics["roc_auc"]) <= 1e-4
    assert abs(average_precision_score(y_test, y_prob) - active_metrics["pr_auc"]) <= 1e-4

    # 2. Endpoint check
    resp = client.get("/api/insights/lift")
    assert resp.status_code == 200
    data = resp.json()
    assert data["n_test"] == len(y_test)
    assert len(data["deciles"]) == 10

    deciles = data["deciles"]
    assert sum(d["customers"] for d in deciles) == data["n_test"]
    assert sum(d["churners"] for d in deciles) == int(y_test.sum())
    assert deciles[-1]["decile"] == 10
    assert deciles[-1]["cumulative_customers_pct"] == pytest.approx(100.0, abs=0.05)
    assert deciles[-1]["cumulative_churners_pct"] == pytest.approx(100.0, abs=0.05)
    assert deciles[0]["lift"] > 1.0
    assert data["summary"]["top20_lift"] > 1.0


def test_planner_endpoint_and_export(client: TestClient) -> None:
    """Verifies /api/planner ranking, budget cap, backtest, and /api/planner/export CSV."""
    payload = {
        "budget": 15000.0,
        "offer_cost": 50.0,
        "offer_success_rate": 0.35,
        "retained_months": 12,
    }
    resp = client.post("/api/planner", json=payload)
    assert resp.status_code == 200
    data = resp.json()

    # budget / offer_cost = 300 contacts allowed, JSON caps preview at 200
    assert 0 < data["contacted"] <= 300
    assert data["spend"] <= payload["budget"]
    assert len(data["customers"]) == min(200, data["contacted"])
    nets = [c["expected_net"] for c in data["customers"]]
    assert nets == sorted(nets, reverse=True)
    assert all(n > 0 for n in nets)
    assert "expected_net_gain_random_same_count" in data["vs_random"]
    assert data["backtest"]["contacted"] > 0

    # Export returns ALL selected customers (all 300 data rows + 1 header row)
    exp_resp = client.post("/api/planner/export", json=payload)
    assert exp_resp.status_code == 200
    assert "text/csv" in exp_resp.headers["content-type"]
    lines = [ln for ln in exp_resp.text.strip().splitlines() if ln]
    assert len(lines) == data["contacted"] + 1


def test_planner_validation_errors_return_422(client: TestClient) -> None:
    """Verifies invalid planner assumptions return HTTP 422 with per-field errors."""
    bad_payload = {
        "budget": -100.0,
        "offer_cost": 0.0,
        "offer_success_rate": 1.5,
        "retained_months": 72,
    }
    resp = client.post("/api/planner", json=bad_payload)
    assert resp.status_code == 422
    fields = [e["field"] for e in resp.json()["errors"]]
    assert any("budget" in f for f in fields)
    assert any("offer_cost" in f for f in fields)
    assert any("offer_success_rate" in f for f in fields)
    assert any("retained_months" in f for f in fields)


def test_what_if_endpoint_and_scenarios(client: TestClient) -> None:
    """Verifies /api/what-if and /api/what-if/scenarios valid, no-change, and 422 cases."""
    cid = client.get("/api/customers?contract=Month-to-month&internet=Fiber%20optic&page_size=1").json()["items"][0]["customer_id"]

    # 1. No-change scenario gives delta == 0
    no_change = client.post("/api/what-if", json={"customer_id": cid, "changes": {}})
    assert no_change.status_code == 200
    nc_data = no_change.json()
    assert nc_data["delta"] == 0.0
    assert nc_data["baseline"] == nc_data["scenario"]

    # 2. Predefined scenarios return numerically valid output
    scen_resp = client.get(f"/api/what-if/scenarios?customer_id={cid}")
    assert scen_resp.status_code == 200
    scenarios = scen_resp.json()["scenarios"]
    assert len(scenarios) >= 1
    for scen in scenarios:
        res = client.post("/api/what-if", json={"customer_id": cid, "changes": scen["changes"]})
        assert res.status_code == 200
        body = res.json()
        assert 0.0 <= body["baseline"]["probability"] <= 1.0
        assert 0.0 <= body["scenario"]["probability"] <= 1.0
        assert body["delta"] == pytest.approx(
            round(body["scenario"]["probability"] - body["baseline"]["probability"], 4), abs=1e-4
        )

    # 3. Inconsistent add-on with InternetService='No' returns 422 with field name
    bad_combo = client.post(
        "/api/what-if",
        json={"customer_id": cid, "changes": {"InternetService": "No", "TechSupport": "Yes"}},
    )
    assert bad_combo.status_code == 422
    assert any("TechSupport" in e["field"] for e in bad_combo.json()["errors"])

    # 4. Unknown value returns 422 with field name
    bad_val = client.post(
        "/api/what-if",
        json={"customer_id": cid, "changes": {"Contract": "Five-Year Special"}},
    )
    assert bad_val.status_code == 422
    assert any("Contract" in e["field"] for e in bad_val.json()["errors"])


def test_models_and_curves_endpoints(client: TestClient) -> None:
    """Verifies /api/models and /api/models/{name}/curves endpoints."""
    # 1. Models overview
    resp_models = client.get("/api/models")
    assert resp_models.status_code == 200
    models_data = resp_models.json()
    assert "active_model" in models_data
    assert "threshold" in models_data
    assert len(models_data["models"]) >= 4

    active_name = models_data["active_model"]

    # 2. Curves for active model
    resp_curves = client.get(f"/api/models/{active_name}/curves")
    assert resp_curves.status_code == 200
    curves = resp_curves.json()
    assert "roc" in curves
    assert len(curves["roc"]) > 0
    assert "pr" in curves
    assert len(curves["pr"]) > 0
    assert "confusion_matrix" in curves


def test_threshold_simulation_endpoint(client: TestClient) -> None:
    """Verifies /api/threshold returns recalculated expected cost, precision, recall, and F1."""
    payload = {"threshold": 0.40}
    response = client.post("/api/threshold", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "precision" in data
    assert "recall" in data
    assert "f1" in data
    assert "flagged_count" in data
    assert "expected_cost" in data
    assert data["expected_cost"] > 0


def test_feature_importance_endpoint(client: TestClient) -> None:
    """Verifies /api/feature-importance returns ranked permutation importances."""
    response = client.get("/api/feature-importance")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) > 0
    assert "feature" in data[0]
    assert "importance" in data[0]
