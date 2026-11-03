"""FastAPI endpoint integration tests using TestClient."""

import io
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
