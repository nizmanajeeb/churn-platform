"""Tests for inference predictor, risk categorization, and driver explainability."""

from pathlib import Path
import pytest

from churn.config import load_config
from churn.models.predictor import ChurnPredictor


@pytest.fixture
def predictor() -> ChurnPredictor:
    """Fixture initializing ChurnPredictor from saved artifacts."""
    config = load_config()
    return ChurnPredictor(config.paths.model_path, config.paths.metadata_path)


def test_risk_band_boundaries(predictor: ChurnPredictor) -> None:
    """Verifies risk band assignment follows threshold rule strictly:
    - High:   prob >= threshold
    - Medium: prob >= threshold * 0.5 and < threshold
    - Low:    prob < threshold * 0.5
    """
    threshold = predictor.threshold

    assert predictor.assign_risk_band(threshold + 0.05) == "High"
    assert predictor.assign_risk_band(threshold) == "High"
    assert predictor.assign_risk_band(threshold * 0.75) == "Medium"
    assert predictor.assign_risk_band(threshold * 0.5) == "Medium"
    assert predictor.assign_risk_band(threshold * 0.49) == "Low"
    assert predictor.assign_risk_band(0.0) == "Low"


def test_single_customer_prediction_schema(predictor: ChurnPredictor) -> None:
    """Verifies structure and keys of single customer prediction."""
    sample_input = {
        "customerID": "TEST-999",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 79.85,
        "TotalCharges": "159.70",
    }

    result = predictor.predict_single(sample_input)

    assert "churn_probability" in result
    assert 0.0 <= result["churn_probability"] <= 1.0
    assert result["risk_band"] in ["High", "Medium", "Low"]
    assert "top_drivers" in result
    assert isinstance(result["top_drivers"], list)
    assert len(result["top_drivers"]) <= 3
    assert "recommended_action" in result
    assert len(result["recommended_action"]) > 0


def test_predictor_handles_unseen_categories(predictor: ChurnPredictor) -> None:
    """Verifies predictor gracefully scores a customer with novel categorical levels."""
    sample_with_novel_values = {
        "customerID": "TEST-NOVEL",
        "gender": "UnknownGender",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 15,
        "PhoneService": "Yes",
        "MultipleLines": "Triple Lines",
        "InternetService": "Satellite Ultra",
        "OnlineSecurity": "Quantum Guard",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Ten-Year Lockin",
        "PaperlessBilling": "Maybe",
        "PaymentMethod": "Bitcoin Lightning",
        "MonthlyCharges": 45.0,
        "TotalCharges": "675.0",
    }

    # Should not raise exception
    result = predictor.predict_single(sample_with_novel_values)
    assert "churn_probability" in result
    assert 0.0 <= result["churn_probability"] <= 1.0
