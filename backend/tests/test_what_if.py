"""Unit tests for What-If simulation validation, feature re-derivation, and scenarios."""

import pandas as pd
import pytest

from churn.config import load_config
from churn.data.cleaner import clean_data
from churn.features.engineering import engineer_features
from churn.models.predictor import ChurnPredictor
from churn.services.what_if import (
    WhatIfValidationError,
    get_applicable_scenarios,
    run_what_if_simulation,
    validate_what_if_scenario,
)


@pytest.fixture
def base_customer():
    """Provides a Fiber optic Month-to-month customer."""
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 6,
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
        "TotalCharges": "479.10",
    }


def test_no_change_scenario_gives_zero_delta(base_customer) -> None:
    """No changes yields identical baseline/scenario probabilities and delta == 0."""
    cfg = load_config()
    predictor = ChurnPredictor(cfg.paths.model_path, cfg.paths.metadata_path)
    res = run_what_if_simulation(predictor, base_customer, {})
    assert res["delta"] == 0.0
    assert res["baseline"] == res["scenario"]
    assert res["applied_changes"] == {}


def test_inconsistent_addon_with_no_internet_raises_422_error(base_customer) -> None:
    """Setting InternetService='No' while an internet add-on is 'Yes' raises WhatIfValidationError."""
    with pytest.raises(WhatIfValidationError) as exc_info:
        validate_what_if_scenario(
            base_customer,
            {"InternetService": "No", "OnlineSecurity": "Yes"},
        )
    fields = [e["field"] for e in exc_info.value.errors]
    assert "OnlineSecurity" in fields


def test_engineered_features_are_recomputed_on_changes(base_customer) -> None:
    """Verifies engineered features update after applying changes and TotalCharges stays unchanged."""
    scenario_attrs, applied, warnings = validate_what_if_scenario(
        base_customer,
        {"Contract": "One year", "TechSupport": "Yes", "tenure": 30},
    )
    assert scenario_attrs["TotalCharges"] == base_customer["TotalCharges"]
    assert any("TotalCharges" in w for w in warnings)
    assert applied == {"Contract": "One year", "TechSupport": "Yes", "tenure": 30}

    df_pair = engineer_features(clean_data(pd.DataFrame([base_customer, scenario_attrs]), drop_duplicates=False))
    # Baseline: Month-to-month + Fiber optic -> high_risk_combo=1, num_addon_services=1 (StreamingTV), tenure_group=0-12
    assert df_pair.loc[0, "high_risk_combo"] == 1
    assert df_pair.loc[0, "num_addon_services"] == 1
    assert df_pair.loc[0, "tenure_group"] == "0-12"

    # Scenario: One year contract -> high_risk_combo=0, TechSupport=Yes -> num_addon_services=2, tenure=30 -> 24-48
    assert df_pair.loc[1, "high_risk_combo"] == 0
    assert df_pair.loc[1, "num_addon_services"] == 2
    assert df_pair.loc[1, "tenure_group"] == "24-48"


def test_applicable_scenarios_filtering(base_customer) -> None:
    """Scenarios that do not apply to the customer are hidden."""
    all_four = get_applicable_scenarios(base_customer)
    assert len(all_four) == 4

    no_internet = dict(base_customer)
    no_internet.update(
        {
            "InternetService": "No",
            "OnlineSecurity": "No internet service",
            "TechSupport": "No internet service",
            "Contract": "One year",
            "PaymentMethod": "Bank transfer (automatic)",
        }
    )
    filtered = get_applicable_scenarios(no_internet)
    assert filtered == []
