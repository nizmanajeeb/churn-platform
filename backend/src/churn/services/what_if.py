"""What-If counterfactual simulation service with consistency validation."""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from churn.data.cleaner import INTERNET_ADDON_COLUMNS
from churn.data.validator import ALLOWED_CATEGORICAL_VALUES, REQUIRED_FEATURE_COLUMNS
from churn.models.predictor import ChurnPredictor

# Modifiable customer attributes (excludes customerID and Churn target)
CHANGEABLE_FIELDS = set(REQUIRED_FEATURE_COLUMNS)

PREDEFINED_SCENARIOS: List[Dict[str, Any]] = [
    {
        "id": "one_year_contract",
        "label": "Move to a one-year contract",
        "changes": {"Contract": "One year"},
    },
    {
        "id": "add_tech_support",
        "label": "Add tech support",
        "changes": {"TechSupport": "Yes"},
    },
    {
        "id": "add_online_security",
        "label": "Add online security",
        "changes": {"OnlineSecurity": "Yes"},
    },
    {
        "id": "auto_bank_transfer",
        "label": "Switch to automatic bank transfer",
        "changes": {"PaymentMethod": "Bank transfer (automatic)"},
    },
]


class WhatIfValidationError(Exception):
    """Raised when What-If inputs contain invalid fields, values, or inconsistent combinations."""

    def __init__(self, errors: List[Dict[str, str]]) -> None:
        self.errors = errors
        summary = "; ".join(e["message"] for e in errors)
        super().__init__(summary)


def get_applicable_scenarios(attributes: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Returns predefined one-click scenarios filtered to those applicable to the customer.

    If `attributes` is None, returns all predefined scenarios.
    """
    if not attributes:
        return [dict(s) for s in PREDEFINED_SCENARIOS]

    contract = str(attributes.get("Contract", ""))
    internet = str(attributes.get("InternetService", ""))
    tech_support = str(attributes.get("TechSupport", ""))
    online_security = str(attributes.get("OnlineSecurity", ""))
    payment_method = str(attributes.get("PaymentMethod", ""))

    applicable: List[Dict[str, Any]] = []
    for scenario in PREDEFINED_SCENARIOS:
        sid = scenario["id"]
        if sid == "one_year_contract":
            if contract == "Month-to-month":
                applicable.append(dict(scenario))
        elif sid == "add_tech_support":
            if internet != "No" and tech_support != "Yes":
                applicable.append(dict(scenario))
        elif sid == "add_online_security":
            if internet != "No" and online_security != "Yes":
                applicable.append(dict(scenario))
        elif sid == "auto_bank_transfer":
            if payment_method != "Bank transfer (automatic)":
                applicable.append(dict(scenario))

    return applicable


def validate_what_if_scenario(
    base_attributes: Dict[str, Any],
    changes: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any], List[str]]:
    """Applies changes to baseline attributes and validates field domains and consistency.

    Args:
        base_attributes: Baseline raw customer attribute dictionary.
        changes: Mapping of field -> proposed new value.

    Returns:
        Tuple[scenario_attributes, applied_changes, warnings]

    Raises:
        WhatIfValidationError: If any field name, value, or cross-field combination is invalid.
    """
    errors: List[Dict[str, str]] = []
    scenario = dict(base_attributes)
    applied_changes: Dict[str, Any] = {}

    # 1. Validate individual changed fields and domains
    for field, value in changes.items():
        if field not in CHANGEABLE_FIELDS:
            errors.append(
                {
                    "field": field,
                    "message": f"Field '{field}' is unknown or cannot be modified in What-If simulation.",
                }
            )
            continue

        if field in ALLOWED_CATEGORICAL_VALUES:
            allowed = ALLOWED_CATEGORICAL_VALUES[field]
            allowed_str = {str(v) for v in allowed}
            if field == "SeniorCitizen":
                if value is None or str(value).strip() not in {"0", "1"}:
                    errors.append(
                        {
                            "field": field,
                            "message": f"{field} must be 0 or 1, got '{value}'.",
                        }
                    )
                    continue
            elif value is None or str(value) not in allowed_str:
                errors.append(
                    {
                        "field": field,
                        "message": f"{field} must be one of {sorted(list(allowed_str))}, got '{value}'.",
                    }
                )
                continue

        elif field == "tenure":
            try:
                t_val = float(value)
                if not np.isfinite(t_val) or t_val < 0 or t_val > 72 or t_val % 1 != 0:
                    raise ValueError()
                value = int(t_val)
            except (TypeError, ValueError):
                errors.append(
                    {
                        "field": field,
                        "message": f"tenure must be an integer between 0 and 72, got '{value}'.",
                    }
                )
                continue

        elif field == "MonthlyCharges":
            try:
                mc_val = float(value)
                if not np.isfinite(mc_val) or mc_val < 0.0 or mc_val > 200.0:
                    raise ValueError()
                value = mc_val
            except (TypeError, ValueError):
                errors.append(
                    {
                        "field": field,
                        "message": f"MonthlyCharges must be a number between 0 and 200, got '{value}'.",
                    }
                )
                continue

        elif field == "TotalCharges":
            s_val = "" if value is None else str(value).strip()
            if s_val != "":
                try:
                    tc_val = float(s_val)
                    if not np.isfinite(tc_val) or tc_val < 0.0:
                        raise ValueError()
                except (TypeError, ValueError):
                    errors.append(
                        {
                            "field": field,
                            "message": f"TotalCharges must be blank or a non-negative number, got '{value}'.",
                        }
                    )
                    continue

        scenario[field] = value
        if str(base_attributes.get(field)) != str(value):
            applied_changes[field] = value

    # 2. Cross-field service consistency checks on the resulting scenario
    if str(scenario.get("InternetService", "")) == "No":
        for addon in INTERNET_ADDON_COLUMNS:
            if str(scenario.get(addon, "No")) == "Yes":
                errors.append(
                    {
                        "field": addon,
                        "message": f"{addon} cannot be 'Yes' when InternetService is 'No'.",
                    }
                )

    if str(scenario.get("PhoneService", "")) == "No" and str(scenario.get("MultipleLines", "No")) == "Yes":
        errors.append(
            {
                "field": "MultipleLines",
                "message": "MultipleLines cannot be 'Yes' when PhoneService is 'No'.",
            }
        )

    if errors:
        raise WhatIfValidationError(errors)

    warnings: List[str] = []
    if "TotalCharges" not in changes:
        warnings.append(
            "TotalCharges stays unchanged at its historical baseline value; only selected attributes and derived features are updated."
        )

    return scenario, applied_changes, warnings


def run_what_if_simulation(
    predictor: ChurnPredictor,
    base_attributes: Dict[str, Any],
    changes: Dict[str, Any],
) -> Dict[str, Any]:
    """Runs baseline and scenario scoring in one pass through the prediction pipeline.

    Reuses ChurnPredictor._score_dataframe so clean_data and engineer_features
    (re-deriving tenure_group, num_addon_services, avg_charge_per_tenure_month,
    and high_risk_combo) execute identically to standard inference.
    """
    scenario_attrs, applied_changes, warnings = validate_what_if_scenario(
        base_attributes, changes
    )

    df_pair = pd.DataFrame([base_attributes, scenario_attrs])
    probs = predictor._score_dataframe(df_pair)

    base_prob = round(float(probs[0]), 4)
    scen_prob = round(float(probs[1]), 4)
    delta = round(scen_prob - base_prob, 4)

    return {
        "baseline": {
            "probability": base_prob,
            "risk_band": predictor.assign_risk_band(base_prob),
        },
        "scenario": {
            "probability": scen_prob,
            "risk_band": predictor.assign_risk_band(scen_prob),
        },
        "delta": delta,
        "applied_changes": applied_changes,
        "warnings": warnings,
    }
