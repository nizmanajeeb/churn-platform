"""Unit tests for pure Retention ROI Planner business logic."""

import pytest

from churn.services.planner import build_retention_plan, compute_expected_net


@pytest.fixture
def sample_customers():
    """Provides sample scored customers with varying probabilities and charges."""
    return [
        {"customer_id": "C-LOW", "churn_probability": 0.10, "monthly_charges": 30.0},
        {"customer_id": "C-HIGH", "churn_probability": 0.80, "monthly_charges": 100.0},
        {"customer_id": "C-MID", "churn_probability": 0.50, "monthly_charges": 80.0},
        {"customer_id": "C-ZERO-NET", "churn_probability": 0.05, "monthly_charges": 20.0},
    ]


def test_budget_below_one_offer_returns_zero_contacts(sample_customers) -> None:
    """Budget smaller than offer_cost yields 0 contacted customers and 0 spend."""
    plan = build_retention_plan(
        customers=sample_customers,
        budget=40.0,
        offer_cost=50.0,
        offer_success_rate=0.5,
        retained_months=12,
    )
    assert plan["contacted"] == 0
    assert plan["spend"] == 0.0
    assert plan["expected_net_gain"] == 0.0
    assert plan["roi"] == 0.0
    assert plan["customers"] == []


def test_zero_success_rate_yields_no_positive_value_contacts(sample_customers) -> None:
    """With offer_success_rate=0, expected_net is -offer_cost <= 0 so 0 contacts are made."""
    plan = build_retention_plan(
        customers=sample_customers,
        budget=1000.0,
        offer_cost=50.0,
        offer_success_rate=0.0,
        retained_months=12,
    )
    assert plan["contacted"] == 0
    assert plan["spend"] == 0.0
    assert plan["customers"] == []


def test_spend_never_exceeds_budget_and_ranking_is_by_expected_net(sample_customers) -> None:
    """Verifies budget cap and descending expected_net ranking."""
    plan = build_retention_plan(
        customers=sample_customers,
        budget=125.0,  # Allows at most floor(125 / 50) = 2 contacts
        offer_cost=50.0,
        offer_success_rate=0.4,
        retained_months=12,
        test_probabilities=[0.8, 0.5, 0.2, 0.1],
        test_monthly_charges=[100.0, 80.0, 40.0, 30.0],
        test_y_true=[1, 0, 1, 0],
    )
    assert plan["contacted"] == 2
    assert plan["spend"] <= 125.0
    assert plan["spend"] == 100.0
    assert [c["id"] for c in plan["customers"]] == ["C-HIGH", "C-MID"]

    nets = [c["expected_net"] for c in plan["customers"]]
    assert nets == sorted(nets, reverse=True)
    assert all(n > 0 for n in nets)
    assert plan["backtest"]["contacted"] == 2
    assert plan["backtest"]["actual_churners_reached"] == 1


def test_compute_expected_net_formula() -> None:
    """Verifies exact expected net value calculation."""
    val = compute_expected_net(
        probability=0.5,
        monthly_charges=100.0,
        offer_cost=50.0,
        offer_success_rate=0.4,
        retained_months=10,
    )
    # 0.5 * 0.4 * 100 * 10 - 50 = 200 - 50 = 150
    assert val == pytest.approx(150.0)
