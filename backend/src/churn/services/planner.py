"""Pure business-logic functions for the Retention ROI Planner."""

import math
from typing import Any, Dict, List, Sequence


def compute_expected_net(
    probability: float,
    monthly_charges: float,
    offer_cost: float,
    offer_success_rate: float,
    retained_months: int,
) -> float:
    """Computes expected net financial gain for targeting one customer.

    Formula:
        expected_net = (churn_probability * success_rate * MonthlyCharges * retained_months) - offer_cost
    """
    expected_saved_value = probability * offer_success_rate * monthly_charges * retained_months
    return expected_saved_value - offer_cost


def build_retention_plan(
    customers: Sequence[Dict[str, Any]],
    budget: float,
    offer_cost: float,
    offer_success_rate: float,
    retained_months: int,
    test_probabilities: Sequence[float] | None = None,
    test_monthly_charges: Sequence[float] | None = None,
    test_y_true: Sequence[int] | None = None,
    preview_limit: int = 200,
) -> Dict[str, Any]:
    """Ranks customers by expected net gain and builds a budget-constrained retention plan.

    Pure function (no I/O or global state) for straightforward unit testing.

    Args:
        customers: Sequence of dicts with 'customer_id', 'churn_probability', 'monthly_charges'.
        budget: Total retention campaign budget ($).
        offer_cost: Cost per retention offer ($). Must be > 0.
        offer_success_rate: Assumed probability that an offer saves a would-be churner [0, 1].
        retained_months: Assumed additional months retained if saved [1, 60].
        test_probabilities: Held-out test set predicted churn probabilities for backtest.
        test_monthly_charges: Held-out test set MonthlyCharges aligned with test_probabilities.
        test_y_true: Held-out test set ground-truth binary churn labels (0 or 1).
        preview_limit: Maximum number of top selected customers to include in JSON response.

    Returns:
        Dict matching the POST /api/planner response contract, plus 'all_selected_customers'
        for CSV export.
    """
    if offer_cost <= 0:
        raise ValueError("offer_cost must be greater than 0.")
    if budget < 0:
        raise ValueError("budget must be non-negative.")

    contacts_allowed = int(math.floor(budget / offer_cost))

    scored_rows: List[Dict[str, Any]] = []
    for cust in customers:
        prob = float(cust["churn_probability"])
        mc = float(cust["monthly_charges"])
        exp_net = compute_expected_net(
            probability=prob,
            monthly_charges=mc,
            offer_cost=offer_cost,
            offer_success_rate=offer_success_rate,
            retained_months=retained_months,
        )
        scored_rows.append(
            {
                "id": str(cust["customer_id"]),
                "probability": round(prob, 4),
                "monthly_charges": round(mc, 2),
                "expected_net": round(exp_net, 2),
                "_raw_expected_net": exp_net,
                "_raw_prob": prob,
                "_raw_mc": mc,
            }
        )

    # Rank strictly by expected_net descending (deterministic tie-break by id)
    scored_rows.sort(key=lambda r: (-r["_raw_expected_net"], r["id"]))

    # Contact only top contacts_allowed customers with positive expected net value
    selected = [r for r in scored_rows if r["_raw_expected_net"] > 0.0][:contacts_allowed]
    contacted = len(selected)
    spend = round(contacted * offer_cost, 2)

    expected_customers_saved = round(
        sum(r["_raw_prob"] * offer_success_rate for r in selected), 2
    )
    expected_revenue_saved = round(
        sum(r["_raw_prob"] * offer_success_rate * r["_raw_mc"] * retained_months for r in selected),
        2,
    )
    expected_net_gain = round(expected_revenue_saved - spend, 2)
    roi = round(expected_net_gain / spend, 4) if spend > 0 else 0.0

    # Random baseline: exact analytical expectation of contacting the same number of
    # customers chosen uniformly at random from the full cohort.
    n_total = len(scored_rows)
    if contacted > 0 and n_total > 0:
        mean_net_all = sum(r["_raw_expected_net"] for r in scored_rows) / n_total
        random_net_gain = round(contacted * mean_net_all, 2)
    else:
        random_net_gain = 0.0
    random_roi = round(random_net_gain / spend, 4) if spend > 0 else 0.0

    # Held-out test backtest: apply the same contact fraction, rank by predicted
    # probability, and evaluate using TRUE churn outcomes.
    backtest = _compute_backtest(
        contacted=contacted,
        n_total=n_total,
        offer_cost=offer_cost,
        offer_success_rate=offer_success_rate,
        retained_months=retained_months,
        test_probabilities=test_probabilities,
        test_monthly_charges=test_monthly_charges,
        test_y_true=test_y_true,
    )

    public_rows = [
        {
            "id": r["id"],
            "probability": r["probability"],
            "monthly_charges": r["monthly_charges"],
            "expected_net": r["expected_net"],
        }
        for r in selected
    ]

    return {
        "contacted": contacted,
        "spend": spend,
        "expected_customers_saved": expected_customers_saved,
        "expected_revenue_saved": expected_revenue_saved,
        "expected_net_gain": expected_net_gain,
        "roi": roi,
        "vs_random": {
            "expected_net_gain_random_same_count": random_net_gain,
            "roi_random": random_roi,
        },
        "backtest": backtest,
        "customers": public_rows[:preview_limit],
        "all_selected_customers": public_rows,
    }


def _compute_backtest(
    contacted: int,
    n_total: int,
    offer_cost: float,
    offer_success_rate: float,
    retained_months: int,
    test_probabilities: Sequence[float] | None,
    test_monthly_charges: Sequence[float] | None,
    test_y_true: Sequence[int] | None,
) -> Dict[str, Any]:
    """Evaluates the same contact fraction on the held-out test set with true labels."""
    if (
        test_probabilities is None
        or test_monthly_charges is None
        or test_y_true is None
        or len(test_probabilities) == 0
        or n_total == 0
        or contacted == 0
    ):
        return {
            "contacted": 0,
            "contact_fraction": 0.0,
            "spend": 0.0,
            "actual_churners_reached": 0,
            "expected_customers_saved": 0.0,
            "expected_revenue_saved": 0.0,
            "net_gain": 0.0,
            "roi": 0.0,
        }

    n_test = len(test_probabilities)
    contact_fraction = contacted / n_total
    bt_contacted = min(n_test, max(0, int(round(contact_fraction * n_test))))

    if bt_contacted == 0:
        return {
            "contacted": 0,
            "contact_fraction": round(contact_fraction, 4),
            "spend": 0.0,
            "actual_churners_reached": 0,
            "expected_customers_saved": 0.0,
            "expected_revenue_saved": 0.0,
            "net_gain": 0.0,
            "roi": 0.0,
        }

    # Rank held-out test customers by predicted churn probability descending
    indexed = sorted(
        range(n_test),
        key=lambda idx: -float(test_probabilities[idx]),
    )[:bt_contacted]

    actual_churners = int(sum(int(test_y_true[i]) for i in indexed))
    bt_spend = round(bt_contacted * offer_cost, 2)
    bt_saved_customers = round(actual_churners * offer_success_rate, 2)
    bt_revenue_saved = round(
        sum(
            int(test_y_true[i])
            * offer_success_rate
            * float(test_monthly_charges[i])
            * retained_months
            for i in indexed
        ),
        2,
    )
    bt_net_gain = round(bt_revenue_saved - bt_spend, 2)
    bt_roi = round(bt_net_gain / bt_spend, 4) if bt_spend > 0 else 0.0

    return {
        "contacted": bt_contacted,
        "contact_fraction": round(contact_fraction, 4),
        "spend": bt_spend,
        "actual_churners_reached": actual_churners,
        "expected_customers_saved": bt_saved_customers,
        "expected_revenue_saved": bt_revenue_saved,
        "net_gain": bt_net_gain,
        "roi": bt_roi,
    }
