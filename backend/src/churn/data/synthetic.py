"""Fallback synthetic data generator reproducing the Telco Customer Churn schema."""

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger("churn.data")


def generate_synthetic_data(n_samples: int = 7043, seed: int = 42) -> pd.DataFrame:
    """Generates a synthetic Telco Customer Churn dataset matching the exact schema.

    WARNING: This generator should only be used as a fallback if the real CSV is missing.
    Churn probabilities reflect real-world risk drivers:
    - Month-to-month contracts
    - Fiber optic internet
    - Short tenure
    - Electronic check payments
    TotalCharges contains blank strings ' ' for customers with tenure 0.

    Args:
        n_samples: Number of synthetic customer records to produce (default: 7043).
        seed: Random seed for reproducibility.

    Returns:
        pd.DataFrame: Synthetic dataset with the exact IBM Telco schema.
    """
    logger.warning(
        "REAL DATASET MISSING: Falling back to synthetic dataset generation. "
        "Generated records will have data_source='synthetic'."
    )
    rng = np.random.default_rng(seed)

    # 1. Customer IDs
    customer_ids = [f"SYNTH-{i:05d}" for i in range(1, n_samples + 1)]

    # 2. Demographic features
    genders = rng.choice(["Male", "Female"], size=n_samples)
    senior_citizens = rng.choice([0, 1], size=n_samples, p=[0.84, 0.16])
    partners = rng.choice(["Yes", "No"], size=n_samples, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], size=n_samples, p=[0.30, 0.70])

    # 3. Account tenure (0 to 72 months, with some tenure 0 representing brand-new signups)
    # Roughly 11 customers at tenure 0 in real dataset (~0.15%)
    tenures = rng.integers(0, 73, size=n_samples)
    # Explicitly ensure ~11 tenure 0 instances
    zero_idx = rng.choice(n_samples, size=11, replace=False)
    tenures[zero_idx] = 0

    # 4. Phone services
    phone_service = rng.choice(["Yes", "No"], size=n_samples, p=[0.90, 0.10])
    multiple_lines = []
    for ps in phone_service:
        if ps == "No":
            multiple_lines.append("No phone service")
        else:
            multiple_lines.append(rng.choice(["Yes", "No"], p=[0.45, 0.55]))

    # 5. Internet services & add-on features
    internet_service = rng.choice(["Fiber optic", "DSL", "No"], size=n_samples, p=[0.44, 0.34, 0.22])

    addon_cols = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    addons: dict[str, list[str]] = {col: [] for col in addon_cols}

    for net in internet_service:
        for col in addon_cols:
            if net == "No":
                addons[col].append("No internet service")
            else:
                addons[col].append(rng.choice(["Yes", "No"], p=[0.38, 0.62]))

    # 6. Contract & Billing
    contracts = rng.choice(["Month-to-month", "One year", "Two year"], size=n_samples, p=[0.55, 0.21, 0.24])
    paperless = rng.choice(["Yes", "No"], size=n_samples, p=[0.59, 0.41])
    payment_methods = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        size=n_samples,
        p=[0.34, 0.23, 0.22, 0.21],
    )

    # 7. Monthly charges (higher for fiber and extra add-ons)
    monthly_charges = np.zeros(n_samples, dtype=float)
    for i in range(n_samples):
        base = 20.0
        if internet_service[i] == "Fiber optic":
            base += 50.0
        elif internet_service[i] == "DSL":
            base += 25.0
        # Add small charges per active addon
        active_addons = sum(1 for col in addon_cols if addons[col][i] == "Yes")
        base += active_addons * 4.5
        noise = rng.uniform(-4.0, 4.0)
        monthly_charges[i] = np.clip(round(base + noise, 2), 18.25, 118.75)

    # 8. TotalCharges: string format with blank string ' ' for tenure-0 customers
    total_charges = []
    for i in range(n_samples):
        if tenures[i] == 0:
            total_charges.append(" ")
        else:
            estimated = round(tenures[i] * monthly_charges[i] + rng.uniform(-10.0, 10.0), 2)
            total_charges.append(str(max(18.25, estimated)))

    # 9. Realistic Churn Probability Calculation (~26.5% overall churn rate)
    # Logit model to produce risk scores based on known drivers
    logits = -1.6  # Baseline
    for i in range(n_samples):
        logit = -1.6
        if contracts[i] == "Month-to-month":
            logit += 1.4
        elif contracts[i] == "Two year":
            logit -= 1.3

        if internet_service[i] == "Fiber optic":
            logit += 0.8
        elif internet_service[i] == "No":
            logit -= 0.6

        if payment_methods[i] == "Electronic check":
            logit += 0.5

        if tenures[i] < 12:
            logit += 0.7
        elif tenures[i] > 48:
            logit -= 0.9

        if senior_citizens[i] == 1:
            logit += 0.2

        prob = 1.0 / (1.0 + np.exp(-logit))
        churn_decision = "Yes" if rng.uniform() < prob else "No"
        total_charges.append(churn_decision)  # temporary collection

    churn_decisions = total_charges[n_samples:]
    total_charges = total_charges[:n_samples]

    df = pd.DataFrame(
        {
            "customerID": customer_ids,
            "gender": genders,
            "SeniorCitizen": senior_citizens,
            "Partner": partners,
            "Dependents": dependents,
            "tenure": tenures,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": addons["OnlineSecurity"],
            "OnlineBackup": addons["OnlineBackup"],
            "DeviceProtection": addons["DeviceProtection"],
            "TechSupport": addons["TechSupport"],
            "StreamingTV": addons["StreamingTV"],
            "StreamingMovies": addons["StreamingMovies"],
            "Contract": contracts,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment_methods,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "Churn": churn_decisions,
        }
    )

    return df
