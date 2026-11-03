"""Tests for data cleaning, imputation, and category normalization."""

import numpy as np
import pandas as pd
import pytest

from churn.data.cleaner import clean_data, separate_features_target


def test_cleaner_imputes_blank_total_charges() -> None:
    """Verifies that blank TotalCharges for tenure-0 customers are imputed with 0.0."""
    raw_df = pd.DataFrame(
        {
            "customerID": ["CUST-01", "CUST-02"],
            "gender": ["Female", "Male"],
            "SeniorCitizen": [0, 1],
            "Partner": ["Yes", "No"],
            "Dependents": ["No", "No"],
            "tenure": [0, 5],
            "PhoneService": ["Yes", "Yes"],
            "MultipleLines": ["No", "Yes"],
            "InternetService": ["DSL", "Fiber optic"],
            "OnlineSecurity": ["No", "Yes"],
            "OnlineBackup": ["No", "No"],
            "DeviceProtection": ["No", "No"],
            "TechSupport": ["No", "No"],
            "StreamingTV": ["No", "Yes"],
            "StreamingMovies": ["No", "No"],
            "Contract": ["Month-to-month", "One year"],
            "PaperlessBilling": ["Yes", "No"],
            "PaymentMethod": ["Electronic check", "Mailed check"],
            "MonthlyCharges": [25.0, 75.0],
            "TotalCharges": [" ", "375.0"],
            "Churn": ["No", "Yes"],
        }
    )

    cleaned = clean_data(raw_df)

    assert cleaned.loc[0, "TotalCharges"] == 0.0
    assert cleaned.loc[1, "TotalCharges"] == 375.0
    assert np.issubdtype(cleaned["TotalCharges"].dtype, np.floating)


def test_cleaner_normalizes_redundant_categories() -> None:
    """Verifies normalization of 'No internet service' and 'No phone service' to 'No'."""
    raw_df = pd.DataFrame(
        {
            "customerID": ["CUST-01"],
            "gender": ["Female"],
            "SeniorCitizen": [0],
            "Partner": ["Yes"],
            "Dependents": ["No"],
            "tenure": [12],
            "PhoneService": ["No"],
            "MultipleLines": ["No phone service"],
            "InternetService": ["No"],
            "OnlineSecurity": ["No internet service"],
            "OnlineBackup": ["No internet service"],
            "DeviceProtection": ["No internet service"],
            "TechSupport": ["No internet service"],
            "StreamingTV": ["No internet service"],
            "StreamingMovies": ["No internet service"],
            "Contract": ["One year"],
            "PaperlessBilling": ["No"],
            "PaymentMethod": ["Mailed check"],
            "MonthlyCharges": [20.0],
            "TotalCharges": ["240.0"],
            "Churn": ["No"],
        }
    )

    cleaned = clean_data(raw_df)
    assert cleaned.loc[0, "MultipleLines"] == "No"
    assert cleaned.loc[0, "OnlineSecurity"] == "No"
    assert cleaned.loc[0, "OnlineBackup"] == "No"
    assert cleaned.loc[0, "DeviceProtection"] == "No"
    assert cleaned.loc[0, "TechSupport"] == "No"
    assert cleaned.loc[0, "StreamingTV"] == "No"
    assert cleaned.loc[0, "StreamingMovies"] == "No"


def test_cleaner_maps_target_and_senior_citizen() -> None:
    """Verifies target binary mapping (1/0) and SeniorCitizen string categorical representation."""
    raw_df = pd.DataFrame(
        {
            "customerID": ["C1", "C2"],
            "gender": ["Male", "Female"],
            "SeniorCitizen": [0, 1],
            "Partner": ["No", "Yes"],
            "Dependents": ["No", "No"],
            "tenure": [10, 20],
            "PhoneService": ["Yes", "Yes"],
            "MultipleLines": ["No", "Yes"],
            "InternetService": ["DSL", "No"],
            "OnlineSecurity": ["Yes", "No"],
            "OnlineBackup": ["No", "No"],
            "DeviceProtection": ["No", "No"],
            "TechSupport": ["No", "No"],
            "StreamingTV": ["No", "No"],
            "StreamingMovies": ["No", "No"],
            "Contract": ["Month-to-month", "Two year"],
            "PaperlessBilling": ["Yes", "No"],
            "PaymentMethod": ["Electronic check", "Bank transfer (automatic)"],
            "MonthlyCharges": [50.0, 20.0],
            "TotalCharges": ["500.0", "400.0"],
            "Churn": ["Yes", "No"],
        }
    )

    cleaned = clean_data(raw_df)
    assert list(cleaned["Churn"]) == [1, 0]
    assert list(cleaned["SeniorCitizen"]) == ["No", "Yes"]


def test_cleaner_drops_duplicate_records() -> None:
    """Verifies that duplicate customerIDs are dropped."""
    raw_df = pd.DataFrame(
        {
            "customerID": ["DUP-01", "DUP-01"],
            "gender": ["Male", "Male"],
            "SeniorCitizen": [0, 0],
            "Partner": ["No", "No"],
            "Dependents": ["No", "No"],
            "tenure": [10, 10],
            "PhoneService": ["Yes", "Yes"],
            "MultipleLines": ["No", "No"],
            "InternetService": ["DSL", "DSL"],
            "OnlineSecurity": ["Yes", "Yes"],
            "OnlineBackup": ["No", "No"],
            "DeviceProtection": ["No", "No"],
            "TechSupport": ["No", "No"],
            "StreamingTV": ["No", "No"],
            "StreamingMovies": ["No", "No"],
            "Contract": ["Month-to-month", "Month-to-month"],
            "PaperlessBilling": ["Yes", "Yes"],
            "PaymentMethod": ["Electronic check", "Electronic check"],
            "MonthlyCharges": [50.0, 50.0],
            "TotalCharges": ["500.0", "500.0"],
            "Churn": ["No", "No"],
        }
    )

    cleaned = clean_data(raw_df)
    assert len(cleaned) == 1
