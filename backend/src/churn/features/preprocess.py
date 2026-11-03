"""Preprocessing pipeline combining numeric scaling and categorical one-hot encoding."""

from typing import Any, List
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Columns assigned to numeric scaling
NUMERIC_FEATURES: List[str] = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "num_addon_services",
    "avg_charge_per_tenure_month",
    "high_risk_combo",
]

# Columns assigned to one-hot encoding
CATEGORICAL_FEATURES: List[str] = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "tenure_group",
]


def create_preprocessor() -> ColumnTransformer:
    """Builds the scikit-learn ColumnTransformer for preprocessing.

    - StandardScaler is fitted on numeric features.
    - OneHotEncoder(handle_unknown='ignore') is fitted on categorical features,
      ensuring unseen categories during inference are safely encoded as all-zeros.
    - The preprocessor is designed to live inside an end-to-end Pipeline so it is
      fitted solely on training folds, eliminating data leakage.
    """
    numeric_transformer = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor


def build_pipeline(classifier: Any) -> Pipeline:
    """Constructs an end-to-end Pipeline with preprocessing and classifier estimator.

    Args:
        classifier: A scikit-learn compatible estimator.

    Returns:
        Pipeline: Combined preprocessing + classification pipeline.
    """
    preprocessor = create_preprocessor()
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )
    return pipeline


def get_feature_names(pipeline: Pipeline) -> List[str]:
    """Extracts output feature names after ColumnTransformer transformation.

    Args:
        pipeline: Fitted Pipeline instance.

    Returns:
        List[str]: Clean list of feature names.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    raw_names = preprocessor.get_feature_names_out()
    # Clean prefixes like 'num__' and 'cat__' for readability
    clean_names = [name.replace("num__", "").replace("cat__", "") for name in raw_names]
    return clean_names
