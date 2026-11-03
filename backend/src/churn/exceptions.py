"""Custom exceptions for the customer churn prediction platform."""

from typing import List, Optional


class ChurnException(Exception):
    """Base exception for all domain-specific errors in the churn platform."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class DataValidationError(ChurnException):
    """Raised when dataset or input records fail validation checks.
    
    Contains an aggregated list of all validation issues detected at once,
    allowing users/developers to fix all data issues in a single pass.
    """

    def __init__(self, errors: List[str]) -> None:
        self.errors = errors
        summary = f"Data validation failed with {len(errors)} error(s):\n - " + "\n - ".join(errors)
        super().__init__(summary)


class ModelNotFoundError(ChurnException):
    """Raised when a trained model artifact or metadata is missing from the disk."""

    def __init__(self, message: Optional[str] = None) -> None:
        default_msg = (
            "No trained model artifact found. Please run the training pipeline first: "
            "`python -m churn.cli train`."
        )
        super().__init__(message or default_msg)


class PredictionInputError(ChurnException):
    """Raised when prediction input cannot be parsed or lacks mandatory feature fields."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
