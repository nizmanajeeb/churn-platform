"""Pydantic v2 schemas defining request and response contracts for the FastAPI backend."""

from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    """Health status response."""

    status: str = "ok"
    version: str = "1.0.0"


class CustomerInputSchema(BaseModel):
    """Schema for individual customer inference validation."""

    customerID: Optional[str] = Field(default=None, description="Unique customer ID (optional for prediction)")
    gender: str = Field(..., description="Gender: Male, Female")
    SeniorCitizen: Union[int, str] = Field(..., description="Senior citizen indicator (0, 1, 'No', 'Yes')")
    Partner: str = Field(..., description="Partner: Yes, No")
    Dependents: str = Field(..., description="Dependents: Yes, No")
    tenure: int = Field(..., ge=0, le=72, description="Tenure in months (0 to 72)")
    PhoneService: str = Field(..., description="Phone service: Yes, No")
    MultipleLines: str = Field(..., description="Multiple lines: Yes, No, 'No phone service'")
    InternetService: str = Field(..., description="Internet service: DSL, 'Fiber optic', No")
    OnlineSecurity: str = Field(..., description="Online security: Yes, No, 'No internet service'")
    OnlineBackup: str = Field(..., description="Online backup: Yes, No, 'No internet service'")
    DeviceProtection: str = Field(..., description="Device protection: Yes, No, 'No internet service'")
    TechSupport: str = Field(..., description="Tech support: Yes, No, 'No internet service'")
    StreamingTV: str = Field(..., description="Streaming TV: Yes, No, 'No internet service'")
    StreamingMovies: str = Field(..., description="Streaming movies: Yes, No, 'No internet service'")
    Contract: str = Field(..., description="Contract: Month-to-month, One year, Two year")
    PaperlessBilling: str = Field(..., description="Paperless billing: Yes, No")
    PaymentMethod: str = Field(
        ...,
        description="Payment method: Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic)",
    )
    MonthlyCharges: float = Field(..., ge=0.0, le=200.0, description="Monthly recurring charge")
    TotalCharges: Union[float, str] = Field(..., description="Total cumulative charges (can be empty string for tenure 0)")
    Churn: Optional[str] = Field(default=None, description="Actual churn status (optional)")

    @field_validator("gender")
    def validate_gender(cls, v: str) -> str:
        if v not in {"Male", "Female"}:
            raise ValueError(f"gender must be 'Male' or 'Female', got '{v}'")
        return v

    @field_validator("Partner", "Dependents", "PhoneService", "PaperlessBilling")
    def validate_binary_yes_no(cls, v: str, info: Any) -> str:
        if v not in {"Yes", "No"}:
            raise ValueError(f"{info.field_name} must be 'Yes' or 'No', got '{v}'")
        return v

    @field_validator("Contract")
    def validate_contract(cls, v: str) -> str:
        if v not in {"Month-to-month", "One year", "Two year"}:
            raise ValueError(f"Contract must be 'Month-to-month', 'One year', or 'Two year', got '{v}'")
        return v

    @field_validator("InternetService")
    def validate_internet(cls, v: str) -> str:
        if v not in {"Fiber optic", "DSL", "No"}:
            raise ValueError(f"InternetService must be 'Fiber optic', 'DSL', or 'No', got '{v}'")
        return v

    @field_validator("PaymentMethod")
    def validate_payment_method(cls, v: str) -> str:
        allowed = {
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        }
        if v not in allowed:
            raise ValueError(f"PaymentMethod must be one of {sorted(list(allowed))}, got '{v}'")
        return v


class FeatureContribution(BaseModel):
    """Driver attribution item."""

    feature: str
    value: float


class PredictResponse(BaseModel):
    """Output contract for single customer inference."""

    churn_probability: float
    risk_band: str
    top_drivers: List[str]
    contributions: List[FeatureContribution]
    recommended_action: str


class BatchPredictRowResult(BaseModel):
    """Result for an individual row within a batch prediction."""

    customer_id: Optional[str]
    churn_probability: float
    risk_band: str
    top_drivers: List[str]


class BatchRowError(BaseModel):
    """Error encountered on a specific row during batch CSV processing."""

    row: int
    message: str


class BatchPredictResponse(BaseModel):
    """Output contract for batch CSV upload prediction."""

    results: List[BatchPredictRowResult]
    errors: List[BatchRowError]


class ChartItem(BaseModel):
    """Rate breakdown item."""

    label: str
    rate: float


class HistogramBin(BaseModel):
    """Risk score distribution bin."""

    bin: str
    count: int


class MonthlyChargeBin(BaseModel):
    """Monthly charges histogram bin comparison."""

    bin: str
    churned: int
    retained: int


class OverviewResponse(BaseModel):
    """Business KPI overview response."""

    total_customers: int
    churn_rate: float
    high_risk_count: int
    revenue_at_risk: float
    churn_by_contract: List[ChartItem]
    churn_by_tenure: List[ChartItem]
    risk_distribution: List[HistogramBin]
    monthly_charge_distribution: List[MonthlyChargeBin]
    data_source: str


class CustomerListItem(BaseModel):
    """Summary item in customer table view."""

    customer_id: str
    churn_probability: float
    risk_band: str
    contract: str
    internet_service: str
    tenure: int
    monthly_charges: float
    top_drivers: List[str]
    watchlisted: bool


class CustomerListResponse(BaseModel):
    """Paginated customer list response."""

    items: List[CustomerListItem]
    total: int
    page: int
    page_size: int


class CustomerDetailResponse(BaseModel):
    """Individual customer deep-dive report."""

    attributes: Dict[str, Any]
    probability: float
    band: str
    contributions: List[FeatureContribution]
    recommended_action: str
    watchlisted: bool


class ModelSummaryItem(BaseModel):
    """Model evaluation performance summary."""

    name: str
    roc_auc: float
    pr_auc: float
    precision: float
    recall: float
    f1: float
    imbalance_handling: str


class ModelsResponse(BaseModel):
    """Registry models overview."""

    active_model: str
    threshold: float
    data_source: str
    models: List[ModelSummaryItem]


class CurvesResponse(BaseModel):
    """ROC and PR curve coordinates for chart plotting."""

    roc: List[Dict[str, float]]
    pr: List[Dict[str, float]]
    confusion_matrix: List[List[int]]


class ThresholdRequest(BaseModel):
    """Input payload for live threshold tuning simulation."""

    threshold: float = Field(..., ge=0.01, le=0.99, description="Threshold between 0.01 and 0.99")


class ThresholdResponse(BaseModel):
    """Threshold simulation metrics."""

    precision: float
    recall: float
    f1: float
    flagged_count: int
    expected_cost: float


class FeatureImportanceItem(BaseModel):
    """Feature importance item."""

    feature: str
    importance: float
