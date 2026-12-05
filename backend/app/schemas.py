"""Pydantic v2 schemas defining request and response contracts for the FastAPI backend."""

from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field, field_validator, model_validator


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
    """Result for an individual row within a batch prediction (probability and risk band only)."""

    customer_id: Optional[str]
    churn_probability: float
    risk_band: str


class BatchRowError(BaseModel):
    """Error encountered on a specific row during batch CSV processing."""

    row: int
    message: str


class DriftFeatureItem(BaseModel):
    """Population Stability Index drift entry for a single input feature."""

    feature: str
    type: str
    psi: float
    status: str


class DataQualityReport(BaseModel):
    """Upload schema quality and PSI drift diagnostics."""

    rows: int
    status: str
    missing_columns: List[str]
    null_counts: Dict[str, int]
    out_of_range_counts: Dict[str, int]
    unseen_categories: Dict[str, List[str]]
    drift: List[DriftFeatureItem]
    note: str


class BatchPredictResponse(BaseModel):
    """Output contract for batch CSV upload prediction."""

    results: List[BatchPredictRowResult]
    errors: List[BatchRowError]
    data_quality: DataQualityReport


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


class LiftDecileItem(BaseModel):
    """Single decile row for cumulative gain and lift analysis."""

    decile: int
    customers: int
    churners: int
    churn_rate: float
    lift: float
    cumulative_customers_pct: float
    cumulative_churners_pct: float


class LiftSummary(BaseModel):
    """Top-20% targeting summary derived from the held-out test set."""

    top20_capture_pct: float
    top20_lift: float


class LiftResponse(BaseModel):
    """Response contract for GET /api/insights/lift."""

    n_test: int
    baseline_churn_rate: float
    deciles: List[LiftDecileItem]
    summary: LiftSummary


class PlannerRequest(BaseModel):
    """Input assumptions for retention ROI planning."""

    budget: float = Field(default=5000.0, ge=0.0, description="Total retention budget ($)")
    offer_cost: float = Field(default=50.0, gt=0.0, description="Offer cost per customer ($)")
    offer_success_rate: float = Field(default=0.35, ge=0.0, le=1.0, description="Expected save rate (0 to 1)")
    retained_months: int = Field(default=12, ge=1, le=60, description="Retained months per saved customer (1 to 60)")


class PlannerVsRandom(BaseModel):
    """Comparison against random outreach of the same contact count."""

    expected_net_gain_random_same_count: float
    roi_random: float


class PlannerBacktest(BaseModel):
    """Held-out test-set backtest using true churn labels."""

    contacted: int
    contact_fraction: float
    spend: float
    actual_churners_reached: int
    expected_customers_saved: float
    expected_revenue_saved: float
    net_gain: float
    roi: float


class PlannerCustomerRow(BaseModel):
    """Single selected customer row in the retention plan."""

    id: str
    probability: float
    monthly_charges: float
    expected_net: float


class PlannerResponse(BaseModel):
    """Output contract for POST /api/planner."""

    contacted: int
    spend: float
    expected_customers_saved: float
    expected_revenue_saved: float
    expected_net_gain: float
    roi: float
    vs_random: PlannerVsRandom
    backtest: PlannerBacktest
    customers: List[PlannerCustomerRow]


class WhatIfRequest(BaseModel):
    """Input payload for counterfactual What-If risk simulation."""

    customer_id: Optional[str] = Field(default=None, description="Existing customer ID from dataset")
    attributes: Optional[CustomerInputSchema] = Field(default=None, description="Full customer attributes")
    changes: Dict[str, Any] = Field(default_factory=dict, description="Field-to-value overrides")

    @model_validator(mode="after")
    def validate_source_present(self) -> "WhatIfRequest":
        if not self.customer_id and self.attributes is None:
            raise ValueError("Provide either 'customer_id' or 'attributes'.")
        return self


class WhatIfScore(BaseModel):
    """Probability and risk band snapshot."""

    probability: float
    risk_band: str


class WhatIfResponse(BaseModel):
    """Output contract for POST /api/what-if."""

    baseline: WhatIfScore
    scenario: WhatIfScore
    delta: float
    applied_changes: Dict[str, Any]
    warnings: List[str]


class WhatIfScenarioItem(BaseModel):
    """Predefined one-click What-If scenario."""

    id: str
    label: str
    changes: Dict[str, Any]


class WhatIfScenariosResponse(BaseModel):
    """Output contract for GET /api/what-if/scenarios."""

    scenarios: List[WhatIfScenarioItem]
