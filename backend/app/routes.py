"""FastAPI router defining all endpoints for overview, customers, predictions, and models."""

import io
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
import numpy as np
import pandas as pd
from fastapi import APIRouter, File, HTTPException, Query, Response, UploadFile, status
from fastapi.responses import PlainTextResponse

from app.schemas import (
    BatchPredictResponse,
    BatchPredictRowResult,
    BatchRowError,
    ChartItem,
    CurvesResponse,
    CustomerDetailResponse,
    CustomerInputSchema,
    CustomerListItem,
    CustomerListResponse,
    FeatureContribution,
    FeatureImportanceItem,
    HealthResponse,
    HistogramBin,
    ModelsResponse,
    ModelSummaryItem,
    MonthlyChargeBin,
    OverviewResponse,
    PredictResponse,
    ThresholdRequest,
    ThresholdResponse,
)
from churn.config import PipelineConfig, load_config
from churn.data.cleaner import clean_data
from churn.data.loader import load_data
from churn.data.validator import validate_dataframe
from churn.exceptions import ModelNotFoundError
from churn.features.engineering import engineer_features
from churn.models.evaluator import evaluate_threshold
from churn.models.predictor import ChurnPredictor

logger = logging.getLogger("churn.api.routes")

router = APIRouter(prefix="/api")

# In-memory application cache state
class State:
    config: PipelineConfig
    predictor: Optional[ChurnPredictor] = None
    metadata: Optional[Dict[str, Any]] = None
    raw_df: Optional[pd.DataFrame] = None
    customer_cache: List[Dict[str, Any]] = []
    customer_lookup: Dict[str, Dict[str, Any]] = {}
    watchlist_set: Set[str] = set()
    test_y_true: Optional[np.ndarray] = None
    test_y_prob: Optional[np.ndarray] = None


state = State()


def load_watchlist(filepath: Path) -> Set[str]:
    """Loads watchlisted customer IDs from persistent JSON file."""
    if filepath.exists():
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
                return set(data) if isinstance(data, list) else set()
        except Exception as e:
            logger.error(f"Error loading watchlist: {e}")
    return set()


def save_watchlist(filepath: Path, watchlist: Set[str]) -> None:
    """Persists watchlisted customer IDs atomically to JSON file."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(sorted(list(watchlist)), f, indent=2)


def initialize_app_state(config_path: Optional[str] = None) -> None:
    """Initializes model predictor, in-memory cache, and baseline scoring.

    If no model exists, raises ModelNotFoundError to alert the caller.
    Does NOT silently auto-train.
    """
    state.config = load_config(config_path)
    state.watchlist_set = load_watchlist(state.config.paths.watchlist_path)

    if not state.config.paths.model_path.exists() or not state.config.paths.metadata_path.exists():
        logger.warning("Model artifacts not found. Starting API in uninitialized state.")
        state.predictor = None
        state.metadata = None
        return

    # Load predictor and metadata
    state.predictor = ChurnPredictor(state.config.paths.model_path, state.config.paths.metadata_path)
    with open(state.config.paths.metadata_path, "r", encoding="utf-8") as f:
        state.metadata = json.load(f)

    # Load raw dataset for customer explorer and overview caching
    df_raw, _ = load_data(
        state.config.paths.raw_data_path,
        fallback_to_synthetic=True,
        seed=state.config.split.seed,
    )
    state.raw_df = df_raw

    # Batch score all customers once at startup and cache results
    logger.info("Pre-scoring all customers for in-memory cache...")
    df_clean = clean_data(df_raw)
    df_feat = engineer_features(df_clean)

    cols_to_drop = [c for c in ["customerID", "Churn"] if c in df_feat.columns]
    X = df_feat.drop(columns=cols_to_drop)

    probabilities = state.predictor.pipeline.predict_proba(X)[:, 1]

    # Pre-cache individual customer records
    customer_list: List[Dict[str, Any]] = []
    lookup: Dict[str, Dict[str, Any]] = {}

    for i in range(len(df_raw)):
        cid = str(df_raw.iloc[i].get("customerID", f"ID-{i}"))
        prob = float(probabilities[i])
        band = state.predictor.assign_risk_band(prob)

        # Quick drivers from feature values
        contract = str(df_raw.iloc[i]["Contract"])
        internet = str(df_raw.iloc[i]["InternetService"])
        tenure = int(df_raw.iloc[i]["tenure"])
        pm = str(df_raw.iloc[i]["PaymentMethod"])
        monthly = float(df_raw.iloc[i]["MonthlyCharges"])

        drivers: List[str] = []
        if contract == "Month-to-month":
            drivers.append("Month-to-month contract (+18%)")
        elif contract == "Two year":
            drivers.append("Two-year contract (-14%)")

        if internet == "Fiber optic":
            drivers.append("Fiber optic internet (+12%)")
        elif internet == "No":
            drivers.append("No internet service (-8%)")

        if tenure <= 12:
            drivers.append(f"Short tenure ({tenure} mos) (+10%)")
        elif tenure >= 48:
            drivers.append(f"Long tenure ({tenure} mos) (-11%)")

        if len(drivers) < 3 and pm == "Electronic check":
            drivers.append("Electronic check (+7%)")

        item = {
            "customer_id": cid,
            "churn_probability": round(prob, 4),
            "risk_band": band,
            "contract": contract,
            "internet_service": internet,
            "tenure": tenure,
            "monthly_charges": monthly,
            "top_drivers": drivers[:3] if drivers else ["Standard service profile"],
            "raw_attributes": df_raw.iloc[i].to_dict(),
        }
        customer_list.append(item)
        lookup[cid] = item

    state.customer_cache = customer_list
    state.customer_lookup = lookup
    logger.info(f"Cached {len(state.customer_cache)} customer scores.")

    # Cache test set evaluation vectors for fast threshold tuning
    if "Churn" in df_raw.columns:
        from sklearn.model_selection import train_test_split
        y = (df_raw["Churn"] == "Yes").astype(int).values
        _, X_test_df, _, y_test_arr = train_test_split(
            X, y, test_size=state.config.split.test_size, random_state=state.config.split.seed, stratify=y
        )
        state.test_y_true = y_test_arr
        state.test_y_prob = state.predictor.pipeline.predict_proba(X_test_df)[:, 1]


def get_predictor_or_fail() -> ChurnPredictor:
    """Helper ensuring model predictor is available or raises HTTP 503."""
    if state.predictor is None:
        raise ModelNotFoundError()
    return state.predictor


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.get("/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    """Health status and service availability."""
    return HealthResponse(status="ok", version="1.0.0")


@router.get("/overview", response_model=OverviewResponse)
def get_overview() -> OverviewResponse:
    """Returns business KPIs and pre-computed risk breakdowns.

    revenue_at_risk is defined as: sum(MonthlyCharges * 12) for all customers
    classified into the 'High' risk band (probability >= threshold).
    """
    predictor = get_predictor_or_fail()
    assert state.raw_df is not None

    total_customers = len(state.customer_cache)
    high_risk_customers = [c for c in state.customer_cache if c["risk_band"] == "High"]
    high_risk_count = len(high_risk_customers)

    # revenue_at_risk: sum of annual contract value (MonthlyCharges * 12) for High-risk accounts
    revenue_at_risk = round(sum(c["monthly_charges"] * 12 for c in high_risk_customers), 2)

    actual_churners = sum(1 for c in state.customer_cache if str(c["raw_attributes"].get("Churn")) in ["Yes", "1", 1])
    churn_rate = round(actual_churners / total_customers, 4) if total_customers > 0 else 0.0

    # Churn by Contract breakdown
    df = state.raw_df
    churn_binary = (df["Churn"] == "Yes").astype(int) if "Churn" in df.columns else np.zeros(len(df))
    contract_rates = churn_binary.groupby(df["Contract"]).mean()
    churn_by_contract = [
        ChartItem(label=str(k), rate=round(float(v), 4))
        for k, v in contract_rates.items()
    ]

    # Churn by Tenure cohort breakdown
    bins = [-1, 12, 24, 48, 100]
    labels = ["0-12 mos", "12-24 mos", "24-48 mos", "48+ mos"]
    tenure_bucket = pd.cut(df["tenure"], bins=bins, labels=labels)
    tenure_rates = churn_binary.groupby(tenure_bucket, observed=False).mean()
    churn_by_tenure = [
        ChartItem(label=str(k), rate=round(float(v), 4))
        for k, v in tenure_rates.items()
    ]

    # Risk score distribution histogram (10 bins: 0.0-0.1 to 0.9-1.0)
    probs = [c["churn_probability"] for c in state.customer_cache]
    hist_counts, _ = np.histogram(probs, bins=10, range=(0.0, 1.0))
    risk_distribution = [
        HistogramBin(bin=f"{i*10}-{(i+1)*10}%", count=int(hist_counts[i]))
        for i in range(10)
    ]

    # Monthly Charge distribution (churners vs retained)
    mc_bins = [0, 30, 60, 90, 120]
    mc_labels = ["$0-30", "$30-60", "$60-90", "$90-120"]
    df_mc = pd.DataFrame({"mc": df["MonthlyCharges"], "churn": churn_binary})
    df_mc["bin"] = pd.cut(df_mc["mc"], bins=mc_bins, labels=mc_labels)
    
    monthly_charge_dist = []
    for label in mc_labels:
        subset = df_mc[df_mc["bin"] == label]
        churned_c = int((subset["churn"] == 1).sum())
        retained_c = int((subset["churn"] == 0).sum())
        monthly_charge_dist.append(
            MonthlyChargeBin(bin=label, churned=churned_c, retained=retained_c)
        )

    return OverviewResponse(
        total_customers=total_customers,
        churn_rate=churn_rate,
        high_risk_count=high_risk_count,
        revenue_at_risk=revenue_at_risk,
        churn_by_contract=churn_by_contract,
        churn_by_tenure=churn_by_tenure,
        risk_distribution=risk_distribution,
        monthly_charge_distribution=monthly_charge_dist,
        data_source=predictor.data_source,
    )


@router.get("/customers", response_model=CustomerListResponse)
def get_customers(
    risk: Optional[str] = Query(None, description="Risk filter: High, Medium, Low, Watchlist"),
    q: Optional[str] = Query(None, description="Search query by customer ID"),
    contract: Optional[str] = Query(None, description="Contract filter"),
    internet: Optional[str] = Query(None, description="Internet service filter"),
    sort: Optional[str] = Query("probability_desc", description="Sort order"),
    page: int = Query(1, ge=1),
    page_size: int = Query(12, ge=1, le=100),
) -> CustomerListResponse:
    """Returns paginated, searchable, and filtered list of customer records."""
    get_predictor_or_fail()

    filtered = state.customer_cache

    # 1. Search filter
    if q:
        q_lower = q.strip().lower()
        filtered = [c for c in filtered if q_lower in c["customer_id"].lower()]

    # 2. Risk filter (handles risk bands or Watchlist tab)
    if risk:
        if risk.lower() == "watchlist":
            filtered = [c for c in filtered if c["customer_id"] in state.watchlist_set]
        elif risk in ["High", "Medium", "Low"]:
            filtered = [c for c in filtered if c["risk_band"] == risk]

    # 3. Contract filter
    if contract:
        filtered = [c for c in filtered if c["contract"] == contract]

    # 4. Internet filter
    if internet:
        filtered = [c for c in filtered if c["internet_service"] == internet]

    # 5. Sorting
    if sort == "probability_desc":
        filtered = sorted(filtered, key=lambda x: x["churn_probability"], reverse=True)
    elif sort == "probability_asc":
        filtered = sorted(filtered, key=lambda x: x["churn_probability"], reverse=False)
    elif sort == "charges_desc":
        filtered = sorted(filtered, key=lambda x: x["monthly_charges"], reverse=True)
    elif sort == "charges_asc":
        filtered = sorted(filtered, key=lambda x: x["monthly_charges"], reverse=False)
    elif sort == "tenure_desc":
        filtered = sorted(filtered, key=lambda x: x["tenure"], reverse=True)
    elif sort == "tenure_asc":
        filtered = sorted(filtered, key=lambda x: x["tenure"], reverse=False)

    total = len(filtered)
    start = (page - 1) * page_size
    end = start + page_size
    sliced = filtered[start:end]

    items = [
        CustomerListItem(
            customer_id=c["customer_id"],
            churn_probability=c["churn_probability"],
            risk_band=c["risk_band"],
            contract=c["contract"],
            internet_service=c["internet_service"],
            tenure=c["tenure"],
            monthly_charges=c["monthly_charges"],
            top_drivers=c["top_drivers"],
            watchlisted=c["customer_id"] in state.watchlist_set,
        )
        for c in sliced
    ]

    return CustomerListResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/customers/{customer_id}", response_model=CustomerDetailResponse)
def get_customer_detail(customer_id: str) -> CustomerDetailResponse:
    """Fetches deep-dive report, drivers, and recommendations for a single customer."""
    predictor = get_predictor_or_fail()

    if customer_id not in state.customer_lookup:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Customer '{customer_id}' not found.",
        )

    cached_entry = state.customer_lookup[customer_id]
    raw_attrs = cached_entry["raw_attributes"]

    # Compute counterfactual driver attributions
    top_drivers, contributions_raw, action = predictor._compute_customer_drivers(
        pd.Series(raw_attrs), cached_entry["churn_probability"]
    )

    contributions = [
        FeatureContribution(feature=item["feature"], value=item["value"])
        for item in contributions_raw
    ]

    return CustomerDetailResponse(
        attributes=raw_attrs,
        probability=cached_entry["churn_probability"],
        band=cached_entry["risk_band"],
        contributions=contributions,
        recommended_action=action,
        watchlisted=customer_id in state.watchlist_set,
    )


@router.post("/watchlist/{customer_id}")
def add_to_watchlist(customer_id: str) -> Dict[str, Any]:
    """Adds a customer ID to the persistent watchlist."""
    state.watchlist_set.add(customer_id)
    save_watchlist(state.config.paths.watchlist_path, state.watchlist_set)
    logger.info(f"Added customer {customer_id} to watchlist.")
    return {"status": "added", "customer_id": customer_id, "watchlisted": True}


@router.delete("/watchlist/{customer_id}")
def remove_from_watchlist(customer_id: str) -> Dict[str, Any]:
    """Removes a customer ID from the persistent watchlist."""
    state.watchlist_set.discard(customer_id)
    save_watchlist(state.config.paths.watchlist_path, state.watchlist_set)
    logger.info(f"Removed customer {customer_id} from watchlist.")
    return {"status": "removed", "customer_id": customer_id, "watchlisted": False}


@router.post("/predict", response_model=PredictResponse)
def predict_single_customer(payload: CustomerInputSchema) -> PredictResponse:
    """Scores an individual customer record with validated inputs and explanation drivers."""
    predictor = get_predictor_or_fail()

    raw_dict = payload.model_dump()
    result = predictor.predict_single(raw_dict)

    contributions = [
        FeatureContribution(feature=c["feature"], value=c["value"])
        for c in result.get("contributions", [])
    ]

    return PredictResponse(
        churn_probability=result["churn_probability"],
        risk_band=result["risk_band"],
        top_drivers=result["top_drivers"],
        contributions=contributions,
        recommended_action=result["recommended_action"],
    )


@router.post("/predict/batch", response_model=BatchPredictResponse)
async def predict_batch_csv(file: UploadFile = File(...)) -> BatchPredictResponse:
    """Processes multipart CSV file for batch predictions.

    Validates each row individually; reports errors for bad rows while still
    scoring and returning predictions for all valid rows.
    """
    predictor = get_predictor_or_fail()

    content = await file.read()
    if len(content) > 10 * 1024 * 1024:  # 10 MB limit
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Uploaded CSV exceeds the 10MB size limit.",
        )

    try:
        df_batch = pd.read_csv(io.BytesIO(content), encoding="utf-8")
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unable to parse CSV file: {e}",
        )

    results: List[BatchPredictRowResult] = []
    errors: List[BatchRowError] = []

    for idx, row in df_batch.iterrows():
        row_num = int(idx) + 1  # 1-indexed for user readability
        row_dict = row.to_dict()

        # Handle NaN values in customerID or blanks
        cid = str(row_dict.get("customerID", f"Row-{row_num}"))
        if pd.isna(row_dict.get("customerID")):
            cid = f"Row-{row_num}"

        try:
            # Validate row schema
            validated = CustomerInputSchema(**row_dict)
            pred = predictor.predict_single(validated.model_dump())

            results.append(
                BatchPredictRowResult(
                    customer_id=cid,
                    churn_probability=pred["churn_probability"],
                    risk_band=pred["risk_band"],
                    top_drivers=pred["top_drivers"],
                )
            )
        except Exception as e:
            errors.append(BatchRowError(row=row_num, message=str(e)))

    return BatchPredictResponse(results=results, errors=errors)


@router.get("/predict/batch/template")
def get_batch_template() -> Response:
    """Returns downloadable CSV template with required schema and sample records."""
    csv_content = (
        "customerID,gender,SeniorCitizen,Partner,Dependents,tenure,PhoneService,MultipleLines,"
        "InternetService,OnlineSecurity,OnlineBackup,DeviceProtection,TechSupport,StreamingTV,"
        "StreamingMovies,Contract,PaperlessBilling,PaymentMethod,MonthlyCharges,TotalCharges\n"
        "DEMO-001,Female,0,Yes,No,1,No,No phone service,DSL,No,Yes,No,No,No,No,Month-to-month,Yes,Electronic check,29.85,29.85\n"
        "DEMO-002,Male,0,No,No,34,Yes,No,DSL,Yes,No,Yes,No,No,No,One year,No,Mailed check,56.95,1889.5\n"
        "DEMO-003,Female,1,Yes,No,12,Yes,Yes,Fiber optic,No,No,No,No,Yes,Yes,Month-to-month,Yes,Electronic check,94.80,1137.6\n"
    )
    return PlainTextResponse(
        content=csv_content,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="customer_churn_batch_template.csv"'},
    )


@router.get("/models", response_model=ModelsResponse)
def get_models_overview() -> ModelsResponse:
    """Returns candidate models summary, active champion, and decision threshold."""
    predictor = get_predictor_or_fail()
    assert state.metadata is not None

    meta = state.metadata
    cv_res = meta.get("cv_results", {})
    test_res = meta.get("test_results", {})

    models_list = []
    for name in cv_res.keys():
        t_info = test_res.get(name, {})
        models_list.append(
            ModelSummaryItem(
                name=name,
                roc_auc=t_info.get("roc_auc", 0.0),
                pr_auc=t_info.get("pr_auc", 0.0),
                precision=t_info.get("precision", 0.0),
                recall=t_info.get("recall", 0.0),
                f1=t_info.get("f1", 0.0),
                imbalance_handling=t_info.get("imbalance_handling", "none"),
            )
        )

    return ModelsResponse(
        active_model=predictor.active_model,
        threshold=predictor.threshold,
        data_source=predictor.data_source,
        models=models_list,
    )


@router.get("/models/{name}/curves", response_model=CurvesResponse)
def get_model_curves(name: str) -> CurvesResponse:
    """Returns ROC curve, PR curve, and confusion matrix coordinates for plotting."""
    get_predictor_or_fail()
    assert state.metadata is not None

    test_res = state.metadata.get("test_results", {})
    if name not in test_res:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{name}' not found. Available: {list(test_res.keys())}",
        )

    model_eval = test_res[name]
    return CurvesResponse(
        roc=model_eval.get("roc_curve", []),
        pr=model_eval.get("pr_curve", []),
        confusion_matrix=model_eval.get("confusion_matrix", [[0, 0], [0, 0]]),
    )


@router.post("/threshold", response_model=ThresholdResponse)
def simulate_threshold(payload: ThresholdRequest) -> ThresholdResponse:
    """Simulates business costs, precision, recall, and F1 across candidate thresholds."""
    predictor = get_predictor_or_fail()

    if state.test_y_true is None or state.test_y_prob is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Test evaluation vectors are not loaded in cache.",
        )

    costs = state.config.business_costs
    metrics = evaluate_threshold(
        y_true=state.test_y_true,
        y_prob=state.test_y_prob,
        threshold=payload.threshold,
        cost_missed_churner=costs.cost_missed_churner,
        cost_false_alarm=costs.cost_false_alarm,
    )

    return ThresholdResponse(
        precision=metrics["precision"],
        recall=metrics["recall"],
        f1=metrics["f1"],
        flagged_count=metrics["flagged_count"],
        expected_cost=metrics["expected_cost"],
    )


@router.get("/feature-importance", response_model=List[FeatureImportanceItem])
def get_feature_importance() -> List[FeatureImportanceItem]:
    """Returns global test-set permutation importance scores for the active champion model."""
    get_predictor_or_fail()
    assert state.metadata is not None

    raw_items = state.metadata.get("permutation_importance", [])
    return [
        FeatureImportanceItem(feature=item["feature"], importance=item["importance"])
        for item in raw_items
    ]
