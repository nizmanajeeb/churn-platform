# Customer Churn Prediction Platform

[![CI](https://github.com/nizmanajeeb/churn-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/nizmanajeeb/churn-platform/actions/workflows/ci.yml)

A full-stack, production-grade machine learning platform for predicting telecommunications customer churn, diagnosing risk drivers, and prescribing retention interventions. Built with a Python ML pipeline (scikit-learn), a FastAPI backend, and an editorial neo-brutalist React frontend.

---

## 1. Problem Statement

Customer churn represents one of the largest revenue leaks in subscription telecom services. In the IBM Telco cohort of 7,043 customers, the historical churn rate is **26.54%** (1,869 churners), placing **$3,626,029.80** in annualized contract value at risk.

Standard machine learning approaches fail in practice due to two primary pitfalls:
1. **Misleading Accuracy Metrics:** Predicting that no customer churns yields **73.46% accuracy for free**, while capturing 0% of churners.
2. **Symmetric Cost Assumptions:** Default 0.50 decision thresholds treat a missed churner the same as a false alarm. In reality, an undetected churner ($300 lost lifetime value) is **$6\times$ more costly** than an unnecessary retention incentive ($50).

This platform solves both challenges by selecting champion models via **Precision-Recall AUC (PR-AUC)** across stratified cross-validation and tuning classification decision thresholds directly to **minimize expected business costs**.

---

## 2. Real Model Performance Benchmarks

All metrics below were computed directly on the real IBM Telco dataset (`7,043` rows, seed `42`, 80/20 train/test split):

| Model Architecture | Class Weighting | 5-Fold CV PR-AUC (Mean $\pm$ Std) | Test Accuracy | Test ROC-AUC | Test PR-AUC | Test Precision (0.50) | Test Recall (0.50) | Test F1 (0.50) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`dummy` (most frequent)** | None | $0.2653 \pm 0.0001$ | $0.7346$ | $0.5000$ | $0.2654$ | $0.0000$ | $0.0000$ | $0.0000$ | Baseline |
| **`logistic_regression_no_weights`** | None | $0.6630 \pm 0.0133$ | $0.8062$ | $0.8425$ | $0.6377$ | $0.6678$ | $0.5080$ | $0.5761$ | Candidate |
| **`logistic_regression`** | Balanced | $0.6622 \pm 0.0130$ | $0.7331$ | $0.8422$ | $0.6359$ | $0.4983$ | $0.7914$ | $0.6116$ | Candidate |
| **`gradient_boosting`** | Balanced | $0.6610 \pm 0.0236$ | $0.7480$ | $0.8378$ | $0.6506$ | $0.5186$ | $0.7754$ | $0.6220$ | Candidate |
| **`random_forest`** | Balanced | **$0.6632 \pm 0.0164$** | $0.7679$ | **$0.8456$** | **$0.6523$** | **$0.5448$** | **$0.7647$** | **$0.6363$** | **CHAMPION** |

### Business Cost-Optimized Threshold: `0.250`
- **Cost Formula:** $\text{Expected Cost} = (\text{False Negatives} \times \$300) + (\text{False Positives} \times \$50)$
- **At Default 0.50 Cutoff:** Caught $286$ churners, missed $88$ churners. Expected business cost = **$\$38,350.00$**.
- **At Optimal 0.250 Cutoff:** Caught **$348$ churners** (Recall increased to **$93.05\%$**), missing only $26$ churners. Expected business cost = **$\$32,050.00$** (Net savings: **$\$6,300.00$** on test set).

---

## 3. Repository Structure

```text
churn-platform/
├── configs/config.yaml          # Hyperparameters, split seeds, and business costs
├── data/
│   ├── raw/telco_churn.csv      # IBM Telco dataset (7,043 rows, 21 columns)
│   └── watchlist.json           # Persistent customer bookmark store
├── models/
│   ├── model.joblib             # Serialized production pipeline
│   └── metadata.json            # Provenance, metrics, curves, and training stats
├── reports/
│   ├── metrics.json             # Evaluated test metrics and CV scores
│   └── pipeline.log             # Consolidated execution log
├── notebooks/
│   └── 01_eda.ipynb             # Executed exploratory analysis with markdown findings
├── backend/
│   ├── src/churn/               # ML core package
│   │   ├── config.py            # YAML -> frozen dataclasses
│   │   ├── exceptions.py        # DataValidationError, ModelNotFoundError, PredictionInputError
│   │   ├── logging_setup.py     # Console & file logging
│   │   ├── data/                # loader, vectorized validator, cleaner, synthetic fallback
│   │   ├── features/            # engineering (safe ratios, life-cycle bins), preprocess
│   │   ├── models/              # registry, trainer (shared split, CV), evaluator (lift), predictor
│   │   ├── services/            # planner (ROI + backtest), what_if, data_quality (PSI drift)
│   │   ├── utils/               # @timed decorator and atomic file writing
│   │   └── cli.py               # train | evaluate | predict CLI
│   ├── app/                     # FastAPI REST API
│   │   ├── main.py              # Lifespan startup cache (read-only logging) and CORS
│   │   ├── routes.py            # 17 endpoints (core + lift, planner, what-if, data quality)
│   │   ├── schemas.py           # Pydantic v2 schemas
│   │   └── errors.py            # Per-field 422 error mapper
│   ├── tests/                   # 48 pytest integration & unit tests
│   ├── Dockerfile               # Python 3.12-slim backend image (trains at build time)
│   └── requirements.txt         # Pinned backend dependencies
├── frontend/                    # React + Vite application
│   ├── src/
│   │   ├── api/client.js        # Backend API client with 15s AbortController timeout
│   │   ├── styles/tokens.css    # Neo-brutalist CSS variables
│   │   ├── components/          # AppShell, Navigation, CustomerCard, WhatIfPanel, Gauge
│   │   ├── pages/               # Overview, Customers, CustomerDetail, Predict, Planner, Models
│   │   └── App.jsx              # React Router setup
│   ├── Dockerfile               # Multi-stage Node build -> Nginx static + /api proxy
│   ├── nginx.conf               # SPA routing + /api reverse proxy config
│   └── package.json
├── .github/workflows/ci.yml     # GitHub Actions CI (backend, frontend, docker builds)
├── docker-compose.yml           # Single-command backend + frontend orchestration
├── .dockerignore
├── docs/
│   ├── DECISIONS.md             # 28 documented decisions (Decision / Why / Alternative)
│   └── ARCHITECTURE.md          # Data-flow diagram, module breakdown, viva Q&As
├── run_all.ps1                  # Single unified PowerShell startup script
├── run_all.bat                  # Single unified Windows batch startup script
└── README.md
```

---

## 4. Setup & Installation

### Prerequisites
- Python 3.12+
- Node.js 18+ and npm

### 1. Python Virtual Environment Setup
```powershell
# Create virtual environment
python -m venv .venv

# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Install pinned dependencies
python -m pip install -r backend/requirements.txt
```

### 2. Frontend Dependencies Setup
```powershell
cd frontend
npm install
cd ..
```

---

## 5. Execution Commands

### Train the Machine Learning Pipeline
Executes data validation, cleaning, feature engineering, 5-fold cross-validation, threshold tuning, and atomic artifact serialization:
```powershell
python -m churn.cli train
```

### Evaluate the Active Model
Displays the performance report and metrics for the active champion:
```powershell
python -m churn.cli evaluate
```

### Generate Batch Predictions via CLI
```powershell
python -m churn.cli predict --input data/raw/telco_churn.csv --output reports/sample_predictions.csv
```

### Run the Pytest Test Suite
Runs all 48 unit and API integration tests:
```powershell
pytest backend/tests/ -v
```

### Execute the EDA Notebook
```powershell
jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --inplace
```

---

## 6. Running the Application

### Option A: Unified Single Script (Recommended)
Starts both the FastAPI backend (`http://127.0.0.1:8000`) and the React frontend (`http://localhost:5173`) concurrently:
```powershell
# In PowerShell:
.\run_all.ps1

# Or in Windows CMD:
.\run_all.bat
```

### Option B: Separate Terminals

**Terminal 1 (Backend API from project root):**
```powershell
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = "backend\src"
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```
*API Documentation available at: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)*

**Terminal 2 (Frontend):**
```powershell
cd frontend
npm run dev
```
*Open application in browser at: [http://localhost:5173](http://localhost:5173)*

### Option C: Run with Docker (Single Command)
Builds and starts both containers (FastAPI backend on port `8000` and Nginx-served React frontend on port `8080`, proxying `/api` to the backend):
```powershell
docker compose up --build
```
- Open the application at [http://localhost:8080](http://localhost:8080).
- Both services include Docker healthchecks against `/api/health`.
- **Build-Time Training & Cross-Platform Metrics Note:** `.dockerignore` excludes the host's `models/` directory so the container never mutates host artifacts. Instead, `backend/Dockerfile` bundles `data/raw/telco_churn.csv` and executes `python -m churn.cli train` at image build time. Because the Linux container and a Windows/macOS host use different underlying OpenBLAS/CPU floating-point kernels (even with pinned `scikit-learn==1.5.1` and `seed=42`), container-trained metrics may differ slightly at the 4th decimal place from the host benchmarks in `models/metadata.json`.

---

## 7. Competition Features

1. **Held-Out Lift & Cumulative Gain (`GET /api/insights/lift`, Models Page)**
   - Ranks the 1,409 held-out test customers by predicted churn probability into 10 deciles (Decile 1 = highest risk) and compares model capture against a random baseline.
   - **Assumptions & Caveats:** Computed exclusively on the held-out 20% test split (`n = 1,409`, `374` churners) using the canonical `split_train_test` function and sanity-checked against `reports/metrics.json` within `1e-4`. Lift measures ranking concentration, not probability calibration.

2. **Retention ROI Planner (`POST /api/planner`, `POST /api/planner/export`, Planner Page)**
   - Ranks customers by `expected_net = (churn_probability * offer_success_rate * MonthlyCharges * retained_months) - offer_cost`, selects up to `floor(budget / offer_cost)` positive-value contacts, compares against an analytical same-count random baseline, and runs a true-label backtest on the held-out test split using the same contact fraction.
   - **Assumptions & Caveats:** Probabilities are uncalibrated model scores, not calibrated survival chances. Full customer-base figures include the 80% training cohort, whereas the held-out backtest uses unseen test customers with real outcomes. Budget, offer cost, save rate, and retained months are user-adjustable assumptions.

3. **Counterfactual What-If Simulator (`POST /api/what-if`, `GET /api/what-if/scenarios`, Customer Detail & Predict Pages)**
   - Lets operators test plan/service changes (and applicable one-click retention scenarios) by re-deriving engineered features (`tenure_group`, `num_addon_services`, `avg_charge_per_tenure_month`, `high_risk_combo`) and scoring baseline vs. scenario together. Enforces cross-field consistency via HTTP 422 (e.g., disallowing `TechSupport="Yes"` when `InternetService="No"`).
   - **Assumptions & Caveats:** `TotalCharges` stays unchanged at its historical baseline value during simulation (documented in response `warnings`). Output shows how the model's score changes based on observational patterns in past data—it does **not** prove causal retention uplift.

4. **Upload Data Quality & PSI Drift Report (`POST /api/predict/batch`, Predict Batch Tab)**
   - Validates uploads via vectorized column masks (5,000-row and 10 MB limits) and attaches a non-blocking `data_quality` report checking missing columns, nulls, out-of-range values, unseen categories, and Population Stability Index (PSI) across the 19 input features against the training split (`< 0.10` stable, `0.10–0.25` moderate, `> 0.25` significant).
   - **Assumptions & Caveats:** Skips PSI when fewer than 30 valid rows are uploaded because small-sample histograms are noisy. Reference statistics come from the in-memory training split reproduced via `split_train_test` without writing new disk artifacts.

---

## 7. Dataset Schema & Cleaning Summary

- **Records:** 7,043 rows, 21 columns. Target: `Churn` (Yes: 1,869, No: 5,174).
- **TotalCharges Imputation:** Exactly 11 customers have blank `TotalCharges` values. All 11 have `tenure == 0`. These represent new signups who have not yet had their first billing cycle. Their accumulated charges are legitimately `$0.00`.
- **Normalization:** `"No phone service"` and `"No internet service"` are normalized to `"No"` across sub-features because service availability is already captured by `PhoneService` and `InternetService`.
- **Demographic Encoding:** `SeniorCitizen` integer (`0`/`1`) is converted to categorical string (`"No"`/`"Yes"`) to prevent continuous numeric scaling.

---

## 8. Key Architectural Decisions

1. **PR-AUC Model Selection:** Chosen over accuracy to prevent majority-class bias.
2. **Economic Threshold Optimization:** Cuts threshold to `0.250` to minimize expected financial loss ($300 missed churner vs $50 false alarm).
3. **Model-Agnostic Feature Attributions:** Explains customer predictions by comparing against training cohort median/mode without complex SHAP dependencies.
4. **In-Memory Lifespan Pre-Scoring:** Pre-scores all 7,043 customers once at FastAPI boot for sub-5ms query response times.
5. **Neo-Brutalist Design Language:** Pure CSS tokens, Space Mono monospace typography, 2px solid borders, and zero gradients.


---

## 9. System Limitations

- **Cross-Sectional Data:** The dataset is a static snapshot lacking historical billing events or timestamp sequences.
- **Single-Company Catalog:** Dynamics reflect a single carrier's pricing structure and may not generalize to different subscription markets.
- **Cost Matrix Dependency:** Threshold optimization assumes static financial penalties ($300 vs $50); altering marketing retention budgets requires recalculating the optimal cutoff.

---

## 10. AI Assistance Disclosure

This project was developed with the assistance of Antigravity AI. The author reviewed, tested, and verified every software module, machine learning algorithm, and visual interface component, and can explain and defend every design decision, equation, and line of code during a viva.
