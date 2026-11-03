# Customer Churn Prediction Platform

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
│   │   ├── data/                # loader, validator, cleaner, synthetic fallback
│   │   ├── features/            # engineering (safe ratios, life-cycle bins), preprocess
│   │   ├── models/              # registry, trainer (CV & threshold), evaluator, predictor
│   │   ├── utils/               # @timed decorator and atomic file writing
│   │   └── cli.py               # train | evaluate | predict CLI
│   ├── app/                     # FastAPI REST API
│   │   ├── main.py              # Lifespan startup cache and CORS
│   │   ├── routes.py            # 12 endpoints
│   │   ├── schemas.py           # Pydantic v2 schemas
│   │   └── errors.py            # Per-field 422 error mapper
│   ├── tests/                   # 27 pytest integration & unit tests
│   └── requirements.txt         # Pinned backend dependencies
├── frontend/                    # React + Vite application
│   ├── src/
│   │   ├── api/client.js        # Backend API client
│   │   ├── styles/tokens.css    # Neo-brutalist CSS variables
│   │   ├── components/          # AppShell, Navigation, CustomerCard, Gauge, etc.
│   │   ├── pages/               # Overview, Customers, CustomerDetail, Predict, Models
│   │   └── App.jsx              # React Router setup
│   └── package.json
├── docs/
│   ├── DECISIONS.md             # 20 documented decisions (Decision / Why / Alternative)
│   └── ARCHITECTURE.md          # Data-flow diagram, module breakdown, 12 viva Q&As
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
Runs all 27 unit and API integration tests:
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

**Terminal 1 (Backend API):**
```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
*API Documentation available at: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)*

**Terminal 2 (Frontend):**
```powershell
cd frontend
npm run dev
```
*Open application in browser at: [http://localhost:5173](http://localhost:5173)*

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

*(See [docs/DECISIONS.md](file:///c:/Users/NIZMA/Desktop/churn_platform/docs/DECISIONS.md) for complete details on all 20 architectural decisions).*

---

## 9. System Limitations

- **Cross-Sectional Data:** The dataset is a static snapshot lacking historical billing events or timestamp sequences.
- **Single-Company Catalog:** Dynamics reflect a single carrier's pricing structure and may not generalize to different subscription markets.
- **Cost Matrix Dependency:** Threshold optimization assumes static financial penalties ($300 vs $50); altering marketing retention budgets requires recalculating the optimal cutoff.

---

## 10. AI Assistance Disclosure

This project was developed with the assistance of Antigravity AI. The author reviewed, tested, and verified every software module, machine learning algorithm, and visual interface component, and can explain and defend every design decision, equation, and line of code during a viva.
