# System Architecture & Viva Reference

This document describes the end-to-end architecture, module responsibilities, data flows, API inventory, and technical viva Q&As for the Customer Churn Prediction Platform.

---

## 1. High-Level Architecture & Data Flow

The platform strictly separates **offline training** (CLI writes to `models/` and `reports/`) from **online serving** (FastAPI API is read-only for `models/` and `reports/`).

```text
                       OFFLINE TRAINING (CLI: python -m churn.cli train)
  data/raw/telco_churn.csv ──▶ validator ──▶ cleaner ──▶ engineer_features
                                                                │
                                        split_train_test (seed=42, test_size=0.2, stratify=y)
                                           ├── 80% Train ──▶ 5-Fold Stratified CV ──▶ Select Champion (PR-AUC)
                                           │                  └── 20% Val Carve ──▶ Tune Threshold (tau=0.250)
                                           └── 20% Test  ──▶ One-Time Evaluation + Permutation Importance
                                                                │
                                                  atomic_write ─┴─▶ models/model.joblib & models/metadata.json
                                                                    reports/metrics.json & reports/pipeline.log

  ────────────────────────────────────────────────────────────────────────────────────────────────────

                       ONLINE SERVING (FastAPI + React + Docker/Nginx)
  Browser (http://localhost:8080 or :5173)
     │
     ├── Nginx / Vite Proxy (/api/* ──▶ backend:8000/api/*)
     │
     └── FastAPI Lifespan Startup (read-only)
           ├── Loads models/model.joblib (forces n_jobs=1 at prediction time) & models/metadata.json
           ├── Pre-scores all 7,043 accounts into in-memory customer_cache / customer_lookup
           ├── Reproduces split_train_test -> caches train_raw_df, train_df, test_df, test_y_true, test_y_prob
           └── Sanity-checks test ROC-AUC & PR-AUC against reports/metrics.json (tolerance 1e-4)
                 │
                 ├── GET  /api/health                  (async, instant, independent of scoring)
                 ├── GET  /api/overview                (cohort KPIs & distributions from cache)
                 ├── GET  /api/customers               (filtered/paginated cohort explorer)
                 ├── GET  /api/customers/{id}          (single customer counterfactual driver chart)
                 ├── POST /api/predict                 (single-pass [row + variants] predict_proba)
                 ├── POST /api/predict/batch           (vectorized validation + single-pass scoring + PSI drift)
                 ├── GET  /api/insights/lift           (held-out test decile lift & cumulative gain)
                 ├── POST /api/planner & /export       (expected_net ranking + random + held-out backtest)
                 └── POST /api/what-if & /scenarios    (consistent scenario simulation reusing _score_dataframe)
```

---

## 2. Module Breakdown

### ML Core (`backend/src/churn/`)
- `config.py`: Loads `configs/config.yaml` into immutable frozen dataclasses (`PathsConfig`, `SplitConfig`, `BusinessCostsConfig`, `ModelParamsConfig`).
- `data/loader.py`: Ingests `telco_churn.csv` with CRLF support and deterministic synthetic fallback.
- `data/validator.py`:
  - `validate_dataframe`: Full-dataset schema validation for CLI training.
  - `validate_batch_rows`: Vectorized column-wise boolean mask validation for uploaded CSVs (checks required columns, allowed categories, and numeric bounds without per-row loops over valid rows).
- `data/cleaner.py`: Imputes tenure-0 blank `TotalCharges` as `0.0`, normalizes `"No internet service"` / `"No phone service"` to `"No"`, maps `SeniorCitizen` to `"Yes"` / `"No"`, and supports `drop_duplicates=False` so batch rows keep 1-to-1 alignment.
- `features/engineering.py`: Derives 4 leak-free features (`tenure_group`, `num_addon_services`, `avg_charge_per_tenure_month`, `high_risk_combo`).
- `features/preprocess.py`: `ColumnTransformer` (`StandardScaler` for numeric features, `OneHotEncoder(handle_unknown="ignore")` for categorical features).
- `models/trainer.py`:
  - `split_train_test`: Canonical shared stratified train/test split reused by training, Stage 1 lift, Stage 2 backtesting, and Stage 4 drift reference.
  - `train_pipeline`: Runs 5-fold stratified CV, threshold optimization, test evaluation, permutation importance, and atomic serialization.
- `models/evaluator.py`: `evaluate_predictions`, `evaluate_threshold`, `tune_threshold`, `verify_test_metrics_match`, and `compute_lift_and_gain`.
- `models/predictor.py`: `ChurnPredictor` loads the serialized pipeline, forces `n_jobs=1` at inference time, scores single customers + counterfactual driver variants in one DataFrame pass, and batch-scores valid DataFrames in one pass via `_score_dataframe`.

### Domain Services (`backend/src/churn/services/`)
- `planner.py`: Pure functions `compute_expected_net`, `build_retention_plan`, and `_compute_backtest` for budget-constrained ROI planning, analytical random outreach comparison, and held-out true-label backtesting.
- `what_if.py`: `get_applicable_scenarios`, `validate_what_if_scenario`, and `run_what_if_simulation` enforcing domain/cross-field consistency (`InternetService="No"` vs. add-ons) and scoring `[baseline, scenario]` through `ChurnPredictor._score_dataframe`.
- `data_quality.py`: `compute_numeric_psi`, `compute_categorical_psi`, and `build_data_quality_report` computing upload schema checks and 19-feature PSI drift against the training reference split (`>= 30` valid rows required for PSI).

### FastAPI Backend (`backend/app/`)
- `main.py`: FastAPI application factory with CORS and read-only stdout logging (`setup_logging(enable_file_logging=False)`).
- `routes.py`: All 17 REST endpoints; offloads synchronous batch DataFrame scoring via `run_in_threadpool` so `async def /api/health` never blocks.
- `schemas.py` & `errors.py`: Pydantic v2 contracts and structured per-field HTTP 422 handlers.

### React Frontend (`frontend/src/`)
- `api/client.js`: Centralized `fetch` client with a 15-second `AbortController` timeout.
- `components/Navigation.jsx`: `AppShell`, `TopBar`, 5-item `Sidebar` (`Overview`, `Customers`, `Predict`, `Planner`, `Models`), and `StatusStrip`.
- `components/WhatIfPanel.jsx`: Shared What-If scenario simulator embedded in both `CustomerDetail` and `Predict`.
- `pages/`: `Overview.jsx`, `Customers.jsx`, `CustomerDetail.jsx`, `Predict.jsx`, `Planner.jsx`, `Models.jsx`.

---

## 3. API Endpoint Inventory

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Instant non-blocking health check (`status`, `version`). |
| `GET` | `/api/overview` | Cohort KPIs, churn breakdowns, risk histogram, and data source. |
| `GET` | `/api/customers` | Paginated, searchable, filterable customer risk list. |
| `GET` | `/api/customers/{id}` | Customer profile, counterfactual driver chart, and recommendation. |
| `POST`/`DELETE` | `/api/watchlist/{id}` | Add/remove customer from `data/watchlist.json`. |
| `POST` | `/api/predict` | Score one customer and compute top-3 drivers in a single pass. |
| `POST` | `/api/predict/batch` | Vectorized batch scoring (`<= 5,000` rows, `<= 10 MB`) + `data_quality` PSI report. |
| `GET` | `/api/predict/batch/template` | Download sample CSV schema template. |
| `GET` | `/api/models` | Candidate models summary, active champion, and tuned threshold. |
| `GET` | `/api/models/{name}/curves` | ROC curve, PR curve, and confusion matrix for a model. |
| `POST` | `/api/threshold` | Live threshold cost simulation on held-out test vectors. |
| `GET` | `/api/feature-importance` | Held-out test permutation importance ranking. |
| `GET` | `/api/insights/lift` | Held-out test decile lift and cumulative gain curve (`n_test = 1,409`). |
| `POST` | `/api/planner` | Budget-constrained retention plan, random baseline, and held-out backtest. |
| `POST` | `/api/planner/export` | Download CSV of all selected retention plan customers. |
| `POST` | `/api/what-if` | Counterfactual scenario scoring with consistency validation. |
| `GET` | `/api/what-if/scenarios` | Applicable one-click What-If scenarios for a customer profile. |

---

## 4. Viva Questions & Answers (New Architecture & Decision Features)

1. **What is the difference between Lift / Cumulative Gain and ROC-AUC, and why do we show both?**
   - **Answer:** ROC-AUC summarizes ranking separation across *all* possible thresholds (`0` to `1`) in a single number (`0.8456`), treating every rank equally. Decile Lift and Cumulative Gain translate that ranking into an operational targeting curve: *"If our marketing team can only contact the top 20% highest-risk customers, we capture `50.53%` of all churners (`2.52x` better than random outreach)."*

2. **How does the Retention ROI Planner compute expected net value, and why not just rank by churn probability?**
   - **Answer:** It computes $\text{expected\_net}_i = (p_i \times \text{success\_rate} \times \text{MonthlyCharges}_i \times \text{retained\_months}) - \text{offer\_cost}$ and contacts only the top $\lfloor \text{budget} / \text{offer\_cost} \rfloor$ customers with $\text{expected\_net}_i > 0$. Ranking solely by churn probability ignores customer revenue (`MonthlyCharges`): saving a \$20/month customer with a \$50 offer loses money, whereas ranking by `expected_net` maximizes net profit per campaign dollar.

3. **Why is the Planner's held-out backtest more honest than the full-cohort projection?**
   - **Answer:** Two reasons: (a) the full 7,043-customer cohort includes the 80% training split (`5,634` rows) the Random Forest fit on, where predicted probabilities can be optimistically sharp; and (b) the full-cohort projection sums predicted probabilities $p_i$, whereas the held-out backtest ranks the unseen 1,409 test customers by predicted probability and scores the same contact fraction against their **actual ground-truth `Churn` outcomes**.

4. **Why do we state that model probabilities are uncalibrated scores rather than calibrated chances?**
   - **Answer:** Our champion `RandomForestClassifier` is trained with `class_weight="balanced"`, which intentionally upweights minority churn observations during tree splitting and leaf probability voting. That boosts minority-class ranking and recall, but shifts raw `predict_proba` outputs upward relative to true empirical frequencies (`26.54%` base rate) because no post-hoc Platt scaling or isotonic calibration was applied.

5. **What does PSI (Population Stability Index) measure, and what do its thresholds mean?**
   - **Answer:** PSI measures distribution shift between the training reference split (`expected` proportion $p_{\text{ref}}$) and an uploaded batch (`actual` proportion $p_{\text{cur}}$) using $\text{PSI} = \sum (p_{\text{cur}} - p_{\text{ref}}) \ln(p_{\text{cur}} / p_{\text{ref}})$ over reference decile bins (numeric) or smoothed category proportions (categorical). Standard industry thresholds flag `< 0.10` as **stable**, `0.10–0.25` as **moderate shift** (monitor), and `> 0.25` as **significant shift** (alert—model scores may be unreliable). We skip PSI below 30 valid rows because sparse histograms produce noisy estimates.

6. **Why does the What-If simulator warn that changes are not causal?**
   - **Answer:** The model learned correlations from static cross-sectional observations—for instance, customers on `One year` contracts historically churned less than `Month-to-month` customers because loyal customers self-select into annual plans. Flipping `Contract` in a feature vector shows how the *model's score* changes for a profile with that attribute; it does **not** prove that offering an annual contract will causally prevent that individual customer from leaving (which requires randomized A/B testing or uplift modeling).

7. **In What-If simulation, why does `TotalCharges` stay unchanged and why do invalid service bundles return HTTP 422?**
   - **Answer:** `TotalCharges` represents cumulative historical payments already billed to the account—changing a customer's plan today cannot rewrite past invoices, so keeping `TotalCharges` fixed (and documenting that in `warnings`) avoids fabricating synthetic billing history while still recomputing `tenure_group`, `num_addon_services`, `avg_charge_per_tenure_month`, and `high_risk_combo`. Cross-field validation rejects impossible bundles (e.g., `InternetService="No"` with `TechSupport="Yes"`) with HTTP 422 so the model is never scored on out-of-manifold inputs.

8. **How did Stage 0 eliminate the batch upload hang and keep `/api/health` instant?**
   - **Answer:** Previously, `/api/predict/batch` looped row-by-row with Pydantic validation, `clean_data` (with `@timed` INFO logs), and `predict_proba` (with `n_jobs=-1` spawning joblib pools), all inside an `async def` handler that blocked the asyncio event loop (~97s for 500 rows). We replaced the loop with vectorized column-mask validation (`validate_batch_rows`), ran `clean_data`, `engineer_features`, and `predict_proba` once on the valid DataFrame, set `n_jobs=1` at inference time, offloaded batch CPU work via `run_in_threadpool`, and made `/api/health` `async def`—cutting 5,000-row batch latency to ~0.11s while keeping `/api/health` at ~1ms.

9. **Why is a single `split_train_test` function shared across training, Lift, Planner backtest, and Drift?**
   - **Answer:** Any mismatch in random seed, `test_size`, stratification, or row ordering between training and evaluation would leak training observations into the Lift/backtest metrics or corrupt the Drift reference baseline. Centralizing `split_train_test` in `churn.models.trainer` and asserting a `1e-4` ROC-AUC / PR-AUC match against `reports/metrics.json` at API startup guarantees exact split fidelity without storing extra artifacts.

10. **How do the Docker multi-stage build and GitHub Actions CI pipeline work?**
    - **Answer:** `.dockerignore` excludes `.venv`, `node_modules`, and host `models/`. `backend/Dockerfile` (`python:3.12-slim`) installs pinned requirements, copies `configs/`, `data/`, and `backend/`, trains its own model at build time (`python -m churn.cli train`), and serves Uvicorn with `--app-dir backend`. `frontend/Dockerfile` builds the Vite bundle in `node:20-alpine` and copies `dist/` into `nginx:1.27-alpine`, which serves port `80` (mapped to `8080`) and proxies `/api/` to `backend:8000`. `docker-compose.yml` wires both with `/api/health` healthchecks. On every push/PR, `.github/workflows/ci.yml` runs three cached jobs: `backend` (train + `pytest`), `frontend` (`npm ci` + `lint` + `build`), and `docker` (verifies both image builds).
