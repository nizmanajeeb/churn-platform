# Architectural & Implementation Decisions

This document records the foundational technical and design decisions made throughout the project lifecycle. Entries follow the format: **Decision / Why / Alternative considered**.

---

## Stage 1: Data & Machine Learning Pipeline

### 1. TotalCharges Imputation Strategy for Tenure-0 Customers
- **Decision:** Impute the 11 blank `TotalCharges` values with `0.0`.
- **Why:** In-depth exploratory analysis revealed that all 11 records belong exclusively to customers with `tenure == 0`. These represent newly enrolled customers whose first monthly billing cycle has not yet closed; therefore, their cumulative billed charges to date are legitimately `$0.00`.
- **Alternative considered:** Dropping rows (would introduce survivorship bias against newly acquired accounts) or mean/median imputation (would introduce data leakage and inject a non-zero charge for accounts that have existed for zero months).

### 2. Redundant Category Normalization
- **Decision:** Normalize `"No phone service"` and `"No internet service"` to `"No"` across all individual feature service columns (`MultipleLines`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`).
- **Why:** The base availability of internet or phone service is already captured by `InternetService` and `PhoneService`. Keeping redundant `"No service"` levels creates collinear one-hot columns and increases feature dimensionality without adding new mutual information.
- **Alternative considered:** Keeping 3 distinct levels for each add-on feature.

### 3. Senior Citizen Representation as Categorical
- **Decision:** Convert `SeniorCitizen` from numeric integer (`0`/`1`) to string category (`"No"`/`"Yes"`) and process through one-hot encoding.
- **Why:** Demographic status is a nominal categorical attribute, not a continuous or ordinal numerical quantity. Passing it to `StandardScaler` would distort euclidean distances and falsely imply interval scaling.
- **Alternative considered:** Leaving as numeric `0`/`1` and scaling alongside tenure and charges.

### 4. Champion Model Selection Metric: Cross-Validated PR-AUC
- **Decision:** Select the production champion model based on mean Precision-Recall AUC (PR-AUC / Average Precision) across 5-fold Stratified Cross-Validation on training data.
- **Why:** Telco churn exhibits a 26.5% minority positive rate. Standard accuracy is deceptive: a dummy classifier predicting the majority class achieves ~73.5% accuracy for free with 0.0 recall and 0.0 F1. PR-AUC focuses on precision and recall trade-offs across the minority class without being inflated by true negatives.
- **Alternative considered:** Accuracy (misleading on imbalanced datasets) or ROC-AUC (can be overly optimistic when the negative class dominates).

### 5. Imbalance Handling via Cost-Sensitive Loss Weighting
- **Decision:** Apply `class_weight="balanced"` to candidate estimators (Logistic Regression, Random Forest, HistGradientBoosting) and evaluate an unweighted baseline (`logistic_regression_no_weights`) for direct comparison. No synthetic oversampling (SMOTE).
- **Why:** Synthetic oversampling (SMOTE) generates artificial points in feature space that can cross discrete categorical boundaries and produce unrealistic synthetic customer profiles. Algorithmic class weighting transparently adjusts the loss gradient penalty for minority misclassifications.
- **Alternative considered:** SMOTE, ADASYN, or Random Under-Sampling.

### 6. Business Cost-Based Classification Threshold Optimization
- **Decision:** Optimize the classification threshold on a dedicated validation split carved from training data using explicit business economics:
  $$\text{Expected Cost} = (\text{False Negatives} \times \$300) + (\text{False Positives} \times \$50)$$
- **Why:** The default 0.5 cutoff assumes false positives and false negatives carry identical business consequences. In telecommunications, losing an undetected churner ($300 lost lifetime value) is 6x more severe than extending an unnecessary retention incentive ($50 cost). Minimizing expected cost drives the threshold to ~0.250, boosting recall to >93%.
- **Alternative considered:** Static default threshold of 0.50 or maximizing F1 score (which assumes equal financial weighting for precision and recall).

### 7. Feature Engineering Design
- **Decision:** Engineer 4 specific domain features: `tenure_group`, `num_addon_services`, `avg_charge_per_tenure_month` (with safe fallback for tenure 0), and `high_risk_combo` (`Month-to-month` + `Fiber optic`).
- **Why:** Every feature is deterministically computable from inputs known strictly at prediction time, ensuring zero future information leakage.
- **Alternative considered:** Target encoding (prone to severe leakage across folds) or high-degree polynomial feature interactions.

### 8. Explainability via Model-Agnostic Counterfactual Deltas
- **Decision:** Explain individual customer predictions by substituting candidate features with the training cohort's median (numeric) or mode (categorical) and measuring the marginal probability delta.
- **Why:** Highly intuitive, computationally instantaneous, and transparent for viva defense. It produces human-readable explanations like `"Month-to-month contract (+18%)"` without relying on complex external dependencies or approximation heuristics.
- **Alternative considered:** SHAP (heavy dependencies, slower runtime, difficult for a student to defend line-by-line during a viva).

### 9. Atomic Artifact Serialization
- **Decision:** Use an `atomic_write` context manager that serializes to a temporary PID-tagged sibling file before invoking atomic `os.replace`.
- **Why:** Eliminates the risk of corrupted, zero-byte, or partial files if a process is interrupted during model serialization.
- **Alternative considered:** Standard direct file writing (`joblib.dump` / `json.dump`).

---

## Stage 2: Backend API (FastAPI)

### 10. In-Memory Pre-Scoring and Caching at Lifespan Startup
- **Decision:** Score all 7,043 customers once during application lifespan startup and retain an indexed in-memory cache for customer exploration, filtering, sorting, and overview aggregations.
- **Why:** Delivers sub-5ms HTTP response times for UI customer searches, contract filters, risk tabs, and pagination without requiring an external database or re-running model inference on each request.
- **Alternative considered:** Scoring on-the-fly per HTTP request (unnecessary CPU overhead and 50–200ms latency).

### 11. Refusal to Silently Auto-Train Missing Models
- **Decision:** If model artifacts are missing at API boot, log a warning and return HTTP 503 `ModelNotFoundError` with an actionable prompt (`Please run python -m churn.cli train`) rather than silently auto-training.
- **Why:** Training takes significant time and resources; running it silently inside an API server process creates race conditions, blocks port binding, and obscures model provenance.
- **Alternative considered:** Silently kicking off background training on startup.

### 12. Economic Risk Band Threshold Derivation
- **Decision:** Categorize customer churn risk into three bands tied directly to the cost-optimized decision threshold ($\tau$):
  - **High Risk:** $\text{Probability} \ge \tau$ (requires immediate proactive intervention)
  - **Medium Risk:** $\tau \times 0.5 \le \text{Probability} < \tau$ (early warning buffer)
  - **Low Risk:** $\text{Probability} < \tau \times 0.5$ (healthy account)
- **Why:** Anchoring risk bands to the economically optimal threshold ensures that retention operations align directly with business trade-offs rather than arbitrary symmetric percentiles (like 33% / 66%).
- **Alternative considered:** Fixed arbitrary thresholds (e.g. 0.33 / 0.66).

### 13. Per-Field HTTP 422 Error Formatting
- **Decision:** Global exception handler transforms Pydantic's `RequestValidationError` into a structured list of per-field error messages (`{"errors": [{"field": "gender", "message": "..."}]}`).
- **Why:** Allows frontend form fields to immediately map and display orange-bordered validation error boxes beside the exact input controls.
- **Alternative considered:** Generic HTTP 400 with a monolithic raw text error message.

### 14. Non-Blocking Row-Level Batch CSV Processing
- **Decision:** In `/api/predict/batch`, validate and score each row in isolation; collect malformed rows into an `errors: [{"row": n, "message": "..."}]` array while scoring all valid rows in `results`.
- **Why:** In enterprise workflows, a single corrupt line in a 1,000-line CSV upload should not abort scoring for the other 999 valid accounts.
- **Alternative considered:** Aborting the entire batch with HTTP 422 if any single row contains an error.

### 15. Zero-Database JSON Watchlist
- **Decision:** Store customer watchlist bookmarks in a plain JSON file (`data/watchlist.json`) backed by an in-memory set.
- **Why:** Zero database dependencies (no SQLite or Postgres required), atomic persistence across restarts, and trivial to defend in a viva.
- **Alternative considered:** In-memory only (lost on reboot) or relational SQLite database.

### 16. Revenue at Risk Definition
- **Decision:** Compute `revenue_at_risk` as $\sum (\text{MonthlyCharges} \times 12)$ for all customers classified into the `High` risk band.
- **Why:** Accurately reflects the annualized recurring contract revenue under imminent threat of departure, providing executive stakeholders with an actionable financial KPI.
- **Alternative considered:** Monthly total charges sum or expected value probability weighting.

---

## Stage 3: Frontend (React + Vite, Plain CSS Tokens, Recharts)

### 17. Neo-Brutalist-Lite Editorial Design Language
- **Decision:** Build a custom design system based entirely on CSS custom properties (`--bg-page: #E9DCC3`, `--surface: #FBEBD0`, `--accent-yellow: #F9DC3A`, `--accent-orange: #F26B21`, `--ink: #1A1A1A`), 2px solid ink borders, hard button offsets (`3px 3px 0 #1A1A1A`), monospace typography (Space Mono / IBM Plex Mono), tabular numerals, and zero gradients/drop-shadows.
- **Why:** Implements the warm retro-modern editorial aesthetic specified in the design brief without external UI kit bloat, providing maximum layout control and clarity for viva defense.
- **Alternative considered:** Tailwind CSS or prepackaged UI libraries (Material UI, Chakra UI, Ant Design).

### 18. Zero-Mock Real Backend Integration
- **Decision:** Connect all frontend pages and controls exclusively to the live FastAPI backend via `src/api/client.js` with a Vite reverse proxy configuration (`/api -> http://127.0.0.1:8000`).
- **Why:** Guarantees that every displayed metric, KPI card, chart point, customer record, and threshold simulation is computed dynamically from the live ML pipeline.
- **Alternative considered:** Mock fixture data or client-side synthetic simulations.

### 19. Dynamically Derived Analytical Takeaways
- **Decision:** Compute one-line analytical summary takeaways directly from API response numbers below every chart on the Overview dashboard.
- **Why:** Translates statistical visual distributions into actionable executive business insights (e.g. Month-to-month contracts having 15x higher churn risk than 2-year contracts).
- **Alternative considered:** Static, hardcoded text blurbs.

### 20. Counterfactual Risk Shift Visualization
- **Decision:** Represent individual customer feature attributions as a bi-directional horizontal bar chart in Recharts, color-coding positive risk drivers in orange and negative risk drivers in solid ink.
- **Why:** Delivers intuitive model explainability by showing how specific attributes shifted the customer's churn risk relative to the cohort baseline without requiring black-box SHAP graphs.
- **Alternative considered:** Opaque force-directed plots or SHAP summary waterfalls.

---

## Stage 0 (Hardening): Speed, Vectorized Validation, and Read-Only Inference

### 21. Vectorized Batch Validation & Single-Pass Pipeline Inference
- **Decision:** Validate uploaded batch CSVs via column-wise NumPy/pandas boolean masks (`validate_batch_rows`), filter out invalid rows, and run `clean_data(drop_duplicates=False)`, `engineer_features`, and `predict_proba` once across the full valid DataFrame (returning `customer_id`, `churn_probability`, and `risk_band` only). For single predictions, pack the customer row and all counterfactual variants into one DataFrame so `predict_proba` runs once per request, and force `n_jobs=1` on loaded classifiers at prediction time.
- **Why:** Running Pydantic validation, `clean_data`, and `predict_proba` inside a per-row loop (plus `@timed` INFO logs and joblib `n_jobs=-1` worker pool spawns) turned a 500-row upload into ~97s and blocked the async event loop. Vectorizing validation and batching `predict_proba` cuts 5,000-row scoring to under 1 second, while offloading batch execution via `run_in_threadpool` keeps `async def /api/health` instantaneous.
- **Alternative considered:** Increasing Uvicorn worker count (masks per-row inefficiency and multiplies memory usage for the cached 7,043-customer cohort) or dropping row-level error reporting (hurts usability when a single malformed row appears in a bulk CSV).

### 22. Read-Only API Logging & Bounded Frontend Requests
- **Decision:** Disable file logging in the API lifespan (`setup_logging(enable_file_logging=False)`) so request handlers never write to `reports/` or `models/`, enforce a 5,000-row cap on batch CSV uploads alongside the 10 MB size limit, add a 15-second `AbortController` timeout with Retry callbacks across frontend pages, and update `run_all.ps1` / `run_all.bat` to launch Uvicorn from the project root with `--app-dir backend` and `PYTHONPATH=backend\src`.
- **Why:** Ensures strict separation between offline training writes and online read-only serving, prevents browser controls from spinning indefinitely on stalled requests, and guarantees relative paths (`models/`, `configs/`) resolve reliably regardless of launcher entry.
- **Alternative considered:** Writing rotating API logs into `reports/` (violates read-only serving guarantee) or relying on browser default fetch timeouts (several minutes).

---

## Stage 1: Lift and Cumulative Gain (Held-Out Test Set)

### 23. Canonical Shared Train/Test Split & Startup Sanity Check
- **Decision:** Expose a single `split_train_test` helper in `churn.models.trainer` using `config.split.seed`, `config.split.test_size`, and `stratify=y`, and reuse it across training, held-out lift/cumulative gain, retention planner backtesting, and drift reference baselines. At API startup, recompute ROC-AUC and PR-AUC on the held-out test set and assert they match `reports/metrics.json` within `1e-4`.
- **Why:** Eliminates split drift or duplicated `train_test_split` logic across modules and guarantees that held-out evaluation insights (`GET /api/insights/lift`) reflect the exact unseen 1,409-customer test partition used during model benchmarking.
- **Alternative considered:** Saving raw test predictions as a separate artifact in `models/` (violates the read-only/no-new-model-artifacts constraint and risks falling out of sync).

### 24. Decile Lift & Cumulative Gain Chart on Held-Out Data
- **Decision:** Partition held-out test predictions into 10 equal-count risk deciles (Decile 1 = highest predicted probability) via `np.array_split` and serve `GET /api/insights/lift` alongside a Cumulative Gain Recharts curve and decile table on the Models page.
- **Why:** ROC-AUC measures global ranking quality across all thresholds, whereas decile lift and cumulative gain answer the direct marketing question: *"If we only contact the top 20% highest-risk customers, what fraction of total churners do we reach compared to random outreach?"*
- **Alternative considered:** Computing lift on the full 7,043-customer cohort (would include training rows and artificially inflate capture rates).

---

## Stage 2: Retention ROI Planner

### 25. Expected Net Gain Ranking with Analytical Random Baseline & Held-Out Backtest
- **Decision:** Implement pure planner functions in `churn.services.planner` that compute `expected_net_i = p_i * success_rate * MonthlyCharges_i * retained_months - offer_cost`, rank descending, and select up to `floor(budget / offer_cost)` positive-value contacts. Compare against (a) the exact analytical expectation of random outreach of the same contact count (`contacted * mean(expected_net_all)`) and (b) a held-out test backtest applying the same contact fraction ranked by predicted probability and evaluated against true `Churn` outcomes.
- **Why:** Ranking purely by churn probability wastes budget on low-MonthlyCharges accounts where the offer costs more than the expected saved revenue; ranking by `expected_net` aligns outreach with ROI. Pairing the cohort projection with a held-out true-label backtest prevents over-optimism from uncalibrated Random Forest scores or in-sample training customers.
- **Alternative considered:** Monte Carlo sampling for the random baseline (adds non-deterministic noise between API calls) or ranking purely by churn probability (ignores customer LTV differences).

---

## Stage 3: What-If Simulator

### 26. Counterfactual Simulation Reusing Single-Pass Pipeline Scoring & Consistency Validation
- **Decision:** Implement `POST /api/what-if` and `GET /api/what-if/scenarios` backed by `churn.services.what_if`, validating domain values and cross-field consistency (rejecting `InternetService="No"` paired with `"Yes"` add-ons via HTTP 422), keeping `TotalCharges` unchanged (with explicit warning), and scoring `[baseline, scenario]` together through `ChurnPredictor._score_dataframe` so `clean_data` and `engineer_features` (`tenure_group`, `num_addon_services`, `avg_charge_per_tenure_month`, `high_risk_combo`) recompute identically.
- **Why:** Guarantees zero train/serve or feature-derivation skew between standard predictions and counterfactual simulations while preventing physically impossible service bundles from producing misleading scores.
- **Alternative considered:** Modifying `TotalCharges` synthetically when services change (unjustified because historical billed totals cannot be altered retroactively) or validating only in the frontend (leaves API unprotected).

---

## Stage 4: Data Quality and Drift Report for Uploads

### 27. Non-Blocking PSI Drift & Schema Quality Report Using Shared Training Split
- **Decision:** Compute upload data quality (`missing_columns`, `null_counts`, `out_of_range_counts`, `unseen_categories`) on the raw uploaded DataFrame and Population Stability Index (PSI) across the 19 raw input features (skipping `customerID` and `Churn`) against the in-memory training split reproduced via `split_train_test`, without storing any new artifacts on disk. Skip PSI with a clear explanation when fewer than 30 valid rows are present, and wrap report construction defensively so scoring never fails due to diagnostics.
- **Why:** Detecting covariate shift (e.g., shifted `MonthlyCharges` or unseen payment methods) at upload time alerts operators before acting on degraded model scores, while zero new artifacts keeps the `models/` directory frozen and reproducible.
- **Alternative considered:** Persisting reference histograms into `models/` (violates the constraint against new artifacts or modifying `models/`) or running KS tests per column (less interpretable across mixed numeric/categorical features than standardized PSI thresholds `< 0.1`, `0.1–0.25`, `> 0.25`).

---

## Stage 5: Docker, CI, and Documentation

### 28. Build-Time Container Training & Multi-Stage Nginx Reverse Proxy
- **Decision:** Exclude host `models/` via `.dockerignore`, train the backend container's own model inside `backend/Dockerfile` during `docker build` (`RUN python -m churn.cli train`), serve the React production bundle from `nginx:1.27-alpine` proxying `/api/` to `backend:8000` (`http://localhost:8080`), and verify backend, frontend, and Docker image builds in `.github/workflows/ci.yml`.
- **Why:** Guarantees that containerized deployments never mutate or rely on the host's `models/` directory, eliminates CORS complexity via same-origin `/api/` reverse proxying, and ensures every pull request tests training, API tests, frontend build/lint, and Docker packaging automatically.
- **Alternative considered:** Mounting host `./models` into the container at runtime (couples container reproducibility to local host artifacts) or exposing the Vite dev server in production (unsuitable for production static asset delivery).


