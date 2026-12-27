# LoanWise-XAI — Independent Bug & Technical Issue Report

**Audit Date:** 2026-12-27  
**Scope:** Full-stack audit on unmodified application source (`backend/`, `frontend/`, `models/`, `dataset/`) executed in isolated local test/browser environments.

---

## Issue Summary

| ID | Severity | Affected Module | Summary |
|---|---|---|---|
| `BUG-001` | **High** | Frontend Wizard | Lack of React `key` on Next/Submit button mutates `type="button"` to `type="submit"` on Step 3 → 4 click, auto-submitting Step 4 without pause |
| `BUG-002` | **High** | ML Registry / Preprocessing | In-place schema changes to `LoanFeatureEngineer` broke `models/v2_0_0/preprocessor.joblib` rollback compatibility |
| `BUG-003` | **Medium** | ML Pipeline & Latency | Active `Random Forest (n_jobs=-1)` has ~46–64 ms single-row latency vs CatBoost (`1.37 ms`, higher test F1 & lower Brier) |
| `BUG-004` | **Medium** | Frontend Auth / Console | `AuthContext` calls `GET /auth/me` unconditionally on public routes (`/login`, `/demo`), logging `401` console errors |
| `BUG-005` | **Medium** | XAI (LIME Surrogate) | LIME local surrogate exhibits low fidelity (`R² = 0.2902` mean, `0.1120` min) and moderate seed stability (`Top-5 Jaccard = 0.4038`) |
| `BUG-006` | **Medium** | Dataset & Monotonicity | Synthetic Kaggle threshold dominance (`99.48%` approved if `CIBIL >= 550`), `28` raw negative asset rows, non-monotonic OAT loan jump (`₹2.5Cr -> ₹4.5Cr`) |
| `BUG-007` | **Medium** | Performance & Bundle Size | Client PDF chunk (`2.35 MB`) and downloaded sample PDF (`8.21 MB`) are large; synchronous LIME (`num_samples=5000`) degrades concurrency to `2.08 s` |
| `BUG-008` | **Low** | Code Hygiene & Ops | Stale v1 scripts (`backend/preprocess.py`, `train_models.py`, `explain.py`, `fairness.py`), `frontend/*.txt`, `10` oxlint warnings, in-memory rate limits |

---

## Detailed Issue Records

### `BUG-001` — Wizard Step 3 → Step 4 Auto-Submit Bypasses User Review
- **Severity:** High
- **Affected Module:** Loan Application Wizard (Frontend)
- **File:** [`frontend/src/NewApplication.jsx`](../frontend/src/NewApplication.jsx#L1404-L1434)
- **Description:** Inside `<form onSubmit={handleSubmit}>`, the primary action button conditionally renders `<button type="button" onClick={handleNextStep}>Next Step</button>` when `currentStep < 4`, and `<button type="submit">Predict Loan Approval</button>` when `currentStep === 4` at the exact same JSX slot without distinct React `key` props.
- **Reproduction Steps:**
  1. Open `/demo` (or `/apply`), fill Steps 1–3.
  2. Click `Next Step` on Step 3 (`Assets & Credit Info`).
- **Expected Behavior:** The wizard pauses on Step 4 (`Review and Predict`), allowing inspection of the review grid before the user clicks `Predict Loan Approval`.
- **Actual Behavior:** React reuses the `<button>` DOM node and switches its `type` attribute from `"button"` to `"submit"` while browser click dispatch completes, triggering form submission immediately into prediction/Step 5.
- **Supporting Evidence:** [`evaluation/results/e2e_playwright_audit.json`](results/e2e_playwright_audit.json) (`wizard_step4_review_pause_ok: false`, `wizard_step3_auto_submit_bug_reproduced: true`).
- **Root Cause:** Missing unique `key="wizard-next"` and `key="wizard-submit"` props (or explicit `type="button"` on the Predict button calling `submitApplication()`).
- **Recommended Solution:** Add `key="wizard-next"` and `key="wizard-submit"` on the two buttons or change Step 4's button to `type="button" onClick={submitApplication}`.
- **Estimated Effort:** 15 minutes.

### `BUG-002` — Broken Model `v2.0.0` Rollback Artifact Compatibility
- **Severity:** High
- **Affected Module:** Versioned Model Registry & Preprocessing Pipeline
- **Files:** [`backend/ml/preprocessing.py`](../backend/ml/preprocessing.py), [`models/v2_0_0/preprocessor.joblib`](../models/v2_0_0/preprocessor.joblib), [`models/registry.json`](../models/registry.json)
- **Description:** `models/registry.json` defines `rollback_version: "v2.0.0"`, which relies on pickled `LoanFeatureEngineer` inside `models/v2_0_0/preprocessor.joblib`. Updating `LoanFeatureEngineer` in-place for `v3.0.0` removed `luxury_assets_value`, `assets_to_loan`, and `income_per_dependent`.
- **Reproduction Steps:** Run `joblib.load("models/v2_0_0/preprocessor.joblib").transform(raw_df)`.
- **Expected Behavior:** Clean transformation compatible with `v2.0.0` model schema during rollback.
- **Actual Behavior:** Raises `ValueError: columns are missing: {'luxury_assets_value', 'assets_to_loan', 'income_per_dependent'}`.
- **Supporting Evidence:** Observed directly during [`evaluation/scripts/feature_ablation.py`](scripts/feature_ablation.py) execution (`task-745` / `task-750` logs).
- **Root Cause:** Unpickling `v2.0.0` resolves against the mutated `v3.0.0` `LoanFeatureEngineer` class definition.
- **Recommended Solution:** Maintain immutable versioned transformer classes (`LoanFeatureEngineerV2`, `LoanFeatureEngineerV3`) or export pure stateless `FunctionTransformer` configs per model version.
- **Estimated Effort:** 1–2 hours.

### `BUG-003` — Suboptimal Inference Latency & Model Size on Active `v3.0.0` Estimator
- **Severity:** Medium
- **Affected Module:** ML Serving Architecture
- **Files:** [`models/v3_0_0/model.joblib`](../models/v3_0_0/model.joblib), [`backend/ml/train_and_evaluate.py`](../backend/ml/train_and_evaluate.py)
- **Description:** Active `v3.0.0` `CalibratedModelWrapper(RandomForestClassifier(n_estimators=400, n_jobs=-1))` exhibits `45.85 ms` mean single-row inference (`64.00 ms` uncalibrated RF benchmark) and `~3.2 MB` serialized size, whereas `CatBoost` benchmarks at `1.37 ms` latency, `0.9977` test accuracy, and `0.0024` Brier score.
- **Reproduction Steps:** Run `.\venv\Scripts\python.exe evaluation/scripts/model_comparison.py` and `performance_benchmark.py`.
- **Expected Behavior:** Minimal single-row serving latency without multi-core worker pool overhead.
- **Actual Behavior:** `Random Forest` is ~46x slower per single request than `CatBoost` due to joblib/threadpool coordination across 400 trees with `n_jobs=-1`.
- **Supporting Evidence:** [`evaluation/results/model_comparison.json`](results/model_comparison.json), [`evaluation/results/performance_metrics.csv`](results/performance_metrics.csv).
- **Root Cause:** Setting `n_jobs=-1` on single-row inference inside web requests and selecting RF over CatBoost without penalizing single-row latency.
- **Recommended Solution:** Set `n_jobs=1` at inference time (`model.set_params` / base estimator attribute) or promote OOD-validated `CatBoost` (`v3.1.0`).
- **Estimated Effort:** 1 hour.

### `BUG-004` — Unauthenticated `/auth/me` Poll Generates `401` Console Errors on Public Views
- **Severity:** Medium
- **Affected Module:** Frontend Auth Context
- **File:** [`frontend/src/context/AuthContext.jsx`](../frontend/src/context/AuthContext.jsx#L45-L48)
- **Description:** Mounting `AuthProvider` triggers `refreshUser()` (`GET /auth/me`) unconditionally even when landing on `/login`, `/register`, or `/demo`.
- **Reproduction Steps:** Visit `/login` or `/demo` in headless Edge and inspect browser `console.error` events.
- **Expected Behavior:** Zero console errors on normal unauthenticated public pages.
- **Actual Behavior:** Browser logs `Failed to load resource: the server responded with a status of 401 (Unauthorized)` (`6` occurrences observed during Playwright E2E run).
- **Supporting Evidence:** [`evaluation/results/e2e_playwright_audit.json`](results/e2e_playwright_audit.json) (`console_errors_count: 6`).
- **Root Cause:** Backend `/auth/me` returns HTTP 401 rather than `{ authenticated: false, user: null }` (or frontend checks session cookie/hint flag first).
- **Recommended Solution:** Add a public session-status endpoint `/auth/session` returning `200 {"authenticated": false}` or store a non-sensitive UI hint flag in `sessionStorage` when logged in.
- **Estimated Effort:** 30 minutes.

### `BUG-005` — LIME Local Linear Surrogate Low Fidelity & Seed Sensitivity
- **Severity:** Medium
- **Affected Module:** Explainable AI (LIME)
- **File:** [`backend/explanation_service.py`](../backend/explanation_service.py#L12-L19)
- **Description:** Evaluating LIME across 8 real test applicants yields mean local surrogate $R^2 = 0.2902$ (`min = 0.1120`) and Top-5 feature Jaccard stability across seeds (`42` vs `99`) of `0.4038`.
- **Supporting Evidence:** [`evaluation/results/explainability_validation.json`](results/explainability_validation.json).
- **Root Cause:** Tree ensemble decision boundaries exhibit sharp step thresholds (notably `cibil_score ≈ 550`), which global-variance tabular Gaussian perturbations in LIME struggle to approximate linearly.
- **Recommended Solution:** Surface `lime_r2_score` transparency warnings in UI whenever $R^2 < 0.50$, and rely primarily on exact deterministic `TreeSHAP` (`0.0` additivity error).
- **Estimated Effort:** 2 hours.

### `BUG-006` — Dataset Synthetic Determinism, Collinearity, and Non-Monotonic Loan Sensitivity
- **Severity:** Medium
- **Affected Module:** Training Data & ML Behavior
- **Files:** [`dataset/raw/loan_approval_dataset.csv`](../dataset/raw/loan_approval_dataset.csv), [`evaluation/results/scenario_summary.json`](results/scenario_summary.json)
- **Description:**
  1. Raw Kaggle CSV has `28` negative `residential_assets_value` records and leading whitespace headers.
  2. Approval is overwhelmingly rule-governed (`99.48%` approved when `CIBIL >= 550` vs `10.36%` when `< 550`, `r = 0.7705`), while `income_annum` and `loan_amount` correlate at `r = 0.9275`.
  3. OAT Loan Amount sweep at `CIBIL = 560` produces a non-monotonic reversal (`₹2.5Cr -> 53.19%`, `₹4.5Cr -> 64.35%`).
  4. Active `v3.0.0` drops to `93.82%` accuracy on `dataset/synthetic/synthetic_loan_dataset.csv` (`5,000` sample), showing distribution gap between synthetic rules and original Kaggle data.
- **Recommended Solution:** Apply monotonic tree constraints (`monotonic_cst`) on gradient boosted / RF trees where supported, and validate against external real banking credit datasets when available.
- **Estimated Effort:** 4–8 hours (research/retraining).

### `BUG-007` — Synchronous LIME Concurrency Bottleneck & Large Client PDF Size
- **Severity:** Medium
- **Affected Module:** Backend Concurrency & Frontend PDF Generation
- **Files:** [`backend/explanation_service.py`](../backend/explanation_service.py), [`frontend/src/assets/fonts/dejavuFonts.js`](../frontend/src/assets/fonts/dejavuFonts.js)
- **Description:** `explain_loan` runs `LimeTabularExplainer(..., num_samples=5000)` synchronously inside `/explain` & `/demo/explain`, reaching `2,080 ms` average latency under 4-worker concurrency (`performance_benchmark.json`). Client PDF chunk is `2,345.74 KB` and downloaded report PDF reached `8.21 MB` (`8,209,666 bytes`).
- **Recommended Solution:** Reduce LIME `num_samples` to `1500` or cache/skip LIME unless expanded; subset `DejaVuSans` TTF to ASCII + INR (`U+20B9`) glyphs only and downscale embedded PNG chart scale from `2x` to `1.5x` JPEG/compressed PNG.
- **Estimated Effort:** 2–3 hours.

### `BUG-008` — Legacy Dead Code, Oxlint Warnings & In-Memory Operational State
- **Severity:** Low
- **Affected Module:** Repository Hygiene & Scalability
- **Files:** [`backend/preprocess.py`](../backend/preprocess.py), [`backend/train_models.py`](../backend/train_models.py), [`backend/explain.py`](../backend/explain.py), [`backend/fairness.py`](../backend/fairness.py), `frontend/.env.txt`, `frontend/api.js.txt`, [`backend/auth/security.py`](../backend/auth/security.py)
- **Description:** Legacy v1 training/XAI files and `.txt` backup snippets remain in the repo; `oxlint` reports `10` non-fatal React Compiler warnings (`set-state-in-effect`, `purity`, `only-export-components`); `SlidingWindowRateLimiter` and `LATENCY_SAMPLES_MS` reset on worker restart; `JWT_SECRET_KEY` falls back to ephemeral key if unset in `.env`.
- **Recommended Solution:** Archive or remove dead v1 scripts/`.txt` files, refactor `useEffect` async fetches across legacy components, and move rate limiting/metrics to Redis/PostgreSQL for multi-worker deployments.
- **Estimated Effort:** 2 hours.
