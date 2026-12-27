# LoanWise-XAI — Post-Fix Regression & Verification Report

**Date:** 2026-12-27  
**Environment:** Windows 11, Python `3.14.0` (`venv`), Node.js, Vite `v8.4.2`, Microsoft Edge Headless (Playwright)  
**Test Scope:** Backend pytest + coverage, Frontend Node unit tests, Oxlint, Vite production build, Playwright E2E + 7-viewport check, ML regression & LightGBM 5-fold benchmark, Local Google Lighthouse audit.

---

## 1. Automated Test Suite Results

| Verification Suite | Scope | Executed Command | Outcome | Notes |
|---|---|---|---|---|
| **Backend Pytest + Coverage** | `tests/` + `evaluation/tests/` (`6` new regression tests + `78` original) | `venv\Scripts\python.exe -m pytest tests evaluation/tests --cov=backend` | **84 / 84 Passed (100%)** | `0` failed, `0` skipped, duration `17.24s` |
| **Backend Coverage** | `backend/` (`2,838` statements across runtime + offline training scripts) | `pytest-cov` / `coverage` (`evaluation/post_fix/coverage_report/`) | **64.20% overall** (`1,822 / 2,838` stmts) | Core serving modules: `validation.py` **96%**, `preprocessing.py` **96%**, `counterfactual_engine.py` **95%**, `recommendation_engine.py` **95%**, `database.py` **95%**, `financial_utils.py` **91%**, `auth/router.py` **80%**. Offline training scripts (`train_and_evaluate.py`, `generate_synthetic_data.py`, etc.) intentionally excluded from API runtime tests (`0%`). |
| **Frontend Node Tests** | Validation, Indian currency, EMI/stress math, PDF generation (`tests/*.test.mjs`) | `npm test` (in `frontend/`) | **19 / 19 Passed (100%)** | `0` failed, `0` skipped, duration `375.4 ms` |
| **Frontend Static Linter** | `40` files / `104` rules (`oxlint`) | `npm run lint` (in `frontend/`) | **0 Warnings, 0 Errors** | Cleared all `10` baseline Oxlint warnings |
| **Frontend Production Build** | Vite v8.4.2 bundle & chunking | `npm run build` (in `frontend/`) | **Passed** (`495 ms`) | `generateLoanReport` chunk shrank from `2,345.74 KB` -> `543.91 KB` (`186.87 KB` gzip) |
| **Playwright Headless E2E** | Auth, Guest Demo, BUG-001 wizard steps & Enter key, BUG-004 0×401, BUG-005 badge, What-If, EMI, Stress, PDF download, Fairness, History, Admin Dashboard | `python evaluation/post_fix/run_post_fix_e2e.py` | **24 / 24 Checks Passed** | `0` HTTP 401 errors, `0` console errors, `0` JS page errors |
| **Responsive Viewport Matrix** | `320px, 375px, 400px, 768px, 1024px, 1366px, 1920px` | Playwright E2E responsive sweep | **7 / 7 Passed** | **0 px** horizontal overflow across every viewport |

---

## 2. ML Performance Regression Check (`models/v3_0_0`)

Evaluated identically against the untouched held-out split (`dataset/splits_v2/original_test.csv`, `n = 854`, via `load_active_model_bundle()`):

| Metric | Pre-Fix Baseline | Post-Fix Verified | Delta |
|---|---:|---:|---|
| Accuracy | 99.6487% | **99.6487%** | `0.0000` (Identical) |
| Precision | 99.4382% | **99.4382%** | `0.0000` (Identical) |
| Recall | 100.0000% | **100.0000%** | `0.0000` (Identical) |
| F1-Score | 99.7183% | **99.7183%** | `0.0000` (Identical) |
| MCC | 0.992545 | **0.992545** | `0.0000` (Identical) |
| ROC-AUC | 0.999918 | **0.999918** | `0.0000` (Identical) |
| Brier Score | 0.003287 | **0.003287** | `0.0000` (Identical) |
| Warm 1-Row Inference Latency | `45.85 ms` | **`14.39 ms`** (`p95 = 15.26 ms`) | **-68.6% faster** |
| Max Probability Deviation vs Raw `.joblib` | N/A | **`< 1e-12`** | Exact mathematical parity |

---

## 3. Complete 7-Model Benchmark (Including LightGBM)

Executed cleanly using leakage-free inside-fold 5-fold Stratified CV (`original_train.csv`) and untouched held-out test set (`original_test.csv`):

| Model | Test Acc | Test F1 | ROC-AUC | Brier Score | 5-Fold CV F1 (±Std) | Train Time | Warm Latency | Size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority-Class Baseline | 0.621780 | 0.766787 | 0.500000 | 0.378220 | 0.767148 (±0.000000) | 0.001 s | 0.009 ms | 1.12 KB |
| Logistic Regression | 0.941452 | 0.953789 | 0.978620 | 0.045717 | 0.946845 (±0.006895) | 0.015 s | 0.561 ms | 2.28 KB |
| Decision Tree | 0.995316 | 0.996234 | 0.995021 | 0.004684 | 0.995282 (±0.001839) | 0.011 s | 0.349 ms | 4.31 KB |
| Random Forest | 0.996487 | 0.997183 | 0.999913 | 0.006030 | 0.996015 (±0.002171) | 1.153 s | 31.383 ms *(n_jobs=-1)* | 2,997.69 KB |
| XGBoost | 0.996487 | 0.997178 | 0.999878 | 0.003272 | 0.996474 (±0.001663) | 0.598 s | 1.670 ms | 285.96 KB |
| **CatBoost** | **0.997658** | **0.998120** | 0.999440 | **0.002441** | 0.996477 (±0.001482) | 0.926 s | **0.503 ms** | 443.46 KB |
| **LightGBM** | **0.996487** | **0.997183** | **0.999825** | 0.003542 | **0.997184** (±0.001407) | **0.104 s** | 1.326 ms | 457.49 KB |

**Interpretation:** LightGBM achieved the highest 5-fold cross-validation F1 mean (`0.997184`) and fastest training time (`0.104 s`) while matching Random Forest's held-out test accuracy (`99.65%`) with **~24x lower unoptimized inference latency** (`1.326 ms`). CatBoost remains the highest single-metric test accuracy (`99.77%`), F1 (`0.998120`), and lowest Brier score (`0.002441`). Active serving `v3.0.0` Random Forest (`n_jobs=1` at serve time -> `14.39 ms`) was intentionally preserved without retraining per regression policy.

---

## 4. Google Lighthouse Web Audit (`vite preview` production build)

Measured locally against built `frontend/dist` (`127.0.0.1:4179`) backed by live FastAPI (`127.0.0.1:8013`):

| Audited Route | Performance | Accessibility | Best Practices | SEO |
|---|---:|---:|---:|---:|
| **`/login`** | **99.0** | **94.0** | **96.0** | **82.0** |
| **`/demo`** | **88.0** | **91.0** | **96.0** | **82.0** |
