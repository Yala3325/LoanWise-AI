# LoanWise-XAI — Comprehensive Independent Technical Evaluation Report

**Evaluation Date:** 2026-12-27  
**Audited Project Root:** `d:\Team 12\LoanApproval-XAI`  
**Active Model Under Test:** Calibrated Random Forest (`v3.0.0`, `models/v3_0_0/model.joblib`)  
**Evaluation Policy:** Strict non-interference with application source code during initial audit; isolated local test databases (`audit_e2e_*.db`); zero fabricated metrics; all unassessed/blocked items explicitly reported.

---

## Executive Summary

| Dimension | Measured Experimental Result |
|---|---|
| **Independent Test Accuracy (`n=854`)** | **99.65%** (`95% Wilson CI: 98.97% – 99.88%`) |
| **Precision / Recall / F1-Score / Macro-F1** | `99.44%` / `100.00%` / `99.72%` / `99.63%` (`MCC = 0.9925`) |
| **ROC-AUC / PR-AUC (`n=854`)** | `0.999918` (`95% Bootstrap CI: 0.999765 – 1.0000`) / `0.999950` |
| **Probability Calibration (`n=854`)** | `Brier Score = 0.003287`, `Log Loss = 0.013819` |
| **5-Fold Leakage-Free CV (RF Benchmark)** | `F1 = 0.996015 ± 0.002171`, `ROC-AUC = 0.999491` |
| **Fairness Gaps (`n=854` Held-Out Test)** | Education `DPD = 0.0392`, Self-Employed `DPD = 0.0100`, Income `DPD = 0.0898`, Assets `DPD = 0.0261`; `EOD = 0.0000` across all 4 |
| **Warm Single Prediction Latency (`n=30`)** | `45.85 ms` mean (`44.94 ms` median, `54.46 ms` P95) |
| **Automated Test Results** | **Python pytest:** `78 passed, 0 failed`; **Frontend Node tests:** `19 passed, 0 failed`; **Oxlint:** `0 errors` (`10` warnings); **Vite Build:** `passed (549ms)` |
| **Playwright Headless Edge E2E Audit** | `17 / 18` functional checks passed (`BUG-001` Step 3 → Step 4 auto-submit caught); `7 / 7` viewports (`320px–1920px`) `0px` horizontal overflow; `PDF exported (8,209,666 bytes)` |
| **Blocked / Unavailable Sub-Checks** | `LightGBM` benchmark (`lightgbm` missing); `pytest-cov` line coverage (`pytest-cov` missing); `Lighthouse` automated SEO/Performance score (`lighthouse` CLI missing) |
| **Identified Bugs (`BUG_REPORT.md`)** | `2 High`, `5 Medium`, `1 Low` (`8` total issues logged honestly) |
| **Overall Evidence-Based Project Rating** | **7.79 / 10 (`77.94 / 100`)** across `100%` weighted rubric coverage (with 3 sub-checks noted as blocked) |

---

## Phase 1: Project Architecture & Feature Inventory

### Verified Technology Stack
- **Frontend:** React `19.3.1`, Vite `8.4.2`, Tailwind CSS `v4`, Recharts, Lucide React, `jsPDF` + `jsPDF-AutoTable`, `axios`.
- **Backend:** FastAPI `0.166.0`, Pydantic `2.14.4`, SQLAlchemy `2.1.10`, Argon2id (`argon2-cffi`), HttpOnly JWT + CSRF, Alembic.
- **ML & XAI:** `scikit-learn 1.9.1`, `xgboost 3.4.1`, `catboost 1.2.10`, `shap 0.54.1`, `lime 0.2.0.1`, `fairlearn 0.15.0`.

### Feature Inventory Status

| Module / Capability | Status | Key Verification Finding |
|---|---|---|
| Auth, Cookies, CSRF & RBAC | **Fully implemented and verified** | Argon2id hashing, HttpOnly rotation, admin RBAC tested; minor `401` console noise on public `/auth/me` (`BUG-004`) |
| Centralized Validation (FE + BE) | **Fully implemented and verified** | `shared/loan_validation_config.json` & `frontend/src/config/loanValidationConfig.json` verified identical; HTTP 422 field mapping works |
| ML Prediction (`v3.0.0`) & Reliability | **Fully implemented and verified** | 19 engineered features without `luxury_assets_value`; separate `assessment_outcome` & `reliability_indicator` |
| Versioned Rollback Registry | **Broken (`v2.0.0` rollback)** | `models/v2_0_0/preprocessor.joblib` fails unpickling due to mutated `LoanFeatureEngineer` (`BUG-002`) |
| 5-Step Loan Application Wizard | **Implemented but partially functional** | Renders cleanly & preserves inputs, but missing React `key` causes Step 3 → 4 auto-submit (`BUG-001`) |
| TreeSHAP Explanations & Waterfall | **Fully implemented and verified** | `0.0` additivity error, 100% deterministic repeat, `2.83 ms` mean latency |
| LIME Local Explanations | **Implemented but partially functional** | Runs without crashes, but low local linear $R^2$ (`0.2902`) and high concurrency cost (`BUG-005`, `BUG-007`) |
| Personalized Recommendations | **Fully implemented and verified** | `100%` coverage, `0%` duplicates, `0%` falsification/unsafe wording across 30 real cases |
| What-If Simulator & Counterfactuals | **Fully implemented and verified** | `100%` schema validity across 78 counterfactuals, `0` direct-inference mismatches, zero DB writes |
| EMI & Financial Stress Calculators | **Fully implemented and verified** | Matches independent Python calculator within `≤ ₹0.02` across standard, `0%` interest & negative cash flow |
| Fairlearn Fairness Audit & UI | **Fully implemented and verified** | 4 subgroup dimensions (`education`, `self_employed`, `income_group`, `asset_ownership_group`) match deployed CSV exactly |
| Admin Model Performance Dashboard | **Fully implemented and verified** | Admin-only RBAC enforced (`403` for users), live DB vs offline curve separation verified in Playwright |
| Guest Demo Mode | **Fully implemented and verified** | 5 synthetic profiles, real inference, zero DB writes verified via pytest & Playwright |
| History Search, Filter & Comparison | **Fully implemented and verified** | Date filtering, `model_version` badges, PDF export & 2-row comparison implemented |
| Multi-Page A4 PDF Report (`jsPDF`) | **Fully implemented and verified** | Downloads clean multi-page PDF with `₹` glyph via Playwright (`8.21 MB` chunk/file optimization noted) |
| LightGBM / Coverage / Lighthouse | **Blocked by unavailable dependencies** | Not installed in offline local evaluation environment |

---

## Phase 2: Dataset Quality Audit

Source dataset evaluated: `dataset/raw/loan_approval_dataset.csv` (`4,269` rows, `13` columns) and pre-cleaned split artifacts `dataset/splits_v2/original_train.csv` (`3,415`) & `original_test.csv` (`854`).

- **Schema & Cleaning Integrity:** Raw Kaggle CSV exhibits **leading spaces in every column name** (`' no_of_dependents'`, etc.) and **28 negative `residential_assets_value` rows (`-100,000`)**. Cleaned `splits_v2` contains **0 missing values**, **0 full-row duplicates**, **0 feature-only duplicates**, and **0 train-test `loan_id` or feature-vector overlap**.
- **Class Imbalance Ratio:** `Approved = 2,656 (62.22%)`, `Rejected = 1,613 (37.78%)` — Majority/Minority ratio **`1.6466`** (`Education` nearly balanced `2,144 / 2,125`; `Self Employed` `2,150 / 2,119`).
- **Critical Synthetic Rule Observation:** In the raw Kaggle dataset, applicants with `cibil_score >= 550` (`n = 2,484`) have a **`99.48%` approval rate**, whereas `cibil_score < 550` (`n = 1,785`) has a **`10.36%` approval rate**. Moreover, strong multicollinearity exists between `income_annum` and `loan_amount` (`r = 0.9275`), `income_annum` and `luxury_assets_value` (`r = 0.9291`), and `income_annum` and `bank_asset_value` (`r = 0.8511`), while raw linear correlation with `loan_status` is near zero for income (`r = -0.0152`) and loan amount (`r = 0.0161`), dominated solely by `cibil_score` (`r = 0.7705`).
- **Synthetic Augmentation Pool (`45,731` rows):** Excluded from `v3.0.0` training (`used_in_active_v3_training: false`). Evaluating active `v3.0.0` on a `5,000`-row synthetic sample drops accuracy to `93.82%` (`Brier = 0.0589`), proving a distribution shift between the synthetic pool and Kaggle's crisp CIBIL boundary.

![Class Distribution Across Splits](charts/class_distribution.png)
![Pearson Correlation Matrix](charts/correlation_heatmap.png)

---

## Phase 3, 4 & 5: ML Performance, Benchmark Comparison & Generalization

### Active Model (`v3.0.0`) Across Splits

| Split | Samples (`n`) | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Brier Score | MCC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train (seen) | 2,732 | 0.998902 | 0.998824 | 0.999412 | 0.999118 | 0.999828 | 0.001077 | 0.997664 |
| Validation | 683 | 0.997072 | 0.995316 | 1.000000 | 0.997653 | 0.999982 | 0.002078 | 0.993781 |
| **Independent Test** | **854** | **0.996487** | **0.994382** | **1.000000** | **0.997183** | **0.999918** | **0.003287** | **0.992545** |
| Synthetic Pool (Audit Only) | 5,000 | 0.938200 | 0.965012 | 0.934194 | 0.949353 | 0.964413 | 0.058929 | 0.870909 |

- **Independent Test Confusion Matrix (`n=854`, Class 0=Rejected, Class 1=Approved):** `TN = 320`, `FP = 3`, `FN = 0`, `TP = 531` (`Specificity = 0.9907`, `FPR = 0.0093`, `FNR = 0.0000`).
- **Multi-Seed Stability (5 random 80/20 splits `seed=7,21,42,77,99`):** Test accuracy ranged strictly from `0.994145` to `0.998829` (`ROC-AUC 0.998886 – 0.999965`), confirming stability rather than accidental split luck.

### 7-Model Benchmark (Inside-Fold Leakage-Free 5-Fold CV + Untouched Test Set)

| Model | Test Accuracy | Test F1 | ROC-AUC | Brier | 5-Fold CV F1 (± Std) | Train Time | Warm Latency | Serialized Size |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| Majority-Class Baseline | 0.621780 | 0.766787 | 0.500000 | 0.378220 | 0.767148 ± 0.000000 | 0.025 s | 0.019 ms | 1.12 KB |
| Logistic Regression | 0.941452 | 0.953789 | 0.978620 | 0.045717 | 0.946845 ± 0.006895 | 0.033 s | 1.238 ms | 2.27 KB |
| Decision Tree | 0.995316 | 0.996234 | 0.995021 | 0.004684 | 0.995282 ± 0.001839 | 0.022 s | 0.726 ms | 4.30 KB |
| Random Forest (`v3` Base) | 0.996487 | 0.997183 | 0.999913 | 0.006030 | 0.996015 ± 0.002171 | 2.369 s | 63.996 ms | 2,997.53 KB |
| XGBoost | 0.996487 | 0.997178 | 0.999878 | 0.003272 | 0.996474 ± 0.001663 | 0.641 s | 4.166 ms | 285.96 KB |
| **CatBoost** | **0.997658** | **0.998120** | **0.999440** | **0.002441** | **0.996477 ± 0.001482** | 2.016 s | **1.370 ms** | 562.36 KB |
| LightGBM | **BLOCKED** | — | — | — | — | — | — | `lightgbm` missing |

> **Deployment Justification Finding:** While Calibrated Random Forest `v3.0.0` generalizes well (`0.9965` test accuracy, zero FN), our independent benchmark indicates **CatBoost** achieves higher test F1 (`0.9981`), lower Brier score (`0.0024`), ~46x lower single-row prediction latency (`1.37 ms` vs `64.00 ms`), and smaller model footprint.

![Confusion Matrix](charts/confusion_matrix.png)
![ROC Curve](charts/roc_curve.png)
![Calibration Curve](charts/calibration_curve.png)
![Model Comparison](charts/model_comparison.png)

---

## Phase 6 & 7: Feature Ablation, Luxury Sensitivity & 120-Scenario Behavioral Audit

### 4-Way Feature Ablation Experiments (`n=854` Held-Out Test)

| Experiment | Processed Features | Accuracy | F1-Score | ROC-AUC | Brier | Education DPD / EODD |
|---|---:|---:|---:|---:|---:|---|
| A: Raw 11 Features (With Luxury) | 13 | 0.984778 | 0.987862 | 0.997749 | 0.017474 | `0.0486` / `0.0342` |
| B: Raw 10 Features (No Luxury) | 12 | 0.983607 | 0.986916 | 0.997405 | 0.017188 | `0.0462` / `0.0342` |
| C: Compact Reduced Assets | 10 | 0.982436 | 0.985994 | 0.998624 | 0.014979 | `0.0486` / `0.0159` |
| **D: Validated Financial Ratios (`v3`)** | **19** | **0.996487** | **0.997183** | **0.999913** | **0.006030** | **`0.0392` / `0.0071`** |

Adding engineered financial ratios (`emi_to_income`, `loan_to_income`, `loan_to_asset_ratio`, `liquid_assets_to_loan`) lifted test accuracy from `98.36%` → `99.65%` and cut `Brier Score` by nearly 3x while lowering `education` Equalized Odds gap (`0.0342 → 0.0071`). Top global TreeSHAP drivers remain `numeric__cibil_score` (`0.228` mean |SHAP|, `79.61%` RF Gini importance), followed by `numeric__emi_to_income`, `numeric__loan_term`, and `numeric__loan_to_income`.

- **120-Scenario Behavioral Audit:** `85` Approved, `35` Rejected, `17` Manual Review Recommended; Reliability distribution: `57 High Data Support`, `12 Limited Data Support`, `51 Outside Validated Range`; **`0 / 20` repeat determinism mismatches**; **`0` unexpected low-CIBIL approvals**. Notice one OAT non-monotonicity observation: at borderline `CIBIL = 560`, increasing `loan_amount` from `₹2.5Cr` (`53.19%`) to `₹4.5Cr` (`64.35%`) raises probability slightly (`BUG-006`).

![Feature Importance Comparison](charts/feature_importance.png)

---

## Phase 8, 9, 10 & 11: Explainability, Fairness, Recommendations & Counterfactuals

- **TreeSHAP Validation (`n=25`):** Feature alignment & class ordering (`1 = Approved`) verified exact; expected base value = `0.5000`; **max additivity error vs base RF probability = `0.00000000`**; `100%` deterministic repeat; `100%` positive direction for high CIBIL (`>=700`) and `100%` negative for low CIBIL (`<=450`); mean latency `2.83 ms`.
- **LIME Validation (`n=8`):** Mean latency `76.33 ms`, **mean local surrogate $R^2 = 0.2902$ (`min = 0.1120`)**, seed-to-seed Top-5 Jaccard stability `0.4038`. Compared to SHAP, Top-5 feature overlap averaged `54.76%` with **`81.25%` directional sign agreement**.
- **Fairlearn Group Fairness (`n=854`):** All subgroup sample sizes `n >= 131` (zero small-sample flags). `deployed_report_matches_independent_eval: true`. Demographic Parity Ratio across all 4 attributes meets the `>= 0.80` rule of thumb (`0.8707 – 0.9842`), while `gender`, `age`, and `region` are absent from the dataset.
- **Recommendations & Counterfactuals (`n=30` real applicants):** `100%` generation success rate, `100%` coverage, `0%` duplicates, `0%` falsification/unsafe advice, `240.04 ms` mean latency. Counterfactuals (`78` generated scenarios): `100%` schema validity, `100%` feasibility across rejected cases, `1.21` avg modified features, `0.2848` avg normalized L1 distance, `+49.75 pp` avg gain, and **`0` mismatches against direct model inference**.

![Fairlearn Subgroup Analysis](charts/fairness_analysis.png)

---

## Phase 12–19: Functional, E2E Browser, Performance & Hygiene Summary

- **Input Validation & EMI Cross-Check:** `evaluation/tests/` verified all numerical `min-1 / min / max / max+1` boundaries, `NaN`/`Infinity`/boolean/extra-field rejections, API `401/403` RBAC isolation, and JS `financialCalculators.js` exact agreement (`≤ ₹0.02`) against an independent Python reference calculator across standard, `0%` zero-interest, fractional-rate, and negative cash-flow stress tests (**78/78 combined pytest cases passing**; **19/19 frontend Node tests passing**).
- **Playwright Headless Edge (`159.0.4402.78`) E2E Audit:** Passed login/registration, Guest Demo profile evaluation, SHAP waterfall + LIME comparison, recommendations, What-If simulation, EMI & Stress calculators, real PDF export (`LoanWise-XAI_Report_LW-20261227-39440_2026-12-27.pdf`, `8.21 MB`), Fairness Analysis (`07_fairness_page.png`), History, and Admin Model Performance Dashboard (`08_admin_model_performance.png`), with **`0px` horizontal overflow across all 7 viewports (`320px–1920px`)** and **`0` runtime `pageerror`s**. Caught `BUG-001` (Step 3 → 4 auto-submit) and `BUG-004` (`6` unauthenticated `401` console errors).
- **Benchmarks:** Cold backend import `2,448.6 ms`; warm model bundle load `88.7 ms` (`5,248 KB` tracemalloc peak); single prediction `45.85 ms`; explainability (`SHAP+LIME+Sensitivity`) `290.88 ms`; recommendation + counterfactuals `213.05 ms`; concurrent `/demo/explain` (4 workers x 8) `8/8` success (`2,080 ms` mean); frontend `dist/assets` total `3,842.47 KB` (`2,345.74 KB` lazy PDF chunk).

---

## Phase 21: Weighted Project Evaluation & Context Suitability

| Category | Weight | Score (/10) | Weighted | Supporting Evidence & Deductions |
|---|---:|---:|---:|---|
| Machine Learning Performance | 15% | 8.2 | 1.23 | `99.65%` Test Acc, `0.9999` AUC, `0.0033` Brier. `-1.8`: slower single-row RF latency vs CatBoost & broken `v2.0.0` rollback (`BUG-002`). |
| Dataset Quality & Generalization | 10% | 5.8 | 0.58 | Clean 80/20 split (`0` overlap). `-4.2`: Kaggle CIBIL step-rule artifact (`99.48% >=550`), `28` raw negative assets, `r=0.928` collinearity, `93.8%` synthetic drop. |
| Explainable AI Correctness | 10% | 7.8 | 0.78 | TreeSHAP `0.0` error, waterfall & sensitivity checks. `-2.2`: LIME low $R^2=0.2902$, moderate seed stability (`0.404`), high sync cost. |
| Fairness & Responsible AI | 10% | 7.2 | 0.72 | 4-dimension Fairlearn metrics match dashboard (`DPD <= 0.0898`, `EOD=0.0`). `-2.8`: missing gender/age/region columns in dataset. |
| Functional Correctness | 15% | 8.5 | 1.275 | Exact counterfactual/EMI/validation parity, working PDF & Admin/Demo modes. `-1.5`: `BUG-001` wizard Step 3 → 4 auto-submit. |
| Frontend & User Experience | 10% | 8.0 | 0.80 | Zero overflow `320–1920px`, peach/orange contrast & visualizations. `-2.0`: `BUG-001`, `6` unauth `401` console logs, Lighthouse blocked. |
| Backend & API Reliability | 8% | 8.4 | 0.672 | HTTP 422 Pydantic validation, graceful SHAP/DB fallbacks, 8/8 concurrent passes. `-1.6`: in-memory rate limit/latency state & dead legacy files. |
| Security & Privacy | 7% | 8.6 | 0.602 | Argon2id, HttpOnly JWT/CSRF, strict RBAC, demo isolation, sanitized errors. `-1.4`: ephemeral JWT default warning & `/auth/me` 401 noise. |
| Performance & Scalability | 5% | 6.5 | 0.325 | Warm load `88.7 ms`, TreeSHAP `2.83 ms`. `-3.5`: sync LIME `2.08 s` under concurrency, RF `n_jobs=-1` single-row overhead, `8.2 MB` PDF / `2.35 MB` chunk. |
| Innovation & Research Value | 5% | 8.6 | 0.43 | Integrated calibrated XAI + counterfactual What-If + EMI/Stress shock simulator + Fairlearn + Guest Demo. |
| Code Quality & Documentation | 5% | 7.6 | 0.38 | `0` oxlint errors, modular architecture, `78+19` tests. `-2.4`: `10` oxlint warnings, stale `.txt`/v1 scripts, `pytest-cov` missing. |
| **Total Assessed Rubric Score** | **100%** | — | **7.79 / 10 (77.94 / 100)** | All 11 categories directly evaluated (`100%` category weight coverage; 3 tool-dependent sub-checks blocked). |

### Context-Specific Suitability Verdicts
1. **Final-Year B.Tech AIML Project — Strong Pass (`~8.5 / 10`):** Exceeds typical undergraduate scope with genuine XAI verification, ablation, Fairlearn, counterfactuals, and full-stack auth/testing.
2. **Placement Portfolio Showcase — Strong (`~8.2 / 10`):** Isolated `/demo` mode, Admin telemetry, and visual UI polish make strong impressions once `BUG-001` and PDF size are trimmed.
3. **Research Prototype — Moderate-Good (`~7.4 / 10`):** Strong XAI & fairness methodology, constrained scientifically by relying on a single synthetic-rule Kaggle dataset.
4. **Production Fintech Readiness — Not Yet Production-Ready (`~6.2 / 10`):** Cannot deploy to live lending without real banking data calibration, Redis/DB rate-limit state, `BUG-001`/`BUG-002` fixes, and faster/async explainability.

