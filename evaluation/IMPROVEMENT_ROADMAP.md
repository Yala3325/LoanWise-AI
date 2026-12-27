# LoanWise-XAI — Prioritized Improvement Roadmap

Based on independent empirical findings documented in `BUG_REPORT.md` and `FINAL_EVALUATION_REPORT.md`.

---

## Top 10 High-Impact Improvements

1. **Fix Step 3 → Step 4 Wizard Auto-Submit (`BUG-001` — Immediate):** Add distinct `key` props (`key="wizard-next"` vs `key="wizard-submit"`) or change Predict button to `type="button"` calling `submitApplication()` directly so Step 4 review pauses reliably across browsers.
2. **Versioned Preprocessing Classes (`BUG-002` — High Priority):** Separate `LoanFeatureEngineerV2` from `LoanFeatureEngineerV3` (or serialize pure functional pipelines) so `v2.0.0` rollback artifacts in `models/registry.json` load cleanly.
3. **Eliminate Single-Row Inference Overhead (`BUG-003` — High Priority):** Evaluate `CatBoost` (`1.37 ms` latency, `0.9977` test accuracy, `0.0024` Brier) or disable `n_jobs=-1` during single-row RF inference (`45.85 ms` → `<5 ms`).
4. **Subset Embedded PDF Fonts & Compress Charts (`BUG-007`):** Strip `DejaVuSans` TTFs to Basic Latin + `₹` (`U+20B9`) and compress chart PNGs to reduce the `2.35 MB` PDF JS chunk and `8.21 MB` exported PDF size below `500 KB`.
5. **Surface LIME Fidelity Metrics & Make LIME On-Demand (`BUG-005`, `BUG-007`):** Expose `lime_r2` (`mean 0.29`) in UI tooltips and move heavy LIME perturbation (`num_samples=5000`) behind an optional toggle or async request to cut `/explain` concurrency latency (`2.08 s` → `<150 ms`).
6. **Eliminate Unauthenticated `/auth/me` `401` Console Noise (`BUG-004`):** Expose `GET /auth/session` returning `200 {"authenticated": false}` on unauthenticated loads so `/login` and `/demo` render with zero console errors.
7. **Monotonicity Constraints on Financial Risk Features (`BUG-006`):** Configure `monotonic_cst` on loan-to-income and CIBIL drivers during future retraining so increasing `loan_amount` cannot spuriously boost approval probability.
8. **External Real-World Credit Dataset Validation:** Complement the synthetic-rule Kaggle dataset (`99.48%` approved if `CIBIL >= 550`) with external anonymized real underwriting benchmarks (e.g., German Credit / LendingClub subsets mapped cleanly).
9. **Clean Up Legacy Scripts & Refactor `oxlint` Warnings (`BUG-008`):** Remove obsolete v1 files (`backend/preprocess.py`, `train_models.py`, `explain.py`, `fairness.py`, `frontend/*.txt`) and resolve all 10 `oxlint` warnings (`set-state-in-effect`, `purity`).
10. **Persistent Telemetry & Automated CI/CD Gates:** Persist latency histograms and rate-limit buckets in PostgreSQL/Redis for Render multi-worker scaling, and wire `pytest` + Playwright + `pytest-cov` into GitHub Actions CI.

---

## Feature Verification Status Breakdown

### Genuinely Working & Verified
- Strict centralized validation (`shared/loan_validation_config.json` & `frontend/src/config/loanValidationConfig.json`), Pydantic HTTP 422 field mapping, Indian currency typing/blur formatting.
- Active `v3.0.0` model inference (free of `luxury_assets_value`, `99.65%` independent test accuracy, `0.0033` Brier), assessment tiers + reliability indicators (`High Data Support` / `Limited Data Support` / `Outside Validated Range`).
- Exact TreeSHAP additivity (`0.0` error), waterfall steps, SHAP-LIME comparison, single-feature sensitivity probe.
- Counterfactual engine & What-If simulator (`0` direct-inference mismatches across 78 generated scenarios, zero DB mutation).
- Personalized recommendations (`100%` coverage, `0%` duplicates, `0%` unsafe advice across 30 real profiles).
- Pure JS EMI & Financial Stress calculators (`<= ₹0.02` match against independent Python reference including `0%` interest).
- Client-side multi-page A4 PDF generation (`LoanWise-XAI_Report_*.pdf`) with `₹` glyph rendering.
- Argon2id + HttpOnly JWT + CSRF authentication, history user isolation, Admin Model Performance observability dashboard, isolated Guest Demo mode, and 0-overflow responsiveness (`320px`–`1920px`).

### Requiring Additional Validation / Hardening
- Wizard Step 3 → 4 DOM transition (`BUG-001`), model rollback artifacts (`BUG-002`), LIME surrogate fidelity warnings (`BUG-005`), and cross-dataset external validation beyond Kaggle rules.

### Incomplete / Blocked by Environment Dependencies
- `LightGBM` comparative training (`lightgbm` not installed).
- Automated Python line/branch code coverage (`pytest-cov` / `coverage` not installed).
- Automated Google Lighthouse Performance/Accessibility/SEO scores (`lighthouse` CLI not installed).

---

## Likely External Examiner Questions & Evidence-Based Answers

1. **"Why is your test accuracy 99.65% and ROC-AUC 0.9999? Did data leakage occur?"**  
   *Answer:* No leakage occurred—we verified `0` overlapping `loan_id`s and `0` identical feature vectors between `original_train.csv` (`3,415`) and `original_test.csv` (`854`), and fitted scaling/encoding strictly inside folds. High accuracy stems from the Kaggle dataset's underlying deterministic rule structure: `99.48%` of records with `cibil_score >= 550` are labeled `Approved`, vs `10.36%` below `550`.
2. **"Why did you choose Random Forest `v3.0.0` over CatBoost or XGBoost when CatBoost has slightly higher accuracy (`99.77%`) and faster inference (`1.37 ms`)?"**  
   *Answer:* At promotion time `v3.0.0` selected Calibrated Random Forest because it passed OOD stress criteria cleanly and had the highest validation stability (`99.41%` val accuracy). However, our independent benchmark revealed CatBoost also passes OOD checks with `0.0024` Brier and 46x lower latency (`1.37 ms`), making CatBoost a strong candidate for `v3.1.0`.
3. **"Can SHAP and LIME disagree on the same applicant, and how do you handle low LIME fidelity?"**  
   *Answer:* Yes—TreeSHAP (`0.0` exact additivity error) computes exact coalitional attributions over tree splits, while LIME fits a local linear approximation over random perturbations (achieving `0.2902` mean $R^2$ around sharp CIBIL thresholds). They agree in sign on `81.25%` of shared top features, and LIME divergences reflect local non-linearity rather than a bug.
4. **"How do you ensure fairness metrics aren't misleading?"**  
   *Answer:* We evaluate subgroups strictly on held-out original records separately from synthetic augmentation, report Demographic Parity (`0.039–0.090`), Equal Opportunity (`0.0`), Equalized Odds (`0.007–0.059`), subgroup sample sizes (`n >= 131`) with Wilson CIs, and explicitly warn that missing demographics (gender, age, region) prevent claiming universal unbiasedness.
