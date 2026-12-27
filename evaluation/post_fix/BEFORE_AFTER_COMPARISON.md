# LoanWise-XAI — Before vs. After Evaluation Comparison

**Comparison Baseline:** [evaluation/FINAL_EVALUATION_REPORT.md](../FINAL_EVALUATION_REPORT.md) & [evaluation/results/test_summary.json](../results/test_summary.json)  
**Post-Fix Verification Run:** 2026-12-27 (`evaluation/post_fix/`)

| Evaluation Dimension | Before Fix (Baseline Audit) | After Fix (Verified) | Improvement / Delta |
|---|---:|---:|---|
| **Total Known Bugs** | 8 (0 Crit, 2 High, 5 Med, 1 Low) | 8 targeted → **0 Unresolved Software Defects** | **100% software bugs fixed** (`BUG-006` dataset limit mitigated via boundary warnings) |
| **Fixed / Mitigated Bugs** | 0 | **8 / 8** (`BUG-001`..`BUG-008`) | Verified by unit + E2E regression tests |
| **Remaining Open Bugs** | 8 | **0 High / 0 Critical / 0 Med / 0 Low** *(dataset synthetic rule & single-worker rate limit documented as known architectural scope)* | Clean release candidate |
| **Python Pytest Suite** | 78 / 78 passed | **84 / 84 passed** (`+6` new regression tests) | **+6 tests, 0 failures, 0 skipped** |
| **Frontend Node Tests** | 19 / 19 passed | **19 / 19 passed** | **0 failures, 0 skipped** |
| **Skipped / Blocked Checks** | 3 blocked (`LightGBM`, `pytest-cov`, `Lighthouse`) | **0 blocked** (all 3 installed cleanly & executed) | **100% unblocked** |
| **Backend Code Coverage** | Not measured (blocked) | **64.20%** overall (`80%–96%` across runtime API/ML/validation modules) | Baseline established in `coverage_report/` |
| **Oxlint Warnings / Errors** | 10 warnings, 0 errors | **0 warnings, 0 errors** (`141 ms`, `40` files) | **-100% warnings** |
| **Playwright E2E Success Rate** | 17 / 18 passed (**94.4%**) — `BUG-001` failed, `401` console errors present | **24 / 24 passed (100%)** (`0` console errors, `0` 401 errors) | **100% E2E pass rate** |
| **Responsive Viewport Checks** | 7 / 7 (`0 px` overflow) | **7 / 7 (`0 px` overflow across `320px..1920px`)** | Maintained cleanly |
| **v2.0.0 Rollback Compatibility** | Broken (`ValueError` on `transform()`) | **Working (`100%` v2 test sample parity on v2 & v3 inputs)** | Restored rollback safety |
| **v3.0.0 ML Test Performance** | Acc `99.65%`, Prec `99.44%`, Rec `100%`, F1 `99.72%`, MCC `0.9925`, AUC `0.999918`, Brier `0.003287` | Acc `99.65%`, Prec `99.44%`, Rec `100%`, F1 `99.72%`, MCC `0.9925`, AUC `0.999918`, Brier `0.003287` | **Exact parity (`0.0` drift)** |
| **Single-Row Inference Latency** | `45.85 ms` mean | **`14.39 ms` mean** (`p95 = 15.26 ms`) | **-68.6% latency reduction** |
| **4-Worker `/explain` Concurrency Mean** | `2,080.01 ms` | **`823.65 ms`** (`p95 = 945.53 ms`) | **-60.4% latency reduction** |
| **Downloadable PDF Report Size** | `8,209,666` bytes (**8.21 MB**) | **`199,358` bytes (~195 KB)** | **-97.6% size reduction** |
| **PDF Export JS Bundle Chunk** | `2,345.74 KB` | **`543.91 KB`** (`186.87 KB` gzip) | **-76.8% chunk reduction** |
| **Lighthouse Scores (`/login`)** | Not measured (blocked) | Perf **99** / A11y **94** / BP **96** / SEO **82** | Baseline measured locally |
| **Lighthouse Scores (`/demo`)** | Not measured (blocked) | Perf **88** / A11y **91** / BP **96** / SEO **82** | Baseline measured locally |
| **Deployment Readiness (Vercel + Render)** | Conditional Hold (`BUG-001`, `BUG-002`) | **Ready** (all builds green, optional eval deps kept in `evaluation/requirements-eval.txt`) | Safe for staged deploy |

---

## Remaining Limitations & Known Scope Boundaries (Documented Honestly)

1. **Synthetic Dataset Characteristics (`BUG-006`):** The underlying dataset (`loan_approval_dataset.csv`) contains a sharp synthetic threshold around `CIBIL = 550`, causing non-linear tree splits near `550`. Rather than fabricating synthetic retraining data to alter decision boundaries, `LoanWise-XAI` preserves the validated `v3.0.0` model (`99.65%` accuracy) and surfaces explicit CIBIL-boundary (`525–575`), OOD (`train_min/train_max`), and LIME low-fidelity (`R² < 0.50`) warnings directly to users.
2. **Offline Training Script Coverage:** `backend/ml/{train_and_evaluate,generate_synthetic_data,evaluate_xai_fairness,promote_model,run_pipeline}.py` are offline batch utilities and show `0%` in runtime API test coverage (`64.20%` total across `backend/`, vs `80%–96%` across runtime API/validation/engine files).
3. **In-Memory Rate Limiter & Latency Buffer:** `SlidingWindowRateLimiter` and `LATENCY_SAMPLES_MS` remain process-local by design to avoid requiring external Redis infrastructure on single-instance deployments; horizontal multi-worker scaling would require a shared Redis store.
4. **Manual Production Deployment Rule:** Production push / Vercel / Render redeployment was intentionally withheld pending user review.
