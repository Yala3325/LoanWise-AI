# LoanWise-XAI

Explainable AI (XAI) Loan Approval Decision Support System built with **FastAPI**, **React + Vite**, **scikit-learn / CatBoost / Decision Tree**, **SHAP**, **LIME**, and **Fairlearn**.

---

## Quick Start Commands

Run the backend and frontend in two separate terminals from the repository root (`LoanApproval-XAI`):

### Backend (FastAPI on port `8000`)

```powershell
.\venv\Scripts\Activate.ps1
uvicorn backend.main:app --reload --port 8000
```

### Frontend (React + Vite on port `5173`)

```powershell
cd frontend
npm run dev
```

---

## Centralized Input Validation Architecture

All loan application constraints, currency metadata, error message templates, and financial consistency thresholds are maintained in a single authoritative configuration:

- Backend source: `shared/loan_validation_config.json` (loaded by `backend/validation.py`)
- Frontend source: `frontend/src/config/loanValidationConfig.json` (used by `frontend/src/utils/loanValidation.js`, verified identical to `shared/loan_validation_config.json` via automated tests)
- Runtime sync endpoint: `GET /validation-config` (exposes active limits and observed training distribution ranges)

### Application Validation Limits

| Field | Minimum | Maximum | Accepted Type / Values |
|---|---:|---:|---|
| Education (`education`) | — | — | `Graduate` / `Not Graduate` |
| Self Employed (`self_employed`) | — | — | `Yes` / `No` |
| Number of Dependents (`no_of_dependents`) | 0 | 10 | Integer (0 allowed) |
| Annual Income (`income_annum`) | ₹60,000 | ₹1,00,00,000 | Integer (0 rejected) |
| Loan Amount (`loan_amount`) | ₹10,000 | ₹5,00,00,000 | Integer (0 rejected) |
| Loan Term (`loan_term`) | 1 year | 30 years | Integer (0 rejected) |
| CIBIL Score (`cibil_score`) | 300 | 900 | Integer |
| Residential Assets (`residential_assets_value`) | ₹0 | ₹10,00,00,000 | Integer (0 allowed) |
| Commercial Assets (`commercial_assets_value`) | ₹0 | ₹10,00,00,000 | Integer (0 allowed) |
| Bank Assets (`bank_asset_value`) | ₹0 | ₹10,00,00,000 | Integer (0 allowed) |

> **Note:** `luxury_assets_value` was removed in Model `v3.0.0` after feature-importance, correlation (`r = 0.93` with income vs `r = -0.008` with target), and sensitivity testing showed it distorted asset ratios and caused borderline approval flips. Eligible assets now include only residential, commercial, and bank assets. These limits are application-level constraints, not universal banking eligibility criteria. Invalid inputs (empty fields, negative values, decimals, scientific notation such as `1e6`, `NaN`, `Infinity`, booleans, alphabetic/special characters, unexpected fields, or malformed JSON) are strictly rejected without silent clamping, rounding, or coercion.

---

## Training Dataset Range Analysis (`original_train.csv`, n = 3,415)

| Feature | Train Min | Train Max | Mean | Median | Std Dev | P05 – P95 |
|---|---:|---:|---:|---:|---:|---|
| `no_of_dependents` | 0 | 5 | 2.48 | 2.00 | 1.70 | 0 – 5 |
| `income_annum` | ₹2,00,000 | ₹99,00,000 | ₹50,40,410 | ₹50,00,000 | ₹27,98,597 | ₹6,00,000 – ₹94,00,000 |
| `loan_amount` | ₹3,00,000 | ₹3,95,00,000 | ₹1,50,51,449 | ₹1,44,00,000 | ₹89,97,539 | ₹18,00,000 – ₹3,07,30,000 |
| `loan_term` | 2 | 20 | 10.86 | 10.00 | 5.72 | 2 – 20 |
| `cibil_score` | 300 | 900 | 598.22 | 596.00 | 172.67 | 330 – 868 |
| `residential_assets_value` | ₹0 | ₹2,87,00,000 | ₹74,17,365 | ₹56,00,000 | ₹64,45,136 | ₹3,00,000 – ₹2,08,30,000 |
| `commercial_assets_value` | ₹0 | ₹1,94,00,000 | ₹49,58,799 | ₹37,00,000 | ₹43,45,481 | ₹2,00,000 – ₹1,38,00,000 |
| `bank_asset_value` | ₹0 | ₹1,47,00,000 | ₹49,46,764 | ₹45,00,000 | ₹32,37,725 | ₹5,00,000 – ₹1,11,00,000 |

---

## Model v3.0.0 Comparison (Before vs After Removing `luxury_assets_value`)

| Metric | Baseline `v2.0.0` (With Luxury) | Promoted `v3.0.0` (Without Luxury) |
|---|---|---|
| Active Estimator | Decision Tree (Calibrated) | Random Forest (Calibrated) |
| Raw / Processed Features | 11 / 20 | 10 / 19 |
| Test Accuracy | 1.0000 | 0.9965 |
| Test Precision | 1.0000 | 0.9944 |
| Test Recall | 1.0000 | 1.0000 |
| Test F1-Score | 1.0000 | 0.9972 |
| Test ROC-AUC | 1.0000 | 0.9999 |
| Test Brier Score | 0.0000 | 0.0033 |
| OOD Low-CIBIL Risky Stress Check | Flipped `0.63% -> 99.99%` on luxury alone | Passed (decisively Rejected) |

Rollback artifacts for `v2.0.0` (`models/v2_0_0/`) and `v1.0.0` (`models/v1_legacy/`) are preserved in `models/registry.json`.

All application limits fully enclose the valid training dataset ranges. Valid inputs that fall outside the observed training range (for example, `income_annum = ₹60,000` or `loan_term = 30`) trigger non-blocking **Model Reliability Warnings** rather than being rejected.

---

## Personalized Suggestions, Counterfactuals & What-If Simulator

After each prediction in **New Loan Application** (`POST /explain`), the **Personalized Suggestions & Improvement Analysis** panel displays:

1. **Key Areas for Improvement** — Prioritized (`High` / `Medium` / `Low`) actions combining local Approved-class SHAP contributions (`backend/shap_analyzer.py`), financial ratios (`backend/financial_utils.py`), and model-tested alternatives (`backend/recommendation_engine.py`).
2. **Your Financial Strengths** — Positive SHAP drivers and healthy affordability/collateral indicators.
3. **Recommended Alternative Scenarios** — Realistic counterfactual variations (`loan_amount`, `loan_term`, `cibil_score`, and combined improvements) executed directly on the trained model (`backend/counterfactual_engine.py`).
4. **Interactive What-If Simulator** — Live sliders for CIBIL Score, Loan Amount, and Loan Term calling `POST /simulate` (authenticated, CSRF-protected, rate-limited at 60 requests/min, zero duplicate history writes) with an Original vs Simulated comparison chart.

Standalone endpoints:
- `POST /recommend` — Returns SHAP-backed personalized recommendations without persisting a prediction history record.
- `POST /simulate` — Evaluates `{"original": LoanApplication, "simulated": LoanApplication}` against the active model without persisting history.

### Downloadable PDF Assessment Report
- Client-side multi-page A4 PDF generation via `jsPDF` and `jsPDF-AutoTable` (`frontend/src/utils/generateLoanReport.js`, `frontend/src/components/DownloadReport.jsx`, and `frontend/src/utils/chartExport.js`).
- Embeds Unicode `DejaVuSans` fonts supporting the `₹` symbol (`frontend/src/assets/fonts/dejavuFonts.js`), Indian numbering format, dark-blue/white banking styling, exported Recharts/vector SHAP & simulation charts, and filename `LoanWise-XAI_Report_[ReportID]_[Date].pdf`.

---

## Error Handling & Decision Categories

The system explicitly separates:

1. **Input Validation Errors (`HTTP 422`):** Standardized JSON payload containing `error_code`, `message`, `detail`, and per-field `errors` (`error_code`, `field`, `message`, `limits`). Mapped directly to the corresponding form inputs with focus/scroll recovery.
2. **Financial Consistency Warnings (Non-Blocking):** Computed loan-to-income ratio, total declared assets, loan-to-assets ratio (safe when total assets equal ₹0), and estimated EMI-to-income ratio. Never overrides the ML prediction.
3. **Model Reliability Warnings (Non-Blocking):** Out-of-distribution checks against training dataset bounds and borderline confidence bands (`40%–60%`).
4. **Loan Prediction Result:** Calibrated ML approval/rejection prediction preserved independently of advisory warnings.
5. **System & Explanation Errors:**
   - `HTTP 503` when the model bundle or database is unavailable (without leaking internal file paths, credentials, or stack traces).
   - `HTTP 500` sanitized error responses for unexpected server/preprocessing/inference failures with structured backend logging.
   - Separate SHAP/LIME failure handling in `POST /explain`: if prediction succeeds but explanation generation fails, the endpoint returns `HTTP 200` with the valid prediction alongside `explanation_status` (`"partial"` or `"unavailable"`) and `explanation_error`.

---

## Testing & Verification

### Backend Tests
```powershell
.\venv\Scripts\python.exe -m pytest tests\ -v
```

### Frontend Tests, Lint & Build
```powershell
cd frontend
npm test
npm run lint
npm run build
```
