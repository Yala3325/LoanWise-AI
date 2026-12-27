# LoanWise-XAI Independent Evaluation Suite

Self-contained technical audit, benchmarking, QA test suite, and report artifacts inside `evaluation/`. Application source code (`backend/`, `frontend/`, `models/`, `dataset/`) was **not** altered during evaluation.

## Directory Structure

- `scripts/` — Reproducible empirical audit scripts (dataset quality, independent model eval, 7-model comparison, 4-way feature ablation, 120-scenario behavioral test, XAI validation, Fairlearn fairness eval, counterfactual/recommendation audit, performance benchmark).
- `tests/` — Isolated pytest suite covering boundary validation, prediction invariants, Python reference vs JS EMI/Stress calculations, recommendation safety, and API/RBAC security.
- `results/` — Raw CSV/JSON experimental outputs, `pytest` log, Playwright E2E JSON, and sample exported report PDF.
- `charts/` — Publication-ready matplotlib charts generated directly from evaluation runs.
- `screenshots/` — Headless Microsoft Edge Playwright screenshots across desktop & mobile (`320px`, `375px`, `768px`, `1366px`, `1920px`).
- `e2e_playwright_audit.py` — End-to-end headless Edge browser verification across guest demo, PDF download, responsive viewports, registration, fairness, history, and admin dashboards.
- `generate_evaluation_pdf.mjs` — Compiles `FINAL_EVALUATION_REPORT.pdf` with embedded charts using `jsPDF` + `DejaVuSans`.

## Reproducible Audit Commands

Run from repository root (`d:\Team 12\LoanApproval-XAI`):

```powershell
# 1. Core ML, Dataset, Ablation, XAI, Fairness, Scenario, Counterfactual & Performance Audits
foreach ($s in @('dataset_validation.py','model_evaluation.py','model_comparison.py','feature_ablation.py','explainability_validation.py','fairness_evaluation.py','scenario_testing.py','counterfactual_testing.py','performance_benchmark.py')) { .\venv\Scripts\python.exe "evaluation/scripts/$s" }

# 2. Isolated Evaluation & Regression Pytest Suites
.\venv\Scripts\python.exe -m pytest evaluation/tests/ tests/ -v

# 3. Frontend Unit Tests, Oxlint & Production Build
Set-Location frontend; npm test; npm run lint; npm run build; Set-Location ..

# 4. Headless Microsoft Edge Playwright E2E + Responsive Viewport Audit
python evaluation/e2e_playwright_audit.py

# 5. Generate Final Evaluation Report PDF
node evaluation/generate_evaluation_pdf.mjs
```

## Software & Environment Recorded

- **OS:** Windows 11 (`Windows-11-10.0.26300-SP0`), 12-core Intel64
- **Python:** `3.14.0` (`scikit-learn==1.9.1`, `xgboost==3.4.1`, `catboost==1.2.10`, `shap==0.54.1`, `lime==0.2.0.1`, `fairlearn==0.15.0`, `fastapi==0.166.0`, `pydantic==2.14.4`)
- **Playwright Browser:** Microsoft Edge `159.0.4402.78` (Headless)
- **Random Seeds:** `42` (split/comparison baseline), multi-seed stability `(7, 21, 42, 77, 99)`
