# LoanWise AI Model 2.0 — ML Architecture & Versioning Guide

## Overview
LoanWise AI Model 2.0 separates raw dataset preservation, class-conditional synthetic expansion (50,000 records), unified preprocessing with financial affordability features, multi-model validation/calibration, XAI + Fairlearn evaluation, and safe versioned deployment with v1 rollback support.

## Pipeline Stages (`backend/ml/`)
1. **Phase 2 — Synthetic Expansion (`backend/ml/generate_synthetic_data.py`)**
   - Preserves cleaned original records in `dataset/raw/original_loan_dataset.csv` (4,269 records).
   - Splits 80/20 stratified into `dataset/splits_v2/original_train.csv` (3,415) and `original_test.csv` (854) **before** synthetic fitting.
   - Fits a Class-Conditional Gaussian Copula exclusively on `original_train.csv`, generating 45,731 domain-constrained records (`dataset/synthetic/synthetic_loan_dataset.csv`).
   - Combines into `dataset/combined/combined_loan_dataset.csv` (50,000 records with `source` = `original` | `synthetic`) and writes `reports/dataset_quality_report.json`.

2. **Phase 3 — Unified Preprocessing (`backend/ml/preprocessing.py`)**
   - `LoanFeatureEngineer` sanitizes negative asset values (`>= 0`) and engineers `total_assets`, `loan_to_income`, `estimated_annual_emi`, `emi_to_income`, `assets_to_loan`, `liquid_assets_to_loan`, and `income_per_dependent`.
   - Used identically in training, evaluation, `/predict`, `/explain`, SHAP, and LIME.
   - `evaluate_prediction_reliability()` flags borderline confidence (`40%–60%`) and out-of-distribution ratios with `Manual Review` guidance.

3. **Phases 4–6 — Training, Ablation & Calibration (`backend/ml/train_and_evaluate.py`)**
   - Benchmarks Logistic Regression, Decision Tree, Random Forest, XGBoost, CatBoost, and LightGBM (if installed) across `original_only` and `25%`/`50%`/`100%` synthetic mixes on untouched `original_test.csv`.
   - Tunes CatBoost with early stopping and applies Platt calibration (`CalibratedModelWrapper`) only when validation Brier score improves.
   - Outputs `reports/model_comparison.csv`, `reports/ablation_model_comparison.csv`, `reports/classification_report.json`, `reports/training_summary.json`, and 4 diagnostic curves (`confusion_matrix.png`, `roc_curve.png`, `precision_recall_curve.png`, `calibration_curve.png`).
   - Saves candidate bundle to `models/v2_0_0/` without overwriting `models/catboost.joblib`.

4. **Phases 8–9 — XAI & Fairlearn (`backend/ml/evaluate_xai_fairness.py`)**
   - Generates SHAP & LIME reports for the active Model 2.0 estimator and separates `original` vs `synthetic` metrics in `reports/fairness_detailed_report.json` and `reports/fairness_report.csv`.

5. **Phase 11 — Registry & Rollback (`backend/ml/promote_model.py`, `backend/ml/registry.py`)**
   - Backs up legacy v1 artifacts to `models/v1_legacy/`.
   - Promotes `v2.0.0` in `models/registry.json` only after passing quality & performance gates (`ROC-AUC >= 0.95`, `F1 >= 0.93`, `Brier <= 0.08`).
   - Supports rollback via `python -c "from backend.ml.promote_model import rollback_to_v1; rollback_to_v1()"`.

## Running the Full Pipeline Locally
```powershell
cd "D:\Team 12\LoanApproval-XAI"
.\venv\Scripts\python.exe -m backend.ml.run_pipeline
.\venv\Scripts\python.exe -m pytest tests\test_auth_and_api.py tests\test_ml_pipeline_v2.py -v
cd frontend
npm run build
```
