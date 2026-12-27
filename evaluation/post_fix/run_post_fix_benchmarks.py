"""Post-fix ML regression verification, LightGBM 5-fold benchmark, and LIME concurrency test."""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_DIR))

from backend.explanation_service import explain_loan
from backend.ml.preprocessing import RAW_FEATURE_COLUMNS, transform_to_dataframe
from backend.ml.registry import load_active_model_bundle
from evaluation.scripts.model_comparison import main as run_full_model_comparison, build_candidate_models
import evaluation.scripts.model_comparison as mc_mod

POST_FIX_DIR = BASE_DIR / "evaluation" / "post_fix"
POST_FIX_DIR.mkdir(parents=True, exist_ok=True)


def verify_post_fix_v3_regression():
    orig_test = pd.read_csv(BASE_DIR / "dataset" / "splits_v2" / "original_test.csv")
    y_test = (orig_test["loan_status"].astype(str).str.strip().str.lower() == "approved").astype(int).to_numpy()
    m, p, meta, _ = load_active_model_bundle()
    x_df = transform_to_dataframe(p, orig_test[RAW_FEATURE_COLUMNS])

    probs = m.predict_proba(x_df)[:, 1]
    preds = (probs >= 0.5).astype(int)

    # Warm 1-row latency benchmark (50 sequential calls on DataFrame)
    latencies = []
    for i in range(50):
        row = x_df.iloc[i : i + 1]
        t0 = time.perf_counter()
        _ = m.predict_proba(row)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    return {
        "model_version": meta["version"],
        "model_name": meta["model_name"],
        "test_samples": int(len(y_test)),
        "accuracy": round(float(accuracy_score(y_test, preds)), 6),
        "precision": round(float(precision_score(y_test, preds)), 6),
        "recall": round(float(recall_score(y_test, preds)), 6),
        "f1_score": round(float(f1_score(y_test, preds)), 6),
        "mcc": round(float(matthews_corrcoef(y_test, preds)), 6),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 6),
        "brier_score": round(float(brier_score_loss(y_test, probs)), 6),
        "warm_1row_latency_mean_ms": round(float(np.mean(latencies)), 2),
        "warm_1row_latency_p95_ms": round(float(np.percentile(latencies, 95)), 2),
    }


def benchmark_explain_concurrency(n_workers: int = 4, n_requests: int = 8):
    m, p, _, _ = load_active_model_bundle()
    raw_sample = {
        "education": "Graduate",
        "self_employed": "No",
        "no_of_dependents": 1,
        "income_annum": 2400000,
        "loan_amount": 3500000,
        "loan_term": 12,
        "cibil_score": 760,
        "residential_assets_value": 4500000,
        "commercial_assets_value": 1200000,
        "bank_asset_value": 1800000,
    }

    def prep_fn(d):
        return transform_to_dataframe(p, pd.DataFrame([d])[RAW_FEATURE_COLUMNS])

    x_df = prep_fn(raw_sample)

    # Sequential warm timing
    seq_ms = []
    for _ in range(3):
        t0 = time.perf_counter()
        expl = explain_loan(m, x_df.values, raw_data=raw_sample, prepare_input_fn=prep_fn)
        seq_ms.append((time.perf_counter() - t0) * 1000.0)

    # 4-worker concurrency timing
    def task(_):
        t0 = time.perf_counter()
        _ = explain_loan(m, x_df.values, raw_data=raw_sample, prepare_input_fn=prep_fn)
        return (time.perf_counter() - t0) * 1000.0

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        conc_ms = list(pool.map(task, range(n_requests)))

    return {
        "warm_sequential_explain_mean_ms": round(float(np.mean(seq_ms)), 2),
        "concurrent_4worker_explain_mean_ms": round(float(np.mean(conc_ms)), 2),
        "concurrent_4worker_explain_p95_ms": round(float(np.percentile(conc_ms, 95)), 2),
        "lime_r2_sample": expl.get("lime_r2"),
        "lime_fidelity_warning_sample": expl.get("lime_fidelity_warning"),
    }


def main():
    v3_reg = verify_post_fix_v3_regression()
    conc = benchmark_explain_concurrency()

    # Run full comparison including newly installed LightGBM into evaluation/post_fix/
    orig_results_dir = mc_mod.RESULTS_DIR
    orig_charts_dir = mc_mod.CHARTS_DIR
    mc_mod.RESULTS_DIR = POST_FIX_DIR
    mc_mod.CHARTS_DIR = POST_FIX_DIR
    try:
        assert "LightGBM" in build_candidate_models(), "LightGBM missing!"
        run_full_model_comparison()
    finally:
        mc_mod.RESULTS_DIR = orig_results_dir
        mc_mod.CHARTS_DIR = orig_charts_dir

    comp_rows = json.loads((POST_FIX_DIR / "model_comparison.json").read_text(encoding="utf-8"))
    summary = {
        "v3_regression": v3_reg,
        "explain_concurrency": conc,
        "model_comparison_with_lightgbm": comp_rows,
    }
    (POST_FIX_DIR / "post_fix_benchmarks.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
