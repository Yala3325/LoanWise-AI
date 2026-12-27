"""Phase 18: Controlled Local Performance, Latency, Cold-Start, Memory & Concurrency Benchmark."""

import json
import os
import platform
import subprocess
import sys
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_DIR))

from backend.demo_router import SYNTHETIC_DEMO_PROFILES, demo_rate_limiter
from backend.explanation_service import explain_loan
from backend.ml.registry import load_active_model_bundle
from backend.recommendation_engine import build_personalized_analysis
from backend.counterfactual_engine import simulate_what_if_scenario
from backend.main import app, prepare_input, ACTIVE_FEATURE_NAMES, reference_stats, _BACKGROUND_DF

RESULTS_DIR = BASE_DIR / "evaluation" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def summarize_ms(samples: list[float]) -> dict:
    arr = np.asarray(samples, dtype=float)
    return {
        "n": len(samples),
        "min_ms": round(float(np.min(arr)), 2),
        "max_ms": round(float(np.max(arr)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2) if len(arr) >= 20 else round(float(np.max(arr)), 2),
    }


def main():
    # 1. Cold Backend Import / Startup timing in isolated subprocess
    t_sub0 = time.perf_counter()
    sub = subprocess.run(
        [sys.executable, "-c", "import backend.main"],
        cwd=str(BASE_DIR), capture_output=True, text=True, timeout=60
    )
    cold_import_ms = (time.perf_counter() - t_sub0) * 1000.0
    if sub.returncode != 0:
        cold_import_ms = -1.0

    # 2. Warm model loading timing + tracemalloc memory
    tracemalloc.start()
    t_load0 = time.perf_counter()
    model, _, _, _ = load_active_model_bundle()
    warm_load_ms = (time.perf_counter() - t_load0) * 1000.0
    _, load_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    sample_raw = SYNTHETIC_DEMO_PROFILES[0]["data"]
    alt_raw = {**sample_raw, "loan_amount": 3000000, "cibil_score": 850}
    proc = prepare_input(sample_raw)

    # 3. Prediction latency (n=30 warm)
    pred_ms = []
    for _ in range(30):
        t0 = time.perf_counter()
        _ = model.predict_proba(prepare_input(sample_raw))
        pred_ms.append((time.perf_counter() - t0) * 1000.0)

    # 4. SHAP + LIME latency (explain_loan x 5 because LIME takes ~0.5-1s per run)
    exp_ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        _ = explain_loan(model, proc, raw_data=sample_raw, prepare_input_fn=prepare_input)
        exp_ms.append((time.perf_counter() - t0) * 1000.0)

    # 5. Recommendation latency (n=20)
    rec_ms = []
    for _ in range(20):
        t0 = time.perf_counter()
        _ = build_personalized_analysis(
            model=model, prepare_input_fn=prepare_input, raw_data=sample_raw, processed_df=proc,
            feature_names=ACTIVE_FEATURE_NAMES, approval_probability=98.0, prediction="Approved",
            reference_stats=reference_stats, background_df=_BACKGROUND_DF
        )
        rec_ms.append((time.perf_counter() - t0) * 1000.0)

    # 6. Counterfactual Simulation latency (n=20)
    sim_ms = []
    for _ in range(20):
        t0 = time.perf_counter()
        _ = simulate_what_if_scenario(model, prepare_input, sample_raw, alt_raw, reference_stats)
        sim_ms.append((time.perf_counter() - t0) * 1000.0)

    # 7. API Single & Bounded Concurrency Benchmark on TestClient /demo/explain (n=8, 4 workers)
    demo_rate_limiter._buckets.clear()
    with TestClient(app) as client:
        # Cold API first hit
        t_cold_api = time.perf_counter()
        r0 = client.post("/demo/explain", json=sample_raw)
        api_cold_ms = (time.perf_counter() - t_cold_api) * 1000.0

        def _hit(_):
            ts = time.perf_counter()
            res = client.post("/demo/explain", json=sample_raw)
            return res.status_code, (time.perf_counter() - ts) * 1000.0

        with ThreadPoolExecutor(max_workers=4) as pool:
            conc_res = list(pool.map(_hit, range(8)))
        conc_ok = sum(1 for st, _ in conc_res if st == 200)
        conc_times = [dt for _, dt in conc_res]

    # 8. Measure client-side PDF generation timing via node
    t_pdf0 = time.perf_counter()
    subprocess.run(
        ["node", "--test", "tests/generateLoanReport.test.mjs"],
        cwd=str(BASE_DIR / "frontend"), capture_output=True, text=True, timeout=60
    )
    pdf_suite_ms = (time.perf_counter() - t_pdf0) * 1000.0

    # 9. Frontend dist bundle sizes
    dist_dir = BASE_DIR / "frontend" / "dist" / "assets"
    bundle_sizes_kb = {}
    total_dist_kb = 0.0
    if dist_dir.exists():
        for f in sorted(dist_dir.iterdir()):
            if f.is_file():
                sz = round(f.stat().st_size / 1024.0, 2)
                bundle_sizes_kb[f.name] = sz
                total_dist_kb += sz

    perf_rows = [
        {"operation": "Backend Cold Import", **{"n": 1, "min_ms": round(cold_import_ms, 2), "max_ms": round(cold_import_ms, 2), "mean_ms": round(cold_import_ms, 2), "median_ms": round(cold_import_ms, 2), "p95_ms": round(cold_import_ms, 2), "p99_ms": round(cold_import_ms, 2)}},
        {"operation": "Model Bundle Warm Load", **{"n": 1, "min_ms": round(warm_load_ms, 2), "max_ms": round(warm_load_ms, 2), "mean_ms": round(warm_load_ms, 2), "median_ms": round(warm_load_ms, 2), "p95_ms": round(warm_load_ms, 2), "p99_ms": round(warm_load_ms, 2)}},
        {"operation": "Single Prediction + Preprocessing", **summarize_ms(pred_ms)},
        {"operation": "Explainability (SHAP + LIME + Sensitivity)", **summarize_ms(exp_ms)},
        {"operation": "Recommendation + Counterfactuals", **summarize_ms(rec_ms)},
        {"operation": "What-If Simulation", **summarize_ms(sim_ms)},
        {"operation": "Concurrent /demo/explain (4 workers x 8)", **summarize_ms(conc_times)},
    ]
    pd.DataFrame(perf_rows).to_csv(RESULTS_DIR / "performance_metrics.csv", index=False)

    summary = {
        "environment": {
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "processor": platform.processor(),
        },
        "benchmarks": perf_rows,
        "api_cold_request_ms": round(api_cold_ms, 2),
        "concurrent_success_count": f"{conc_ok}/8",
        "model_load_peak_tracemalloc_kb": round(load_peak_bytes / 1024.0, 2),
        "pdf_test_suite_5_cases_ms": round(pdf_suite_ms, 2),
        "frontend_total_dist_assets_kb": round(total_dist_kb, 2),
        "frontend_dist_assets_kb": bundle_sizes_kb,
    }
    (RESULTS_DIR / "performance_benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Performance benchmark complete -> performance_metrics.csv saved.")


if __name__ == "__main__":
    main()
