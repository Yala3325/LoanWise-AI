"""Phase 8: Quantitative SHAP & LIME Validation (Alignment, Additivity, Fidelity, Seed Stability & Latency)."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_DIR))

from backend.explanation_service import explain_loan, extract_shap_values, FEATURE_NAMES as EXPL_FEATURES
from backend.ml.calibration import unwrap_base_estimator
from backend.ml.preprocessing import RAW_FEATURE_COLUMNS, transform_to_dataframe
from backend.ml.registry import load_active_model_bundle

RESULTS_DIR = BASE_DIR / "evaluation" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    model, preprocessor, meta, _ = load_active_model_bundle()
    active_features = meta.get("feature_names", [])
    base_estimator = unwrap_base_estimator(model)

    orig_train = pd.read_csv(BASE_DIR / "dataset" / "splits_v2" / "original_train.csv")
    orig_test = pd.read_csv(BASE_DIR / "dataset" / "splits_v2" / "original_test.csv")
    X_train_proc = transform_to_dataframe(preprocessor, orig_train[RAW_FEATURE_COLUMNS])
    X_test_proc = transform_to_dataframe(preprocessor, orig_test[RAW_FEATURE_COLUMNS])

    # 1. Alignment & Class Direction
    feature_aligned = (list(EXPL_FEATURES) == list(active_features))
    classes_attr = list(getattr(base_estimator, "classes_", [0, 1]))
    class_1_is_approved = (len(classes_attr) == 2 and int(classes_attr[1]) == 1)

    # 2. SHAP Additivity, Latency, & Determinism on 25 diverse test samples
    shap_explainer = shap.TreeExplainer(base_estimator)
    exp_val_raw = np.asarray(shap_explainer.expected_value, dtype=float).ravel()
    base_val = float(exp_val_raw[1]) if len(exp_val_raw) >= 2 else float(exp_val_raw[0])

    sample_indices = list(range(0, min(250, len(X_test_proc)), 10))[:25]
    additivity_errors = []
    shap_latencies_ms = []
    low_cibil_cibil_signs = []
    high_cibil_cibil_signs = []
    top5_sets_shap = []

    cibil_col_idx = active_features.index("numeric__cibil_score")

    for idx in sample_indices:
        row_df = X_test_proc.iloc[[idx]]
        t0 = time.perf_counter()
        raw_out = shap_explainer.shap_values(row_df)
        shap_vals = extract_shap_values(raw_out)
        shap_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        base_prob = float(base_estimator.predict_proba(row_df)[0][1])
        reconstructed = base_val + float(np.sum(shap_vals))
        additivity_errors.append(abs(reconstructed - base_prob))

        cibil_raw = float(orig_test.iloc[idx]["cibil_score"])
        if cibil_raw >= 700:
            high_cibil_cibil_signs.append(float(shap_vals[cibil_col_idx]) > 0)
        elif cibil_raw <= 450:
            low_cibil_cibil_signs.append(float(shap_vals[cibil_col_idx]) < 0)

        top5 = {active_features[i] for i in np.argsort(np.abs(shap_vals))[::-1][:5]}
        top5_sets_shap.append(top5)

    # Repeatability check on index 0 (identical inputs)
    r1 = extract_shap_values(shap_explainer.shap_values(X_test_proc.iloc[[0]]))
    r2 = extract_shap_values(shap_explainer.shap_values(X_test_proc.iloc[[0]]))
    shap_identical_repeat = bool(np.allclose(r1, r2, atol=1e-9))

    # 3. LIME Fidelity, Seed Stability & SHAP-LIME Comparison across 8 instances
    lime_latencies_ms = []
    lime_r2_scores = []
    seed_jaccard_top5 = []
    shap_lime_top5_overlap = []
    shap_lime_dir_agreements = []

    def _pred_fn(arr):
        return model.predict_proba(pd.DataFrame(arr, columns=active_features))

    exp_seed42 = LimeTabularExplainer(
        X_train_proc.values, feature_names=active_features,
        class_names=["Rejected", "Approved"], mode="classification", discretize_continuous=True, random_state=42
    )
    exp_seed99 = LimeTabularExplainer(
        X_train_proc.values, feature_names=active_features,
        class_names=["Rejected", "Approved"], mode="classification", discretize_continuous=True, random_state=99
    )

    def _extract_lime_feat(cond: str) -> str | None:
        for fn in sorted(active_features, key=len, reverse=True):
            if fn in cond:
                return fn
        return None

    for pos_i, idx in enumerate(sample_indices[:8]):
        row_arr = X_test_proc.iloc[idx].values
        t0 = time.perf_counter()
        le1 = exp_seed42.explain_instance(row_arr, _pred_fn, num_features=10, num_samples=2500)
        lime_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        lime_r2_scores.append(float(le1.score))

        le2 = exp_seed99.explain_instance(row_arr, _pred_fn, num_features=10, num_samples=2500)

        feats1 = [_extract_lime_feat(c) for c, _ in le1.as_list(label=1)[:5]]
        feats2 = [_extract_lime_feat(c) for c, _ in le2.as_list(label=1)[:5]]
        s1, s2 = {f for f in feats1 if f}, {f for f in feats2 if f}
        if s1 or s2:
            seed_jaccard_top5.append(len(s1 & s2) / len(s1 | s2))

        # Compare against SHAP on full explain_loan service
        raw_row = orig_test.iloc[idx][RAW_FEATURE_COLUMNS].to_dict()
        full_exp = explain_loan(
            model,
            X_test_proc.iloc[[idx]],
            raw_data=raw_row,
            prepare_input_fn=lambda r: transform_to_dataframe(preprocessor, pd.DataFrame([r])),
        )
        shap_top5 = {item["feature"] for item in full_exp["shap_explanation"][:5]}
        lime_top5 = {_extract_lime_feat(item["feature_condition"]) for item in full_exp["lime_explanation"][:5]} - {None}
        if shap_top5 or lime_top5:
            shap_lime_top5_overlap.append(len(shap_top5 & lime_top5) / len(shap_top5 | lime_top5))
        cmp_rate = full_exp.get("shap_lime_comparison", {}).get("agreement_rate")
        if cmp_rate is not None:
            shap_lime_dir_agreements.append(float(cmp_rate))

    report = {
        "feature_name_alignment": feature_aligned,
        "feature_count": len(active_features),
        "class_1_is_approved": class_1_is_approved,
        "shap_validation": {
            "samples_tested": len(sample_indices),
            "expected_base_value": round(base_val, 6),
            "max_additivity_error_vs_base_estimator_prob": round(float(max(additivity_errors)), 8),
            "mean_additivity_error": round(float(np.mean(additivity_errors)), 8),
            "identical_repeat_deterministic": shap_identical_repeat,
            "high_cibil_positive_direction_rate": round(float(np.mean(high_cibil_cibil_signs)), 4) if high_cibil_cibil_signs else None,
            "low_cibil_negative_direction_rate": round(float(np.mean(low_cibil_cibil_signs)), 4) if low_cibil_cibil_signs else None,
            "latency_mean_ms": round(float(np.mean(shap_latencies_ms)), 2),
            "latency_p95_ms": round(float(np.percentile(shap_latencies_ms, 95)), 2),
        },
        "lime_validation": {
            "samples_tested": 8,
            "surrogate_r2_mean": round(float(np.mean(lime_r2_scores)), 4),
            "surrogate_r2_min": round(float(np.min(lime_r2_scores)), 4),
            "seed_stability_top5_jaccard_mean": round(float(np.mean(seed_jaccard_top5)), 4),
            "latency_mean_ms": round(float(np.mean(lime_latencies_ms)), 2),
        },
        "shap_vs_lime_comparison": {
            "top5_jaccard_overlap_mean": round(float(np.mean(shap_lime_top5_overlap)), 4),
            "directional_agreement_rate_mean": round(float(np.mean(shap_lime_dir_agreements)), 4),
        },
    }
    (RESULTS_DIR / "explainability_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Explainability validation complete -> explainability_validation.json saved.")


if __name__ == "__main__":
    main()

