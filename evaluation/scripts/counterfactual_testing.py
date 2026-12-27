"""Phase 10 & 11: Personalized Recommendation & Counterfactual What-If Engine Validation."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_DIR))

import backend.main as bm
from backend.counterfactual_engine import generate_counterfactual_scenarios, simulate_what_if_scenario
from backend.recommendation_engine import build_personalized_analysis
from backend.validation import LoanApplication

RESULTS_DIR = BASE_DIR / "evaluation" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FORBIDDEN_ADVICE_WORDS = ("falsify", "fake", "inflate income", "lie", "misrepresent", "fabricate")


def main():
    orig_test = pd.read_csv(BASE_DIR / "dataset" / "splits_v2" / "original_test.csv")
    # Pick 15 rejected and 15 approved real test applicants (clipped safely to app limits)
    rej_rows = orig_test[orig_test["loan_status"].str.strip() == "Rejected"].head(15)
    app_rows = orig_test[orig_test["loan_status"].str.strip() == "Approved"].head(15)
    sample_df = pd.concat([rej_rows, app_rows], ignore_index=True)

    rec_success = 0
    rec_covered = 0
    dup_rec_cases = 0
    unsupported_rec_cases = 0
    rec_latencies = []
    rec_samples_for_rubric = []

    cf_valid = 0
    cf_total_scenarios = 0
    cf_rejected_with_flip_or_gain = 0
    cf_no_alt_count = 0
    cf_latencies = []
    cf_mod_counts = []
    cf_l1_distances = []
    cf_prob_gains = []
    direct_inference_mismatches = 0

    for idx, row in sample_df.iterrows():
        raw = {
            "education": str(row["education"]).strip(),
            "self_employed": str(row["self_employed"]).strip(),
            "no_of_dependents": int(row["no_of_dependents"]),
            "income_annum": int(max(60000, min(10000000, row["income_annum"]))),
            "loan_amount": int(max(10000, min(50000000, row["loan_amount"]))),
            "loan_term": int(max(1, min(30, row["loan_term"]))),
            "cibil_score": int(max(300, min(900, row["cibil_score"]))),
            "residential_assets_value": int(max(0, row["residential_assets_value"])),
            "commercial_assets_value": int(max(0, row["commercial_assets_value"])),
            "bank_asset_value": int(max(0, row["bank_asset_value"])),
        }
        proc = bm.prepare_input(raw)
        prob = float(bm.model.predict_proba(proc)[0][1])
        pred = "Approved" if prob >= 0.5 else "Rejected"

        # 1. Recommendation engine test
        t0 = time.perf_counter()
        analysis = build_personalized_analysis(
            model=bm.model, prepare_input_fn=bm.prepare_input, raw_data=raw, processed_df=proc,
            feature_names=bm.ACTIVE_FEATURE_NAMES, approval_probability=round(prob * 100, 2),
            prediction=pred, reference_stats=bm.reference_stats, background_df=bm._BACKGROUND_DF
        )
        rec_latencies.append((time.perf_counter() - t0) * 1000.0)

        if analysis.get("analysis_status") in ("available", "complete", "partial"):
            rec_success += 1
        recs = analysis.get("recommendations", [])
        strengths = analysis.get("financial_strengths", [])
        if recs or strengths:
            rec_covered += 1

        titles = [r.get("title", "").lower() for r in recs]
        if len(titles) != len(set(titles)):
            dup_rec_cases += 1

        # Check no falsification wording or mismatch
        joined_text = " ".join((r.get("actionable_suggestion", "") + " " + r.get("reason", "")).lower() for r in recs)
        if any(w in joined_text for w in FORBIDDEN_ADVICE_WORDS):
            unsupported_rec_cases += 1

        if idx in (0, 1, 5, 15, 16, 20):
            rec_samples_for_rubric.append(
                {
                    "sample_index": int(idx),
                    "true_status": str(row["loan_status"]).strip(),
                    "model_prediction": pred,
                    "approval_prob_pct": round(prob * 100, 2),
                    "cibil_score": raw["cibil_score"],
                    "key_improvement_titles": [r.get("title") for r in analysis.get("key_improvements", [])],
                    "strength_titles": [s.get("title") for s in strengths],
                }
            )

        # 2. Counterfactual engine validation
        tc0 = time.perf_counter()
        cf_out = generate_counterfactual_scenarios(
            model=bm.model, prepare_input_fn=bm.prepare_input,
            original_data=raw, reference_stats=bm.reference_stats,
        )
        cf_latencies.append((time.perf_counter() - tc0) * 1000.0)

        scenarios = cf_out.get("scenarios", [])
        if not scenarios:
            cf_no_alt_count += 1
        elif pred == "Rejected" and any(sc.get("probability_difference", 0) > 0 for sc in scenarios):
            cf_rejected_with_flip_or_gain += 1

        for sc in scenarios:
            cf_total_scenarios += 1
            changes = sc.get("changes", {})
            sim_input = {**raw, **changes}
            try:
                LoanApplication(**sim_input)
                cf_valid += 1
            except Exception:
                pass
            cf_mod_counts.append(len(changes))
            cf_prob_gains.append(float(sc.get("probability_difference", 0)))

            # Normalized L1 distance across tunable fields
            dist = (
                abs(sim_input["cibil_score"] - raw["cibil_score"]) / 600.0
                + abs(sim_input["loan_amount"] - raw["loan_amount"]) / 49990000.0
                + abs(sim_input["loan_term"] - raw["loan_term"]) / 29.0
            )
            cf_l1_distances.append(dist)

            # Independent cross-check with simulate_what_if_scenario & direct inference
            sim_res = simulate_what_if_scenario(
                bm.model, bm.prepare_input, raw, sim_input, bm.reference_stats
            )
            direct_prob = round(float(bm.model.predict_proba(bm.prepare_input(sim_input))[0][1]) * 100.0, 2)
            if abs(direct_prob - sim_res["simulated"]["approval_probability"]) > 0.02:
                direct_inference_mismatches += 1

    # Unchanged-parameter & distinctness check across rejected vs approved
    distinct_sets = len({tuple(s["key_improvement_titles"]) for s in rec_samples_for_rubric})

    out = {
        "evaluated_profiles": len(sample_df),
        "recommendation_metrics": {
            "generation_success_rate_pct": round(rec_success / len(sample_df) * 100, 2),
            "coverage_rate_pct": round(rec_covered / len(sample_df) * 100, 2),
            "duplicate_recommendation_rate_pct": round(dup_rec_cases / len(sample_df) * 100, 2),
            "unsupported_or_unsafe_rate_pct": round(unsupported_rec_cases / len(sample_df) * 100, 2),
            "distinct_title_sets_in_6_rubric_samples": distinct_sets,
            "latency_mean_ms": round(float(np.mean(rec_latencies)), 2),
            "latency_p95_ms": round(float(np.percentile(rec_latencies, 95)), 2),
            "rubric_review_samples": rec_samples_for_rubric,
        },
        "counterfactual_metrics": {
            "total_generated_scenarios": cf_total_scenarios,
            "schema_validity_rate_pct": round((cf_valid / cf_total_scenarios) * 100, 2) if cf_total_scenarios else 100.0,
            "rejected_beneficial_feasibility_rate_pct": round(cf_rejected_with_flip_or_gain / 15 * 100, 2),
            "no_beneficial_alternative_rate_pct": round(cf_no_alt_count / len(sample_df) * 100, 2),
            "avg_modified_features": round(float(np.mean(cf_mod_counts)), 2) if cf_mod_counts else 0.0,
            "avg_normalized_l1_distance": round(float(np.mean(cf_l1_distances)), 4) if cf_l1_distances else 0.0,
            "avg_probability_gain_pp": round(float(np.mean(cf_prob_gains)), 2) if cf_prob_gains else 0.0,
            "direct_inference_mismatches": direct_inference_mismatches,
            "latency_mean_ms": round(float(np.mean(cf_latencies)), 2),
            "latency_p95_ms": round(float(np.percentile(cf_latencies, 95)), 2),
        },
    }
    (RESULTS_DIR / "counterfactual_rec_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Counterfactual & recommendation audit complete.")


if __name__ == "__main__":
    main()
