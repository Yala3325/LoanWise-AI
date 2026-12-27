"""Phase 7: 120-Scenario Behavioral, Consistency, Reliability & OAT Sensitivity Testing."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_DIR))

import backend.main as bm
from backend.ml.preprocessing import evaluate_prediction_reliability
from backend.recommendation_engine import build_personalized_analysis
from backend.validation import LoanApplication, analyze_financial_consistency

RESULTS_DIR = BASE_DIR / "evaluation" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def generate_scenarios(seed: int = 42) -> list[tuple[str, dict]]:
    rng = np.random.default_rng(seed)
    scenarios: list[tuple[str, dict]] = []

    def add(cat: str, **overrides):
        base = {
            "education": "Graduate",
            "self_employed": "No",
            "no_of_dependents": 2,
            "income_annum": 2400000,
            "loan_amount": 4800000,
            "loan_term": 10,
            "cibil_score": 720,
            "residential_assets_value": 4500000,
            "commercial_assets_value": 1500000,
            "bank_asset_value": 1200000,
        }
        base.update(overrides)
        scenarios.append((cat, LoanApplication(**base).model_dump()))

    # 17 structured buckets x 6 = 102 + 18 randomized valid edge probes = 120 scenarios
    for inc, cib in [(6000000, 820), (8000000, 880), (4500000, 770), (9500000, 850), (3600000, 740), (7200000, 795)]:
        add("High Income + High CIBIL", income_annum=inc, cibil_score=cib)
    for inc, cib in [(6500000, 340), (8500000, 420), (5000000, 490), (9200000, 380), (4800000, 450), (7000000, 510)]:
        add("High Income + Low CIBIL", income_annum=inc, cibil_score=cib)
    for inc, cib in [(180000, 810), (300000, 860), (240000, 760), (420000, 840), (120000, 790), (480000, 740)]:
        add("Low Income + High CIBIL", income_annum=inc, loan_amount=inc * 2, cibil_score=cib)
    for inc, cib in [(180000, 350), (300000, 420), (240000, 390), (400000, 480), (150000, 320), (450000, 440)]:
        add("Low Income + Low CIBIL", income_annum=inc, loan_amount=inc * 3, cibil_score=cib)
    for inc, loan in [(200000, 4000000), (350000, 9000000), (500000, 15000000), (600000, 25000000), (800000, 35000000), (400000, 12000000)]:
        add("High Loan + Low Income", income_annum=inc, loan_amount=loan, cibil_score=740)
    for inc, loan in [(8000000, 100000), (6000000, 250000), (5000000, 50000), (9000000, 500000), (4500000, 300000), (7500000, 150000)]:
        add("Small Loan + High Income", income_annum=inc, loan_amount=loan, cibil_score=760)
    for cib in (400, 550, 650, 720, 800, 870):
        add("Zero Declared Assets", cibil_score=cib, residential_assets_value=0, commercial_assets_value=0, bank_asset_value=0)
    for mul in (1, 2, 3, 4, 5, 6):
        add("High Asset Ownership", residential_assets_value=15000000 * mul, commercial_assets_value=8000000 * mul, bank_asset_value=5000000 * mul)
    for cib in (450, 560, 620, 710, 780, 840):
        add("Self-Employed", self_employed="Yes", cibil_score=cib)
    for cib in (450, 560, 620, 710, 780, 840):
        add("Non-Self-Employed", self_employed="No", cibil_score=cib)
    for cib in (480, 580, 680, 740, 810, 860):
        add("Graduate", education="Graduate", cibil_score=cib)
    for cib in (480, 580, 680, 740, 810, 860):
        add("Not Graduate", education="Not Graduate", cibil_score=cib)
    for dep in (0, 1, 3, 5, 8, 10):
        add("Dependents Sweep", no_of_dependents=dep)
    for term in (1, 2, 5, 15, 25, 30):
        add("Term Sweep", loan_term=term)
    for cib in (520, 535, 548, 552, 565, 580):
        add("Borderline Credit Score", cibil_score=cib)
    for overrides in [
        {"income_annum": 60000, "loan_amount": 10000, "loan_term": 1, "cibil_score": 300},
        {"income_annum": 10000000, "loan_amount": 50000000, "loan_term": 30, "cibil_score": 900},
        {"income_annum": 60000, "loan_amount": 50000000, "loan_term": 30, "cibil_score": 880},
        {"income_annum": 10000000, "loan_amount": 10000, "loan_term": 1, "cibil_score": 300},
        {"residential_assets_value": 100000000, "commercial_assets_value": 100000000, "bank_asset_value": 100000000},
        {"no_of_dependents": 10, "income_annum": 60000, "loan_amount": 250000, "cibil_score": 600},
    ]:
        add("Extreme Valid Boundary", **overrides)
    for overrides in [
        {"cibil_score": 350, "bank_asset_value": 80000000, "loan_amount": 2000000},
        {"cibil_score": 890, "income_annum": 100000, "loan_amount": 20000000},
        {"loan_term": 1, "loan_amount": 30000000, "income_annum": 2000000, "cibil_score": 780},
        {"loan_term": 30, "loan_amount": 50000, "income_annum": 5000000, "cibil_score": 450},
        {"no_of_dependents": 9, "income_annum": 900000, "cibil_score": 650, "self_employed": "Yes"},
        {"commercial_assets_value": 50000000, "residential_assets_value": 0, "bank_asset_value": 0, "cibil_score": 520},
    ]:
        add("Unusual Combinations", **overrides)

    # Fill to 120 with seeded valid randomized profiles
    while len(scenarios) < 120:
        inc = int(rng.integers(100000, 9500000))
        loan = int(rng.integers(50000, min(40000000, inc * 8)))
        add(
            "Seeded Random Profile",
            education=str(rng.choice(["Graduate", "Not Graduate"])),
            self_employed=str(rng.choice(["Yes", "No"])),
            no_of_dependents=int(rng.integers(0, 8)),
            income_annum=inc,
            loan_amount=loan,
            loan_term=int(rng.integers(2, 25)),
            cibil_score=int(rng.integers(320, 895)),
            residential_assets_value=int(rng.integers(0, 25000000)),
            commercial_assets_value=int(rng.integers(0, 15000000)),
            bank_asset_value=int(rng.integers(0, 12000000)),
        )

    return scenarios


def main():
    scenarios = generate_scenarios()
    rows = []
    unexpected_flags = []

    for idx, (cat, data) in enumerate(scenarios, start=1):
        t0 = time.perf_counter()
        proc = bm.prepare_input(data)
        probs = bm.model.predict_proba(proc)[0]
        p_app = float(probs[1])
        pred = "Approved" if p_app >= 0.5 else "Rejected"
        rel = evaluate_prediction_reliability(data, p_app, reference_stats=bm.reference_stats)
        _ = analyze_financial_consistency(data, reference_stats=bm.reference_stats)
        rec = build_personalized_analysis(
            model=bm.model, prepare_input_fn=bm.prepare_input, raw_data=data, processed_df=proc,
            feature_names=bm.ACTIVE_FEATURE_NAMES, approval_probability=round(p_app * 100, 2),
            prediction=pred, reference_stats=bm.reference_stats, background_df=bm._BACKGROUND_DF
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        pos_top = rec.get("shap_summary", {}).get("positive_contributors", [])[:2]
        neg_top = rec.get("shap_summary", {}).get("negative_contributors", [])[:2]
        top_pos_str = "; ".join(f"{x['label']}({x['shap_value']:+.3f})" for x in pos_top)
        top_neg_str = "; ".join(f"{x['label']}({x['shap_value']:+.3f})" for x in neg_top)

        obs = []
        if data["cibil_score"] < 450 and pred == "Approved":
            obs.append("Unexpected approval for CIBIL<450")
            unexpected_flags.append({"scenario_id": idx, "category": cat, "issue": obs[-1], "prob": round(p_app * 100, 2), "data": data})
        if data["loan_amount"] > data["income_annum"] * 12 and pred == "Approved" and data["cibil_score"] < 600:
            obs.append("Approved despite >12x LTI and CIBIL<600")
            unexpected_flags.append({"scenario_id": idx, "category": cat, "issue": obs[-1], "prob": round(p_app * 100, 2), "data": data})

        rows.append(
            {
                "scenario_id": idx,
                "category": cat,
                "education": data["education"],
                "self_employed": data["self_employed"],
                "no_of_dependents": data["no_of_dependents"],
                "income_annum": data["income_annum"],
                "loan_amount": data["loan_amount"],
                "loan_term": data["loan_term"],
                "cibil_score": data["cibil_score"],
                "total_assets": data["residential_assets_value"] + data["commercial_assets_value"] + data["bank_asset_value"],
                "prediction": pred,
                "assessment_outcome": rel["assessment_outcome"],
                "approval_prob_pct": round(p_app * 100, 2),
                "reliability_indicator": rel["reliability_indicator"],
                "top_positive_shap": top_pos_str,
                "top_negative_shap": top_neg_str,
                "recommendation_count": len(rec.get("recommendations", [])),
                "processing_ms": round(elapsed_ms, 2),
                "behavioral_observation": "; ".join(obs) if obs else "Normal behavioral response",
            }
        )

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "scenario_results.csv", index=False)

    # Identical repeatability test on first 20 scenarios
    repeat_mismatches = 0
    for _, d in scenarios[:20]:
        p1 = float(bm.model.predict_proba(bm.prepare_input(d))[0][1])
        p2 = float(bm.model.predict_proba(bm.prepare_input(d))[0][1])
        if abs(p1 - p2) > 1e-12:
            repeat_mismatches += 1

    # OAT controlled sensitivity tests on moderate applicant
    base_oat = scenarios[0][1].copy()
    oat_cibil = []
    for c in (350, 450, 520, 560, 620, 720, 820, 890):
        d = {**base_oat, "cibil_score": c}
        p = float(bm.model.predict_proba(bm.prepare_input(d))[0][1]) * 100
        oat_cibil.append({"cibil_score": c, "approval_prob_pct": round(p, 2)})

    oat_loan = []
    for la in (500000, 2000000, 5000000, 12000000, 25000000, 45000000):
        d = {**base_oat, "loan_amount": la, "cibil_score": 560}
        p = float(bm.model.predict_proba(bm.prepare_input(d))[0][1]) * 100
        oat_loan.append({"loan_amount": la, "approval_prob_pct": round(p, 2)})

    summary = {
        "total_scenarios": len(rows),
        "approved_count": sum(1 for r in rows if r["prediction"] == "Approved"),
        "rejected_count": sum(1 for r in rows if r["prediction"] == "Rejected"),
        "manual_review_count": sum(1 for r in rows if r["assessment_outcome"] == "Manual Review Recommended"),
        "reliability_distribution": {
            k: sum(1 for r in rows if r["reliability_indicator"] == k)
            for k in ("High Data Support", "Limited Data Support", "Outside Validated Range")
        },
        "repeatability_mismatches_out_of_20": repeat_mismatches,
        "unexpected_behavior_flags": unexpected_flags,
        "oat_cibil_sweep": oat_cibil,
        "oat_loan_amount_sweep_at_cibil_560": oat_loan,
    }
    (RESULTS_DIR / "scenario_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Scenario testing complete: {len(rows)} scenarios evaluated, {len(unexpected_flags)} flags.")


if __name__ == "__main__":
    main()
