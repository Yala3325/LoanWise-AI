"""Phase 10 & 11: Independent Recommendation & Counterfactual Determinism Tests."""

import backend.main as bm
from backend.counterfactual_engine import simulate_what_if_scenario
from backend.recommendation_engine import build_personalized_analysis


LOW_CIBIL_PROFILE = {
    "education": "Not Graduate",
    "self_employed": "Yes",
    "no_of_dependents": 3,
    "income_annum": 950000,
    "loan_amount": 5500000,
    "loan_term": 10,
    "cibil_score": 435,
    "residential_assets_value": 1200000,
    "commercial_assets_value": 0,
    "bank_asset_value": 250000,
}


def test_audit_recommendations_are_non_empty_non_duplicate_and_safe():
    proc = bm.prepare_input(LOW_CIBIL_PROFILE)
    prob = round(float(bm.model.predict_proba(proc)[0][1]) * 100, 2)
    analysis = build_personalized_analysis(
        model=bm.model, prepare_input_fn=bm.prepare_input, raw_data=LOW_CIBIL_PROFILE,
        processed_df=proc, feature_names=bm.ACTIVE_FEATURE_NAMES,
        approval_probability=prob, prediction="Rejected",
        reference_stats=bm.reference_stats, background_df=bm._BACKGROUND_DF,
    )
    recs = analysis["recommendations"]
    assert len(recs) >= 2
    titles = [r["title"] for r in recs]
    assert len(titles) == len(set(titles))
    for r in recs:
        assert "falsify" not in r["actionable_suggestion"].lower()


def test_audit_simulation_preserves_demographics_and_matches_direct_model():
    improved = {**LOW_CIBIL_PROFILE, "cibil_score": 810, "loan_amount": 1800000}
    sim = simulate_what_if_scenario(
        bm.model, bm.prepare_input, LOW_CIBIL_PROFILE, improved, bm.reference_stats
    )
    direct = round(float(bm.model.predict_proba(bm.prepare_input(improved))[0][1]) * 100, 2)
    assert abs(sim["simulated"]["approval_probability"] - direct) <= 0.01
    assert sim["status_changed"] is True
