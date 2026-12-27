"""Phase 3 & 6: Independent Prediction Consistency, Luxury Exclusion & Reliability Tests."""

import pandas as pd
import backend.main as bm
from backend.ml.preprocessing import evaluate_prediction_reliability


BASE_INPUT = {
    "education": "Graduate",
    "self_employed": "No",
    "no_of_dependents": 2,
    "income_annum": 2800000,
    "loan_amount": 4500000,
    "loan_term": 12,
    "cibil_score": 815,
    "residential_assets_value": 8500000,
    "commercial_assets_value": 2000000,
    "bank_asset_value": 2500000,
}


def test_audit_identical_inputs_yield_identical_probabilities():
    df = bm.prepare_input(BASE_INPUT)
    p1 = float(bm.model.predict_proba(df)[0][1])
    p2 = float(bm.model.predict_proba(df)[0][1])
    assert abs(p1 - p2) < 1e-12


def test_audit_model_feature_count_and_absence_of_luxury_assets():
    assert not any("luxury" in f.lower() for f in bm.ACTIVE_FEATURE_NAMES)
    df = bm.prepare_input(BASE_INPUT)
    assert df.shape == (1, len(bm.ACTIVE_FEATURE_NAMES))
    assert not df.isna().any().any()


def test_audit_reliability_indicator_distinguishes_ood_vs_core():
    p_core = float(bm.model.predict_proba(bm.prepare_input(BASE_INPUT))[0][1])
    rel_core = evaluate_prediction_reliability(BASE_INPUT, p_core, reference_stats=bm.reference_stats)
    assert rel_core["reliability_indicator"] == "High Data Support"
    assert rel_core["assessment_outcome"] == "Predicted Approval"

    ood = {
        **BASE_INPUT,
        "income_annum": 80000,
        "loan_amount": 45000000,
        "residential_assets_value": 0,
        "commercial_assets_value": 0,
        "bank_asset_value": 0,
    }
    p_ood = float(bm.model.predict_proba(bm.prepare_input(ood))[0][1])
    rel_ood = evaluate_prediction_reliability(ood, p_ood, reference_stats=bm.reference_stats)
    assert rel_ood["reliability_indicator"] == "Outside Validated Range"
