"""Isolated Guest Demo endpoints executing real ML inference without DB persistence."""

import logging
import time
from typing import Any, Dict

import pandas as pd
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict

from backend.auth.security import SlidingWindowRateLimiter
from backend.counterfactual_engine import simulate_what_if_scenario
from backend.explanation_service import _BACKGROUND_DF, explain_loan
from backend.ml.preprocessing import evaluate_prediction_reliability
from backend.recommendation_engine import build_personalized_analysis
from backend.runtime_state import get_model_bundle_state, record_prediction_latency
from backend.validation import LoanApplication, analyze_financial_consistency

logger = logging.getLogger("loanwise.demo")
demo_rate_limiter = SlidingWindowRateLimiter()

router = APIRouter(prefix="/demo", tags=["Guest Demo"])


SYNTHETIC_DEMO_PROFILES = [
    {
        "id": "strong-credit",
        "title": "Strong Credit Profile",
        "tag": "High CIBIL & Balanced Leverage",
        "description": "Salaried applicant with strong 815 CIBIL score, steady income, and healthy asset backing.",
        "data": {
            "education": "Graduate",
            "self_employed": "No",
            "no_of_dependents": 1,
            "income_annum": 2800000,
            "loan_amount": 4500000,
            "loan_term": 12,
            "cibil_score": 815,
            "residential_assets_value": 8500000,
            "commercial_assets_value": 2000000,
            "bank_asset_value": 2500000,
        },
    },
    {
        "id": "moderate-credit",
        "title": "Moderate Credit Profile",
        "tag": "Borderline Review Scenario",
        "description": "Self-employed applicant with moderate 625 CIBIL score testing threshold & what-if tuning.",
        "data": {
            "education": "Graduate",
            "self_employed": "Yes",
            "no_of_dependents": 2,
            "income_annum": 1500000,
            "loan_amount": 4200000,
            "loan_term": 15,
            "cibil_score": 625,
            "residential_assets_value": 3200000,
            "commercial_assets_value": 800000,
            "bank_asset_value": 900000,
        },
    },
    {
        "id": "low-credit",
        "title": "Low Credit Profile",
        "tag": "Credit Improvement Candidate",
        "description": "High leverage and sub-500 CIBIL profile demonstrating rejection factors and actionable suggestions.",
        "data": {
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
        },
    },
    {
        "id": "high-loan",
        "title": "High Loan Request",
        "tag": "High Loan-to-Income Ratio",
        "description": "Good 745 credit score paired with an aggressive loan-to-income ask exceeding typical ratios.",
        "data": {
            "education": "Graduate",
            "self_employed": "No",
            "no_of_dependents": 1,
            "income_annum": 2400000,
            "loan_amount": 28000000,
            "loan_term": 20,
            "cibil_score": 745,
            "residential_assets_value": 7000000,
            "commercial_assets_value": 1500000,
            "bank_asset_value": 1800000,
        },
    },
    {
        "id": "limited-asset",
        "title": "Limited Asset Profile",
        "tag": "Low Collateral / Liquid Reserves",
        "description": "Applicant with strong credit score (765) and income but minimal declared physical collateral.",
        "data": {
            "education": "Graduate",
            "self_employed": "No",
            "no_of_dependents": 1,
            "income_annum": 1800000,
            "loan_amount": 3200000,
            "loan_term": 15,
            "cibil_score": 765,
            "residential_assets_value": 0,
            "commercial_assets_value": 0,
            "bank_asset_value": 120000,
        },
    },
]


class DemoSimulationRequest(BaseModel):
    """Strict request schema for guest What-If simulation (no DB write)."""

    model_config = ConfigDict(extra="forbid", strict=True)

    original: LoanApplication
    simulated: LoanApplication


def _client_key(request: Request, suffix: str) -> str:
    host = request.client.host if request.client and request.client.host else "unknown"
    return f"demo:{suffix}:{host}"


def _prepare_input(preprocessor: Any, data: Dict[str, Any], feature_names: list[str]) -> pd.DataFrame:
    row = {
        "no_of_dependents": data["no_of_dependents"],
        "education": data["education"],
        "self_employed": data["self_employed"],
        "income_annum": data["income_annum"],
        "loan_amount": data["loan_amount"],
        "loan_term": data["loan_term"],
        "cibil_score": data["cibil_score"],
        "residential_assets_value": data["residential_assets_value"],
        "commercial_assets_value": data["commercial_assets_value"],
        "bank_asset_value": data["bank_asset_value"],
    }
    raw_df = pd.DataFrame([row])
    transformed = preprocessor.transform(raw_df)
    return pd.DataFrame(transformed, columns=feature_names)


@router.get("/profiles")
def get_demo_profiles():
    """Return selectable synthetic applicant profiles for isolated guest exploration."""
    return {
        "demo_mode": True,
        "notice": "Synthetic demonstration profiles for interactive platform evaluation. No personal user data is stored.",
        "profiles": SYNTHETIC_DEMO_PROFILES,
    }


@router.post("/explain")
def demo_explain_loan(application: LoanApplication, request: Request):
    """Run real ML prediction, SHAP/LIME, reliability checks, and recommendations without DB persistence."""
    allowed, retry_after = demo_rate_limiter.check_and_consume(
        key=_client_key(request, "explain"),
        limit=30,
        window_seconds=60,
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Guest demo rate limit reached. Please wait {retry_after} seconds and try again.",
        )

    bundle = get_model_bundle_state()
    if not bundle["model_available"] or bundle["model"] is None or bundle["preprocessor"] is None:
        raise HTTPException(
            status_code=503,
            detail="The loan prediction model is currently unavailable. Please try again later.",
        )

    model = bundle["model"]
    preprocessor = bundle["preprocessor"]
    reference_stats = bundle["reference_stats"]
    feature_names = bundle["feature_names"]
    prepare_fn = lambda row: _prepare_input(preprocessor, row, feature_names)

    data = application.model_dump()
    start = time.perf_counter()
    try:
        processed_df = prepare_fn(data)
        probabilities = model.predict_proba(processed_df)[0]
    except Exception:
        logger.exception("Guest demo inference failed")
        raise HTTPException(
            status_code=500,
            detail="The prediction model could not evaluate this demo profile right now.",
        )
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    record_prediction_latency(latency_ms)

    pred_int = 1 if float(probabilities[1]) >= 0.5 else 0
    prediction = "Approved" if pred_int == 1 else "Rejected"
    approval_pct = round(float(probabilities[1]) * 100, 2)
    rejection_pct = round(float(probabilities[0]) * 100, 2)

    reliability = evaluate_prediction_reliability(
        data,
        float(probabilities[1]),
        reference_stats=reference_stats,
    )
    consistency = analyze_financial_consistency(data, reference_stats=reference_stats)

    try:
        explanation = explain_loan(
            model,
            processed_df,
            raw_data=data,
            prepare_input_fn=prepare_fn,
        )
        shap_ok = explanation.get("shap_available", True)
        lime_ok = explanation.get("lime_available", True)
        explanation_status = "available" if (shap_ok and lime_ok) else "partial"
        explanation_error = None if explanation_status == "available" else explanation.get("partial_error")
    except Exception:
        logger.exception("Guest demo explanation failed")
        explanation_status = "unavailable"
        explanation_error = (
            "Explainable AI details (SHAP/LIME) are temporarily unavailable, "
            "but the demo prediction completed successfully."
        )
        explanation = {
            "shap_explanation": [],
            "lime_explanation": [],
            "shap_available": False,
            "lime_available": False,
            "explanation_note": "Explanation generation failed; the prediction result above remains valid.",
        }

    personalized_analysis = None
    personalized_analysis_error = None
    try:
        personalized_analysis = build_personalized_analysis(
            model=model,
            prepare_input_fn=prepare_fn,
            raw_data=data,
            processed_df=processed_df,
            feature_names=feature_names,
            approval_probability=approval_pct,
            prediction=prediction,
            reference_stats=reference_stats,
            background_df=_BACKGROUND_DF,
        )
    except Exception:
        logger.exception("Guest demo recommendation generation failed")
        personalized_analysis_error = "Personalized suggestions are temporarily unavailable."

    return {
        "demo_mode": True,
        "prediction": prediction,
        "approval_probability": approval_pct,
        "rejection_probability": rejection_pct,
        "model": bundle["model_name"],
        "model_version": bundle["model_version"],
        "prediction_latency_ms": latency_ms,
        "decision_status": reliability["decision_status"],
        "assessment_outcome": reliability["assessment_outcome"],
        "requires_manual_review": reliability["requires_manual_review"],
        "confidence_level": reliability["confidence_level"],
        "reliability_indicator": reliability["reliability_indicator"],
        "reliability_summary": reliability["reliability_summary"],
        "threshold_distance": reliability["threshold_distance"],
        "review_reasons": reliability["review_reasons"],
        "financial_warnings": consistency["financial_warnings"],
        "model_reliability_warnings": consistency["model_reliability_warnings"],
        "affordability_metrics": {
            **reliability["affordability_metrics"],
            **consistency["financial_metrics"],
        },
        "disclaimer": reliability["disclaimer"],
        "history_id": None,
        "message": "Synthetic Guest Demo prediction generated (not saved to database).",
        "explanation_status": explanation_status,
        "explanation_error": explanation_error,
        "explanation": explanation,
        "personalized_analysis": personalized_analysis,
        "personalized_analysis_error": personalized_analysis_error,
    }


@router.post("/simulate")
def demo_simulate_loan(payload: DemoSimulationRequest, request: Request):
    """Run real What-If model simulation in Guest Demo mode without DB writes."""
    allowed, retry_after = demo_rate_limiter.check_and_consume(
        key=_client_key(request, "simulate"),
        limit=45,
        window_seconds=60,
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Guest simulation rate limit reached. Please wait {retry_after} seconds.",
        )

    bundle = get_model_bundle_state()
    if not bundle["model_available"] or bundle["model"] is None or bundle["preprocessor"] is None:
        raise HTTPException(
            status_code=503,
            detail="The loan prediction model is currently unavailable. Please try again later.",
        )

    prepare_fn = lambda row: _prepare_input(
        bundle["preprocessor"],
        row,
        bundle["feature_names"],
    )
    result = simulate_what_if_scenario(
        model=bundle["model"],
        prepare_input_fn=prepare_fn,
        original_data=payload.original.model_dump(),
        simulated_data=payload.simulated.model_dump(),
        reference_stats=bundle["reference_stats"],
    )
    result["demo_mode"] = True
    return result
