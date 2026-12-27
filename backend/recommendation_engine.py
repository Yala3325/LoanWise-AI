"""Personalized XAI recommendation engine combining SHAP, domain rules, and real counterfactuals."""

from typing import Any, Callable, Dict, List

import pandas as pd

from backend.counterfactual_engine import generate_counterfactual_scenarios
from backend.financial_utils import (
    compute_financial_profile,
    format_feature_display_value,
    format_indian_currency,
    get_cibil_band,
)
from backend.shap_analyzer import analyze_local_shap

MANDATORY_DISCLAIMER = (
    "These suggestions are generated using Explainable AI and machine learning "
    "simulations. Actual loan approval depends on the financial institution's assessment."
)


def _priority_rank(priority: str) -> int:
    return {"High": 3, "Medium": 2, "Low": 1, "Strength": 0}.get(priority, 0)


def _make_recommendation(
    rec_id: str,
    category: str,
    title: str,
    current_value: str,
    reason: str,
    shap_contribution: float | None,
    priority: str,
    actionable_suggestion: str,
    counterfactual: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    simulated_impact = None
    alternative_value = None
    if counterfactual is not None:
        alternative_value = counterfactual.get("alternative_value")
        simulated_impact = {
            "original_probability": counterfactual["original_probability"],
            "simulated_probability": counterfactual["simulated_probability"],
            "probability_difference": counterfactual["probability_difference"],
            "simulated_prediction": counterfactual["simulated_prediction"],
        }

    return {
        "id": rec_id,
        "category": category,
        "title": title,
        "current_value": current_value,
        "reason": reason,
        "shap_contribution": shap_contribution,
        "priority": priority,
        "actionable_suggestion": actionable_suggestion,
        "alternative_value": alternative_value,
        "simulated_impact": simulated_impact,
    }


def build_personalized_analysis(
    model: Any,
    prepare_input_fn: Callable[[Dict[str, Any]], pd.DataFrame],
    raw_data: Dict[str, Any],
    processed_df: pd.DataFrame,
    feature_names: List[str],
    approval_probability: float,
    prediction: str,
    reference_stats: Dict[str, Any] | None = None,
    background_df: pd.DataFrame | None = None,
) -> Dict[str, Any]:
    """Build dynamic personalized suggestions, strengths, and real counterfactual scenarios."""
    profile = compute_financial_profile(raw_data)

    # 1. Local SHAP extraction (graceful fallback if explainer fails)
    shap_error = None
    try:
        shap_info = analyze_local_shap(
            model=model,
            processed_df=processed_df,
            feature_names=feature_names,
            raw_data=raw_data,
            background_df=background_df,
        )
    except Exception:
        shap_error = "Local SHAP breakdown is temporarily unavailable for this profile."
        shap_info = {
            "shap_available": False,
            "contributions": [],
            "positive_contributors": [],
            "negative_contributors": [],
            "shap_map": {},
            "scale_note": (
                "SHAP values represent additive model-score contributions toward the "
                "Approved class, not direct probability percentages."
            ),
        }

    shap_map: Dict[str, float] = shap_info["shap_map"]

    # 2. Real counterfactual simulation search
    counterfactuals = generate_counterfactual_scenarios(
        model=model,
        prepare_input_fn=prepare_input_fn,
        original_data=raw_data,
        reference_stats=reference_stats,
    )
    best_by_field = counterfactuals.get("best_by_field", {})

    cibil = profile["cibil_score"]
    lti = profile["loan_to_income"]
    emi_ratio = profile["emi_to_income"]
    total_assets = profile["total_assets"]
    lta = profile["loan_to_asset_ratio"]
    bank_assets = profile["bank_asset_value"]
    loan_amount = profile["loan_amount"]
    loan_term = profile["loan_term"]

    improvements: List[Dict[str, Any]] = []
    strengths: List[Dict[str, Any]] = []

    # --- A. Credit Score Improvement vs Strength ---
    cibil_shap = shap_map.get("cibil_score")
    cibil_cf = best_by_field.get("cibil_score")
    if cibil < 750 or (cibil_shap is not None and cibil_shap < 0):
        priority = "High" if (cibil < 650 or (cibil_shap is not None and cibil_shap < -0.05)) else "Medium"
        reason = (
            f"Your CIBIL score of {cibil} ({get_cibil_band(cibil)}) is below the strong-credit tier (750+)"
            if cibil < 750
            else "Credit score variations near your profile reduced the model's approval margin."
        )
        improvements.append(
            _make_recommendation(
                rec_id="credit_score",
                category="Credit Score Improvement",
                title="Strengthen Your CIBIL Credit Profile",
                current_value=format_feature_display_value("cibil_score", raw_data, profile),
                reason=reason,
                shap_contribution=cibil_shap,
                priority=priority,
                actionable_suggestion=(
                    "Pay all existing EMIs and credit card bills on time, keep credit "
                    "utilization under 30%, avoid multiple new credit inquiries, and check "
                    "your bureau report for inaccuracies before reapplying."
                ),
                counterfactual=cibil_cf,
            )
        )
    else:
        strengths.append(
            _make_recommendation(
                rec_id="credit_strength",
                category="Positive Financial Strengths",
                title="Strong Credit History (CIBIL Score)",
                current_value=format_feature_display_value("cibil_score", raw_data, profile),
                reason=(
                    f"A CIBIL score of {cibil} places you in the {get_cibil_band(cibil)} tier, "
                    "demonstrating consistent historical credit discipline."
                ),
                shap_contribution=cibil_shap,
                priority="Strength",
                actionable_suggestion=(
                    "Maintain timely repayments and low revolving credit utilization to "
                    "preserve your credit standing during lender verification."
                ),
            )
        )

    # --- B. Loan-to-Income & Borrowing Amount Analysis ---
    lti_shap = shap_map.get("loan_to_income")
    loan_amt_shap = shap_map.get("loan_amount")
    loan_cf = best_by_field.get("loan_amount")

    if lti > 4.0 or (lti_shap is not None and lti_shap < 0) or (loan_amt_shap is not None and loan_amt_shap < -0.005):
        priority = "High" if lti > 6.0 else "Medium"
        improvements.append(
            _make_recommendation(
                rec_id="loan_amount",
                category="Loan Amount & Leverage Adjustment",
                title="Align Loan Amount with Annual Income",
                current_value=(
                    f"{format_indian_currency(loan_amount)} ({lti:.2f}x annual income)"
                ),
                reason=(
                    f"Requested borrowing of {format_indian_currency(loan_amount)} is "
                    f"{lti:.2f}x your annual income ({format_indian_currency(profile['income_annum'])}), "
                    "increasing repayment leverage."
                ),
                shap_contribution=lti_shap if lti_shap is not None else loan_amt_shap,
                priority=priority,
                actionable_suggestion=(
                    "Consider borrowing only the essential principal or increasing your "
                    "down payment from verified savings so the loan-to-income ratio stays manageable."
                ),
                counterfactual=loan_cf,
            )
        )
    elif lti <= 3.5 and (lti_shap is None or lti_shap >= 0):
        strengths.append(
            _make_recommendation(
                rec_id="lti_strength",
                category="Loan-to-Income Ratio Analysis",
                title="Manageable Loan-to-Income Ratio",
                current_value=f"{lti:.2f}x annual income",
                reason=(
                    f"Your requested loan ({format_indian_currency(loan_amount)}) is conservative "
                    f"relative to your annual income ({format_indian_currency(profile['income_annum'])})."
                ),
                shap_contribution=lti_shap,
                priority="Strength",
                actionable_suggestion=(
                    "Keep salary slips, ITRs, and bank statements ready to substantiate "
                    "your income during underwriting."
                ),
            )
        )

    # --- C. Repayment Term & EMI Affordability Optimization ---
    emi_shap = shap_map.get("emi_to_income")
    term_shap = shap_map.get("loan_term")
    term_cf = best_by_field.get("loan_term")

    if emi_ratio > 0.45 or (emi_shap is not None and emi_shap < 0) or term_cf is not None:
        priority = "High" if emi_ratio > 0.65 else "Medium"
        improvements.append(
            _make_recommendation(
                rec_id="loan_term",
                category="Loan Repayment Term Optimization",
                title="Optimize Repayment Tenure & EMI Burden",
                current_value=(
                    f"{loan_term} years (Est. EMI: {format_indian_currency(round(profile['estimated_monthly_emi']))}/mo, "
                    f"{emi_ratio * 100:.1f}% of income)"
                ),
                reason=(
                    f"At an illustrative {profile['assumed_annual_rate'] * 100:.1f}% p.a. rate, "
                    f"estimated annual EMIs consume {emi_ratio * 100:.1f}% of gross annual income."
                ),
                shap_contribution=emi_shap if emi_shap is not None else term_shap,
                priority=priority,
                actionable_suggestion=(
                    "Compare shorter vs longer repayment tenures with your lender to balance "
                    "monthly cash-flow affordability against total interest cost."
                ),
                counterfactual=term_cf,
            )
        )
    elif emi_ratio <= 0.40 and (emi_shap is None or emi_shap >= 0):
        strengths.append(
            _make_recommendation(
                rec_id="emi_strength",
                category="Loan Repayment Term Optimization",
                title="Comfortable Estimated EMI Affordability",
                current_value=f"{emi_ratio * 100:.1f}% of annual income ({loan_term} yrs)",
                reason=(
                    f"Estimated monthly EMI ({format_indian_currency(round(profile['estimated_monthly_emi']))}) "
                    "leaves healthy disposable income headroom."
                ),
                shap_contribution=emi_shap,
                priority="Strength",
                actionable_suggestion=(
                    "Confirm actual lender interest rates and existing monthly obligations "
                    "before finalizing your tenure."
                ),
            )
        )

    # --- D. Financial Stability, Collateral & Liquidity ---
    lta_shap = shap_map.get("loan_to_asset_ratio")
    total_assets_shap = shap_map.get("total_assets")
    liquid_shap = shap_map.get("liquid_assets_to_loan")

    if total_assets == 0 or (lta is not None and lta > 1.5) or (lta_shap is not None and lta_shap < 0):
        improvements.append(
            _make_recommendation(
                rec_id="financial_stability",
                category="Financial Stability",
                title="Strengthen Collateral & Liquid Reserves",
                current_value=(
                    f"Eligible Assets: {format_indian_currency(total_assets)} "
                    f"(Bank: {format_indian_currency(bank_assets)})"
                ),
                reason=(
                    "Zero declared residential, commercial, or bank assets leave the loan uncollateralized."
                    if total_assets == 0
                    else f"The loan-to-eligible-asset ratio ({lta:.2f}x) exceeds your declared tangible asset base."
                ),
                shap_contribution=lta_shap if lta_shap is not None else total_assets_shap,
                priority="Medium" if total_assets == 0 or (lta and lta > 2.0) else "Low",
                actionable_suggestion=(
                    "Build verifiable liquid savings for down payment and emergency reserves, "
                    "or ensure any legitimate property/bank valuation records are accurately documented."
                ),
            )
        )
    else:
        strengths.append(
            _make_recommendation(
                rec_id="collateral_strength",
                category="Financial Stability",
                title="Solid Tangible Asset & Liquid Coverage",
                current_value=(
                    f"{format_indian_currency(total_assets)} total "
                    f"(Bank: {format_indian_currency(bank_assets)})"
                ),
                reason=(
                    f"Combined residential, commercial, and bank assets cover "
                    f"{(total_assets / max(loan_amount, 1)):.2f}x of the requested loan."
                ),
                shap_contribution=total_assets_shap if total_assets_shap is not None else liquid_shap,
                priority="Strength",
                actionable_suggestion=(
                    "Prepare property ownership deeds and recent bank statements to support "
                    "collateral and liquidity verification."
                ),
            )
        )

    # --- E. Household Dependents & Per-Person Income ---
    inc_pp_shap = shap_map.get("income_per_person")
    deps = profile["no_of_dependents"]
    if deps >= 3 and profile["income_per_person"] < 500000:
        improvements.append(
            _make_recommendation(
                rec_id="household_buffer",
                category="Financial Stability",
                title="Factor Household Expense Obligations",
                current_value=(
                    f"{format_indian_currency(round(profile['income_per_person']))}/person "
                    f"({deps} dependents)"
                ),
                reason=(
                    "Higher household dependency reduces net disposable income available for "
                    "loan servicing."
                ),
                shap_contribution=inc_pp_shap,
                priority="Low",
                actionable_suggestion=(
                    "Maintain a dedicated emergency fund covering 6 months of household "
                    "expenses plus EMIs before taking on long-term debt."
                ),
            )
        )

    # Guarantee at least one item in strengths/improvements when applicable
    if not improvements and prediction == "Rejected":
        improvements.append(
            _make_recommendation(
                rec_id="overall_review",
                category="Application Review",
                title="Review Combined Eligibility Factors with Lender",
                current_value=f"Approval probability: {approval_probability:.2f}%",
                reason=(
                    "Multiple profile factors jointly contributed to the model's rejection "
                    "decision."
                ),
                shap_contribution=None,
                priority="High",
                actionable_suggestion=(
                    "Consult the lender regarding credit score requirements, maximum "
                    "eligible borrowing, and co-applicant options."
                ),
                counterfactual=counterfactuals["scenarios"][0]
                if counterfactuals.get("scenarios")
                else None,
            )
        )

    if not strengths and prediction == "Approved":
        strengths.append(
            _make_recommendation(
                rec_id="overall_strength",
                category="Positive Financial Strengths",
                title="Balanced Overall Applicant Profile",
                current_value=f"Approval probability: {approval_probability:.2f}%",
                reason=(
                    "Your combined credit, income, and repayment parameters aligned "
                    "favorably with historical approvals."
                ),
                shap_contribution=None,
                priority="Strength",
                actionable_suggestion=(
                    "Keep all income, identity, and asset documents ready for formal underwriting."
                ),
            )
        )

    # Sort improvements by priority then absolute SHAP magnitude
    improvements.sort(
        key=lambda item: (
            _priority_rank(item["priority"]),
            abs(item["shap_contribution"]) if item["shap_contribution"] is not None else 0.0,
        ),
        reverse=True,
    )
    strengths.sort(
        key=lambda item: abs(item["shap_contribution"])
        if item["shap_contribution"] is not None
        else 0.0,
        reverse=True,
    )

    # Combine up to 5 top personalized recommendations (prioritizing improvements, then strengths)
    combined_recommendations = (improvements[:4] + strengths)[:5]
    if len(combined_recommendations) < 5:
        for extra in improvements[4:] + strengths:
            if extra not in combined_recommendations:
                combined_recommendations.append(extra)
            if len(combined_recommendations) >= 5:
                break

    return {
        "analysis_status": "available" if shap_info["shap_available"] else "partial",
        "analysis_warning": shap_error,
        "key_improvements": improvements[:5],
        "financial_strengths": strengths[:5],
        "recommended_scenarios": counterfactuals["scenarios"],
        "beneficial_scenarios_found": counterfactuals["beneficial_scenarios_found"],
        "no_beneficial_scenario_note": counterfactuals.get("note"),
        "recommendations": combined_recommendations[:5],
        "shap_summary": {
            "shap_available": shap_info["shap_available"],
            "positive_contributors": shap_info["positive_contributors"][:5],
            "negative_contributors": shap_info["negative_contributors"][:5],
            "scale_note": shap_info["scale_note"],
        },
        "financial_profile": profile,
        "disclaimer": MANDATORY_DISCLAIMER,
    }
