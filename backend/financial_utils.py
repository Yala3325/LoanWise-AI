"""Shared financial metrics, Indian formatting, and profile helpers for XAI analysis."""

from typing import Any, Dict

from backend.validation import (
    ASSET_FIELD_NAMES,
    CONSISTENCY_THRESHOLDS,
    format_indian_currency,
    format_indian_number,
)


def compute_financial_profile(raw_data: Dict[str, Any]) -> Dict[str, Any]:
    """Calculate deterministic financial ratios and EMI metrics without zero-division errors."""
    income_annum = int(raw_data["income_annum"])
    loan_amount = int(raw_data["loan_amount"])
    loan_term = int(raw_data["loan_term"])
    cibil_score = int(raw_data["cibil_score"])
    no_of_dependents = int(raw_data["no_of_dependents"])

    residential_assets = int(raw_data["residential_assets_value"])
    commercial_assets = int(raw_data["commercial_assets_value"])
    bank_assets = int(raw_data["bank_asset_value"])

    total_assets = residential_assets + commercial_assets + bank_assets
    monthly_income = income_annum / 12.0
    income_per_person = income_annum / (1.0 + no_of_dependents)

    loan_to_income = loan_amount / max(income_annum, 1)
    loan_to_asset_ratio = (loan_amount / total_assets) if total_assets > 0 else None
    liquid_assets_to_loan = bank_assets / max(loan_amount, 1)

    annual_rate = float(
        CONSISTENCY_THRESHOLDS.get("assumed_annual_interest_rate", 0.095)
    )
    monthly_rate = annual_rate / 12.0
    n_months = max(loan_term, 1) * 12
    factor = (1.0 + monthly_rate) ** n_months
    monthly_emi = loan_amount * monthly_rate * factor / max(factor - 1.0, 1e-6)
    annual_emi = monthly_emi * 12.0
    emi_to_income = annual_emi / max(income_annum, 1)

    return {
        "income_annum": income_annum,
        "monthly_income": round(monthly_income, 2),
        "income_per_person": round(income_per_person, 2),
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "cibil_score": cibil_score,
        "no_of_dependents": no_of_dependents,
        "residential_assets_value": residential_assets,
        "commercial_assets_value": commercial_assets,
        "bank_asset_value": bank_assets,
        "total_assets": total_assets,
        "loan_to_income": round(loan_to_income, 2),
        "loan_to_asset_ratio": round(loan_to_asset_ratio, 2)
        if loan_to_asset_ratio is not None
        else None,
        "liquid_assets_to_loan": round(liquid_assets_to_loan, 4),
        "estimated_monthly_emi": round(monthly_emi, 2),
        "estimated_annual_emi": round(annual_emi, 2),
        "emi_to_income": round(emi_to_income, 4),
        "assumed_annual_rate": annual_rate,
    }


def get_cibil_band(cibil_score: int) -> str:
    """Return standard credit score qualitative tier."""
    if cibil_score >= 800:
        return "Excellent"
    if cibil_score >= 750:
        return "Very Good"
    if cibil_score >= 650:
        return "Good"
    if cibil_score >= 550:
        return "Fair"
    return "Needs Improvement"


def format_feature_display_value(
    feature_key: str,
    raw_data: Dict[str, Any],
    profile: Dict[str, Any],
) -> str:
    """Format a raw or derived feature into a clear applicant-facing value string."""
    currency_fields = {
        "income_annum",
        "loan_amount",
        "residential_assets_value",
        "commercial_assets_value",
        "bank_asset_value",
        "total_assets",
        "income_per_person",
        "estimated_annual_emi",
    }
    if feature_key in currency_fields:
        val = profile.get(feature_key, raw_data.get(feature_key, 0))
        return format_indian_currency(round(float(val)))

    if feature_key == "cibil_score":
        score = int(profile["cibil_score"])
        return f"{score} / 900 ({get_cibil_band(score)})"
    if feature_key == "loan_term":
        return f"{int(profile['loan_term'])} years"
    if feature_key == "no_of_dependents":
        deps = int(profile["no_of_dependents"])
        return f"{deps} dependent" if deps == 1 else f"{deps} dependents"
    if feature_key == "loan_to_income":
        return f"{profile['loan_to_income']:.2f}x annual income"
    if feature_key == "loan_to_asset_ratio":
        ratio = profile["loan_to_asset_ratio"]
        return (
            f"{ratio:.2f}x total assets"
            if ratio is not None
            else "No declared assets (₹0)"
        )
    if feature_key == "emi_to_income":
        return f"{profile['emi_to_income'] * 100:.1f}% of annual income"
    if feature_key == "liquid_assets_to_loan":
        return f"{profile['liquid_assets_to_loan'] * 100:.1f}% of loan amount"
    if feature_key == "education":
        return str(raw_data.get("education", "—"))
    if feature_key == "self_employed":
        val = str(raw_data.get("self_employed", "—"))
        return "Self-Employed" if val == "Yes" else "Salaried / Not Self-Employed"

    raw_val = raw_data.get(feature_key, profile.get(feature_key))
    if isinstance(raw_val, (int, float)):
        return format_indian_number(round(float(raw_val)))
    return str(raw_val if raw_val is not None else "—")


__all__ = [
    "ASSET_FIELD_NAMES",
    "compute_financial_profile",
    "format_feature_display_value",
    "format_indian_currency",
    "format_indian_number",
    "get_cibil_band",
]
