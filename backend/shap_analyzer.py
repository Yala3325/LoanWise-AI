"""Local SHAP analyzer extracting verified Approved-class contributions."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import shap

from backend.financial_utils import compute_financial_profile, format_feature_display_value
from backend.ml.calibration import unwrap_base_estimator

FEATURE_LABELS: Dict[str, str] = {
    "cibil_score": "CIBIL Score",
    "emi_to_income": "EMI-to-Income Ratio",
    "loan_to_income": "Loan-to-Income Ratio",
    "loan_to_asset_ratio": "Loan-to-Asset Ratio",
    "loan_term": "Loan Term",
    "loan_amount": "Loan Amount",
    "income_annum": "Annual Income",
    "total_assets": "Total Eligible Assets",
    "residential_assets_value": "Residential Assets",
    "commercial_assets_value": "Commercial Assets",
    "bank_asset_value": "Bank Assets",
    "liquid_assets_to_loan": "Bank Assets-to-Loan Ratio",
    "income_per_person": "Income per Household Member",
    "estimated_annual_emi": "Estimated Annual EMI",
    "no_of_dependents": "Number of Dependents",
    "education": "Education",
    "self_employed": "Employment Status",
}


def normalize_feature_key(feature_name: str) -> str:
    """Strip ColumnTransformer prefixes into canonical feature keys."""
    name = str(feature_name).strip()
    if name.startswith("numeric__"):
        return name[len("numeric__") :]
    if name.startswith("categorical__"):
        name = name[len("categorical__") :]
    if name.startswith("education_"):
        return "education"
    if name.startswith("self_employed_"):
        return "self_employed"
    return name


def _extract_positive_class_shap(shap_output: Any, expected_len: int) -> np.ndarray:
    """Verify and extract 1D SHAP contributions toward class 1 (Approved)."""
    if isinstance(shap_output, list):
        target = shap_output[1] if len(shap_output) > 1 else shap_output[0]
        arr = np.asarray(target, dtype=float)
    else:
        arr = np.asarray(shap_output, dtype=float)

    if arr.ndim == 3:
        if arr.shape[-1] == 2:
            arr = arr[0, :, 1]
        elif arr.shape[0] == 2:
            arr = arr[1, 0, :]
        else:
            raise ValueError(f"Unsupported 3D SHAP shape: {arr.shape}")
    elif arr.ndim == 2:
        arr = arr[0]
    elif arr.ndim != 1:
        raise ValueError(f"Unsupported SHAP dimensions: {arr.ndim}")

    if len(arr) != expected_len:
        raise ValueError(
            f"SHAP length {len(arr)} does not match feature count {expected_len}."
        )
    return arr


def analyze_local_shap(
    model: Any,
    processed_df: pd.DataFrame,
    feature_names: List[str],
    raw_data: Dict[str, Any],
    background_df: pd.DataFrame | None = None,
) -> Dict[str, Any]:
    """Compute and group local SHAP values toward the Approved class (class 1)."""
    profile = compute_financial_profile(raw_data)
    instance = pd.DataFrame(np.asarray(processed_df), columns=feature_names)
    if instance.shape[0] != 1:
        raise ValueError("SHAP analyzer expects a single applicant row.")

    base_estimator = unwrap_base_estimator(model)

    # Verify binary class ordering so index 1 always represents Approved (1)
    classes = getattr(base_estimator, "classes_", np.array([0, 1]))
    if len(classes) == 2 and int(classes[1]) != 1:
        raise ValueError("Model class index 1 does not correspond to Approved (1).")

    try:
        explainer = shap.TreeExplainer(base_estimator)
        raw_shap = explainer.shap_values(instance)
        shap_values = _extract_positive_class_shap(raw_shap, len(feature_names))
    except Exception:
        if background_df is None or background_df.empty:
            raise
        explainer = shap.Explainer(
            base_estimator.predict_proba,
            background_df.iloc[:100],
        )
        raw_shap = explainer(instance).values
        shap_values = _extract_positive_class_shap(raw_shap, len(feature_names))

    grouped: Dict[str, float] = {}
    for raw_feat, val in zip(feature_names, shap_values):
        key = normalize_feature_key(raw_feat)
        grouped[key] = grouped.get(key, 0.0) + float(val)

    contributions: List[Dict[str, Any]] = []
    for key, shap_val in grouped.items():
        if shap_val > 1e-6:
            direction = "positive"
        elif shap_val < -1e-6:
            direction = "negative"
        else:
            direction = "neutral"

        contributions.append(
            {
                "feature": key,
                "label": FEATURE_LABELS.get(key, key.replace("_", " ").title()),
                "current_value": format_feature_display_value(key, raw_data, profile),
                "shap_value": round(float(shap_val), 6),
                "direction": direction,
            }
        )

    contributions.sort(key=lambda item: abs(item["shap_value"]), reverse=True)

    positive_contributors = [
        item for item in contributions if item["direction"] == "positive"
    ]
    negative_contributors = [
        item for item in contributions if item["direction"] == "negative"
    ]

    return {
        "shap_available": True,
        "contributions": contributions,
        "positive_contributors": positive_contributors,
        "negative_contributors": negative_contributors,
        "shap_map": {item["feature"]: item["shap_value"] for item in contributions},
        "scale_note": (
            "SHAP values represent additive feature contributions toward the Approved "
            "class in model output space, not direct probability percentages."
        ),
    }
