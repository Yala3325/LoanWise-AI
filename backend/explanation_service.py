import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from backend.ml.calibration import unwrap_base_estimator
from backend.ml.registry import load_training_background_for_lime

# Load training background aligned with the active model schema
_BACKGROUND_DF, FEATURE_NAMES = load_training_background_for_lime()

lime_explainer = LimeTabularExplainer(
    training_data=_BACKGROUND_DF.values,
    feature_names=FEATURE_NAMES,
    class_names=["Rejected", "Approved"],
    mode="classification",
    discretize_continuous=True,
    random_state=42,
)


def extract_shap_values(shap_output):
    if isinstance(shap_output, list):
        if len(shap_output) > 1:
            shap_output = shap_output[1]
        else:
            shap_output = shap_output[0]

    shap_values = np.asarray(shap_output)

    if shap_values.ndim == 3:
        if shap_values.shape[-1] == 2:
            shap_values = shap_values[0, :, 1]
        elif shap_values.shape[0] == 2:
            shap_values = shap_values[1, 0, :]
        else:
            raise ValueError(
                f"Unsupported SHAP output shape: {shap_values.shape}"
            )
    elif shap_values.ndim == 2:
        shap_values = shap_values[0]
    elif shap_values.ndim != 1:
        raise ValueError(
            f"Unsupported SHAP output dimensions: {shap_values.ndim}"
        )

    if len(shap_values) != len(FEATURE_NAMES):
        raise ValueError(
            "SHAP feature count does not match the input feature count."
        )

    return shap_values


def _extract_expected_value(explainer, fallback_probs: float) -> float:
    """Extract scalar class-1 expected base value from SHAP explainer safely."""
    expected = getattr(explainer, "expected_value", None)
    if expected is None:
        return round(float(fallback_probs), 6)
    arr = np.asarray(expected, dtype=float).ravel()
    if len(arr) >= 2:
        return round(float(arr[1]), 6)
    if len(arr) == 1:
        return round(float(arr[0]), 6)
    return round(float(fallback_probs), 6)


def _match_lime_feature_key(condition: str) -> str | None:
    """Map a LIME condition string back to its base feature name in FEATURE_NAMES."""
    for feat in sorted(FEATURE_NAMES, key=len, reverse=True):
        if feat in condition:
            return feat
    return None


def _compute_shap_lime_comparison(shap_results: list, lime_results: list) -> dict:
    """Compare local SHAP and LIME feature directions without fabricating consensus."""
    if not shap_results or not lime_results:
        return {
            "comparable_count": 0,
            "agreement_count": 0,
            "agreement_rate": None,
            "items": [],
        }

    shap_by_feat = {item["feature"]: item for item in shap_results}
    lime_by_feat = {}
    for item in lime_results:
        key = _match_lime_feature_key(str(item.get("feature_condition", "")))
        if key and key not in lime_by_feat:
            lime_by_feat[key] = item

    shared = [f for f in shap_by_feat if f in lime_by_feat]
    items = []
    agreements = 0
    for feat in shared[:8]:
        s_val = float(shap_by_feat[feat]["shap_value"])
        l_val = float(lime_by_feat[feat]["lime_weight"])
        agreed = (s_val > 0 and l_val > 0) or (s_val < 0 and l_val < 0) or (s_val == 0 and l_val == 0)
        if agreed:
            agreements += 1
        items.append(
            {
                "feature": feat,
                "shap_value": round(s_val, 6),
                "shap_impact": shap_by_feat[feat]["impact"],
                "lime_weight": round(l_val, 6),
                "lime_impact": lime_by_feat[feat]["impact"],
                "condition": lime_by_feat[feat]["feature_condition"],
                "agreement": "Aligned" if agreed else "Divergent",
            }
        )

    comparable_count = len(items)
    agreement_rate = round(agreements / comparable_count, 4) if comparable_count > 0 else None
    return {
        "comparable_count": comparable_count,
        "agreement_count": agreements,
        "agreement_rate": agreement_rate,
        "items": items,
    }


def _compute_feature_sensitivity(model, raw_data: dict, prepare_input_fn) -> list:
    """Run controlled single-feature sensitivity perturbations using real model inference."""
    if not raw_data or prepare_input_fn is None:
        return []

    base_df = prepare_input_fn(raw_data)
    base_prob = float(model.predict_proba(base_df)[0][1]) * 100.0

    scenarios = [
        ("CIBIL Score (+50 pts)", "cibil_score", min(900, int(raw_data["cibil_score"]) + 50)),
        ("CIBIL Score (-50 pts)", "cibil_score", max(300, int(raw_data["cibil_score"]) - 50)),
        ("Loan Amount (-20%)", "loan_amount", max(10000, int(round(raw_data["loan_amount"] * 0.8)))),
        ("Loan Amount (+20%)", "loan_amount", min(50000000, int(round(raw_data["loan_amount"] * 1.2)))),
        ("Annual Income (+20%)", "income_annum", min(10000000, int(round(raw_data["income_annum"] * 1.2)))),
        ("Loan Term (+5 yrs)", "loan_term", min(30, int(raw_data["loan_term"]) + 5)),
    ]

    rows = []
    batch_inputs = []
    meta = []
    for label, field, new_val in scenarios:
        if new_val == raw_data[field]:
            continue
        mod = dict(raw_data)
        mod[field] = new_val
        batch_inputs.append(prepare_input_fn(mod))
        meta.append((label, field, raw_data[field], new_val))

    if not batch_inputs:
        return []

    batch_df = pd.concat(batch_inputs, ignore_index=True)
    probs = model.predict_proba(batch_df)[:, 1] * 100.0
    for (label, field, old_v, new_v), p in zip(meta, probs):
        rows.append(
            {
                "scenario": label,
                "field": field,
                "original_value": old_v,
                "perturbed_value": new_v,
                "base_probability": round(base_prob, 2),
                "perturbed_probability": round(float(p), 2),
                "delta_pp": round(float(p) - base_prob, 2),
            }
        )
    return rows


def explain_loan(model, transformed_data, raw_data=None, prepare_input_fn=None):
    instance = pd.DataFrame(
        np.asarray(transformed_data),
        columns=FEATURE_NAMES,
    )

    if instance.shape[0] != 1:
        raise ValueError(
            "Explanation service expects exactly one loan application."
        )

    base_estimator = unwrap_base_estimator(model)
    fallback_base = float(np.mean(model.predict_proba(_BACKGROUND_DF.iloc[:100])[:, 1]))

    shap_results = []
    shap_waterfall = []
    shap_base_value = fallback_base
    shap_error = None
    try:
        try:
            shap_explainer = shap.TreeExplainer(base_estimator)
            shap_output = shap_explainer.shap_values(instance)
            shap_values = extract_shap_values(shap_output)
            shap_base_value = _extract_expected_value(shap_explainer, fallback_base)
        except Exception:
            # Fallback for linear/non-tree estimators if ever selected by validation
            shap_explainer = shap.Explainer(
                base_estimator.predict_proba,
                _BACKGROUND_DF.iloc[:100],
            )
            shap_exp = shap_explainer(instance)
            shap_values = extract_shap_values(shap_exp.values)
            shap_base_value = _extract_expected_value(shap_explainer, fallback_base)

        for feature, value, impact in zip(
            FEATURE_NAMES,
            instance.iloc[0].values,
            shap_values,
        ):
            if impact > 0:
                direction = "Supports Approval"
            elif impact < 0:
                direction = "Supports Rejection"
            else:
                direction = "Neutral"

            shap_results.append(
                {
                    "feature": feature,
                    "feature_value": round(float(value), 4),
                    "shap_value": round(float(impact), 6),
                    "impact": direction,
                }
            )

        shap_results.sort(
            key=lambda item: abs(item["shap_value"]),
            reverse=True,
        )

        # Build additive waterfall steps from expected base value to final raw SHAP sum
        running = float(shap_base_value)
        for item in shap_results[:8]:
            delta = float(item["shap_value"])
            start_val = running
            running = start_val + delta
            shap_waterfall.append(
                {
                    "feature": item["feature"],
                    "feature_value": item["feature_value"],
                    "shap_value": round(delta, 6),
                    "start_value": round(start_val, 6),
                    "end_value": round(running, 6),
                    "impact": item["impact"],
                }
            )
    except Exception:
        shap_error = "SHAP explanation could not be generated for this application."

    def predict_function(rows):
        input_dataframe = pd.DataFrame(rows, columns=FEATURE_NAMES)
        return model.predict_proba(input_dataframe)

    lime_results = []
    lime_r2 = None
    lime_fidelity_warning = False
    lime_error = None
    try:
        lime_explanation = lime_explainer.explain_instance(
            data_row=instance.iloc[0].values,
            predict_fn=predict_function,
            num_features=min(len(FEATURE_NAMES), 15),
            num_samples=1500,
        )
        raw_score = getattr(lime_explanation, "score", None)
        if raw_score is not None and np.isfinite(float(raw_score)):
            lime_r2 = round(float(raw_score), 4)
            lime_fidelity_warning = lime_r2 < 0.50

        for feature, weight in lime_explanation.as_list(label=1):
            if weight > 0:
                direction = "Supports Approval"
            elif weight < 0:
                direction = "Supports Rejection"
            else:
                direction = "Neutral"

            lime_results.append(
                {
                    "feature_condition": feature,
                    "lime_weight": round(float(weight), 6),
                    "impact": direction,
                }
            )
    except Exception:
        lime_error = "LIME explanation could not be generated for this application."

    if shap_error and lime_error:
        raise RuntimeError("Both SHAP and LIME explanations failed.")

    shap_lime_comparison = _compute_shap_lime_comparison(shap_results, lime_results)
    feature_sensitivity = []
    try:
        feature_sensitivity = _compute_feature_sensitivity(model, raw_data, prepare_input_fn)
    except Exception:
        feature_sensitivity = []

    stability_note = (
        f"SHAP and LIME agreed in sign on {shap_lime_comparison['agreement_count']} of "
        f"{shap_lime_comparison['comparable_count']} comparable top features."
        if shap_lime_comparison["comparable_count"] > 0
        else "SHAP and LIME side-by-side comparison available when both explainers succeed."
    )

    return {
        "shap_explanation": shap_results[:10],
        "shap_base_value": round(float(shap_base_value), 6),
        "shap_waterfall": shap_waterfall,
        "lime_explanation": lime_results,
        "lime_r2": lime_r2,
        "lime_fidelity_warning": lime_fidelity_warning,
        "shap_lime_comparison": shap_lime_comparison,
        "feature_sensitivity": feature_sensitivity,
        "stability_summary": stability_note,
        "shap_available": shap_error is None,
        "lime_available": lime_error is None,
        "partial_error": shap_error or lime_error,
        "explanation_note": (
            "Positive SHAP values indicate contributions toward the Approved class, "
            "while negative values indicate contributions toward the Rejected class. "
            "LIME weights show local linear approximations around this applicant. "
            "These describe model behavior and feature associations, not causal "
            "relationships or guaranteed bank lending decisions."
        ),
    }
