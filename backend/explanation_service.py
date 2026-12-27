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


def explain_loan(model, transformed_data):
    instance = pd.DataFrame(
        np.asarray(transformed_data),
        columns=FEATURE_NAMES,
    )

    if instance.shape[0] != 1:
        raise ValueError(
            "Explanation service expects exactly one loan application."
        )

    base_estimator = unwrap_base_estimator(model)

    shap_results = []
    shap_error = None
    try:
        try:
            shap_explainer = shap.TreeExplainer(base_estimator)
            shap_output = shap_explainer.shap_values(instance)
            shap_values = extract_shap_values(shap_output)
        except Exception:
            # Fallback for linear/non-tree estimators if ever selected by validation
            shap_explainer = shap.Explainer(
                base_estimator.predict_proba,
                _BACKGROUND_DF.iloc[:100],
            )
            shap_exp = shap_explainer(instance)
            shap_values = extract_shap_values(shap_exp.values)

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
    except Exception:
        shap_error = "SHAP explanation could not be generated for this application."

    def predict_function(rows):
        input_dataframe = pd.DataFrame(rows, columns=FEATURE_NAMES)
        return model.predict_proba(input_dataframe)

    lime_results = []
    lime_error = None
    try:
        lime_explanation = lime_explainer.explain_instance(
            data_row=instance.iloc[0].values,
            predict_fn=predict_function,
            num_features=min(len(FEATURE_NAMES), 15),
            num_samples=5000,
        )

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

    return {
        "shap_explanation": shap_results[:10],
        "lime_explanation": lime_results,
        "shap_available": shap_error is None,
        "lime_available": lime_error is None,
        "partial_error": shap_error or lime_error,
        "explanation_note": (
            "Positive SHAP values indicate contributions toward the Approved class, "
            "while negative values indicate contributions toward the Rejected class. "
            "LIME weights show local contributions to the Approved class. "
            "These describe model behavior and feature associations, not causal "
            "relationships or guaranteed bank lending decisions."
        ),
    }
