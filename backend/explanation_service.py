
import numpy as np
import pandas as pd
import shap

from pathlib import Path
from lime.lime_tabular import LimeTabularExplainer


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset" / "processed"

# Load training dataset
X_train = pd.read_csv(DATA_DIR / "X_train.csv")

FEATURE_NAMES = X_train.columns.tolist()


# ==========================================
# INITIALIZE LIME EXPLAINER
# ==========================================

lime_explainer = LimeTabularExplainer(
    training_data=X_train.values,
    feature_names=FEATURE_NAMES,
    class_names=["Rejected", "Approved"],
    mode="classification",
    discretize_continuous=True,
    random_state=42
)


# ==========================================
# SHAP VALUE EXTRACTION
# ==========================================

def extract_shap_values(shap_output):

    # Handle models that return a list for each class
    if isinstance(shap_output, list):

        if len(shap_output) > 1:
            shap_output = shap_output[1]
        else:
            shap_output = shap_output[0]

    shap_values = np.asarray(shap_output)

    # Handle different SHAP output dimensions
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


# ==========================================
# SHAP AND LIME EXPLANATION FUNCTION
# ==========================================

def explain_loan(model, transformed_data):

    # --------------------------------------
    # PREPARE INPUT DATA
    # --------------------------------------

    instance = pd.DataFrame(
        np.asarray(transformed_data),
        columns=FEATURE_NAMES
    )

    if instance.shape[0] != 1:
        raise ValueError(
            "Explanation service expects exactly one loan application."
        )

    # --------------------------------------
    # SHAP EXPLANATION - CATBOOST
    # --------------------------------------

    shap_explainer = shap.TreeExplainer(model)

    shap_output = shap_explainer.shap_values(instance)

    shap_values = extract_shap_values(shap_output)

    shap_results = []

    for feature, value, impact in zip(
        FEATURE_NAMES,
        instance.iloc[0].values,
        shap_values
    ):

        if impact > 0:
            direction = "Supports Approval"

        elif impact < 0:
            direction = "Supports Rejection"

        else:
            direction = "Neutral"

        shap_results.append({

            "feature": feature,

            "feature_value": float(value),

            "shap_value": round(
                float(impact), 6
            ),

            "impact": direction

        })

    # Sort by absolute SHAP impact
    shap_results.sort(
        key=lambda item: abs(item["shap_value"]),
        reverse=True
    )

    # --------------------------------------
    # LIME EXPLANATION - CATBOOST
    # --------------------------------------

    def predict_function(rows):

        input_dataframe = pd.DataFrame(
            rows,
            columns=FEATURE_NAMES
        )

        return model.predict_proba(input_dataframe)

    lime_explanation = lime_explainer.explain_instance(

        data_row=instance.iloc[0].values,

        predict_fn=predict_function,

        num_features=len(FEATURE_NAMES),

        num_samples=5000

    )

    lime_results = []

    for feature, weight in lime_explanation.as_list(label=1):

        if weight > 0:
            direction = "Supports Approval"

        elif weight < 0:
            direction = "Supports Rejection"

        else:
            direction = "Neutral"

        lime_results.append({

            "feature_condition": feature,

            "lime_weight": round(
                float(weight), 6
            ),

            "impact": direction

        })

    # --------------------------------------
    # FINAL EXPLANATION RESPONSE
    # --------------------------------------

    return {

        "shap_explanation": shap_results[:10],

        "lime_explanation": lime_results,

        "explanation_note": (
            "Positive SHAP values indicate contributions "
            "toward the Approved class, while negative "
            "values indicate contributions toward the "
            "Rejected class. LIME weights show local "
            "contributions to the Approved class. "
            "These are model explanations, not causal "
            "relationships or guaranteed bank decisions."
        )

    }
