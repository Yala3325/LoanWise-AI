"""Unified SHAP, LIME & Fairlearn Evaluation for Model 2.0 (Phases 8-9).

Uses the exact same model and unified preprocessor as inference, and reports
Fairlearn metrics separately for original real test records vs synthetic records.
"""

import json
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
import shap
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
)
from lime.lime_tabular import LimeTabularExplainer
from sklearn.metrics import accuracy_score, confusion_matrix

from backend.ml.calibration import unwrap_base_estimator
from backend.ml.preprocessing import (
    RAW_FEATURE_COLUMNS,
    get_processed_feature_names,
    transform_to_dataframe,
)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
SPLIT_DIR = BASE_DIR / "dataset" / "splits_v2"
SYNTHETIC_PATH = BASE_DIR / "dataset" / "synthetic" / "synthetic_loan_dataset.csv"
CANDIDATE_MODEL_DIR = BASE_DIR / "models" / "v2_0_0"
REPORT_DIR = BASE_DIR / "reports"

TARGET_MAP = {"Approved": 1, "Rejected": 0}


def _selection_rate(y_true, y_pred):
    return float(np.mean(y_pred))


def _false_positive_rate(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0


def _false_negative_rate(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0


def _evaluate_fairness_subset(
    df_raw: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    source_label: str,
) -> tuple[list, dict]:
    metrics = {
        "accuracy": accuracy_score,
        "selection_rate": _selection_rate,
        "false_positive_rate": _false_positive_rate,
        "false_negative_rate": _false_negative_rate,
    }
    csv_rows = []
    summary = {}

    for attribute in ["education", "self_employed"]:
        sensitive = df_raw[attribute].astype(str).str.strip()
        frame = MetricFrame(
            metrics=metrics,
            y_true=y_true,
            y_pred=y_pred,
            sensitive_features=sensitive,
        )
        dp_diff = float(
            demographic_parity_difference(
                y_true=y_true,
                y_pred=y_pred,
                sensitive_features=sensitive,
            )
        )
        eo_diff = float(
            equalized_odds_difference(
                y_true=y_true,
                y_pred=y_pred,
                sensitive_features=sensitive,
            )
        )

        summary[attribute] = {
            "source": source_label,
            "demographic_parity_difference": round(dp_diff, 6),
            "equalized_odds_difference": round(eo_diff, 6),
            "group_differences": {
                k: round(float(v), 6)
                for k, v in frame.difference(method="between_groups").items()
            },
        }

        by_group = frame.by_group.reset_index().rename(columns={attribute: "Group"})
        by_group.insert(0, "Sensitive_Attribute", attribute)
        by_group["Source"] = source_label
        csv_rows.append(by_group)

    return csv_rows, summary


def run_xai_and_fairness_evaluation(model_dir: Path = CANDIDATE_MODEL_DIR) -> Dict[str, Any]:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    model = joblib.load(model_dir / "model.joblib")
    preprocessor = joblib.load(model_dir / "preprocessor.joblib")
    feature_names = get_processed_feature_names(preprocessor)
    base_estimator = unwrap_base_estimator(model)

    orig_train = pd.read_csv(SPLIT_DIR / "original_train.csv")
    orig_test = pd.read_csv(SPLIT_DIR / "original_test.csv")
    synth_sample = pd.read_csv(SYNTHETIC_PATH).sample(n=2000, random_state=42)

    X_train_proc = transform_to_dataframe(preprocessor, orig_train[RAW_FEATURE_COLUMNS])
    X_test_proc = transform_to_dataframe(preprocessor, orig_test[RAW_FEATURE_COLUMNS])
    X_synth_proc = transform_to_dataframe(preprocessor, synth_sample[RAW_FEATURE_COLUMNS])

    y_test = orig_test["loan_status"].map(TARGET_MAP).to_numpy()
    y_synth = synth_sample["loan_status"].map(TARGET_MAP).to_numpy()

    # 1. Global + Local SHAP on the exact serving estimator
    X_shap_sample = X_test_proc.iloc[:min(250, len(X_test_proc))]
    try:
        explainer = shap.TreeExplainer(base_estimator)
        shap_raw = explainer.shap_values(X_shap_sample)
    except Exception:
        explainer = shap.Explainer(base_estimator.predict_proba, X_train_proc.iloc[:100])
        shap_raw = explainer(X_shap_sample).values

    if isinstance(shap_raw, list):
        shap_arr = np.asarray(shap_raw[1] if len(shap_raw) > 1 else shap_raw[0])
    else:
        shap_arr = np.asarray(shap_raw)
        if shap_arr.ndim == 3:
            shap_arr = shap_arr[:, :, 1]

    global_importance = np.abs(shap_arr).mean(axis=0)
    shap_importance_df = pd.DataFrame(
        {"Feature": feature_names, "Mean_SHAP_Importance": global_importance}
    ).sort_values(by="Mean_SHAP_Importance", ascending=False)
    shap_importance_df.to_csv(REPORT_DIR / "shap_feature_importance.csv", index=False)

    local_shap_df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Feature_Value": X_test_proc.iloc[0].values,
            "SHAP_Value": shap_arr[0],
        }
    )
    local_shap_df["Impact"] = np.where(
        local_shap_df["SHAP_Value"] > 0,
        "Supports Approval",
        "Supports Rejection",
    )
    local_shap_df.to_csv(REPORT_DIR / "shap_individual_explanation.csv", index=False)

    # 2. LIME on the exact unified preprocessor & model
    lime_explainer = LimeTabularExplainer(
        training_data=X_train_proc.values,
        feature_names=feature_names,
        class_names=["Rejected", "Approved"],
        mode="classification",
        discretize_continuous=True,
        random_state=42,
    )

    def _predict_fn(rows):
        df = pd.DataFrame(rows, columns=feature_names)
        return model.predict_proba(df)

    lime_exp = lime_explainer.explain_instance(
        data_row=X_test_proc.iloc[0].values,
        predict_fn=_predict_fn,
        num_features=len(feature_names),
        num_samples=2500,
    )
    lime_df = pd.DataFrame(
        lime_exp.as_list(label=1),
        columns=["Feature_Condition", "LIME_Weight"],
    )
    lime_df["Impact"] = np.where(
        lime_df["LIME_Weight"] > 0,
        "Supports Approval",
        "Supports Rejection",
    )
    lime_df.to_csv(REPORT_DIR / "lime_individual_explanation.csv", index=False)

    # 3. Fairlearn Fairness Report (Original real test set vs Synthetic sample separated)
    y_test_pred = model.predict(X_test_proc)
    y_synth_pred = model.predict(X_synth_proc)

    orig_rows, orig_summary = _evaluate_fairness_subset(
        orig_test, y_test, y_test_pred, source_label="original"
    )
    synth_rows, synth_summary = _evaluate_fairness_subset(
        synth_sample, y_synth, y_synth_pred, source_label="synthetic"
    )

    # Keep fairness_report.csv on original test data so /fairness endpoint reflects real test metrics
    orig_fairness_df = pd.concat(orig_rows, ignore_index=True)
    orig_fairness_df[
        ["Sensitive_Attribute", "Group", "accuracy", "selection_rate", "false_positive_rate", "false_negative_rate"]
    ].to_csv(REPORT_DIR / "fairness_report.csv", index=False)

    combined_fairness_df = pd.concat(orig_rows + synth_rows, ignore_index=True)
    combined_fairness_df.to_csv(REPORT_DIR / "fairness_report_by_source.csv", index=False)

    detailed_fairness = {
        "original_test_fairness": orig_summary,
        "synthetic_sample_fairness": synth_summary,
        "note": (
            "Original real test data and synthetic records are evaluated separately so "
            "synthetic balancing never hides disparities on real applicant subgroups. "
            "Small group gaps do not prove absence of bias."
        ),
    }
    (REPORT_DIR / "fairness_detailed_report.json").write_text(
        json.dumps(detailed_fairness, indent=2),
        encoding="utf-8",
    )

    return {
        "top_shap_features": shap_importance_df.head(5).to_dict(orient="records"),
        "fairness": detailed_fairness,
    }


if __name__ == "__main__":
    run_xai_and_fairness_evaluation()
