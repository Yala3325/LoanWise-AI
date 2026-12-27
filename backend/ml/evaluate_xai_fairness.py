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
    equal_opportunity_difference,
    equalized_odds_difference,
)
from lime.lime_tabular import LimeTabularExplainer
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve

from backend.ml.calibration import unwrap_base_estimator
from backend.ml.preprocessing import (
    ASSET_COLUMNS,
    RAW_FEATURE_COLUMNS,
    get_processed_feature_names,
    transform_to_dataframe,
)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
SPLIT_DIR = BASE_DIR / "dataset" / "splits_v2"
SYNTHETIC_PATH = BASE_DIR / "dataset" / "synthetic" / "synthetic_loan_dataset.csv"
CANDIDATE_MODEL_DIR = BASE_DIR / "models" / "v3_0_0"
REPORT_DIR = BASE_DIR / "reports"

TARGET_MAP = {"Approved": 1, "Rejected": 0}
MIN_FAIRNESS_SAMPLE_SIZE = 30


def _selection_rate(y_true, y_pred):
    return float(np.mean(y_pred))


def _true_positive_rate(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0


def _false_positive_rate(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0


def _false_negative_rate(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0


def _sample_count(y_true, y_pred):
    return int(len(y_true))


def _derive_fairness_attributes(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Create non-mutating derived subgroup labels for broader fairness auditing."""
    enriched = df_raw.copy()
    income = pd.to_numeric(enriched["income_annum"], errors="coerce").fillna(0.0)
    enriched["income_group"] = np.select(
        [income < 2_500_000, income <= 6_000_000],
        ["Low Income (< 25L)", "Middle Income (25L-60L)"],
        default="High Income (> 60L)",
    )
    total_assets = sum(
        pd.to_numeric(enriched[col], errors="coerce").fillna(0.0)
        for col in ASSET_COLUMNS
    )
    enriched["asset_ownership_group"] = np.select(
        [total_assets < 5_000_000, total_assets <= 15_000_000],
        ["Minimal Assets (< 50L)", "Moderate Assets (50L-1.5Cr)"],
        default="High Assets (> 1.5Cr)",
    )
    return enriched


def _evaluate_fairness_subset(
    df_raw: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    source_label: str,
) -> tuple[list, dict]:
    enriched = _derive_fairness_attributes(df_raw)
    metrics = {
        "accuracy": accuracy_score,
        "selection_rate": _selection_rate,
        "true_positive_rate": _true_positive_rate,
        "false_positive_rate": _false_positive_rate,
        "false_negative_rate": _false_negative_rate,
        "sample_size": _sample_count,
    }
    csv_rows = []
    summary = {}

    for attribute in ["education", "self_employed", "income_group", "asset_ownership_group"]:
        sensitive = enriched[attribute].astype(str).str.strip()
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
        eopp_diff = float(
            equal_opportunity_difference(
                y_true=y_true,
                y_pred=y_pred,
                sensitive_features=sensitive,
            )
        )

        by_group = frame.by_group.reset_index().rename(columns={attribute: "Group"})
        by_group["sample_size"] = by_group["sample_size"].astype(int)
        by_group["insufficient_data"] = by_group["sample_size"] < MIN_FAIRNESS_SAMPLE_SIZE
        small_groups = by_group[by_group["insufficient_data"]]["Group"].tolist()

        summary[attribute] = {
            "source": source_label,
            "demographic_parity_difference": round(dp_diff, 6),
            "equal_opportunity_difference": round(eopp_diff, 6),
            "equalized_odds_difference": round(eo_diff, 6),
            "small_sample_groups": small_groups,
            "insufficient_data_warning": bool(small_groups),
            "group_differences": {
                k: round(float(v), 6)
                for k, v in frame.difference(method="between_groups").items()
                if k != "sample_size"
            },
        }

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
        [
            "Sensitive_Attribute",
            "Group",
            "accuracy",
            "selection_rate",
            "true_positive_rate",
            "false_positive_rate",
            "false_negative_rate",
            "sample_size",
            "insufficient_data",
        ]
    ].to_csv(REPORT_DIR / "fairness_report.csv", index=False)

    combined_fairness_df = pd.concat(orig_rows + synth_rows, ignore_index=True)
    combined_fairness_df.to_csv(REPORT_DIR / "fairness_report_by_source.csv", index=False)

    # 4. Offline ROC & Probability Calibration Curves for Admin Model Performance Dashboard
    y_test_probs = model.predict_proba(X_test_proc)[:, 1]
    fpr_arr, tpr_arr, thresh_arr = roc_curve(y_test, y_test_probs)
    if len(fpr_arr) > 45:
        idx = np.linspace(0, len(fpr_arr) - 1, 45, dtype=int)
        fpr_arr = fpr_arr[idx]
        tpr_arr = tpr_arr[idx]
        thresh_arr = thresh_arr[idx]

    roc_points = [
        {
            "fpr": round(float(f), 4),
            "tpr": round(float(t), 4),
            "threshold": round(float(th) if np.isfinite(th) else 1.0, 4),
        }
        for f, t, th in zip(fpr_arr, tpr_arr, thresh_arr)
    ]

    frac_pos, mean_pred = calibration_curve(y_test, y_test_probs, n_bins=8, strategy="uniform")
    calibration_points = [
        {
            "mean_predicted_prob": round(float(mp), 4),
            "fraction_of_positives": round(float(fp), 4),
        }
        for mp, fp in zip(mean_pred, frac_pos)
    ]
    cm = confusion_matrix(y_test, y_test_pred, labels=[0, 1])
    curves_payload = {
        "model_version": "v3.0.0",
        "test_samples": int(len(y_test)),
        "roc_curve": roc_points,
        "calibration_curve": calibration_points,
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
    }
    (REPORT_DIR / "model_curves_v3.json").write_text(
        json.dumps(curves_payload, indent=2),
        encoding="utf-8",
    )

    detailed_fairness = {
        "original_test_fairness": orig_summary,
        "synthetic_sample_fairness": synth_summary,
        "note": (
            "Original real test data and synthetic records are evaluated separately so "
            "synthetic balancing never hides disparities on real applicant subgroups. "
            "Small group gaps do not prove absence of bias; limited metrics alone cannot guarantee fairness."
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
