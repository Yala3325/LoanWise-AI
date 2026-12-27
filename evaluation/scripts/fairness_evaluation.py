"""Phase 9: Comprehensive Fairlearn Group Fairness & Uncertainty Audit on Held-Out Test Data."""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    demographic_parity_ratio,
    equal_opportunity_difference,
    equalized_odds_difference,
)
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_DIR))

from backend.ml.preprocessing import ASSET_COLUMNS, RAW_FEATURE_COLUMNS, transform_to_dataframe
from backend.ml.registry import load_active_model_bundle

RESULTS_DIR = BASE_DIR / "evaluation" / "results"
CHARTS_DIR = BASE_DIR / "evaluation" / "charts"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_MAP = {"Approved": 1, "Rejected": 0}


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + (z**2) / n
    center = (p + (z**2) / (2 * n)) / denom
    half = (z * np.sqrt((p * (1 - p) / n) + (z**2) / (4 * n**2))) / denom
    return round(float(max(0.0, center - half)), 4), round(float(min(1.0, center + half)), 4)


def main():
    model, preprocessor, _, _ = load_active_model_bundle()
    orig_test = pd.read_csv(BASE_DIR / "dataset" / "splits_v2" / "original_test.csv")
    X_test_proc = transform_to_dataframe(preprocessor, orig_test[RAW_FEATURE_COLUMNS])
    y_true = orig_test["loan_status"].map(TARGET_MAP).to_numpy()
    y_pred = model.predict(X_test_proc)

    enriched = orig_test.copy()
    enriched["education"] = enriched["education"].astype(str).str.strip()
    enriched["self_employed"] = enriched["self_employed"].astype(str).str.strip()
    inc = pd.to_numeric(enriched["income_annum"], errors="coerce").fillna(0.0)
    enriched["income_group"] = np.select(
        [inc < 2_500_000, inc <= 6_000_000],
        ["Low Income (< 25L)", "Middle Income (25L-60L)"],
        default="High Income (> 60L)",
    )
    tot_assets = sum(pd.to_numeric(enriched[c], errors="coerce").fillna(0.0) for c in ASSET_COLUMNS)
    enriched["asset_ownership_group"] = np.select(
        [tot_assets < 5_000_000, tot_assets <= 15_000_000],
        ["Minimal Assets (< 50L)", "Moderate Assets (50L-1.5Cr)"],
        default="High Assets (> 1.5Cr)",
    )

    def _sel(yt, yp):
        return float(np.mean(yp))

    def _tpr(yt, yp):
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        return float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    def _fpr(yt, yp):
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        return float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    def _fnr(yt, yp):
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        return float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    attrs = ["education", "self_employed", "income_group", "asset_ownership_group"]
    group_rows = []
    attr_summaries = {}

    for attr in attrs:
        sens = enriched[attr]
        frame = MetricFrame(
            metrics={
                "accuracy": accuracy_score,
                "precision": lambda yt, yp: precision_score(yt, yp, zero_division=0),
                "recall": lambda yt, yp: recall_score(yt, yp, zero_division=0),
                "f1_score": lambda yt, yp: f1_score(yt, yp, zero_division=0),
                "selection_rate": _sel,
                "tpr": _tpr,
                "fpr": _fpr,
                "fnr": _fnr,
            },
            y_true=y_true,
            y_pred=y_pred,
            sensitive_features=sens,
        )

        attr_summaries[attr] = {
            "demographic_parity_difference": round(float(demographic_parity_difference(y_true, y_pred, sensitive_features=sens)), 6),
            "demographic_parity_ratio": round(float(demographic_parity_ratio(y_true, y_pred, sensitive_features=sens)), 6),
            "equal_opportunity_difference": round(float(equal_opportunity_difference(y_true, y_pred, sensitive_features=sens)), 6),
            "equalized_odds_difference": round(float(equalized_odds_difference(y_true, y_pred, sensitive_features=sens)), 6),
        }

        for grp_name, row_vals in frame.by_group.iterrows():
            mask = (sens == grp_name).to_numpy()
            n_grp = int(mask.sum())
            k_correct = int((y_true[mask] == y_pred[mask]).sum())
            k_sel = int(y_pred[mask].sum())
            acc_ci = wilson_ci(k_correct, n_grp)
            sel_ci = wilson_ci(k_sel, n_grp)
            group_rows.append(
                {
                    "attribute": attr,
                    "group": grp_name,
                    "sample_size": n_grp,
                    "accuracy": round(float(row_vals["accuracy"]), 6),
                    "accuracy_95ci": f"{acc_ci[0]}–{acc_ci[1]}",
                    "precision": round(float(row_vals["precision"]), 6),
                    "recall": round(float(row_vals["recall"]), 6),
                    "f1_score": round(float(row_vals["f1_score"]), 6),
                    "selection_rate": round(float(row_vals["selection_rate"]), 6),
                    "selection_rate_95ci": f"{sel_ci[0]}–{sel_ci[1]}",
                    "tpr": round(float(row_vals["tpr"]), 6),
                    "fpr": round(float(row_vals["fpr"]), 6),
                    "fnr": round(float(row_vals["fnr"]), 6),
                    "low_sample_warning": n_grp < 30,
                }
            )

    df_fair = pd.DataFrame(group_rows)
    df_fair.to_csv(RESULTS_DIR / "fairness_metrics.csv", index=False)

    # Verify deployed report alignment with fresh calculation
    deployed_fair = pd.read_csv(BASE_DIR / "reports" / "fairness_report.csv")
    matches_deployed = len(deployed_fair) == len(df_fair) and np.allclose(
        deployed_fair.sort_values(["Sensitive_Attribute", "Group"])["accuracy"].values,
        df_fair.sort_values(["attribute", "group"])["accuracy"].values,
        atol=1e-5,
    )

    out_json = {
        "evaluated_dataset": "dataset/splits_v2/original_test.csv (n=854)",
        "missing_demographic_fields_noted": ["gender", "age", "marital_status", "region/caste (absent from Kaggle schema)"],
        "attribute_summaries": attr_summaries,
        "deployed_report_matches_independent_eval": bool(matches_deployed),
    }
    (RESULTS_DIR / "fairness_evaluation.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    # Chart: Selection Rate & FPR across all evaluated subgroups
    fig, ax = plt.subplots(figsize=(10, 5.4))
    labels = [f"{r['attribute'].replace('_group','').replace('_',' ').title()}\n{r['group']}" for r in group_rows]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, [r["selection_rate"] * 100 for r in group_rows], w, label="Selection Rate (%)", color="#D96B27")
    ax.bar(x + w / 2, [r["fpr"] * 100 for r in group_rows], w, label="False Positive Rate (%)", color="#1E4E8C")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.5)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Fairlearn Subgroup Selection Rate & FPR (Held-Out Test Set, n=854)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "fairness_analysis.png", dpi=160)
    plt.close(fig)

    print("Fairness evaluation complete -> fairness_metrics.csv & chart saved.")


if __name__ == "__main__":
    main()
