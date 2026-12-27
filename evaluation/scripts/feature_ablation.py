"""Phase 6: Global SHAP, Permutation Importance, Luxury Asset Sensitivity & 4-Way Feature Ablation."""

import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_DIR))

from backend.ml.calibration import unwrap_base_estimator
from backend.ml.preprocessing import RAW_FEATURE_COLUMNS, build_preprocessor, transform_to_dataframe
from backend.ml.registry import load_active_model_bundle

RESULTS_DIR = BASE_DIR / "evaluation" / "results"
CHARTS_DIR = BASE_DIR / "evaluation" / "charts"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_MAP = {"Approved": 1, "Rejected": 0}


def _eval_experiment(name: str, prep: Pipeline, X_tr_df: pd.DataFrame, y_tr: np.ndarray,
                     X_te_df: pd.DataFrame, y_te: np.ndarray, raw_test: pd.DataFrame) -> dict:
    prep.fit(X_tr_df)
    X_tr_p = prep.transform(X_tr_df)
    X_te_p = prep.transform(X_te_df)
    feat_names = (
        list(prep.named_steps["column_transformer"].get_feature_names_out())
        if hasattr(prep, "named_steps")
        else list(prep.get_feature_names_out())
    )

    clf = RandomForestClassifier(n_estimators=250, min_samples_leaf=2, random_state=42, n_jobs=-1)
    clf.fit(X_tr_p, y_tr)
    probs = clf.predict_proba(X_te_p)[:, 1]
    preds = (probs >= 0.5).astype(int)

    dpd_edu = float(demographic_parity_difference(y_te, preds, sensitive_features=raw_test["education"].str.strip()))
    eod_edu = float(equalized_odds_difference(y_te, preds, sensitive_features=raw_test["education"].str.strip()))

    importances = sorted(
        [{"feature": f, "importance": round(float(imp), 5)} for f, imp in zip(feat_names, clf.feature_importances_)],
        key=lambda d: d["importance"], reverse=True
    )[:6]

    return {
        "experiment": name,
        "feature_count": len(feat_names),
        "accuracy": round(float(accuracy_score(y_te, preds)), 6),
        "precision": round(float(precision_score(y_te, preds, zero_division=0)), 6),
        "recall": round(float(recall_score(y_te, preds, zero_division=0)), 6),
        "f1_score": round(float(f1_score(y_te, preds, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(y_te, probs)), 6),
        "brier_score": round(float(brier_score_loss(y_te, probs)), 6),
        "education_dpd": round(dpd_edu, 6),
        "education_eod": round(eod_edu, 6),
        "top_features": importances,
    }


def main():
    model, preprocessor, meta, _ = load_active_model_bundle()
    feature_names = meta.get("feature_names", [])
    base_estimator = unwrap_base_estimator(model)

    orig_train = pd.read_csv(BASE_DIR / "dataset" / "splits_v2" / "original_train.csv")
    orig_test = pd.read_csv(BASE_DIR / "dataset" / "splits_v2" / "original_test.csv")
    y_train = orig_train["loan_status"].map(TARGET_MAP).to_numpy()
    y_test = orig_test["loan_status"].map(TARGET_MAP).to_numpy()

    # 1. Permutation Importance + Global TreeSHAP on v3.0.0 held-out test set
    X_test_proc = transform_to_dataframe(preprocessor, orig_test[RAW_FEATURE_COLUMNS])
    perm = permutation_importance(base_estimator, X_test_proc, y_test, n_repeats=10, random_state=42, n_jobs=-1)

    explainer = shap.TreeExplainer(base_estimator)
    shap_raw = explainer.shap_values(X_test_proc.iloc[:250])
    if isinstance(shap_raw, list):
        shap_arr = np.asarray(shap_raw[1] if len(shap_raw) > 1 else shap_raw[0])
    else:
        shap_arr = np.asarray(shap_raw)
        if shap_arr.ndim == 3:
            shap_arr = shap_arr[:, :, 1]

    mean_abs_shap = np.abs(shap_arr).mean(axis=0)
    fi_rows = []
    for idx, feat in enumerate(feature_names):
        fi_rows.append(
            {
                "feature": feat,
                "mean_abs_shap": round(float(mean_abs_shap[idx]), 6),
                "permutation_importance_mean": round(float(perm.importances_mean[idx]), 6),
                "permutation_importance_std": round(float(perm.importances_std[idx]), 6),
                "rf_gini_importance": round(float(base_estimator.feature_importances_[idx]), 6),
            }
        )
    fi_df = pd.DataFrame(fi_rows).sort_values("mean_abs_shap", ascending=False)
    fi_df.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)

    # 2. Ablation Experiments A, B, C, D
    cats = ["education", "self_employed"]
    raw_with_lux = [
        "no_of_dependents", "income_annum", "loan_amount", "loan_term", "cibil_score",
        "residential_assets_value", "commercial_assets_value", "luxury_assets_value", "bank_asset_value",
    ]
    raw_no_lux = [c for c in raw_with_lux if c != "luxury_assets_value"]

    prep_A = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
        ("num", StandardScaler(), raw_with_lux),
    ])
    prep_B = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
        ("num", StandardScaler(), raw_no_lux),
    ])

    # Experiment C: Compact reduced redundant set (summed total_assets instead of 3 individual asset columns)
    train_c = orig_train[RAW_FEATURE_COLUMNS].copy()
    test_c = orig_test[RAW_FEATURE_COLUMNS].copy()
    for dframe in (train_c, test_c):
        dframe["total_assets"] = (
            dframe["residential_assets_value"] + dframe["commercial_assets_value"] + dframe["bank_asset_value"]
        )
    compact_nums = ["no_of_dependents", "income_annum", "loan_amount", "loan_term", "cibil_score", "total_assets"]
    prep_C = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
        ("num", StandardScaler(), compact_nums),
    ])

    exp_A = _eval_experiment("Experiment A: Original 11 Features (With Luxury Assets)", prep_A,
                             orig_train[cats + raw_with_lux], y_train, orig_test[cats + raw_with_lux], y_test, orig_test)
    exp_B = _eval_experiment("Experiment B: 10 Raw Features (No Luxury Assets)", prep_B,
                             orig_train[cats + raw_no_lux], y_train, orig_test[cats + raw_no_lux], y_test, orig_test)
    exp_C = _eval_experiment("Experiment C: Reduced Redundant Features (Total Assets)", prep_C,
                             train_c[cats + compact_nums], y_train, test_c[cats + compact_nums], y_test, orig_test)
    exp_D = _eval_experiment("Experiment D: v3.0.0 Validated Ratios (19 Features)", build_preprocessor(),
                             orig_train[RAW_FEATURE_COLUMNS], y_train, orig_test[RAW_FEATURE_COLUMNS], y_test, orig_test)

    # 3. Luxury Asset Sensitivity Test on v2.0.0 vs v1_legacy vs v3.0.0
    lux_sensitivity = {}
    low_cibil_case = {
        "no_of_dependents": 2, "education": "Graduate", "self_employed": "No",
        "income_annum": 800000, "loan_amount": 3500000, "loan_term": 10, "cibil_score": 410,
        "residential_assets_value": 1000000, "commercial_assets_value": 0, "bank_asset_value": 200000,
    }
    for ver_label, dir_name in [("v1_legacy_catboost", "v1_legacy"), ("v2_0_0_decision_tree", "v2_0_0")]:
        vdir = BASE_DIR / "models" / dir_name
        if ver_label == "v1_legacy_catboost":
            m_old = joblib.load(vdir / "catboost.joblib")
            p_old = joblib.load(vdir / "preprocessor.joblib")
        else:
            m_old = joblib.load(vdir / "model.joblib")
            p_old = joblib.load(vdir / "preprocessor.joblib")
        sweep = []
        for lux in (0, 5000000, 20000000, 40000000):
            row = {**low_cibil_case, "luxury_assets_value": lux}
            tot_assets_v2 = (
                row["residential_assets_value"] + row["commercial_assets_value"]
                + row["luxury_assets_value"] + row["bank_asset_value"]
            )
            row["total_assets"] = tot_assets_v2
            row["loan_to_income"] = row["loan_amount"] / max(row["income_annum"], 1)
            row["assets_to_loan"] = tot_assets_v2 / max(row["loan_amount"], 1)
            row["income_per_dependent"] = row["income_annum"] / (row["no_of_dependents"] + 1)
            r_mo = 0.095 / 12.0
            n_mo = row["loan_term"] * 12.0
            fac = (1.0 + r_mo) ** n_mo
            ann_emi = (row["loan_amount"] * r_mo * fac / max(fac - 1.0, 1e-6)) * 12.0
            row["estimated_annual_emi"] = ann_emi
            row["emi_to_income"] = ann_emi / max(row["income_annum"], 1)
            row["liquid_assets_to_loan"] = row["bank_asset_value"] / max(row["loan_amount"], 1)
            df_in = pd.DataFrame([row])
            transformer = (
                p_old.named_steps["column_transformer"]
                if hasattr(p_old, "named_steps") and "column_transformer" in p_old.named_steps
                else p_old
            )
            prob = float(m_old.predict_proba(transformer.transform(df_in))[0][1])
            sweep.append({"luxury_assets_value": lux, "approval_prob_pct": round(prob * 100, 2)})
        lux_sensitivity[ver_label] = sweep

    v3_prob = float(model.predict_proba(transform_to_dataframe(preprocessor, pd.DataFrame([low_cibil_case])))[0][1])
    lux_sensitivity["v3_0_0_no_luxury_feature"] = {"fixed_approval_prob_pct": round(v3_prob * 100, 2)}

    payload = {
        "experiments": [exp_A, exp_B, exp_C, exp_D],
        "luxury_asset_sensitivity_low_cibil_410": lux_sensitivity,
    }
    (RESULTS_DIR / "feature_ablation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Charts
    top_fi = fi_df.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    y_pos = np.arange(len(top_fi))
    ax.barh(y_pos - 0.18, top_fi["mean_abs_shap"], 0.35, label="Mean |SHAP|", color="#D96B27")
    ax.barh(y_pos + 0.18, top_fi["permutation_importance_mean"], 0.35, label="Permutation Imp.", color="#0F766E")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f.replace("numeric__", "").replace("categorical__", "") for f in top_fi["feature"]], fontsize=8)
    ax.set_xlabel("Importance Magnitude")
    ax.set_title("Global SHAP vs Permutation Importance (v3.0.0 Test Set)")
    ax.legend()
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "feature_importance.png", dpi=160)
    plt.close(fig)

    # SHAP Summary Beeswarm-like Bar/Dot plot (top 10 features mean+-std)
    top10_idx = np.argsort(mean_abs_shap)[::-1][:10][::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(
        [feature_names[i].replace("numeric__", "").replace("categorical__", "") for i in top10_idx],
        mean_abs_shap[top10_idx],
        color="#1E4E8C",
    )
    ax.set_xlabel("Mean |TreeSHAP Value| (Approved Class 1)")
    ax.set_title("Top 10 Global TreeSHAP Feature Drivers (n=250 Test Samples)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "shap_summary.png", dpi=160)
    plt.close(fig)

    print("Feature ablation & dominance audit complete.")


if __name__ == "__main__":
    main()
