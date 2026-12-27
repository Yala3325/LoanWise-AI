"""Phase 2: Comprehensive Dataset Quality, Leakage, Outlier & Correlation Audit."""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = BASE_DIR / "evaluation" / "results"
CHARTS_DIR = BASE_DIR / "evaluation" / "charts"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CHARTS_DIR.mkdir(parents=True, exist_ok=True)


def _strip_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [c.strip() for c in out.columns]
    for col in out.select_dtypes(include="object").columns:
        out[col] = out[col].astype(str).str.strip()
    return out


def main():
    raw_kaggle = _strip_df(pd.read_csv(BASE_DIR / "dataset" / "raw" / "loan_approval_dataset.csv"))
    orig_full = _strip_df(pd.read_csv(BASE_DIR / "dataset" / "raw" / "original_loan_dataset.csv"))
    orig_train = _strip_df(pd.read_csv(BASE_DIR / "dataset" / "splits_v2" / "original_train.csv"))
    orig_test = _strip_df(pd.read_csv(BASE_DIR / "dataset" / "splits_v2" / "original_test.csv"))
    synth = _strip_df(pd.read_csv(BASE_DIR / "dataset" / "synthetic" / "synthetic_loan_dataset.csv"))
    combined = _strip_df(pd.read_csv(BASE_DIR / "dataset" / "combined" / "combined_loan_dataset.csv"))

    # Inspect raw vs original splits
    feature_cols_no_id = [c for c in orig_train.columns if c not in ("loan_id", "loan_status")]
    feature_cols_no_lux = [c for c in feature_cols_no_id if c != "luxury_assets_value"]

    train_ids = set(orig_train["loan_id"].tolist())
    test_ids = set(orig_test["loan_id"].tolist())
    id_overlap = len(train_ids & test_ids)

    # Feature-vector duplicate overlap between train and test
    train_hashes = set(pd.util.hash_pandas_object(orig_train[feature_cols_no_lux], index=False).tolist())
    test_hashes = set(pd.util.hash_pandas_object(orig_test[feature_cols_no_lux], index=False).tolist())
    feature_overlap = len(train_hashes & test_hashes)

    # Missing, duplicates, negative financial values in raw Kaggle vs cleaned original
    num_cols_orig = [
        "no_of_dependents",
        "income_annum",
        "loan_amount",
        "loan_term",
        "cibil_score",
        "residential_assets_value",
        "commercial_assets_value",
        "luxury_assets_value",
        "bank_asset_value",
    ]
    cat_cols = ["education", "self_employed"]

    negatives_raw = {
        col: int((pd.to_numeric(raw_kaggle[col], errors="coerce") < 0).sum())
        for col in num_cols_orig
    }
    negatives_train = {
        col: int((pd.to_numeric(orig_train[col], errors="coerce") < 0).sum())
        for col in num_cols_orig
    }

    # Detailed numeric summary on orig_full (4,269) + orig_train (3,415) + synth (45,731)
    rows = []
    for col in num_cols_orig:
        s_raw = pd.to_numeric(raw_kaggle[col], errors="coerce")
        s_trn = pd.to_numeric(orig_train[col], errors="coerce")
        s_tst = pd.to_numeric(orig_test[col], errors="coerce")
        q1, q3 = s_raw.quantile(0.25), s_raw.quantile(0.75)
        iqr = q3 - q1
        iqr_outliers = int(((s_raw < (q1 - 1.5 * iqr)) | (s_raw > (q3 + 1.5 * iqr))).sum())

        rows.append(
            {
                "feature": col,
                "raw_missing": int(s_raw.isna().sum()),
                "raw_negative_count": int((s_raw < 0).sum()),
                "raw_min": float(s_raw.min()),
                "raw_max": float(s_raw.max()),
                "raw_mean": round(float(s_raw.mean()), 2),
                "raw_median": round(float(s_raw.median()), 2),
                "raw_std": round(float(s_raw.std()), 2),
                "iqr_outliers": iqr_outliers,
                "train_min": float(s_trn.min()),
                "train_max": float(s_trn.max()),
                "test_min": float(s_tst.min()),
                "test_max": float(s_tst.max()),
            }
        )

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "dataset_quality.csv", index=False)

    # Target & correlation analysis on raw Kaggle dataset
    raw_enc = raw_kaggle.copy()
    raw_enc["target"] = (raw_enc["loan_status"] == "Approved").astype(int)
    corr_matrix = raw_enc[num_cols_orig + ["target"]].corr(numeric_only=True)

    # High inter-feature correlations (|r| >= 0.70)
    high_corrs = []
    cols_check = num_cols_orig + ["target"]
    for i in range(len(cols_check)):
        for j in range(i + 1, len(cols_check)):
            cval = float(corr_matrix.loc[cols_check[i], cols_check[j]])
            if abs(cval) >= 0.50:
                high_corrs.append(
                    {"feature_a": cols_check[i], "feature_b": cols_check[j], "pearson_r": round(cval, 4)}
                )

    # CIBIL threshold inspect (why does Kaggle loan_approval_dataset hit ~99.6% accuracy?)
    cibil_lt_550 = raw_enc[raw_enc["cibil_score"] < 550]
    cibil_ge_550 = raw_enc[raw_enc["cibil_score"] >= 550]

    # Check processed X_train / X_test if standardized before or clean
    proc_x_train = pd.read_csv(BASE_DIR / "dataset" / "processed" / "X_train.csv")

    cls_counts = raw_kaggle["loan_status"].value_counts().to_dict()
    majority_n = max(cls_counts.values())
    minority_n = min(cls_counts.values())
    imbalance_ratio = round(majority_n / minority_n, 4)

    audit = {
        "datasets": {
            "raw_kaggle_csv": {
                "path": "dataset/raw/loan_approval_dataset.csv",
                "rows": int(len(raw_kaggle)),
                "cols": int(raw_kaggle.shape[1]),
                "has_leading_whitespace_headers": True,
                "duplicates_full_row": int(raw_kaggle.duplicated().sum()),
                "duplicates_no_id": int(raw_kaggle.duplicated(subset=feature_cols_no_id).sum()),
                "missing_values_total": int(raw_kaggle.isna().sum().sum()),
                "negative_value_counts": negatives_raw,
            },
            "original_cleaned": {
                "path": "dataset/raw/original_loan_dataset.csv",
                "rows": int(len(orig_full)),
                "cols": int(orig_full.shape[1]),
            },
            "original_train_v2": {
                "rows": int(len(orig_train)),
                "class_counts": orig_train["loan_status"].value_counts().to_dict(),
                "negative_value_counts": negatives_train,
            },
            "original_test_v2": {
                "rows": int(len(orig_test)),
                "class_counts": orig_test["loan_status"].value_counts().to_dict(),
            },
            "synthetic_dataset": {
                "rows": int(len(synth)),
                "cols": int(synth.shape[1]),
                "class_counts": synth["loan_status"].value_counts().to_dict(),
                "used_in_active_v3_training": False,
            },
            "combined_dataset": {
                "rows": int(len(combined)),
                "cols": int(combined.shape[1]),
            },
            "legacy_processed_x_train": {
                "rows": int(len(proc_x_train)),
                "cols": int(proc_x_train.shape[1]),
            },
        },
        "split_integrity": {
            "loan_id_overlap_train_test": id_overlap,
            "feature_vector_overlap_no_lux": feature_overlap,
            "imbalance_ratio_majority_to_minority": imbalance_ratio,
            "approval_rate_pct": round(cls_counts.get("Approved", 0) / len(raw_kaggle) * 100, 2),
        },
        "cibil_regime_separability": {
            "cibil_lt_550_count": int(len(cibil_lt_550)),
            "cibil_lt_550_approval_rate_pct": round(float(cibil_lt_550["target"].mean() * 100), 2),
            "cibil_ge_550_count": int(len(cibil_ge_550)),
            "cibil_ge_550_approval_rate_pct": round(float(cibil_ge_550["target"].mean() * 100), 2),
        },
        "strong_correlations_abs_ge_0_5": high_corrs,
        "target_correlations": {
            col: round(float(corr_matrix.loc[col, "target"]), 4) for col in num_cols_orig
        },
        "categorical_distributions_raw": {
            col: raw_kaggle[col].value_counts().to_dict() for col in cat_cols
        },
    }
    (RESULTS_DIR / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # Chart 1: Class Distribution across Splits
    fig, ax = plt.subplots(figsize=(8, 4.8))
    split_names = ["Raw Kaggle\n(n=4,269)", "Train Split v2\n(n=3,415)", "Test Split v2\n(n=854)", "Synthetic Pool\n(n=45,731)"]
    app_counts = [
        int((raw_kaggle["loan_status"] == "Approved").sum()),
        int((orig_train["loan_status"] == "Approved").sum()),
        int((orig_test["loan_status"] == "Approved").sum()),
        int((synth["loan_status"] == "Approved").sum()),
    ]
    rej_counts = [
        int((raw_kaggle["loan_status"] == "Rejected").sum()),
        int((orig_train["loan_status"] == "Rejected").sum()),
        int((orig_test["loan_status"] == "Rejected").sum()),
        int((synth["loan_status"] == "Rejected").sum()),
    ]
    x = np.arange(len(split_names))
    w = 0.35
    ax.bar(x - w / 2, app_counts, w, label="Approved", color="#15803D")
    ax.bar(x + w / 2, rej_counts, w, label="Rejected", color="#B91C1C")
    ax.set_xticks(x)
    ax.set_xticklabels(split_names)
    ax.set_ylabel("Record Count (log scale)")
    ax.set_yscale("log")
    ax.set_title("Class Distribution Across Original Splits & Synthetic Pool")
    ax.legend()
    for idx, (a, r) in enumerate(zip(app_counts, rej_counts)):
        ax.text(idx - w / 2, a * 1.08, str(a), ha="center", va="bottom", fontsize=8)
        ax.text(idx + w / 2, r * 1.08, str(r), ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "class_distribution.png", dpi=160)
    plt.close(fig)

    # Chart 2: Correlation Heatmap (raw Kaggle numeric + target)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr_matrix.values, cmap="coolwarm", vmin=-1, vmax=1)
    labels = [c.replace("_value", "").replace("_", "\n") for c in corr_matrix.columns]
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=8, rotation=45, ha="right")
    ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = corr_matrix.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(val) > 0.55 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Pearson Correlation Matrix (Raw Kaggle Dataset + Target)")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "correlation_heatmap.png", dpi=160)
    plt.close(fig)

    print("Dataset validation complete -> dataset_audit.json & charts saved.")


if __name__ == "__main__":
    main()
