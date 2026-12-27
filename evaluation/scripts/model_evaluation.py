"""Phase 3 & 5: Independent ML Performance, Calibration, CI, Learning Curve & Generalization Audit."""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import learning_curve, train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_DIR))

from backend.ml.preprocessing import RAW_FEATURE_COLUMNS, build_preprocessor, transform_to_dataframe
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


def bootstrap_auc_ci(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    aucs = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_prob[idx]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return round(float(lo), 6), round(float(hi), 6)


def full_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    acc = float(accuracy_score(y_true, y_pred))
    ci_lo, ci_hi = wilson_ci(int((y_pred == y_true).sum()), len(y_true))

    return {
        "n_samples": int(len(y_true)),
        "accuracy": round(acc, 6),
        "accuracy_95ci": [ci_lo, ci_hi],
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 6),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 6),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 6),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 6),
        "specificity": round(spec, 6),
        "sensitivity": round(sens, 6),
        "fpr": round(fpr, 6),
        "fnr": round(fnr, 6),
        "log_loss": round(float(log_loss(y_true, y_prob, labels=[0, 1])), 6),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 6),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "classification_report": classification_report(
            y_true, y_pred, target_names=["Rejected (0)", "Approved (1)"], output_dict=True
        ),
    }


def main():
    model, preprocessor, meta, _ = load_active_model_bundle()

    orig_train_df = pd.read_csv(BASE_DIR / "dataset" / "splits_v2" / "original_train.csv")
    orig_test_df = pd.read_csv(BASE_DIR / "dataset" / "splits_v2" / "original_test.csv")

    # Recreate exact train / val split used in v3 training (seed 42, stratify=y)
    y_train_all = orig_train_df["loan_status"].map(TARGET_MAP).to_numpy()
    idx_all = np.arange(len(orig_train_df))
    idx_tr, idx_val = train_test_split(idx_all, test_size=0.20, random_state=42, stratify=y_train_all)

    tr_df = orig_train_df.iloc[idx_tr].reset_index(drop=True)
    val_df = orig_train_df.iloc[idx_val].reset_index(drop=True)

    X_tr_proc = transform_to_dataframe(preprocessor, tr_df[RAW_FEATURE_COLUMNS])
    X_val_proc = transform_to_dataframe(preprocessor, val_df[RAW_FEATURE_COLUMNS])
    X_test_proc = transform_to_dataframe(preprocessor, orig_test_df[RAW_FEATURE_COLUMNS])

    y_tr = tr_df["loan_status"].map(TARGET_MAP).to_numpy()
    y_val = val_df["loan_status"].map(TARGET_MAP).to_numpy()
    y_test = orig_test_df["loan_status"].map(TARGET_MAP).to_numpy()

    prob_tr = model.predict_proba(X_tr_proc)[:, 1]
    prob_val = model.predict_proba(X_val_proc)[:, 1]
    prob_test = model.predict_proba(X_test_proc)[:, 1]

    m_tr = full_metrics(y_tr, prob_tr)
    m_val = full_metrics(y_val, prob_val)
    m_test = full_metrics(y_test, prob_test)
    m_test["roc_auc_95ci"] = list(bootstrap_auc_ci(y_test, prob_test))

    # Synthetic 5k sample check (strictly labeled synthetic, separate from test accuracy)
    synth_df = pd.read_csv(BASE_DIR / "dataset" / "synthetic" / "synthetic_loan_dataset.csv").sample(
        n=5000, random_state=42
    )
    X_synth = transform_to_dataframe(preprocessor, synth_df[RAW_FEATURE_COLUMNS])
    y_synth = synth_df["loan_status"].map(TARGET_MAP).to_numpy()
    m_synth = full_metrics(y_synth, model.predict_proba(X_synth)[:, 1])

    # Multi-seed isolated retraining check on original_full (seeds: 7, 21, 42, 77, 99)
    full_orig = pd.concat([orig_train_df, orig_test_df], ignore_index=True)
    y_full = full_orig["loan_status"].map(TARGET_MAP).to_numpy()
    seed_results = []
    from sklearn.ensemble import RandomForestClassifier

    for s in (7, 21, 42, 77, 99):
        df_s_tr, df_s_te, y_s_tr, y_s_te = train_test_split(
            full_orig[RAW_FEATURE_COLUMNS], y_full, test_size=0.20, random_state=s, stratify=y_full
        )
        prep_s = build_preprocessor().fit(df_s_tr)
        X_s_tr = transform_to_dataframe(prep_s, df_s_tr)
        X_s_te = transform_to_dataframe(prep_s, df_s_te)
        clf_s = RandomForestClassifier(n_estimators=200, random_state=s, n_jobs=-1)
        clf_s.fit(X_s_tr, y_s_tr)
        p_s = clf_s.predict_proba(X_s_te)[:, 1]
        seed_results.append(
            {
                "seed": s,
                "accuracy": round(float(accuracy_score(y_s_te, (p_s >= 0.5).astype(int))), 6),
                "f1": round(float(f1_score(y_s_te, (p_s >= 0.5).astype(int))), 6),
                "roc_auc": round(float(roc_auc_score(y_s_te, p_s)), 6),
                "brier": round(float(brier_score_loss(y_s_te, p_s)), 6),
            }
        )

    # Save CSV summary
    csv_rows = []
    for split_label, md in [
        ("Train (seen 2,732)", m_tr),
        ("Validation (683)", m_val),
        ("Independent Test (854)", m_test),
        ("Synthetic Audit Pool (5,000)", m_synth),
    ]:
        row = {k: v for k, v in md.items() if k not in ("classification_report", "accuracy_95ci", "roc_auc_95ci")}
        row["split"] = split_label
        row["accuracy_95ci"] = f"{md['accuracy_95ci'][0]}–{md['accuracy_95ci'][1]}"
        csv_rows.append(row)
    pd.DataFrame(csv_rows).to_csv(RESULTS_DIR / "model_metrics.csv", index=False)

    # Inspect estimator metadata safely
    inner = getattr(model, "base_estimator", model)
    eval_details = {
        "model_version": meta.get("version"),
        "model_name": meta.get("model_name"),
        "wrapped_type": type(model).__name__,
        "base_estimator_type": type(inner).__name__,
        "hyperparameters": {k: str(v) for k, v in inner.get_params().items()} if hasattr(inner, "get_params") else {},
        "class_encoding": {"0": "Rejected", "1": "Approved"},
        "decision_threshold": 0.5,
        "feature_count": len(meta.get("feature_names", [])),
        "feature_names": meta.get("feature_names", []),
        "splits": {"train": m_tr, "validation": m_val, "independent_test": m_test, "synthetic_audit": m_synth},
        "multi_seed_stability": seed_results,
    }
    (RESULTS_DIR / "model_eval_details.json").write_text(json.dumps(eval_details, indent=2), encoding="utf-8")

    # Charts
    # 1. Confusion Matrix
    cm = np.array([[m_test["tn"], m_test["fp"]], [m_test["fn"], m_test["tp"]]])
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    im = ax.imshow(cm, cmap="Oranges")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Rejected (0)", "Pred Approved (1)"])
    ax.set_yticklabels(["Actual Rejected (0)", "Actual Approved (1)"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14, fontweight="bold",
                    color="white" if cm[i, j] > cm.max() * 0.5 else "black")
    fig.colorbar(im, ax=ax)
    ax.set_title(f"Confusion Matrix — Independent Test Set (n={len(y_test)})")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    # 2. ROC Curve
    fpr_c, tpr_c, _ = roc_curve(y_test, prob_test)
    fig, ax = plt.subplots(figsize=(6, 4.8))
    ax.plot(fpr_c, tpr_c, color="#D96B27", lw=2.2, label=f"v3.0.0 RF (AUC = {m_test['roc_auc']:.5f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Independent Held-Out Test Set")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "roc_curve.png", dpi=160)
    plt.close(fig)

    # 3. Precision-Recall Curve
    prec_c, rec_c, _ = precision_recall_curve(y_test, prob_test)
    fig, ax = plt.subplots(figsize=(6, 4.8))
    ax.plot(rec_c, prec_c, color="#0F766E", lw=2.2, label=f"v3.0.0 RF (PR-AUC = {m_test['pr_auc']:.5f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve — Independent Held-Out Test Set")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "precision_recall_curve.png", dpi=160)
    plt.close(fig)

    # 4. Calibration Curve
    frac_pos, mean_pred = calibration_curve(y_test, prob_test, n_bins=8, strategy="uniform")
    fig, ax = plt.subplots(figsize=(6, 4.8))
    ax.plot(mean_pred, frac_pos, "s-", color="#D96B27", lw=2, label=f"v3.0.0 RF (Brier = {m_test['brier_score']:.5f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect Calibration")
    ax.set_xlabel("Mean Predicted Approval Probability")
    ax.set_ylabel("Empirical Fraction Approved")
    ax.set_title("Probability Calibration Reliability Curve (Test Set)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "calibration_curve.png", dpi=160)
    plt.close(fig)

    # 5. Learning Curve (leakage-free fit using RandomForestClassifier clone on train split)
    train_sizes, tr_scores, cv_scores = learning_curve(
        clone(inner), X_tr_proc, y_tr, cv=5, scoring="f1",
        train_sizes=np.linspace(0.15, 1.0, 6), n_jobs=-1, random_state=42
    )
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.plot(train_sizes, tr_scores.mean(axis=1), "o-", color="#0F766E", label="Training F1")
    ax.plot(train_sizes, cv_scores.mean(axis=1), "o-", color="#D96B27", label="5-Fold CV F1")
    ax.fill_between(
        train_sizes,
        cv_scores.mean(axis=1) - cv_scores.std(axis=1),
        cv_scores.mean(axis=1) + cv_scores.std(axis=1),
        alpha=0.15, color="#D96B27"
    )
    ax.set_xlabel("Training Sample Size")
    ax.set_ylabel("F1-Score")
    ax.set_title("Learning Curve (Random Forest Base Estimator)")
    ax.set_ylim(0.95, 1.005)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "learning_curve.png", dpi=160)
    plt.close(fig)

    print("Independent ML evaluation complete -> model_metrics.csv & 5 charts saved.")


if __name__ == "__main__":
    main()

