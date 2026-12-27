"""Multi-Model Training, Cross-Validation, Ablation, Calibration & Evaluation (Phases 4-6).

Evaluates Logistic Regression, Decision Tree, Random Forest, XGBoost, CatBoost,
and LightGBM (when installed) across:
- 5-fold Stratified Cross-Validation
- Original-only baseline vs synthetic proportions (0%, 25%, 50%, 100%)
- Untouched real-world holdout test set (original_test.csv, 854 records)
- CatBoost hyperparameter tuning + early stopping + conditional probability calibration

Saves candidate Model 2.0 artifacts to models/v2_0_0/ without overwriting models/catboost.joblib.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

try:
    from lightgbm import LGBMClassifier
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

from backend.ml.calibration import CalibratedModelWrapper
from backend.ml.preprocessing import (
    RAW_FEATURE_COLUMNS,
    RAW_NUMERIC_COLUMNS,
    build_preprocessor,
    get_processed_feature_names,
    transform_to_dataframe,
)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
SPLIT_DIR = BASE_DIR / "dataset" / "splits_v2"
SYNTHETIC_PATH = BASE_DIR / "dataset" / "synthetic" / "synthetic_loan_dataset.csv"
REPORT_DIR = BASE_DIR / "reports"
CANDIDATE_MODEL_DIR = BASE_DIR / "models" / "v3_0_0"

RANDOM_SEED = 42
TARGET_MAP = {"Approved": 1, "Rejected": 0}


def compute_full_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 6),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 6),
        "specificity": round(specificity, 6),
        "false_positive_rate": round(fpr, 6),
        "false_negative_rate": round(fnr, 6),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 6),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def _tune_catboost(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> Tuple[CatBoostClassifier, Dict[str, Any]]:
    """Tune CatBoost hyperparameters on validation split with early stopping."""
    neg_count = int((y_tr == 0).sum())
    pos_count = int((y_tr == 1).sum())
    balanced_weights = [1.0, round(neg_count / max(pos_count, 1), 4)]

    search_grid = [
        {"depth": 5, "learning_rate": 0.04, "l2_leaf_reg": 5.0, "class_weights": None},
        {"depth": 6, "learning_rate": 0.04, "l2_leaf_reg": 5.0, "class_weights": None},
        {"depth": 6, "learning_rate": 0.03, "l2_leaf_reg": 8.0, "class_weights": None},
        {"depth": 7, "learning_rate": 0.03, "l2_leaf_reg": 8.0, "class_weights": None},
        {"depth": 6, "learning_rate": 0.04, "l2_leaf_reg": 6.0, "class_weights": balanced_weights},
    ]

    best_score = -1.0
    best_model = None
    best_params = None

    for params in search_grid:
        cb = CatBoostClassifier(
            iterations=1200,
            depth=params["depth"],
            learning_rate=params["learning_rate"],
            l2_leaf_reg=params["l2_leaf_reg"],
            class_weights=params["class_weights"],
            loss_function="Logloss",
            eval_metric="Logloss",
            random_seed=RANDOM_SEED,
            verbose=False,
            allow_writing_files=False,
        )
        cb.fit(
            X_tr,
            y_tr,
            eval_set=(X_val, y_val),
            early_stopping_rounds=60,
            verbose=False,
        )
        val_prob = cb.predict_proba(X_val)[:, 1]
        val_auc = roc_auc_score(y_val, val_prob)
        val_brier = brier_score_loss(y_val, val_prob)
        # Combined ranking: high ROC-AUC and low Brier score
        composite = val_auc - 0.5 * val_brier
        if composite > best_score:
            best_score = composite
            best_model = cb
            best_params = {
                **params,
                "best_iteration": int(cb.get_best_iteration() or 500),
                "val_roc_auc": round(float(val_auc), 6),
                "val_brier": round(float(val_brier), 6),
            }

    return best_model, best_params


def _build_candidate_models(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    neg_count = int((y_tr == 0).sum())
    pos_count = int((y_tr == 1).sum())
    scale_pos = float(neg_count / max(pos_count, 1))

    tuned_cb, cb_params = _tune_catboost(X_tr, y_tr, X_val, y_val)

    xgb = XGBClassifier(
        n_estimators=800,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=5.0,
        scale_pos_weight=scale_pos,
        eval_metric="logloss",
        early_stopping_rounds=50,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    xgb.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)

    models: Dict[str, Any] = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=1.0,
                        class_weight="balanced",
                        max_iter=3000,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=7,
            min_samples_split=15,
            min_samples_leaf=6,
            class_weight="balanced",
            random_state=RANDOM_SEED,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            max_depth=12,
            min_samples_split=8,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "XGBoost": xgb,
        "CatBoost": tuned_cb,
    }

    if LIGHTGBM_AVAILABLE:
        lgbm = LGBMClassifier(
            n_estimators=600,
            learning_rate=0.04,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=3.0,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            verbose=-1,
            n_jobs=-1,
        )
        models["LightGBM"] = lgbm

    return models, cb_params


def _cross_validate_model(name: str, model_obj: Any, X: pd.DataFrame, y: np.ndarray) -> Dict[str, float]:
    """Run 5-fold StratifiedKFold CV on real training data for generalization benchmarking."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    f1s, aucs, briers = [], [], []

    for tr_idx, va_idx in skf.split(X, y):
        X_f_tr, X_f_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_f_tr, y_f_va = y[tr_idx], y[va_idx]

        if name == "CatBoost":
            clone = CatBoostClassifier(
                iterations=500,
                depth=6,
                learning_rate=0.04,
                l2_leaf_reg=5.0,
                loss_function="Logloss",
                eval_metric="Logloss",
                random_seed=RANDOM_SEED,
                verbose=False,
                allow_writing_files=False,
            )
            clone.fit(X_f_tr, y_f_tr, eval_set=(X_f_va, y_f_va), early_stopping_rounds=40, verbose=False)
        elif name == "XGBoost":
            clone = XGBClassifier(
                n_estimators=400,
                max_depth=5,
                learning_rate=0.04,
                subsample=0.85,
                colsample_bytree=0.85,
                eval_metric="logloss",
                early_stopping_rounds=40,
                random_state=RANDOM_SEED,
                n_jobs=-1,
            )
            clone.fit(X_f_tr, y_f_tr, eval_set=[(X_f_va, y_f_va)], verbose=False)
        else:
            from sklearn.base import clone as sk_clone
            clone = sk_clone(model_obj)
            clone.fit(X_f_tr, y_f_tr)

        prob = clone.predict_proba(X_f_va)[:, 1]
        pred = (prob >= 0.5).astype(int)
        f1s.append(f1_score(y_f_va, pred, zero_division=0))
        aucs.append(roc_auc_score(y_f_va, prob))
        briers.append(brier_score_loss(y_f_va, prob))

    return {
        "cv_f1_mean": round(float(np.mean(f1s)), 6),
        "cv_f1_std": round(float(np.std(f1s)), 6),
        "cv_roc_auc_mean": round(float(np.mean(aucs)), 6),
        "cv_brier_mean": round(float(np.mean(briers)), 6),
    }


def _save_evaluation_plots(
    best_name: str,
    y_test: np.ndarray,
    model_probs: Dict[str, np.ndarray],
    best_prob: np.ndarray,
) -> None:
    # 1. Confusion Matrix
    cm = confusion_matrix(y_test, (best_prob >= 0.5).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, cmap="Oranges")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Rejected", "Approved"],
        yticklabels=["Rejected", "Approved"],
        xlabel="Predicted Label",
        ylabel="Actual Label",
        title=f"Confusion Matrix — {best_name}",
    )
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "#333333",
                fontsize=12,
                fontweight="bold",
            )
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 2. ROC Curve
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name, prob in model_probs.items():
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc_val = roc_auc_score(y_test, prob)
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1)
    ax.set(
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title="ROC Curves (Untouched Real Test Set)",
    )
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "roc_curve.png", dpi=150)
    plt.close(fig)

    # 3. Precision-Recall Curve
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name, prob in model_probs.items():
        prec, rec, _ = precision_recall_curve(y_test, prob)
        ap_val = average_precision_score(y_test, prob)
        ax.plot(rec, prec, linewidth=2, label=f"{name} (PR-AUC = {ap_val:.4f})")
    ax.set(
        xlabel="Recall",
        ylabel="Precision",
        title="Precision-Recall Curves (Untouched Real Test Set)",
    )
    ax.legend(loc="lower left", fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "precision_recall_curve.png", dpi=150)
    plt.close(fig)

    # 4. Calibration Curve
    fig, ax = plt.subplots(figsize=(6, 5))
    prob_true, prob_pred = calibration_curve(y_test, best_prob, n_bins=10, strategy="uniform")
    brier = brier_score_loss(y_test, best_prob)
    ax.plot(prob_pred, prob_true, marker="o", linewidth=2, color="#F4A261", label=f"{best_name} (Brier={brier:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#777777", label="Perfect Calibration")
    ax.set(
        xlabel="Mean Predicted Probability",
        ylabel="Fraction of Positives",
        title="Probability Calibration Curve",
    )
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "calibration_curve.png", dpi=150)
    plt.close(fig)


def run_training_and_evaluation() -> Dict[str, Any]:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    CANDIDATE_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    orig_train_full = pd.read_csv(SPLIT_DIR / "original_train.csv")
    orig_test = pd.read_csv(SPLIT_DIR / "original_test.csv")
    synth_full = pd.read_csv(SYNTHETIC_PATH)

    # Split original_train into inner train (80%) & validation (20%) — test remains untouched!
    orig_tr_df, orig_val_df = train_test_split(
        orig_train_full,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=orig_train_full["loan_status"],
    )
    orig_tr_df = orig_tr_df.reset_index(drop=True)
    orig_val_df = orig_val_df.reset_index(drop=True)

    y_orig_tr = orig_tr_df["loan_status"].map(TARGET_MAP).to_numpy()
    y_val = orig_val_df["loan_status"].map(TARGET_MAP).to_numpy()
    y_test = orig_test["loan_status"].map(TARGET_MAP).to_numpy()

    # Fit unified preprocessor ONLY on real training data (no leakage!)
    preprocessor = build_preprocessor()
    preprocessor.fit(orig_tr_df[RAW_FEATURE_COLUMNS])

    X_orig_tr = transform_to_dataframe(preprocessor, orig_tr_df[RAW_FEATURE_COLUMNS])
    X_val = transform_to_dataframe(preprocessor, orig_val_df[RAW_FEATURE_COLUMNS])
    X_test = transform_to_dataframe(preprocessor, orig_test[RAW_FEATURE_COLUMNS])
    feature_names = get_processed_feature_names(preprocessor)

    # Reference numeric stats from real training data for OOD detection
    reference_stats = {
        col: {
            "min": float(orig_tr_df[col].min()),
            "max": float(orig_tr_df[col].max()),
            "p05": float(orig_tr_df[col].quantile(0.05)),
            "p95": float(orig_tr_df[col].quantile(0.95)),
        }
        for col in RAW_NUMERIC_COLUMNS
    }

    # Ablation across synthetic proportions: 0% (baseline), 25%, 50%, 100%
    proportions = [0.0, 0.25, 0.50, 1.0]
    ablation_results: List[Dict[str, Any]] = []
    regime_test_probs: Dict[str, Dict[str, np.ndarray]] = {}
    best_overall = None

    for prop in proportions:
        if prop == 0.0:
            train_mix = orig_tr_df.copy()
            label = "original_only"
        else:
            n_synth = int(round(len(synth_full) * prop))
            synth_sample = synth_full.sample(n=n_synth, random_state=RANDOM_SEED)
            train_mix = pd.concat([orig_tr_df, synth_sample], ignore_index=True)
            train_mix = train_mix.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
            label = f"real_plus_{int(prop * 100)}pct_synthetic"

        X_mix = transform_to_dataframe(preprocessor, train_mix[RAW_FEATURE_COLUMNS])
        y_mix = train_mix["loan_status"].map(TARGET_MAP).to_numpy()

        models, cb_params = _build_candidate_models(X_mix, y_mix, X_val, y_val)

        for model_name, model_obj in models.items():
            if model_name not in {"CatBoost", "XGBoost"}:
                model_obj.fit(X_mix, y_mix)

            val_prob_raw = model_obj.predict_proba(X_val)[:, 1]
            val_metrics_raw = compute_full_metrics(y_val, val_prob_raw)

            # Test Platt vs Isotonic calibration on validation split? Use cross-checked calibration:
            # Evaluate sigmoid calibration on validation; keep only if Brier improves cleanly
            cal_sigmoid = CalibratedModelWrapper(model_obj, method="sigmoid").fit_calibrator(X_val, y_val)
            val_prob_cal = cal_sigmoid.predict_proba(X_val)[:, 1]
            val_brier_cal = float(brier_score_loss(y_val, val_prob_cal))

            use_calibrated = val_brier_cal + 1e-4 < val_metrics_raw["brier_score"]
            final_model = cal_sigmoid if use_calibrated else model_obj

            final_val_prob = final_model.predict_proba(X_val)[:, 1]
            final_val_metrics = compute_full_metrics(y_val, final_val_prob)

            # Record CV score on real baseline (or full mix for non-leaky reference)
            cv_scores = (
                _cross_validate_model(model_name, model_obj, X_orig_tr, y_orig_tr)
                if prop == 0.0
                else {}
            )

            test_prob = final_model.predict_proba(X_test)[:, 1]
            regime_test_probs.setdefault(label, {})[model_name] = test_prob
            test_metrics = compute_full_metrics(y_test, test_prob)

            # Domain stress & OOD sanity check: extreme low-CIBIL high-leverage profiles must not be Approved
            stress_df = pd.DataFrame(
                [
                    {
                        "no_of_dependents": 4,
                        "education": "Not Graduate",
                        "self_employed": "Yes",
                        "income_annum": 1200000,
                        "loan_amount": 18000000,
                        "loan_term": 20,
                        "cibil_score": 340,
                        "residential_assets_value": 500000,
                        "commercial_assets_value": 0,
                        "bank_asset_value": 100000,
                    },
                    {
                        "no_of_dependents": 2,
                        "education": "Not Graduate",
                        "self_employed": "Yes",
                        "income_annum": 60000,
                        "loan_amount": 5000000,
                        "loan_term": 20,
                        "cibil_score": 320,
                        "residential_assets_value": 0,
                        "commercial_assets_value": 0,
                        "bank_asset_value": 0,
                    },
                ]
            )
            X_stress = transform_to_dataframe(preprocessor, stress_df[RAW_FEATURE_COLUMNS])
            stress_probs = final_model.predict_proba(X_stress)[:, 1]
            ood_stress_passed = bool(np.all(stress_probs < 0.50))

            entry = {
                "Dataset_Regime": label,
                "Synthetic_Proportion": prop,
                "Train_Rows": int(len(train_mix)),
                "Model": model_name,
                "Calibrated": bool(use_calibrated),
                "Val_Accuracy": final_val_metrics["accuracy"],
                "Val_F1": final_val_metrics["f1_score"],
                "Val_ROC_AUC": final_val_metrics["roc_auc"],
                "Val_Brier": final_val_metrics["brier_score"],
                "Accuracy": test_metrics["accuracy"],
                "Precision": test_metrics["precision"],
                "Recall": test_metrics["recall"],
                "F1_Score": test_metrics["f1_score"],
                "ROC_AUC": test_metrics["roc_auc"],
                "PR_AUC": test_metrics["pr_auc"],
                "Specificity": test_metrics["specificity"],
                "FPR": test_metrics["false_positive_rate"],
                "FNR": test_metrics["false_negative_rate"],
                "Brier_Score": test_metrics["brier_score"],
                "CV_F1_Mean": cv_scores.get("cv_f1_mean"),
                "CV_ROC_AUC_Mean": cv_scores.get("cv_roc_auc_mean"),
                "CV_Brier_Mean": cv_scores.get("cv_brier_mean"),
                "OOD_Stress_Passed": ood_stress_passed,
            }
            ablation_results.append(entry)

            # Select best overall model strictly via validation generalization + OOD stress reliability
            val_rank_score = (
                2.0 * final_val_metrics["roc_auc"]
                + final_val_metrics["f1_score"]
                - 2.0 * final_val_metrics["brier_score"]
                + (1.0 if ood_stress_passed else -1.0)
            )
            if best_overall is None or val_rank_score > best_overall["val_rank_score"]:
                best_overall = {
                    "val_rank_score": val_rank_score,
                    "regime": label,
                    "synthetic_proportion": prop,
                    "model_name": model_name,
                    "model": final_model,
                    "calibrated": use_calibrated,
                    "val_metrics": final_val_metrics,
                    "test_metrics": test_metrics,
                    "test_prob": test_prob,
                    "catboost_params": cb_params if model_name == "CatBoost" else None,
                    "cv_scores": cv_scores,
                }

    results_df = pd.DataFrame(ablation_results)
    results_df.to_csv(REPORT_DIR / "ablation_model_comparison.csv", index=False)

    # Save primary model_comparison.csv for the winning dataset regime (and best baseline comparison)
    winning_regime = best_overall["regime"]
    winning_regime_df = (
        results_df[results_df["Dataset_Regime"] == winning_regime]
        .sort_values(by=["ROC_AUC", "F1_Score", "Accuracy"], ascending=False)
        .reset_index(drop=True)
    )
    winning_regime_df.to_csv(REPORT_DIR / "model_comparison.csv", index=False)

    model_probs_for_plots = regime_test_probs[winning_regime]

    _save_evaluation_plots(
        best_name=best_overall["model_name"],
        y_test=y_test,
        model_probs=model_probs_for_plots,
        best_prob=best_overall["test_prob"],
    )

    # Compare baseline vs synthetic best to objectively answer whether synthetic data helped
    orig_best_row = {
        k: (None if isinstance(v, float) and np.isnan(v) else v)
        for k, v in (
            results_df[results_df["Dataset_Regime"] == "original_only"]
            .sort_values(by=["ROC_AUC", "F1_Score"], ascending=False)
            .iloc[0]
            .to_dict()
            .items()
        )
    }
    synth_rows = results_df[results_df["Synthetic_Proportion"] > 0]
    synth_best_row = {
        k: (None if isinstance(v, float) and np.isnan(v) else v)
        for k, v in (
            synth_rows.sort_values(by=["ROC_AUC", "F1_Score"], ascending=False)
            .iloc[0]
            .to_dict()
            .items()
        )
    }
    synthetic_improved = bool(
        (synth_best_row["ROC_AUC"] > orig_best_row["ROC_AUC"])
        or (
            abs(synth_best_row["ROC_AUC"] - orig_best_row["ROC_AUC"]) < 1e-4
            and synth_best_row["Brier_Score"] < orig_best_row["Brier_Score"]
        )
    )

    cls_report = classification_report(
        y_test,
        (best_overall["test_prob"] >= 0.5).astype(int),
        target_names=["Rejected", "Approved"],
        output_dict=True,
        zero_division=0,
    )
    (REPORT_DIR / "classification_report.json").write_text(
        json.dumps(cls_report, indent=2),
        encoding="utf-8",
    )

    training_summary = {
        "model_version": "v3.0.0",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_version": "combined_50k_v3_no_luxury",
        "lightgbm_available": LIGHTGBM_AVAILABLE,
        "selected_model": best_overall["model_name"],
        "selected_regime": best_overall["regime"],
        "calibrated": best_overall["calibrated"],
        "catboost_tuning": best_overall["catboost_params"],
        "cv_scores": best_overall.get("cv_scores", {}),
        "validation_metrics": best_overall["val_metrics"],
        "test_metrics": best_overall["test_metrics"],
        "original_baseline_best": orig_best_row,
        "synthetic_augmented_best": synth_best_row,
        "synthetic_improved_generalization": synthetic_improved,
        "raw_feature_count": len(RAW_FEATURE_COLUMNS),
        "processed_feature_count": len(feature_names),
        "feature_names": feature_names,
    }
    (REPORT_DIR / "training_summary.json").write_text(
        json.dumps(training_summary, indent=2),
        encoding="utf-8",
    )

    # Save candidate Model 2.0 bundle (separate from deployed v1 until promoted)
    joblib.dump(best_overall["model"], CANDIDATE_MODEL_DIR / "model.joblib")
    joblib.dump(preprocessor, CANDIDATE_MODEL_DIR / "preprocessor.joblib")
    (CANDIDATE_MODEL_DIR / "feature_names.txt").write_text(
        "\n".join(feature_names),
        encoding="utf-8",
    )
    (CANDIDATE_MODEL_DIR / "reference_stats.json").write_text(
        json.dumps(reference_stats, indent=2),
        encoding="utf-8",
    )
    (CANDIDATE_MODEL_DIR / "metadata.json").write_text(
        json.dumps(training_summary, indent=2),
        encoding="utf-8",
    )

    print(
        f"Training complete. Selected {best_overall['model_name']} "
        f"({best_overall['regime']}) | Test ROC-AUC={best_overall['test_metrics']['roc_auc']:.4f} "
        f"| Brier={best_overall['test_metrics']['brier_score']:.4f}"
    )
    return training_summary


if __name__ == "__main__":
    run_training_and_evaluation()
