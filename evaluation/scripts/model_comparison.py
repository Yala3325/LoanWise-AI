"""Phase 4: Multi-Model Comparison with Leakage-Free Inside-Fold 5-Fold Stratified CV & Benchmarks."""

import json
import pickle
import sys
import time
import tracemalloc
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

try:
    from lightgbm import LGBMClassifier
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_DIR))

from backend.ml.preprocessing import RAW_FEATURE_COLUMNS, build_preprocessor, transform_to_dataframe

RESULTS_DIR = BASE_DIR / "evaluation" / "results"
CHARTS_DIR = BASE_DIR / "evaluation" / "charts"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_MAP = {"Approved": 1, "Rejected": 0}


def build_candidate_models():
    models = {
        "Majority-Class Baseline": lambda: DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": lambda: Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, random_state=42))]
        ),
        "Decision Tree": lambda: DecisionTreeClassifier(max_depth=10, random_state=42),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=250, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "XGBoost": lambda: XGBClassifier(
            n_estimators=250, max_depth=5, learning_rate=0.06, subsample=0.9,
            colsample_bytree=0.9, eval_metric="logloss", random_state=42, n_jobs=-1
        ),
        "CatBoost": lambda: CatBoostClassifier(
            iterations=400, depth=6, learning_rate=0.06, random_seed=42, verbose=0
        ),
    }
    if LIGHTGBM_AVAILABLE:
        models["LightGBM"] = lambda: LGBMClassifier(n_estimators=250, random_state=42, verbose=-1)
    return models


def main():
    orig_train = pd.read_csv(BASE_DIR / "dataset" / "splits_v2" / "original_train.csv")
    orig_test = pd.read_csv(BASE_DIR / "dataset" / "splits_v2" / "original_test.csv")

    X_train_raw = orig_train[RAW_FEATURE_COLUMNS].reset_index(drop=True)
    y_train = orig_train["loan_status"].map(TARGET_MAP).to_numpy()
    X_test_raw = orig_test[RAW_FEATURE_COLUMNS].reset_index(drop=True)
    y_test = orig_test["loan_status"].map(TARGET_MAP).to_numpy()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = build_candidate_models()

    rows = []
    # Pre-fit full train preprocessor for final held-out test timing & evaluation
    prep_full = build_preprocessor().fit(X_train_raw)
    X_train_proc_full = transform_to_dataframe(prep_full, X_train_raw)
    X_test_proc_full = transform_to_dataframe(prep_full, X_test_raw)
    single_sample = X_test_proc_full.iloc[[0]]

    for name, factory in candidates.items():
        # Leakage-free 5-fold CV (preprocessor fitted cleanly per training fold)
        fold_f1s = []
        fold_aucs = []
        for tr_idx, va_idx in skf.split(X_train_raw, y_train):
            prep_f = build_preprocessor().fit(X_train_raw.iloc[tr_idx])
            X_f_tr = transform_to_dataframe(prep_f, X_train_raw.iloc[tr_idx])
            X_f_va = transform_to_dataframe(prep_f, X_train_raw.iloc[va_idx])
            clf_f = factory()
            clf_f.fit(X_f_tr, y_train[tr_idx])
            p_va = clf_f.predict_proba(X_f_va)[:, 1]
            fold_f1s.append(f1_score(y_train[va_idx], (p_va >= 0.5).astype(int), zero_division=0))
            if len(np.unique(y_train[va_idx])) > 1:
                fold_aucs.append(roc_auc_score(y_train[va_idx], p_va))

        # Fit on full original_train & measure train time, memory, serialized size & latency
        clf = factory()
        tracemalloc.start()
        t0 = time.perf_counter()
        clf.fit(X_train_proc_full, y_train)
        train_s = time.perf_counter() - t0
        _, peak_mem_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        probs = clf.predict_proba(X_test_proc_full)[:, 1]
        preds = (probs >= 0.5).astype(int)

        # Warm single-row prediction latency (avg of 50 calls)
        latencies = []
        for _ in range(50):
            ts = time.perf_counter()
            clf.predict_proba(single_sample)
            latencies.append((time.perf_counter() - ts) * 1000.0)

        size_kb = len(pickle.dumps(clf)) / 1024.0
        rows.append(
            {
                "model": name,
                "status": "Evaluated",
                "accuracy": round(float(accuracy_score(y_test, preds)), 6),
                "precision": round(float(precision_score(y_test, preds, zero_division=0)), 6),
                "recall": round(float(recall_score(y_test, preds, zero_division=0)), 6),
                "f1_score": round(float(f1_score(y_test, preds, zero_division=0)), 6),
                "roc_auc": round(float(roc_auc_score(y_test, probs)), 6),
                "brier_score": round(float(brier_score_loss(y_test, probs)), 6),
                "cv_f1_mean": round(float(np.mean(fold_f1s)), 6),
                "cv_f1_std": round(float(np.std(fold_f1s)), 6),
                "cv_auc_mean": round(float(np.mean(fold_aucs)), 6),
                "train_time_s": round(float(train_s), 4),
                "latency_mean_ms": round(float(np.mean(latencies)), 3),
                "model_size_kb": round(float(size_kb), 2),
                "train_peak_mem_kb": round(float(peak_mem_bytes / 1024.0), 2),
            }
        )

    if not LIGHTGBM_AVAILABLE:
        rows.append(
            {
                "model": "LightGBM",
                "status": "BLOCKED (lightgbm package not installed in venv)",
                "accuracy": None, "precision": None, "recall": None, "f1_score": None,
                "roc_auc": None, "brier_score": None, "cv_f1_mean": None, "cv_f1_std": None,
                "cv_auc_mean": None, "train_time_s": None, "latency_mean_ms": None,
                "model_size_kb": None, "train_peak_mem_kb": None,
            }
        )

    df_comp = pd.DataFrame(rows)
    df_comp.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    (RESULTS_DIR / "model_comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    # Plot Model Comparison Chart (evaluated models only)
    eval_df = df_comp[df_comp["status"] == "Evaluated"].copy()
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(eval_df))
    w = 0.25
    ax.bar(x - w, eval_df["accuracy"], w, label="Test Accuracy", color="#D96B27")
    ax.bar(x, eval_df["f1_score"], w, label="Test F1", color="#0F766E")
    ax.bar(x + w, eval_df["roc_auc"], w, label="ROC-AUC", color="#1E4E8C")
    ax.set_xticks(x)
    ax.set_xticklabels(eval_df["model"], rotation=18, ha="right", fontsize=9)
    ax.set_ylim(0.5, 1.03)
    ax.set_ylabel("Score")
    ax.set_title("Model Benchmark Comparison (Untouched Test Set, 5-Fold Leakage-Free CV)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "model_comparison.png", dpi=160)
    plt.close(fig)

    print("Model comparison complete -> model_comparison.csv & chart saved.")


if __name__ == "__main__":
    main()
