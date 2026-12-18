"""Versioned Model Registry & Safe Loader with Rollback Support (Phase 11)."""

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_DIR = BASE_DIR / "models"
REGISTRY_PATH = MODEL_DIR / "registry.json"


def load_active_model_bundle() -> Tuple[Any, Any, Dict[str, Any], Dict[str, Any] | None]:
    """Load the active promoted model bundle from registry.json, or safely fall back to v1."""
    if REGISTRY_PATH.exists():
        try:
            registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
            active_ver = registry.get("active_version")
            ver_info = registry.get("versions", {}).get(active_ver)
            if ver_info:
                ver_dir = BASE_DIR / ver_info["path"]
                model_file = ver_dir / "model.joblib"
                prep_file = ver_dir / "preprocessor.joblib"
                if model_file.exists() and prep_file.exists():
                    model = joblib.load(model_file)
                    preprocessor = joblib.load(prep_file)
                    ref_path = ver_dir / "reference_stats.json"
                    ref_stats = (
                        json.loads(ref_path.read_text(encoding="utf-8"))
                        if ref_path.exists()
                        else None
                    )
                    meta = {
                        "version": active_ver,
                        "model_name": ver_info.get("model_name", "CatBoost"),
                        "is_v2_pipeline": True,
                        "feature_names": (ver_dir / "feature_names.txt")
                        .read_text(encoding="utf-8")
                        .splitlines()
                        if (ver_dir / "feature_names.txt").exists()
                        else [],
                    }
                    return model, preprocessor, meta, ref_stats
        except Exception:
            # Fall back safely to legacy v1 artifacts if registry bundle fails
            pass

    legacy_model = MODEL_DIR / "catboost.joblib"
    legacy_prep = MODEL_DIR / "preprocessor.joblib"
    if not legacy_model.exists() or not legacy_prep.exists():
        raise FileNotFoundError(
            "Neither a promoted registry model nor legacy catboost.joblib/preprocessor.joblib was found."
        )

    model = joblib.load(legacy_model)
    preprocessor = joblib.load(legacy_prep)
    feature_names = [str(f) for f in preprocessor.get_feature_names_out()]
    meta = {
        "version": "v1.0.0",
        "model_name": "CatBoost",
        "is_v2_pipeline": False,
        "feature_names": feature_names,
    }
    return model, preprocessor, meta, None


def load_training_background_for_lime() -> Tuple[pd.DataFrame, list]:
    """Load background matrix matching the active model's feature schema for LIME."""
    _, preprocessor, meta, _ = load_active_model_bundle()
    if meta["is_v2_pipeline"]:
        split_train = BASE_DIR / "dataset" / "splits_v2" / "original_train.csv"
        if split_train.exists():
            from backend.ml.preprocessing import RAW_FEATURE_COLUMNS, transform_to_dataframe

            raw_df = pd.read_csv(split_train)
            proc_df = transform_to_dataframe(preprocessor, raw_df[RAW_FEATURE_COLUMNS])
            return proc_df, list(proc_df.columns)

    legacy_x_train = pd.read_csv(BASE_DIR / "dataset" / "processed" / "X_train.csv")
    return legacy_x_train, legacy_x_train.columns.tolist()
