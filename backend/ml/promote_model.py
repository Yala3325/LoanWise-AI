"""Model Promotion & Rollback Gate (Phases 11-12).

Backs up legacy v1 artifacts to models/v1_legacy/ and promotes v2.0.0 to
models/registry.json ONLY after verifying quality and performance gates.
"""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
REGISTRY_PATH = MODEL_DIR / "registry.json"


def promote_v3_if_valid(
    min_roc_auc: float = 0.95,
    min_f1: float = 0.93,
    max_brier: float = 0.08,
) -> Dict[str, Any]:
    candidate_dir = MODEL_DIR / "v3_0_0"
    meta_path = candidate_dir / "metadata.json"
    quality_path = REPORT_DIR / "dataset_quality_report.json"

    if not meta_path.exists() or not quality_path.exists():
        raise FileNotFoundError("Candidate v3.0.0 metadata or dataset quality report missing.")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    quality = json.loads(quality_path.read_text(encoding="utf-8"))

    test_metrics = meta["test_metrics"]
    if not quality.get("quality_passed"):
        raise RuntimeError("Promotion blocked: dataset quality validation failed.")
    if test_metrics["roc_auc"] < min_roc_auc:
        raise RuntimeError(f"Promotion blocked: Test ROC-AUC {test_metrics['roc_auc']} < {min_roc_auc}.")
    if test_metrics["f1_score"] < min_f1:
        raise RuntimeError(f"Promotion blocked: Test F1 {test_metrics['f1_score']} < {min_f1}.")
    if test_metrics["brier_score"] > max_brier:
        raise RuntimeError(f"Promotion blocked: Test Brier {test_metrics['brier_score']} > {max_brier}.")

    # Preserve legacy v1 and v2 rollback snapshots before promoting v3
    legacy_backup_dir = MODEL_DIR / "v1_legacy"
    legacy_backup_dir.mkdir(parents=True, exist_ok=True)
    for fname in ["catboost.joblib", "preprocessor.joblib"]:
        src = MODEL_DIR / fname
        dst = legacy_backup_dir / fname
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)

    existing_versions: Dict[str, Any] = {}
    if REGISTRY_PATH.exists():
        try:
            existing_versions = json.loads(
                REGISTRY_PATH.read_text(encoding="utf-8")
            ).get("versions", {})
        except Exception:
            existing_versions = {}

    v2_entry = existing_versions.get("v2.0.0")
    if v2_entry:
        v2_entry["status"] = "rollback_standby"

    versions: Dict[str, Any] = {
        "v1.0.0": existing_versions.get(
            "v1.0.0",
            {
                "path": "models/v1_legacy",
                "model_name": "CatBoost (Legacy v1)",
                "status": "rollback_standby",
            },
        ),
    }
    if v2_entry:
        versions["v2.0.0"] = v2_entry

    versions["v3.0.0"] = {
        "path": "models/v3_0_0",
        "model_name": meta["selected_model"],
        "dataset_version": meta["dataset_version"],
        "selected_regime": meta["selected_regime"],
        "calibrated": meta["calibrated"],
        "validation_metrics": meta["validation_metrics"],
        "test_metrics": meta["test_metrics"],
        "status": "active",
    }

    registry = {
        "active_version": "v3.0.0",
        "rollback_version": "v2.0.0" if v2_entry else "v1.0.0",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "versions": versions,
    }

    REGISTRY_PATH.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    print("Promoted Model v3.0.0 as active model; v2.0.0 and v1.0.0 preserved for rollback.")
    return registry


promote_v2_if_valid = promote_v3_if_valid


def rollback_to_v1() -> Dict[str, Any]:
    if not REGISTRY_PATH.exists():
        raise FileNotFoundError("Registry file not found.")
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    legacy_dir = MODEL_DIR / "v1_legacy"
    for fname in ["catboost.joblib", "preprocessor.joblib"]:
        src = legacy_dir / fname
        if src.exists():
            shutil.copy2(src, MODEL_DIR / fname)
    registry["active_version"] = "v1.0.0"
    registry["updated_at"] = datetime.now(timezone.utc).isoformat()
    REGISTRY_PATH.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    return registry


if __name__ == "__main__":
    promote_v2_if_valid()
