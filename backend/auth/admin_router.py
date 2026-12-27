import json
from collections import defaultdict
from pathlib import Path
from typing import List

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.auth.dependencies import require_admin, require_csrf
from backend.auth.schemas import (
    AdminUpdateRoleRequest,
    AdminUpdateStatusRequest,
    AdminUserItem,
)
from backend.database import (
    PredictionHistory,
    PredictionOwnership,
    RefreshToken,
    User,
    get_db,
    utcnow,
)
from backend.runtime_state import get_latency_summary, get_model_bundle_state

BASE_DIR = Path(__file__).resolve().parent.parent.parent
REPORT_DIR = BASE_DIR / "reports"

router = APIRouter(prefix="/admin", tags=["Admin"])


@router.get("/users", response_model=List[AdminUserItem])
def list_users(
    _: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    counts = dict(
        db.query(
            PredictionOwnership.user_id,
            func.count(PredictionOwnership.id),
        )
        .group_by(PredictionOwnership.user_id)
        .all()
    )

    users = db.query(User).order_by(User.created_at.desc(), User.id.desc()).all()
    return [
        AdminUserItem(
            id=user.id,
            full_name=user.full_name,
            email=user.email,
            role=user.role,
            is_active=user.is_active,
            is_verified=user.is_verified,
            created_at=user.created_at,
            prediction_count=int(counts.get(user.id, 0)),
        )
        for user in users
    ]


@router.patch("/users/{user_id}/role", response_model=AdminUserItem)
def update_user_role(
    user_id: int,
    payload: AdminUpdateRoleRequest,
    _: None = Depends(require_csrf),
    admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    if user_id == admin_user.id and payload.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="You cannot remove your own administrator role.",
        )

    target = db.query(User).filter(User.id == user_id).first()
    if target is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )

    target.role = payload.role
    db.commit()
    db.refresh(target)

    pred_count = (
        db.query(PredictionOwnership)
        .filter(PredictionOwnership.user_id == target.id)
        .count()
    )

    return AdminUserItem(
        id=target.id,
        full_name=target.full_name,
        email=target.email,
        role=target.role,
        is_active=target.is_active,
        is_verified=target.is_verified,
        created_at=target.created_at,
        prediction_count=pred_count,
    )


def _read_json_safe(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


@router.get("/model-performance")
def get_admin_model_performance(
    _: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Administrator-only ML performance, live application stats, latency, curves, and fairness."""
    records = (
        db.query(PredictionHistory)
        .order_by(PredictionHistory.created_at.asc(), PredictionHistory.id.asc())
        .all()
    )

    total_apps = len(records)
    predicted_approvals = sum(1 for r in records if str(r.prediction) == "Approved")
    predicted_rejections = sum(1 for r in records if str(r.prediction) == "Rejected")
    manual_reviews = sum(
        1
        for r in records
        if (40.0 <= float(r.approval_probability or 0.0) <= 60.0)
        or (int(r.cibil_score or 300) < 500 and float(r.approval_probability or 0.0) >= 50.0)
    )

    by_date: dict[str, dict[str, int]] = defaultdict(
        lambda: {"approved": 0, "rejected": 0, "total": 0}
    )
    for r in records:
        day_key = r.created_at.date().isoformat() if r.created_at else "Unknown"
        by_date[day_key]["total"] += 1
        if str(r.prediction) == "Approved":
            by_date[day_key]["approved"] += 1
        else:
            by_date[day_key]["rejected"] += 1

    daily_trends = [
        {"date": day, **counts}
        for day, counts in list(sorted(by_date.items()))[-14:]
    ]

    training_summary = _read_json_safe(REPORT_DIR / "training_summary.json") or {}
    model_curves = _read_json_safe(REPORT_DIR / "model_curves_v3.json")
    fairness_detailed = _read_json_safe(REPORT_DIR / "fairness_detailed_report.json")

    model_comparison = []
    comp_path = REPORT_DIR / "model_comparison.csv"
    if comp_path.exists():
        try:
            comp_df = pd.read_csv(comp_path)
            model_comparison = comp_df.to_dict(orient="records")
        except Exception:
            model_comparison = []

    global_shap = []
    shap_path = REPORT_DIR / "shap_feature_importance.csv"
    if shap_path.exists():
        try:
            shap_df = pd.read_csv(shap_path).head(12)
            global_shap = [
                {
                    "feature": str(row["Feature"]),
                    "mean_abs_shap": round(float(row["Mean_SHAP_Importance"]), 6),
                }
                for _, row in shap_df.iterrows()
            ]
        except Exception:
            global_shap = []

    bundle = get_model_bundle_state()
    model_meta = bundle.get("model_meta") or {}

    return {
        "live_application_stats": {
            "total_applications": total_apps,
            "predicted_approvals": predicted_approvals,
            "predicted_rejections": predicted_rejections,
            "manual_review_recommendations": manual_reviews,
            "approval_rate": round((predicted_approvals / total_apps) * 100, 2) if total_apps else 0.0,
            "daily_trends": daily_trends,
            "note": "Computed directly from persisted live database applications; never simulated.",
        },
        "latency_stats": get_latency_summary(),
        "offline_evaluation": {
            "active_model": {
                "name": bundle.get("model_name"),
                "version": bundle.get("model_version"),
                "trained_at": training_summary.get("trained_at") or model_meta.get("created_at"),
                "dataset_version": training_summary.get("dataset_version") or model_meta.get("dataset_version"),
                "selected_regime": training_summary.get("selected_regime"),
                "calibrated": training_summary.get("calibrated"),
                "feature_count": len(bundle.get("feature_names") or []),
                "feature_names": bundle.get("feature_names") or [],
            },
            "training_summary": {
                "cv_scores": training_summary.get("cv_scores"),
                "validation_metrics": training_summary.get("validation_metrics"),
                "test_metrics": training_summary.get("test_metrics"),
                "lightgbm_available": training_summary.get("lightgbm_available", False),
            },
            "model_comparison": model_comparison,
            "curves": model_curves,
            "global_shap_importance": global_shap,
            "fairness_detailed": fairness_detailed,
            "note": "Offline evaluation metrics measured on held-out original test split (separate from live traffic).",
        },
    }


@router.patch("/users/{user_id}/status", response_model=AdminUserItem)
def update_user_status(
    user_id: int,
    payload: AdminUpdateStatusRequest,
    _: None = Depends(require_csrf),
    admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    if user_id == admin_user.id and not payload.is_active:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="You cannot deactivate your own administrator account.",
        )

    target = db.query(User).filter(User.id == user_id).first()
    if target is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )

    target.is_active = payload.is_active
    if not payload.is_active:
        now = utcnow()
        (
            db.query(RefreshToken)
            .filter(
                RefreshToken.user_id == target.id,
                RefreshToken.revoked_at.is_(None),
            )
            .update({"revoked_at": now}, synchronize_session=False)
        )

    db.commit()
    db.refresh(target)

    pred_count = (
        db.query(PredictionOwnership)
        .filter(PredictionOwnership.user_id == target.id)
        .count()
    )

    return AdminUserItem(
        id=target.id,
        full_name=target.full_name,
        email=target.email,
        role=target.role,
        is_active=target.is_active,
        is_verified=target.is_verified,
        created_at=target.created_at,
        prediction_count=pred_count,
    )


def _read_json_safe(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


@router.get("/model-performance")
def get_admin_model_performance(
    _: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Administrator-only ML performance, live application stats, latency, curves, and fairness."""
    records = (
        db.query(PredictionHistory)
        .order_by(PredictionHistory.created_at.asc(), PredictionHistory.id.asc())
        .all()
    )

    total_apps = len(records)
    predicted_approvals = sum(1 for r in records if str(r.prediction) == "Approved")
    predicted_rejections = sum(1 for r in records if str(r.prediction) == "Rejected")
    manual_reviews = sum(
        1
        for r in records
        if (40.0 <= float(r.approval_probability or 0.0) <= 60.0)
        or (int(r.cibil_score or 300) < 500 and float(r.approval_probability or 0.0) >= 50.0)
    )

    by_date: dict[str, dict[str, int]] = defaultdict(
        lambda: {"approved": 0, "rejected": 0, "total": 0}
    )
    for r in records:
        day_key = r.created_at.date().isoformat() if r.created_at else "Unknown"
        by_date[day_key]["total"] += 1
        if str(r.prediction) == "Approved":
            by_date[day_key]["approved"] += 1
        else:
            by_date[day_key]["rejected"] += 1

    daily_trends = [
        {"date": day, **counts}
        for day, counts in list(sorted(by_date.items()))[-14:]
    ]

    training_summary = _read_json_safe(REPORT_DIR / "training_summary.json") or {}
    model_curves = _read_json_safe(REPORT_DIR / "model_curves_v3.json")
    fairness_detailed = _read_json_safe(REPORT_DIR / "fairness_detailed_report.json")

    model_comparison = []
    comp_path = REPORT_DIR / "model_comparison.csv"
    if comp_path.exists():
        try:
            comp_df = pd.read_csv(comp_path)
            model_comparison = comp_df.to_dict(orient="records")
        except Exception:
            model_comparison = []

    global_shap = []
    shap_path = REPORT_DIR / "shap_feature_importance.csv"
    if shap_path.exists():
        try:
            shap_df = pd.read_csv(shap_path).head(12)
            global_shap = [
                {
                    "feature": str(row["Feature"]),
                    "mean_abs_shap": round(float(row["Mean_SHAP_Importance"]), 6),
                }
                for _, row in shap_df.iterrows()
            ]
        except Exception:
            global_shap = []

    bundle = get_model_bundle_state()
    model_meta = bundle.get("model_meta") or {}

    return {
        "live_application_stats": {
            "total_applications": total_apps,
            "predicted_approvals": predicted_approvals,
            "predicted_rejections": predicted_rejections,
            "manual_review_recommendations": manual_reviews,
            "approval_rate": round((predicted_approvals / total_apps) * 100, 2) if total_apps else 0.0,
            "daily_trends": daily_trends,
            "note": "Computed directly from persisted live database applications; never simulated.",
        },
        "latency_stats": get_latency_summary(),
        "offline_evaluation": {
            "active_model": {
                "name": bundle.get("model_name"),
                "version": bundle.get("model_version"),
                "trained_at": training_summary.get("trained_at") or model_meta.get("created_at"),
                "dataset_version": training_summary.get("dataset_version") or model_meta.get("dataset_version"),
                "selected_regime": training_summary.get("selected_regime"),
                "calibrated": training_summary.get("calibrated"),
                "feature_count": len(bundle.get("feature_names") or []),
                "feature_names": bundle.get("feature_names") or [],
            },
            "training_summary": {
                "cv_scores": training_summary.get("cv_scores"),
                "validation_metrics": training_summary.get("validation_metrics"),
                "test_metrics": training_summary.get("test_metrics"),
                "lightgbm_available": training_summary.get("lightgbm_available", False),
            },
            "model_comparison": model_comparison,
            "curves": model_curves,
            "global_shap_importance": global_shap,
            "fairness_detailed": fairness_detailed,
            "note": "Offline evaluation metrics measured on held-out original test split (separate from live traffic).",
        },
    }
