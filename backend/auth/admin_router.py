from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.auth.dependencies import require_admin, require_csrf
from backend.auth.schemas import (
    AdminUpdateRoleRequest,
    AdminUpdateStatusRequest,
    AdminUserItem,
)
from backend.database import PredictionOwnership, RefreshToken, User, get_db, utcnow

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
