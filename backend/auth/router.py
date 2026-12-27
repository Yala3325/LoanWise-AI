from datetime import timedelta
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy.orm import Session

from backend.auth.dependencies import (
    get_client_ip,
    get_current_user,
    get_optional_user,
    require_csrf,
)
from backend.auth.email_service import (
    EmailDeliveryError,
    EmailServiceNotConfiguredError,
    is_email_configured,
    send_password_reset_email,
)
from backend.auth.schemas import (
    AuthResponse,
    ForgotPasswordRequest,
    LoginRequest,
    MessageResponse,
    RegisterRequest,
    ResetPasswordRequest,
    SessionStatusResponse,
    UserResponse,
)
from backend.auth.security import (
    auth_rate_limiter,
    create_access_token,
    ensure_utc,
    generate_csrf_token,
    generate_opaque_token,
    hash_password,
    hash_token,
    password_needs_rehash,
    validate_password_strength,
    verify_password,
)
from backend.config import settings
from backend.database import (
    PasswordResetToken,
    RefreshToken,
    User,
    get_db,
    utcnow,
)

router = APIRouter(prefix="/auth", tags=["Authentication"])


def _cookie_common_kwargs() -> dict:
    kwargs = {
        "secure": settings.COOKIE_SECURE,
        "samesite": settings.COOKIE_SAMESITE,
    }
    if settings.COOKIE_DOMAIN:
        kwargs["domain"] = settings.COOKIE_DOMAIN
    return kwargs


def _set_csrf_cookie(response: Response, csrf_token: str, remember_me: bool = False) -> None:
    kwargs = _cookie_common_kwargs()
    if remember_me:
        kwargs["max_age"] = settings.REMEMBER_ME_EXPIRE_DAYS * 86400
    response.set_cookie(
        key=settings.CSRF_COOKIE_NAME,
        value=csrf_token,
        httponly=False,
        path="/",
        **kwargs,
    )


def _set_auth_cookies(
    response: Response,
    access_token: str,
    refresh_token: str,
    csrf_token: str,
    remember_me: bool,
) -> None:
    common = _cookie_common_kwargs()

    response.set_cookie(
        key=settings.ACCESS_COOKIE_NAME,
        value=access_token,
        httponly=True,
        path="/",
        max_age=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        **common,
    )

    refresh_kwargs = dict(common)
    if remember_me:
        refresh_kwargs["max_age"] = settings.REMEMBER_ME_EXPIRE_DAYS * 86400

    response.set_cookie(
        key=settings.REFRESH_COOKIE_NAME,
        value=refresh_token,
        httponly=True,
        path="/",
        **refresh_kwargs,
    )

    _set_csrf_cookie(response, csrf_token, remember_me=remember_me)


def _clear_auth_cookies(response: Response) -> None:
    common = _cookie_common_kwargs()
    response.delete_cookie(key=settings.ACCESS_COOKIE_NAME, path="/", **common)
    response.delete_cookie(key=settings.REFRESH_COOKIE_NAME, path="/", **common)
    response.delete_cookie(key=settings.REFRESH_COOKIE_NAME, path="/auth", **common)
    response.delete_cookie(key=settings.CSRF_COOKIE_NAME, path="/", **common)


def _issue_session(
    db: Session,
    request: Request,
    response: Response,
    user: User,
    remember_me: bool,
    family_id: str | None = None,
) -> tuple[str, RefreshToken]:
    now = utcnow()
    ttl_days = (
        settings.REMEMBER_ME_EXPIRE_DAYS
        if remember_me
        else settings.REFRESH_TOKEN_EXPIRE_DAYS
    )
    raw_refresh = generate_opaque_token(48)
    refresh_record = RefreshToken(
        user_id=user.id,
        token_hash=hash_token(raw_refresh),
        family_id=family_id or generate_opaque_token(24),
        remember_me=remember_me,
        expires_at=now + timedelta(days=ttl_days),
        ip_address=get_client_ip(request)[:64],
        user_agent=(request.headers.get("user-agent") or "")[:255],
    )
    db.add(refresh_record)
    db.flush()

    access_token = create_access_token(
        user_id=user.id,
        email=user.email,
        role=user.role,
    )
    csrf_token = generate_csrf_token()
    _set_auth_cookies(
        response=response,
        access_token=access_token,
        refresh_token=raw_refresh,
        csrf_token=csrf_token,
        remember_me=remember_me,
    )
    return csrf_token, refresh_record


@router.get("/csrf")
def get_csrf_token(request: Request, response: Response):
    """Issue or return CSRF double-submit token for safe session bootstrap."""
    existing = request.cookies.get(settings.CSRF_COOKIE_NAME)
    csrf_token = existing or generate_csrf_token()
    if not existing:
        _set_csrf_cookie(response, csrf_token, remember_me=False)
    return {"csrf_token": csrf_token}


@router.post(
    "/register",
    response_model=AuthResponse,
    status_code=status.HTTP_201_CREATED,
)
def register(
    payload: RegisterRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
):
    client_ip = get_client_ip(request)
    allowed, retry_after = auth_rate_limiter.check_and_consume(
        key=f"register:{client_ip}",
        limit=15,
        window_seconds=900,
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many registration attempts. Please try again later.",
            headers={"Retry-After": str(retry_after)},
        )

    if payload.password != payload.confirm_password:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Passwords do not match.",
        )

    try:
        validate_password_strength(payload.password)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    existing_user = db.query(User).filter(User.email == payload.email).first()
    if existing_user is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email address already exists.",
        )

    # Public registration always enforces normal user role
    user = User(
        full_name=payload.full_name,
        email=payload.email,
        password_hash=hash_password(payload.password),
        role="user",
        is_active=True,
        is_verified=False,
    )
    db.add(user)
    db.flush()

    csrf_token, _ = _issue_session(
        db=db,
        request=request,
        response=response,
        user=user,
        remember_me=False,
    )
    db.commit()
    db.refresh(user)

    return AuthResponse(
        message="Account created successfully.",
        user=UserResponse.model_validate(user),
        csrf_token=csrf_token,
    )


@router.post("/login", response_model=AuthResponse)
def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
):
    client_ip = get_client_ip(request)
    rate_key = f"login:{client_ip}:{payload.email}"
    allowed, retry_after = auth_rate_limiter.check_and_consume(
        key=rate_key,
        limit=settings.LOGIN_RATE_LIMIT_MAX,
        window_seconds=settings.LOGIN_RATE_LIMIT_WINDOW_SECONDS,
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many sign-in attempts. Please wait a few minutes and try again.",
            headers={"Retry-After": str(retry_after)},
        )

    user = db.query(User).filter(User.email == payload.email).first()
    if user is None or not verify_password(user.password_hash, payload.password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email address or password.",
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Your account is currently deactivated. Please contact support.",
        )

    if password_needs_rehash(user.password_hash):
        user.password_hash = hash_password(payload.password)

    csrf_token, _ = _issue_session(
        db=db,
        request=request,
        response=response,
        user=user,
        remember_me=payload.remember_me,
    )
    db.commit()
    db.refresh(user)

    auth_rate_limiter.reset(rate_key)

    return AuthResponse(
        message="Signed in successfully.",
        user=UserResponse.model_validate(user),
        csrf_token=csrf_token,
    )


@router.post("/refresh", response_model=AuthResponse)
def refresh_session(
    request: Request,
    response: Response,
    _: None = Depends(require_csrf),
    db: Session = Depends(get_db),
):
    raw_refresh = request.cookies.get(settings.REFRESH_COOKIE_NAME)
    if not raw_refresh:
        _clear_auth_cookies(response)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token missing. Please sign in again.",
        )

    token_hash = hash_token(raw_refresh)
    stored_token = (
        db.query(RefreshToken)
        .filter(RefreshToken.token_hash == token_hash)
        .first()
    )

    if stored_token is None:
        _clear_auth_cookies(response)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid refresh token. Please sign in again.",
        )

    now = utcnow()

    # Reuse detection: if a rotated/revoked token is replayed, revoke its entire family
    if stored_token.revoked_at is not None:
        (
            db.query(RefreshToken)
            .filter(
                RefreshToken.family_id == stored_token.family_id,
                RefreshToken.revoked_at.is_(None),
            )
            .update({"revoked_at": now}, synchronize_session=False)
        )
        db.commit()
        _clear_auth_cookies(response)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session invalidated for security. Please sign in again.",
        )

    expires_at = ensure_utc(stored_token.expires_at)
    if expires_at is None or expires_at <= now:
        stored_token.revoked_at = now
        db.commit()
        _clear_auth_cookies(response)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session expired. Please sign in again.",
        )

    user = db.query(User).filter(User.id == stored_token.user_id).first()
    if user is None or not user.is_active:
        stored_token.revoked_at = now
        db.commit()
        _clear_auth_cookies(response)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Account is inactive or unavailable.",
        )

    # Rotate refresh token
    csrf_token, new_token = _issue_session(
        db=db,
        request=request,
        response=response,
        user=user,
        remember_me=stored_token.remember_me,
        family_id=stored_token.family_id,
    )
    stored_token.revoked_at = now
    stored_token.replaced_by_id = new_token.id
    db.commit()
    db.refresh(user)

    return AuthResponse(
        message="Session refreshed.",
        user=UserResponse.model_validate(user),
        csrf_token=csrf_token,
    )


@router.post("/logout", response_model=MessageResponse)
def logout(
    request: Request,
    response: Response,
    _: None = Depends(require_csrf),
    db: Session = Depends(get_db),
):
    raw_refresh = request.cookies.get(settings.REFRESH_COOKIE_NAME)
    if raw_refresh:
        token_hash = hash_token(raw_refresh)
        stored_token = (
            db.query(RefreshToken)
            .filter(RefreshToken.token_hash == token_hash)
            .first()
        )
        if stored_token is not None and stored_token.revoked_at is None:
            now = utcnow()
            (
                db.query(RefreshToken)
                .filter(
                    RefreshToken.family_id == stored_token.family_id,
                    RefreshToken.revoked_at.is_(None),
                )
                .update({"revoked_at": now}, synchronize_session=False)
            )
            db.commit()

    _clear_auth_cookies(response)
    return MessageResponse(message="Signed out successfully.")


@router.get("/session", response_model=SessionStatusResponse)
def get_session_status(
    request: Request,
    response: Response,
    current_user: User | None = Depends(get_optional_user),
):
    """Non-throwing session probe used on public/guest routes to avoid console 401 noise."""
    if current_user is None:
        return SessionStatusResponse(
            authenticated=False,
            user=None,
            csrf_token=None,
        )

    existing_csrf = request.cookies.get(settings.CSRF_COOKIE_NAME)
    csrf_token = existing_csrf or generate_csrf_token()
    if not existing_csrf:
        _set_csrf_cookie(response, csrf_token, remember_me=False)

    return SessionStatusResponse(
        authenticated=True,
        user=UserResponse.model_validate(current_user),
        csrf_token=csrf_token,
    )


@router.get("/me", response_model=AuthResponse)
def get_me(
    request: Request,
    response: Response,
    current_user: User = Depends(get_current_user),
):
    existing_csrf = request.cookies.get(settings.CSRF_COOKIE_NAME)
    csrf_token = existing_csrf or generate_csrf_token()
    if not existing_csrf:
        _set_csrf_cookie(response, csrf_token, remember_me=False)

    return AuthResponse(
        message="Authenticated",
        user=UserResponse.model_validate(current_user),
        csrf_token=csrf_token,
    )


@router.post("/forgot-password", response_model=MessageResponse)
def forgot_password(
    payload: ForgotPasswordRequest,
    request: Request,
    db: Session = Depends(get_db),
):
    if not is_email_configured():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Password reset email service is not configured. "
                "Please configure SMTP or Resend environment variables."
            ),
        )

    client_ip = get_client_ip(request)
    allowed, retry_after = auth_rate_limiter.check_and_consume(
        key=f"forgot:{client_ip}:{payload.email}",
        limit=5,
        window_seconds=900,
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many password reset requests. Please try again later.",
            headers={"Retry-After": str(retry_after)},
        )

    user = db.query(User).filter(User.email == payload.email).first()
    if user is not None and user.is_active:
        now = utcnow()
        # Invalidate previous unused reset tokens for this user
        (
            db.query(PasswordResetToken)
            .filter(
                PasswordResetToken.user_id == user.id,
                PasswordResetToken.used_at.is_(None),
            )
            .update({"used_at": now}, synchronize_session=False)
        )

        raw_reset_token = generate_opaque_token(32)
        reset_record = PasswordResetToken(
            user_id=user.id,
            token_hash=hash_token(raw_reset_token),
            expires_at=now + timedelta(minutes=settings.RESET_TOKEN_EXPIRE_MINUTES),
        )
        db.add(reset_record)
        db.flush()

        reset_url = (
            f"{settings.FRONTEND_URL}/reset-password?token={quote(raw_reset_token)}"
        )

        try:
            send_password_reset_email(
                recipient_email=user.email,
                recipient_name=user.full_name,
                reset_url=reset_url,
            )
        except EmailServiceNotConfiguredError as exc:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except EmailDeliveryError as exc:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Unable to send password reset email at this moment. Please try again later.",
            ) from exc

        db.commit()

    return MessageResponse(
        message="If an account with that email exists, a password reset link has been sent."
    )


@router.post("/reset-password", response_model=MessageResponse)
def reset_password(
    payload: ResetPasswordRequest,
    response: Response,
    db: Session = Depends(get_db),
):
    if payload.password != payload.confirm_password:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Passwords do not match.",
        )

    try:
        validate_password_strength(payload.password)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    token_hash = hash_token(payload.token.strip())
    reset_record = (
        db.query(PasswordResetToken)
        .filter(PasswordResetToken.token_hash == token_hash)
        .first()
    )

    now = utcnow()
    expires_at = ensure_utc(reset_record.expires_at) if reset_record else None
    if (
        reset_record is None
        or reset_record.used_at is not None
        or expires_at is None
        or expires_at <= now
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This password reset link is invalid or has expired.",
        )

    user = db.query(User).filter(User.id == reset_record.user_id).first()
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Account is unavailable.",
        )

    user.password_hash = hash_password(payload.password)
    reset_record.used_at = now

    # Revoke all active refresh tokens for this user upon password reset
    (
        db.query(RefreshToken)
        .filter(
            RefreshToken.user_id == user.id,
            RefreshToken.revoked_at.is_(None),
        )
        .update({"revoked_at": now}, synchronize_session=False)
    )
    db.commit()

    _clear_auth_cookies(response)
    return MessageResponse(
        message="Your password has been reset successfully. Please sign in with your new password."
    )
