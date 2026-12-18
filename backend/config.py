import os
import secrets
import warnings
from pathlib import Path
from typing import List

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

# Load root .env if present (never override explicit environment variables)
load_dotenv(BASE_DIR / ".env", override=False)


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_csv(value: str | None, default: List[str]) -> List[str]:
    if not value:
        return default
    items = [item.strip().rstrip("/") for item in value.split(",") if item.strip()]
    return items or default


class Settings:
    """Centralized application configuration loaded from environment variables."""

    def __init__(self) -> None:
        self.ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development").strip().lower()
        self.IS_PRODUCTION: bool = (
            self.ENVIRONMENT == "production"
            or _parse_bool(os.getenv("RENDER"), False)
        )

        # JWT secret configuration
        jwt_secret = os.getenv("JWT_SECRET_KEY", "").strip()
        if not jwt_secret:
            if self.IS_PRODUCTION:
                raise RuntimeError(
                    "JWT_SECRET_KEY environment variable must be set in production."
                )
            # Ephemeral warning-logged secret for local development if .env is not yet configured
            warnings.warn(
                "JWT_SECRET_KEY is not set; using a temporary development secret. "
                "Set JWT_SECRET_KEY in .env for persistent sessions.",
                RuntimeWarning,
                stacklevel=2,
            )
            jwt_secret = os.getenv(
                "_DEV_FALLBACK_JWT_SECRET",
                "loanwise-dev-only-secret-change-in-production-"
                + secrets.token_hex(16),
            )
            os.environ.setdefault("_DEV_FALLBACK_JWT_SECRET", jwt_secret)

        self.JWT_SECRET_KEY: str = jwt_secret
        self.JWT_ALGORITHM: str = os.getenv("JWT_ALGORITHM", "HS256")
        self.ACCESS_TOKEN_EXPIRE_MINUTES: int = int(
            os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "15")
        )
        self.REFRESH_TOKEN_EXPIRE_DAYS: int = int(
            os.getenv("REFRESH_TOKEN_EXPIRE_DAYS", "1")
        )
        self.REMEMBER_ME_EXPIRE_DAYS: int = int(
            os.getenv("REMEMBER_ME_EXPIRE_DAYS", "30")
        )
        self.RESET_TOKEN_EXPIRE_MINUTES: int = int(
            os.getenv("RESET_TOKEN_EXPIRE_MINUTES", "30")
        )

        # Frontend & CORS configuration
        default_frontend_url = (
            "https://loanwise-xai.vercel.app"
            if self.IS_PRODUCTION
            else "http://localhost:5173"
        )
        self.FRONTEND_URL: str = os.getenv(
            "FRONTEND_URL", default_frontend_url
        ).strip().rstrip("/")

        default_origins = [
            self.FRONTEND_URL,
            "https://loanwise-xai.vercel.app",
            "https://loanwise-ai-frontend.vercel.app",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ]
        # Preserve order while deduplicating
        deduped_defaults = list(dict.fromkeys(default_origins))
        self.CORS_ORIGINS: List[str] = _parse_csv(
            os.getenv("CORS_ORIGINS"),
            deduped_defaults,
        )

        # Cookie configuration
        self.COOKIE_SECURE: bool = _parse_bool(
            os.getenv("COOKIE_SECURE"),
            default=self.IS_PRODUCTION,
        )
        default_samesite = "none" if self.COOKIE_SECURE else "lax"
        self.COOKIE_SAMESITE: str = os.getenv(
            "COOKIE_SAMESITE", default_samesite
        ).strip().lower()
        if self.COOKIE_SAMESITE not in {"lax", "strict", "none"}:
            self.COOKIE_SAMESITE = default_samesite
        self.COOKIE_DOMAIN: str | None = (
            os.getenv("COOKIE_DOMAIN", "").strip() or None
        )

        # Cookie names
        self.ACCESS_COOKIE_NAME: str = "lw_access_token"
        self.REFRESH_COOKIE_NAME: str = "lw_refresh_token"
        self.CSRF_COOKIE_NAME: str = "lw_csrf_token"

        # Rate limiting
        self.LOGIN_RATE_LIMIT_MAX: int = int(
            os.getenv("LOGIN_RATE_LIMIT_MAX", "10")
        )
        self.LOGIN_RATE_LIMIT_WINDOW_SECONDS: int = int(
            os.getenv("LOGIN_RATE_LIMIT_WINDOW_SECONDS", "900")
        )

        # Email delivery provider configuration (SMTP or Resend)
        self.RESEND_API_KEY: str = os.getenv("RESEND_API_KEY", "").strip()
        self.SMTP_HOST: str = os.getenv("SMTP_HOST", "").strip()
        self.SMTP_PORT: int = int(os.getenv("SMTP_PORT", "587"))
        self.SMTP_USERNAME: str = os.getenv("SMTP_USERNAME", "").strip()
        self.SMTP_PASSWORD: str = os.getenv("SMTP_PASSWORD", "").strip()
        self.SMTP_USE_TLS: bool = _parse_bool(os.getenv("SMTP_USE_TLS"), True)
        self.SMTP_USE_SSL: bool = _parse_bool(os.getenv("SMTP_USE_SSL"), False)
        self.EMAIL_FROM: str = os.getenv(
            "EMAIL_FROM", os.getenv("SMTP_FROM_EMAIL", "")
        ).strip()
        self.EMAIL_FROM_NAME: str = os.getenv(
            "EMAIL_FROM_NAME", "LoanWise AI"
        ).strip()

        # Controlled Admin bootstrap configuration
        self.INITIAL_ADMIN_EMAIL: str = os.getenv(
            "INITIAL_ADMIN_EMAIL", ""
        ).strip().lower()
        self.INITIAL_ADMIN_PASSWORD: str = os.getenv(
            "INITIAL_ADMIN_PASSWORD", ""
        )
        self.INITIAL_ADMIN_NAME: str = os.getenv(
            "INITIAL_ADMIN_NAME", "LoanWise Administrator"
        ).strip()


settings = Settings()
