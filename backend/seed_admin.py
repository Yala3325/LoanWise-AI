"""Controlled environment-based initial Admin account bootstrap."""

from sqlalchemy.orm import Session

from backend.auth.security import hash_password, validate_password_strength
from backend.config import settings
from backend.database import SessionLocal, User, create_database


def ensure_initial_admin(db: Session | None = None) -> bool:
    """Create initial admin from INITIAL_ADMIN_EMAIL / INITIAL_ADMIN_PASSWORD if configured.

    Returns True if a new admin was created, False otherwise.
    Never creates an admin with hardcoded credentials.
    """
    email = settings.INITIAL_ADMIN_EMAIL
    password = settings.INITIAL_ADMIN_PASSWORD

    if not email or not password:
        return False

    validate_password_strength(password)

    own_session = db is None
    session = db or SessionLocal()
    try:
        existing = session.query(User).filter(User.email == email).first()
        if existing is not None:
            return False

        admin = User(
            full_name=settings.INITIAL_ADMIN_NAME or "LoanWise Administrator",
            email=email,
            password_hash=hash_password(password),
            role="admin",
            is_active=True,
            is_verified=True,
        )
        session.add(admin)
        session.commit()
        return True
    except Exception:
        session.rollback()
        raise
    finally:
        if own_session:
            session.close()


if __name__ == "__main__":
    create_database()
    created = ensure_initial_admin()
    if created:
        print(f"Initial admin created for {settings.INITIAL_ADMIN_EMAIL}")
    else:
        print(
            "No admin created (either INITIAL_ADMIN_EMAIL/INITIAL_ADMIN_PASSWORD "
            "not set or account already exists)."
        )
