
import os
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    create_engine,
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

from backend.config import BASE_DIR


def utcnow() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)

# Use Neon PostgreSQL when DATABASE_URL is configured.
# Otherwise, use local SQLite.
DATABASE_URL = os.getenv("DATABASE_URL")

if DATABASE_URL:
    # Ensure SQLAlchemy uses the Psycopg 3 driver.
    if DATABASE_URL.startswith("postgres://"):
        DATABASE_URL = DATABASE_URL.replace(
            "postgres://",
            "postgresql+psycopg://",
            1,
        )
    elif DATABASE_URL.startswith("postgresql://"):
        DATABASE_URL = DATABASE_URL.replace(
            "postgresql://",
            "postgresql+psycopg://",
            1,
        )

    IS_POSTGRESQL = True

else:
    DATABASE_PATH = BASE_DIR / "loan_history.db"
    DATABASE_URL = f"sqlite:///{DATABASE_PATH.as_posix()}"
    IS_POSTGRESQL = False


# ==========================================
# DATABASE ENGINE
# ==========================================

connect_args = (
    {"check_same_thread": False}
    if not IS_POSTGRESQL
    else {}
)

engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    pool_pre_ping=True,
)


# ==========================================
# DATABASE SESSION
# ==========================================

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)


Base = declarative_base()


# ==========================================
# LOAN PREDICTION HISTORY TABLE
# ==========================================

class PredictionHistory(Base):

    __tablename__ = "prediction_history"

    id = Column(Integer, primary_key=True, index=True)

    no_of_dependents = Column(Integer, nullable=False)
    education = Column(String, nullable=False)
    self_employed = Column(String, nullable=False)

    income_annum = Column(Float, nullable=False)
    loan_amount = Column(Float, nullable=False)
    loan_term = Column(Integer, nullable=False)
    cibil_score = Column(Integer, nullable=False)

    residential_assets_value = Column(Float, nullable=False)
    commercial_assets_value = Column(Float, nullable=False)
    luxury_assets_value = Column(Float, nullable=False)
    bank_asset_value = Column(Float, nullable=False)

    prediction = Column(String, nullable=False)

    approval_probability = Column(Float, nullable=False)
    rejection_probability = Column(Float, nullable=False)

    model_name = Column(
        String,
        default="CatBoost",
        nullable=False,
    )

    created_at = Column(
        DateTime,
        default=datetime.utcnow,
        nullable=False,
    )


# ==========================================
# USER & AUTHENTICATION TABLES
# ==========================================

class User(Base):

    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String(120), nullable=False)
    email = Column(String(255), unique=True, index=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(32), default="user", nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    is_verified = Column(Boolean, default=False, nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        default=utcnow,
        nullable=False,
    )
    updated_at = Column(
        DateTime(timezone=True),
        default=utcnow,
        onupdate=utcnow,
        nullable=False,
    )

    refresh_tokens = relationship(
        "RefreshToken",
        back_populates="user",
        cascade="all, delete-orphan",
    )
    reset_tokens = relationship(
        "PasswordResetToken",
        back_populates="user",
        cascade="all, delete-orphan",
    )
    prediction_ownerships = relationship(
        "PredictionOwnership",
        back_populates="user",
        cascade="all, delete-orphan",
    )


class RefreshToken(Base):

    __tablename__ = "refresh_tokens"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    token_hash = Column(String(64), unique=True, index=True, nullable=False)
    family_id = Column(String(64), index=True, nullable=False)
    remember_me = Column(Boolean, default=False, nullable=False)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    revoked_at = Column(DateTime(timezone=True), nullable=True)
    replaced_by_id = Column(Integer, nullable=True)
    ip_address = Column(String(64), nullable=True)
    user_agent = Column(String(255), nullable=True)
    created_at = Column(
        DateTime(timezone=True),
        default=utcnow,
        nullable=False,
    )

    user = relationship("User", back_populates="refresh_tokens")


class PasswordResetToken(Base):

    __tablename__ = "password_reset_tokens"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    token_hash = Column(String(64), unique=True, index=True, nullable=False)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    used_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(
        DateTime(timezone=True),
        default=utcnow,
        nullable=False,
    )

    user = relationship("User", back_populates="reset_tokens")


class PredictionOwnership(Base):
    """Links prediction_history records to authenticated users without altering prediction_history."""

    __tablename__ = "prediction_ownership"

    id = Column(Integer, primary_key=True, index=True)
    prediction_id = Column(Integer, unique=True, index=True, nullable=False)
    user_id = Column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    created_at = Column(
        DateTime(timezone=True),
        default=utcnow,
        nullable=False,
    )

    user = relationship("User", back_populates="prediction_ownerships")


# ==========================================
# CREATE DATABASE TABLES
# ==========================================

def create_database():
    Base.metadata.create_all(bind=engine)


# ==========================================
# DATABASE SESSION DEPENDENCY
# ==========================================

def get_db():

    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()


# ==========================================
# INITIALIZE DATABASE
# ==========================================

create_database()
