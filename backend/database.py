
import os
from pathlib import Path
from datetime import datetime

from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    String,
    Float,
    DateTime,
)
from sqlalchemy.orm import declarative_base, sessionmaker


# ==========================================
# DATABASE CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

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
