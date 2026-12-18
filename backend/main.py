
import json
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException, Depends, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.auth.admin_router import router as admin_router
from backend.auth.dependencies import get_current_user, require_csrf
from backend.auth.router import router as auth_router
from backend.config import settings
from backend.explanation_service import explain_loan
from backend.ml.preprocessing import evaluate_prediction_reliability
from backend.ml.registry import load_active_model_bundle
from backend.seed_admin import ensure_initial_admin

from backend.database import (
    PredictionHistory,
    PredictionOwnership,
    SessionLocal,
    User,
    create_database,
    get_db,
    IS_POSTGRESQL,
)


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "dataset" / "processed"
REPORT_DIR = BASE_DIR / "reports"


# ==========================================
# LOAD ACTIVE VERSIONED MODEL & PREPROCESSOR
# ==========================================

model, preprocessor, model_meta, reference_stats = load_active_model_bundle()
ACTIVE_MODEL_NAME = model_meta.get("model_name", "CatBoost")
ACTIVE_MODEL_VERSION = model_meta.get("version", "v1.0.0")
ACTIVE_FEATURE_NAMES = model_meta.get("feature_names") or list(
    preprocessor.get_feature_names_out()
)


# ==========================================
# FASTAPI APPLICATION
# ==========================================

@asynccontextmanager
async def lifespan(_app: FastAPI):
    create_database()
    ensure_initial_admin()
    yield


app = FastAPI(
    title="Loan Approval XAI API",
    description=(
        "Explainable AI Loan Approval "
        "Decision Support System using CatBoost, SHAP, LIME and Fairlearn"
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ==========================================
# CORS CONFIGURATION
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-CSRF-Token"],
)

app.include_router(auth_router)
app.include_router(admin_router)


# ==========================================
# LOAN APPLICATION INPUT MODEL
# ==========================================

class LoanApplication(BaseModel):

    no_of_dependents: int = Field(ge=0, le=20)
    education: str
    self_employed: str
    income_annum: float = Field(gt=0)
    loan_amount: float = Field(gt=0)
    loan_term: int = Field(gt=0)
    cibil_score: int = Field(ge=300, le=900)
    residential_assets_value: float = Field(ge=0)
    commercial_assets_value: float = Field(ge=0)
    luxury_assets_value: float = Field(ge=0)
    bank_asset_value: float = Field(ge=0)


# ==========================================
# INPUT VALIDATION
# ==========================================

def validate_application(data):

    if data["education"] not in [
        "Graduate",
        "Not Graduate"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Education must be Graduate or Not Graduate"
        )

    if data["self_employed"] not in ["Yes", "No"]:
        raise HTTPException(
            status_code=400,
            detail="Self-employed must be Yes or No"
        )


# ==========================================
# DATA PREPROCESSING
# ==========================================

def prepare_input(data):

    input_df = pd.DataFrame([data])

    processed = preprocessor.transform(input_df)

    processed_df = pd.DataFrame(
        processed,
        columns=ACTIVE_FEATURE_NAMES
    )

    return processed_df


# ==========================================
# SAVE PREDICTION TO DATABASE
# ==========================================

def save_prediction(data, prediction, probabilities, user_id=None):

    db = SessionLocal()

    try:

        record = PredictionHistory(
            no_of_dependents=data["no_of_dependents"],
            education=data["education"],
            self_employed=data["self_employed"],
            income_annum=data["income_annum"],
            loan_amount=data["loan_amount"],
            loan_term=data["loan_term"],
            cibil_score=data["cibil_score"],
            residential_assets_value=data["residential_assets_value"],
            commercial_assets_value=data["commercial_assets_value"],
            luxury_assets_value=data["luxury_assets_value"],
            bank_asset_value=data["bank_asset_value"],
            prediction=(
                "Approved" if prediction == 1 else "Rejected"
            ),
            approval_probability=round(
                float(probabilities[1]) * 100, 2
            ),
            rejection_probability=round(
                float(probabilities[0]) * 100, 2
            ),
            model_name=ACTIVE_MODEL_NAME
        )

        db.add(record)
        db.flush()

        if user_id is not None:
            ownership = PredictionOwnership(
                prediction_id=record.id,
                user_id=user_id,
            )
            db.add(ownership)

        db.commit()
        db.refresh(record)

        return record.id

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


# ==========================================
# FORMAT DATABASE RECORD
# ==========================================

def format_history_record(record):

    return {
        "id": record.id,
        "no_of_dependents": record.no_of_dependents,
        "education": record.education,
        "self_employed": record.self_employed,
        "income_annum": record.income_annum,
        "loan_amount": record.loan_amount,
        "loan_term": record.loan_term,
        "cibil_score": record.cibil_score,
        "residential_assets_value": record.residential_assets_value,
        "commercial_assets_value": record.commercial_assets_value,
        "luxury_assets_value": record.luxury_assets_value,
        "bank_asset_value": record.bank_asset_value,
        "prediction": record.prediction,
        "approval_probability": record.approval_probability,
        "rejection_probability": record.rejection_probability,
        "model": record.model_name,
        "created_at": (
            record.created_at.isoformat()
            if record.created_at else None
        )
    }


# ==========================================
# HOME ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "message": "Loan Approval XAI API is running",
        "version": "1.0.0",
        "model": ACTIVE_MODEL_NAME,
        "model_version": ACTIVE_MODEL_VERSION,
    }


# ==========================================
# HEALTH CHECK ENDPOINT
# ==========================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model": ACTIVE_MODEL_NAME,
        "model_version": ACTIVE_MODEL_VERSION,
        "database": (
            "PostgreSQL" if IS_POSTGRESQL else "SQLite"
        )
    }


# ==========================================
# LOAN PREDICTION ENDPOINT
# ==========================================

@app.post("/predict")
def predict_loan(
    application: LoanApplication,
    _: None = Depends(require_csrf),
    current_user: User = Depends(get_current_user),
):

    try:

        data = application.model_dump()

        validate_application(data)

        processed_df = prepare_input(data)

        probabilities = model.predict_proba(
            processed_df
        )[0]

        prediction = 1 if float(probabilities[1]) >= 0.5 else 0

        reliability = evaluate_prediction_reliability(
            data,
            float(probabilities[1]),
            reference_stats=reference_stats,
        )

        history_id = save_prediction(
            data,
            prediction,
            probabilities,
            user_id=current_user.id,
        )

        return {
            "prediction": (
                "Approved" if prediction == 1 else "Rejected"
            ),
            "approval_probability": round(
                float(probabilities[1]) * 100, 2
            ),
            "rejection_probability": round(
                float(probabilities[0]) * 100, 2
            ),
            "model": ACTIVE_MODEL_NAME,
            "model_version": ACTIVE_MODEL_VERSION,
            "decision_status": reliability["decision_status"],
            "requires_manual_review": reliability["requires_manual_review"],
            "confidence_level": reliability["confidence_level"],
            "review_reasons": reliability["review_reasons"],
            "affordability_metrics": reliability["affordability_metrics"],
            "disclaimer": reliability["disclaimer"],
            "history_id": history_id,
            "message": "Prediction saved successfully"
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )


# ==========================================
# SHAP + LIME EXPLANATION ENDPOINT
# ==========================================

@app.post("/explain")
def explain_prediction(
    application: LoanApplication,
    _: None = Depends(require_csrf),
    current_user: User = Depends(get_current_user),
):

    try:

        data = application.model_dump()

        validate_application(data)

        processed_df = prepare_input(data)

        explanation = explain_loan(
            model,
            processed_df
        )

        probabilities = model.predict_proba(
            processed_df
        )[0]

        prediction = 1 if float(probabilities[1]) >= 0.5 else 0

        reliability = evaluate_prediction_reliability(
            data,
            float(probabilities[1]),
            reference_stats=reference_stats,
        )

        history_id = save_prediction(
            data,
            prediction,
            probabilities,
            user_id=current_user.id,
        )

        return {
            "prediction": (
                "Approved" if prediction == 1 else "Rejected"
            ),
            "approval_probability": round(
                float(probabilities[1]) * 100, 2
            ),
            "rejection_probability": round(
                float(probabilities[0]) * 100, 2
            ),
            "model": ACTIVE_MODEL_NAME,
            "model_version": ACTIVE_MODEL_VERSION,
            "decision_status": reliability["decision_status"],
            "requires_manual_review": reliability["requires_manual_review"],
            "confidence_level": reliability["confidence_level"],
            "review_reasons": reliability["review_reasons"],
            "affordability_metrics": reliability["affordability_metrics"],
            "disclaimer": reliability["disclaimer"],
            "history_id": history_id,
            "message": "Prediction and explanation saved successfully",
            "explanation": explanation
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Explanation failed: {str(error)}"
        )


# ==========================================
# PREDICTION HISTORY ENDPOINT
# ==========================================

@app.get("/history")
def get_prediction_history(
    limit: int = Query(default=100, ge=1, le=500),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):

    try:

        query = db.query(PredictionHistory)
        if current_user.role != "admin":
            query = query.join(
                PredictionOwnership,
                PredictionOwnership.prediction_id == PredictionHistory.id,
            ).filter(PredictionOwnership.user_id == current_user.id)

        records = (
            query
            .order_by(
                PredictionHistory.created_at.desc(),
                PredictionHistory.id.desc()
            )
            .limit(limit)
            .all()
        )

        return {
            "total_records": len(records),
            "history": [
                format_history_record(record)
                for record in records
            ]
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Unable to retrieve history: {str(error)}"
        )


# ==========================================
# INDIVIDUAL HISTORY RECORD
# ==========================================

@app.get("/history/{history_id}")
def get_prediction_by_id(
    history_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):

    record = (
        db.query(PredictionHistory)
        .filter(PredictionHistory.id == history_id)
        .first()
    )

    if record is None:

        raise HTTPException(
            status_code=404,
            detail="Prediction history record not found"
        )

    if current_user.role != "admin":
        ownership = (
            db.query(PredictionOwnership)
            .filter(
                PredictionOwnership.prediction_id == history_id,
                PredictionOwnership.user_id == current_user.id,
            )
            .first()
        )
        if ownership is None:
            raise HTTPException(
                status_code=403,
                detail="You do not have permission to access this prediction record."
            )

    return format_history_record(record)


# ==========================================
# ANALYTICS ENDPOINT
# ==========================================

@app.get("/analytics")
def analytics(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):

    try:

        # Original dataset statistics
        y_train = pd.read_csv(
            DATA_DIR / "y_train.csv"
        ).iloc[:, 0]

        y_test = pd.read_csv(
            DATA_DIR / "y_test.csv"
        ).iloc[:, 0]

        training_records = len(y_train)
        testing_records = len(y_test)

        dataset_approved = int(
            (y_train == 1).sum()
            + (y_test == 1).sum()
        )

        dataset_rejected = int(
            (y_train == 0).sum()
            + (y_test == 0).sum()
        )

        # Live database prediction statistics (scoped by user role)
        live_query = db.query(PredictionHistory)
        if current_user.role != "admin":
            live_query = live_query.join(
                PredictionOwnership,
                PredictionOwnership.prediction_id == PredictionHistory.id,
            ).filter(PredictionOwnership.user_id == current_user.id)

        total_predictions = live_query.count()

        approved_predictions = (
            live_query
            .filter(
                PredictionHistory.prediction == "Approved"
            )
            .count()
        )

        rejected_predictions = (
            live_query
            .filter(
                PredictionHistory.prediction == "Rejected"
            )
            .count()
        )

        # Calculate live prediction percentages
        approval_rate = (
            round(
                approved_predictions / total_predictions * 100,
                2
            )
            if total_predictions > 0 else 0.0
        )

        rejection_rate = (
            round(
                rejected_predictions / total_predictions * 100,
                2
            )
            if total_predictions > 0 else 0.0
        )

        # Get latest five predictions
        recent_records = (
            live_query
            .order_by(
                PredictionHistory.created_at.desc(),
                PredictionHistory.id.desc()
            )
            .limit(5)
            .all()
        )

        recent_predictions = [
            {
                "id": record.id,
                "prediction": record.prediction,
                "approval_probability": record.approval_probability,
                "rejection_probability": record.rejection_probability,
                "model": record.model_name,
                "created_at": (
                    record.created_at.isoformat()
                    if record.created_at else None
                )
            }
            for record in recent_records
        ]

        # Load Model 2.0 dataset expansion & training metadata if available
        quality_report_path = REPORT_DIR / "dataset_quality_report.json"
        training_summary_path = REPORT_DIR / "training_summary.json"

        original_records = training_records + testing_records
        synthetic_records = 0
        combined_records = original_records
        dataset_version = "original_v1"
        selected_regime = "original_only"

        if quality_report_path.exists():
            try:
                quality_data = json.loads(
                    quality_report_path.read_text(encoding="utf-8")
                )
                original_records = int(
                    quality_data.get("original_records_in_combined", original_records)
                )
                synthetic_records = int(
                    quality_data.get("synthetic_records_in_combined", 0)
                )
                combined_records = int(
                    quality_data.get("combined_total_records", original_records)
                )
                dataset_version = "combined_50k_v2"
            except Exception:
                pass

        if training_summary_path.exists():
            try:
                summary_data = json.loads(
                    training_summary_path.read_text(encoding="utf-8")
                )
                selected_regime = summary_data.get(
                    "selected_regime", selected_regime
                )
                dataset_version = summary_data.get(
                    "dataset_version", dataset_version
                )
            except Exception:
                pass

        return {

            "dataset_statistics": {
                "training_records": training_records,
                "testing_records": testing_records,
                "total_records": (
                    training_records + testing_records
                ),
                "approved_records": dataset_approved,
                "rejected_records": dataset_rejected,
                "original_records": original_records,
                "synthetic_records": synthetic_records,
                "combined_records": combined_records,
                "dataset_version": dataset_version,
                "selected_regime": selected_regime,
            },

            "live_prediction_statistics": {
                "total_predictions": total_predictions,
                "approved_predictions": approved_predictions,
                "rejected_predictions": rejected_predictions,
                "approval_rate": approval_rate,
                "rejection_rate": rejection_rate
            },

            "recent_predictions": recent_predictions

        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Analytics failed: {str(error)}"
        )


# ==========================================
# FAIRNESS ANALYSIS ENDPOINT
# ==========================================

@app.get("/fairness")
def fairness_analysis(_: User = Depends(get_current_user)):

    try:

        fairness_path = REPORT_DIR / "fairness_report.csv"

        if not fairness_path.exists():
            raise HTTPException(
                status_code=404,
                detail="Fairness report not found."
            )

        df = pd.read_csv(fairness_path)

        required_columns = [
            "Sensitive_Attribute",
            "Group",
            "accuracy",
            "selection_rate",
            "false_positive_rate",
            "false_negative_rate"
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in df.columns
        ]

        if missing_columns:
            raise HTTPException(
                status_code=500,
                detail=f"Missing fairness columns: {missing_columns}"
            )

        metric_columns = [
            "accuracy",
            "selection_rate",
            "false_positive_rate",
            "false_negative_rate"
        ]

        # Convert metric values to numeric
        for column in metric_columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

        # Remove incomplete rows
        df = df.dropna(subset=required_columns)

        if df.empty:
            raise HTTPException(
                status_code=404,
                detail="No valid fairness records found."
            )

        # Group-wise fairness results
        group_results = []

        for _, row in df.iterrows():

            group_results.append({
                "sensitive_attribute": str(
                    row["Sensitive_Attribute"]
                ),
                "group": str(row["Group"]),
                "accuracy": float(row["accuracy"]),
                "selection_rate": float(
                    row["selection_rate"]
                ),
                "false_positive_rate": float(
                    row["false_positive_rate"]
                ),
                "false_negative_rate": float(
                    row["false_negative_rate"]
                )
            })

        # Calculate metric gaps between groups
        fairness_summary = []

        for attribute, group_df in df.groupby(
            "Sensitive_Attribute"
        ):

            metric_gaps = {}

            for metric in metric_columns:

                values = group_df[metric].tolist()

                metric_gaps[metric] = round(
                    float(max(values) - min(values)),
                    6
                ) if values else 0.0

            fairness_summary.append({
                "sensitive_attribute": str(attribute),
                "group_count": int(len(group_df)),
                "metric_gaps": metric_gaps
            })

        return {
            "status": "success",
            "report": "fairness_report.csv",
            "total_groups": len(group_results),
            "metrics": metric_columns,
            "group_results": group_results,
            "fairness_summary": fairness_summary
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Fairness analysis failed: {str(error)}"
        )
