
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd

from fastapi import FastAPI, HTTPException, Depends, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.auth.admin_router import router as admin_router
from backend.auth.dependencies import get_current_user, require_csrf
from backend.auth.router import router as auth_router
from backend.auth.security import SlidingWindowRateLimiter
from backend.config import settings
from backend.counterfactual_engine import simulate_what_if_scenario
from backend.demo_router import router as demo_router
from backend.explanation_service import _BACKGROUND_DF, explain_loan
from backend.ml.preprocessing import evaluate_prediction_reliability
from backend.ml.registry import load_active_model_bundle
from backend.recommendation_engine import build_personalized_analysis
from backend.runtime_state import record_prediction_latency, set_model_bundle_state
from backend.seed_admin import ensure_initial_admin
from backend.validation import (
    LoanApplication,
    analyze_financial_consistency,
    format_validation_errors,
    get_validation_config_payload,
)

simulation_rate_limiter = SlidingWindowRateLimiter()


class SimulationRequest(BaseModel):
    """Strict request schema for What-If counterfactual simulation (no DB write)."""

    model_config = ConfigDict(extra="forbid", strict=True)

    original: LoanApplication
    simulated: LoanApplication

from backend.database import (
    PredictionHistory,
    PredictionOwnership,
    SessionLocal,
    User,
    create_database,
    get_db,
    IS_POSTGRESQL,
)

logger = logging.getLogger("loanwise.api")
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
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

try:
    model, preprocessor, model_meta, reference_stats = load_active_model_bundle()
    ACTIVE_MODEL_NAME = model_meta.get("model_name", "CatBoost")
    ACTIVE_MODEL_VERSION = model_meta.get("version", "v1.0.0")
    ACTIVE_FEATURE_NAMES = model_meta.get("feature_names") or list(
        preprocessor.get_feature_names_out()
    )
    MODEL_AVAILABLE = True
    set_model_bundle_state(
        model=model,
        preprocessor=preprocessor,
        model_meta=model_meta,
        reference_stats=reference_stats,
        model_name=ACTIVE_MODEL_NAME,
        model_version=ACTIVE_MODEL_VERSION,
        feature_names=ACTIVE_FEATURE_NAMES,
        model_available=True,
    )
except Exception:
    logger.exception("Failed to load active model bundle at startup.")
    model = None
    preprocessor = None
    model_meta = {}
    reference_stats = None
    ACTIVE_MODEL_NAME = "Unavailable"
    ACTIVE_MODEL_VERSION = "unavailable"
    ACTIVE_FEATURE_NAMES = []
    MODEL_AVAILABLE = False
    set_model_bundle_state(
        model=None,
        preprocessor=None,
        model_meta={},
        reference_stats=None,
        model_name="Unavailable",
        model_version="unavailable",
        feature_names=[],
        model_available=False,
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


@app.exception_handler(RequestValidationError)
async def request_validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
):
    payload = format_validation_errors(exc)
    error_summary = [
        {"field": item["field"], "code": item["error_code"]}
        for item in payload.get("errors", [])
    ]
    logger.warning(
        "Validation failure on %s %s: %s",
        request.method,
        request.url.path,
        error_summary,
    )
    return JSONResponse(status_code=422, content=payload)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception(
        "Unhandled server exception on %s %s",
        request.method,
        request.url.path,
    )
    message = "An unexpected error occurred while processing your request. Please try again later."
    return JSONResponse(
        status_code=500,
        content={
            "error_code": "INTERNAL_SERVER_ERROR",
            "message": message,
            "detail": message,
        },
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
app.include_router(demo_router)


# ==========================================
# DATA PREPROCESSING
# ==========================================

def prepare_input(data):
    if preprocessor is None:
        raise RuntimeError("Preprocessor is unavailable.")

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
            # Keep legacy non-null DB column compatible without using luxury assets in ML
            luxury_assets_value=0.0,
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
    model_name = record.model_name or ACTIVE_MODEL_NAME
    if model_name == ACTIVE_MODEL_NAME:
        model_version = ACTIVE_MODEL_VERSION
    elif "catboost" in model_name.lower():
        model_version = "v1.0.0"
    else:
        model_version = "historical"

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
        "model": model_name,
        "model_version": model_version,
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
# HEALTH CHECK & VALIDATION CONFIG ENDPOINTS
# ==========================================

@app.get("/health")
def health():

    return {
        "status": "healthy" if MODEL_AVAILABLE else "degraded",
        "model": ACTIVE_MODEL_NAME,
        "model_version": ACTIVE_MODEL_VERSION,
        "model_available": MODEL_AVAILABLE,
        "database": (
            "PostgreSQL" if IS_POSTGRESQL else "SQLite"
        )
    }


@app.get("/validation-config")
def get_validation_config():

    return get_validation_config_payload(reference_stats=reference_stats)


def _run_loan_prediction(data: dict, user_id: int) -> tuple[dict, pd.DataFrame]:
    """Execute preprocessing, ML prediction, consistency/OOD checks, and DB persistence."""
    if not MODEL_AVAILABLE or model is None or preprocessor is None:
        logger.error("Prediction attempted while model bundle is unavailable.")
        raise HTTPException(
            status_code=503,
            detail="The loan prediction model is currently unavailable. Please try again later.",
        )

    start_time = time.perf_counter()
    try:
        processed_df = prepare_input(data)
    except Exception:
        logger.exception("Preprocessing failed for user_id=%s", user_id)
        raise HTTPException(
            status_code=500,
            detail="Unable to prepare application inputs for model evaluation.",
        )

    try:
        probabilities = model.predict_proba(processed_df)[0]
    except Exception:
        logger.exception("Model inference failed for user_id=%s", user_id)
        raise HTTPException(
            status_code=500,
            detail="The prediction model could not evaluate this application right now.",
        )

    latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
    record_prediction_latency(latency_ms)

    prediction = 1 if float(probabilities[1]) >= 0.5 else 0

    reliability = evaluate_prediction_reliability(
        data,
        float(probabilities[1]),
        reference_stats=reference_stats,
    )
    consistency = analyze_financial_consistency(
        data,
        reference_stats=reference_stats,
    )

    try:
        history_id = save_prediction(
            data,
            prediction,
            probabilities,
            user_id=user_id,
        )
    except SQLAlchemyError:
        logger.exception("Database persistence failed for user_id=%s", user_id)
        raise HTTPException(
            status_code=503,
            detail="Database service is temporarily unavailable. Your prediction could not be saved.",
        )

    response_payload = {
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
        "prediction_latency_ms": latency_ms,
        "decision_status": reliability["decision_status"],
        "assessment_outcome": reliability["assessment_outcome"],
        "requires_manual_review": reliability["requires_manual_review"],
        "confidence_level": reliability["confidence_level"],
        "reliability_indicator": reliability["reliability_indicator"],
        "reliability_summary": reliability["reliability_summary"],
        "threshold_distance": reliability["threshold_distance"],
        "review_reasons": reliability["review_reasons"],
        "financial_warnings": consistency["financial_warnings"],
        "model_reliability_warnings": consistency["model_reliability_warnings"],
        "affordability_metrics": {
            **reliability["affordability_metrics"],
            **consistency["financial_metrics"],
        },
        "disclaimer": reliability["disclaimer"],
        "history_id": history_id,
        "message": "Prediction saved successfully",
    }
    return response_payload, processed_df


# ==========================================
# LOAN PREDICTION ENDPOINT
# ==========================================

@app.post("/predict")
def predict_loan(
    application: LoanApplication,
    _: None = Depends(require_csrf),
    current_user: User = Depends(get_current_user),
):

    data = application.model_dump()
    response_payload, _ = _run_loan_prediction(data, current_user.id)
    return response_payload


# ==========================================
# SHAP + LIME EXPLANATION ENDPOINT
# ==========================================

@app.post("/explain")
def explain_prediction(
    application: LoanApplication,
    _: None = Depends(require_csrf),
    current_user: User = Depends(get_current_user),
):

    data = application.model_dump()
    response_payload, processed_df = _run_loan_prediction(data, current_user.id)

    try:
        explanation = explain_loan(
            model,
            processed_df,
            raw_data=data,
            prepare_input_fn=prepare_input,
        )
        shap_ok = explanation.get("shap_available", True)
        lime_ok = explanation.get("lime_available", True)

        if shap_ok and lime_ok:
            explanation_status = "available"
            explanation_error = None
            message = "Prediction and explanation saved successfully"
        else:
            explanation_status = "partial"
            explanation_error = (
                explanation.get("partial_error")
                or "Some explanation details could not be generated, but your prediction is valid."
            )
            message = "Prediction saved; partial explanation available"
    except Exception:
        logger.exception(
            "Explanation generation failed for history_id=%s",
            response_payload.get("history_id"),
        )
        explanation_status = "unavailable"
        explanation_error = (
            "Explainable AI details (SHAP/LIME) are temporarily unavailable, "
            "but the loan prediction completed successfully."
        )
        explanation = {
            "shap_explanation": [],
            "lime_explanation": [],
            "shap_available": False,
            "lime_available": False,
            "explanation_note": (
                "Explanation generation failed; the prediction result above remains valid."
            ),
        }
        message = "Prediction saved; explanation temporarily unavailable"

    personalized_analysis = None
    personalized_analysis_error = None
    try:
        personalized_analysis = build_personalized_analysis(
            model=model,
            prepare_input_fn=prepare_input,
            raw_data=data,
            processed_df=processed_df,
            feature_names=ACTIVE_FEATURE_NAMES,
            approval_probability=float(response_payload["approval_probability"]),
            prediction=str(response_payload["prediction"]),
            reference_stats=reference_stats,
            background_df=_BACKGROUND_DF,
        )
    except Exception:
        logger.exception(
            "Personalized recommendation generation failed for history_id=%s",
            response_payload.get("history_id"),
        )
        personalized_analysis_error = (
            "Personalized suggestions are temporarily unavailable, "
            "but the loan prediction completed successfully."
        )

    return {
        **response_payload,
        "message": message,
        "explanation_status": explanation_status,
        "explanation_error": explanation_error,
        "explanation": explanation,
        "personalized_analysis": personalized_analysis,
        "personalized_analysis_error": personalized_analysis_error,
    }


# ==========================================
# PERSONALIZED RECOMMENDATIONS ENDPOINT
# ==========================================

@app.post("/recommend")
def recommend_improvements(
    application: LoanApplication,
    _: None = Depends(require_csrf),
    current_user: User = Depends(get_current_user),
):
    """Generate personalized SHAP + counterfactual recommendations without DB persistence."""
    if not MODEL_AVAILABLE or model is None or preprocessor is None:
        raise HTTPException(
            status_code=503,
            detail="The loan prediction model is currently unavailable. Please try again later.",
        )

    data = application.model_dump()
    try:
        processed_df = prepare_input(data)
        probs = model.predict_proba(processed_df)[0]
    except Exception:
        logger.exception("Recommendation inference failed for user_id=%s", current_user.id)
        raise HTTPException(
            status_code=500,
            detail="Unable to evaluate personalized recommendations right now.",
        )

    approval_pct = round(float(probs[1]) * 100, 2)
    prediction = "Approved" if float(probs[1]) >= 0.5 else "Rejected"

    try:
        return build_personalized_analysis(
            model=model,
            prepare_input_fn=prepare_input,
            raw_data=data,
            processed_df=processed_df,
            feature_names=ACTIVE_FEATURE_NAMES,
            approval_probability=approval_pct,
            prediction=prediction,
            reference_stats=reference_stats,
            background_df=_BACKGROUND_DF,
        )
    except Exception:
        logger.exception("Recommendation engine error for user_id=%s", current_user.id)
        raise HTTPException(
            status_code=500,
            detail="Unable to generate personalized recommendations right now.",
        )


# ==========================================
# INTERACTIVE WHAT-IF SIMULATION ENDPOINT
# ==========================================

@app.post("/simulate")
def simulate_loan(
    payload: SimulationRequest,
    _: None = Depends(require_csrf),
    current_user: User = Depends(get_current_user),
):
    """Run real What-If model simulation without creating prediction history records."""
    if not MODEL_AVAILABLE or model is None or preprocessor is None:
        raise HTTPException(
            status_code=503,
            detail="The loan prediction model is currently unavailable. Please try again later.",
        )

    allowed, retry_after = simulation_rate_limiter.check_and_consume(
        key=f"sim:{current_user.id}",
        limit=60,
        window_seconds=60,
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Too many simulation requests. Please wait {retry_after} seconds and try again.",
        )

    try:
        return simulate_what_if_scenario(
            model=model,
            prepare_input_fn=prepare_input,
            original_data=payload.original.model_dump(),
            simulated_data=payload.simulated.model_dump(),
            reference_stats=reference_stats,
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("What-If simulation failed for user_id=%s", current_user.id)
        raise HTTPException(
            status_code=500,
            detail="Unable to run simulation right now. Please try again.",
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

    except SQLAlchemyError:
        logger.exception("Database error retrieving history for user_id=%s", current_user.id)
        raise HTTPException(
            status_code=503,
            detail="Database service is temporarily unavailable while retrieving history.",
        )

    except Exception:
        logger.exception("Unexpected error retrieving history for user_id=%s", current_user.id)
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve prediction history right now.",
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

    except SQLAlchemyError:
        logger.exception("Database error retrieving analytics for user_id=%s", current_user.id)
        raise HTTPException(
            status_code=503,
            detail="Database service is temporarily unavailable while loading analytics.",
        )

    except Exception:
        logger.exception("Analytics computation failed for user_id=%s", current_user.id)
        raise HTTPException(
            status_code=500,
            detail="Unable to load dashboard analytics right now.",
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
        optional_metric_columns = ["true_positive_rate"]

        # Convert metric values to numeric
        for column in metric_columns + optional_metric_columns:
            if column in df.columns:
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

        detailed_json = {}
        detailed_path = REPORT_DIR / "fairness_detailed_report.json"
        if detailed_path.exists():
            try:
                detailed_json = json.loads(detailed_path.read_text(encoding="utf-8")).get(
                    "original_test_fairness", {}
                )
            except Exception:
                detailed_json = {}

        # Group-wise fairness results
        group_results = []

        for _, row in df.iterrows():
            entry = {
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
                ),
            }
            if "true_positive_rate" in df.columns and pd.notna(row["true_positive_rate"]):
                entry["true_positive_rate"] = float(row["true_positive_rate"])
            if "sample_size" in df.columns and pd.notna(row["sample_size"]):
                entry["sample_size"] = int(row["sample_size"])
            if "insufficient_data" in df.columns and pd.notna(row["insufficient_data"]):
                entry["insufficient_data"] = bool(row["insufficient_data"])

            group_results.append(entry)

        # Calculate metric gaps between groups
        fairness_summary = []

        all_gap_metrics = list(metric_columns)
        if "true_positive_rate" in df.columns:
            all_gap_metrics.append("true_positive_rate")

        for attribute, group_df in df.groupby(
            "Sensitive_Attribute"
        ):

            metric_gaps = {}

            for metric in all_gap_metrics:
                values = group_df[metric].dropna().tolist()

                metric_gaps[metric] = round(
                    float(max(values) - min(values)),
                    6
                ) if values else 0.0

            attr_detail = detailed_json.get(str(attribute), {})
            fairness_summary.append({
                "sensitive_attribute": str(attribute),
                "group_count": int(len(group_df)),
                "metric_gaps": metric_gaps,
                "demographic_parity_difference": attr_detail.get(
                    "demographic_parity_difference", metric_gaps.get("selection_rate", 0.0)
                ),
                "equal_opportunity_difference": attr_detail.get(
                    "equal_opportunity_difference", metric_gaps.get("true_positive_rate", 0.0)
                ),
                "equalized_odds_difference": attr_detail.get(
                    "equalized_odds_difference",
                    max(
                        metric_gaps.get("true_positive_rate", 0.0),
                        metric_gaps.get("false_positive_rate", 0.0),
                    ),
                ),
                "insufficient_data_warning": bool(attr_detail.get("insufficient_data_warning", False)),
                "small_sample_groups": attr_detail.get("small_sample_groups", []),
            })

        return {
            "status": "success",
            "report": "fairness_report.csv",
            "total_groups": len(group_results),
            "metrics": all_gap_metrics,
            "group_results": group_results,
            "fairness_summary": fairness_summary,
            "fairness_disclaimer": (
                "Metrics are aggregated over evaluated subgroups on held-out test records without exposing individual applicants. "
                "Low disparity across selected metrics does not guarantee absence of bias across unmeasured factors or subgroups."
            ),
        }

    except HTTPException:
        raise

    except Exception:
        logger.exception("Fairness analysis failed.")
        raise HTTPException(
            status_code=500,
            detail="Unable to load fairness analysis right now.",
        )
