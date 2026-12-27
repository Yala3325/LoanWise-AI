import asyncio
import json
from pathlib import Path

import httpx
import pandas as pd
import pytest

from backend.auth.security import auth_rate_limiter
from backend.database import PredictionHistory, PredictionOwnership, SessionLocal, User, create_database
from backend.main import app
from backend.ml.preprocessing import (
    RAW_FEATURE_COLUMNS,
    build_preprocessor,
    evaluate_prediction_reliability,
    get_processed_feature_names,
)
from backend.ml.registry import load_active_model_bundle

BASE_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def clean_ml_test_state():
    create_database()
    auth_rate_limiter._buckets.clear()
    yield
    db = SessionLocal()
    try:
        test_users = db.query(User).filter(User.email.like("%@mltest.loanwise.ai")).all()
        ids = [u.id for u in test_users]
        if ids:
            owned_ids = [
                r.prediction_id
                for r in db.query(PredictionOwnership)
                .filter(PredictionOwnership.user_id.in_(ids))
                .all()
            ]
            if owned_ids:
                db.query(PredictionHistory).filter(
                    PredictionHistory.id.in_(owned_ids)
                ).delete(synchronize_session=False)
            for u in test_users:
                db.delete(u)
            db.commit()
    finally:
        db.close()


def test_unified_preprocessing_handles_negative_assets_and_ratios():
    sample = pd.DataFrame(
        [
            {
                "education": " Graduate ",
                "self_employed": " No ",
                "no_of_dependents": 2,
                "income_annum": 6000000,
                "loan_amount": 12000000,
                "loan_term": 10,
                "cibil_score": 760,
                "residential_assets_value": -100000,  # Corrupted negative asset in raw CSV
                "commercial_assets_value": 1000000,
                "bank_asset_value": 1500000,
            }
        ]
    )

    prep = build_preprocessor()
    prep.fit(sample[RAW_FEATURE_COLUMNS])
    out = prep.transform(sample[RAW_FEATURE_COLUMNS])
    names = get_processed_feature_names(prep)
    df_out = pd.DataFrame(out, columns=names)

    assert df_out["numeric__residential_assets_value"].iloc[0] == 0.0
    assert df_out["numeric__total_assets"].iloc[0] == 2500000.0
    assert df_out["numeric__loan_to_income"].iloc[0] == pytest.approx(2.0)
    assert df_out["numeric__loan_to_asset_ratio"].iloc[0] == pytest.approx(4.8)
    assert df_out["numeric__income_per_person"].iloc[0] == pytest.approx(2000000.0)
    assert all("luxury" not in name for name in names)
    assert df_out["categorical__education_Graduate"].iloc[0] == 1.0
    assert df_out["categorical__self_employed_No"].iloc[0] == 1.0


def test_reliability_flags_borderline_and_extreme_applications():
    borderline = evaluate_prediction_reliability(
        {
            "income_annum": 2000000,
            "loan_amount": 5000000,
            "loan_term": 10,
            "cibil_score": 600,
            "residential_assets_value": 0,
            "commercial_assets_value": 0,
            "bank_asset_value": 0,
        },
        approval_prob=0.52,
    )
    assert borderline["requires_manual_review"] is True
    assert borderline["decision_status"] == "Manual Review"
    assert len(borderline["review_reasons"]) >= 2

    strong = evaluate_prediction_reliability(
        {
            "income_annum": 8000000,
            "loan_amount": 12000000,
            "loan_term": 10,
            "cibil_score": 810,
            "residential_assets_value": 8000000,
            "commercial_assets_value": 2000000,
            "bank_asset_value": 3000000,
        },
        approval_prob=0.96,
    )
    assert strong["requires_manual_review"] is False
    assert strong["decision_status"] == "Approved"
    assert strong["confidence_level"] == "High"


def test_active_model_bundle_loads_cleanly():
    model, preprocessor, meta, _ = load_active_model_bundle()
    assert model is not None
    assert preprocessor is not None
    assert meta["version"] in {"v1.0.0", "v2.0.0", "v3.0.0"}
    assert all("luxury" not in f for f in meta["feature_names"])
    assert (BASE_DIR / "models" / "v2_0_0" / "model.joblib").exists()
    assert (BASE_DIR / "models" / "v1_legacy" / "catboost.joblib").exists()


def test_dataset_50k_artifacts_if_generated():
    combined_path = BASE_DIR / "dataset" / "combined" / "combined_loan_dataset.csv"
    quality_path = BASE_DIR / "reports" / "dataset_quality_report.json"
    if not combined_path.exists() or not quality_path.exists():
        pytest.skip("Run `python -m backend.ml.run_pipeline` to generate 50,000-row artifacts first.")

    df = pd.read_csv(combined_path)
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    assert len(df) == 50000
    assert quality["quality_passed"] is True
    assert (df["source"] == "original").sum() == quality["original_records_in_combined"]
    assert (df["source"] == "synthetic").sum() == quality["synthetic_records_in_combined"]
    assert df.isna().sum().sum() == 0


def test_prediction_scenarios_via_api():
    scenarios = [
        (
            "high_cibil_high_income",
            {
                "no_of_dependents": 1,
                "education": "Graduate",
                "self_employed": "No",
                "income_annum": 8500000,
                "loan_amount": 15000000,
                "loan_term": 10,
                "cibil_score": 820,
                "residential_assets_value": 9000000,
                "commercial_assets_value": 3000000,
                "bank_asset_value": 4000000,
            },
            "Approved",
        ),
        (
            "low_cibil_risky",
            {
                "no_of_dependents": 4,
                "education": "Not Graduate",
                "self_employed": "Yes",
                "income_annum": 1200000,
                "loan_amount": 18000000,
                "loan_term": 20,
                "cibil_score": 340,
                "residential_assets_value": 500000,
                "commercial_assets_value": 0,
                "bank_asset_value": 100000,
            },
            "Rejected",
        ),
        (
            "simple_salaried_application",
            {
                "no_of_dependents": 0,
                "education": "Graduate",
                "self_employed": "No",
                "income_annum": 5000000,
                "loan_amount": 10000000,
                "loan_term": 10,
                "cibil_score": 750,
                "residential_assets_value": 5000000,
                "commercial_assets_value": 2500000,
                "bank_asset_value": 3000000,
            },
            "Approved",
        ),
    ]

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            reg = await client.post(
                "/auth/register",
                json={
                    "full_name": "ML Tester",
                    "email": "runner@mltest.loanwise.ai",
                    "password": "Str0ng!Pass123",
                    "confirm_password": "Str0ng!Pass123",
                    "terms_accepted": True,
                },
            )
            assert reg.status_code == 201
            csrf = reg.json()["csrf_token"]

            for name, payload, expected in scenarios:
                res = await client.post(
                    "/predict",
                    json=payload,
                    headers={"X-CSRF-Token": csrf},
                )
                assert res.status_code == 200, f"{name} failed: {res.text}"
                body = res.json()
                assert body["prediction"] == expected, f"{name} got {body}"
                assert "decision_status" in body
                assert "disclaimer" in body

            # Invalid input range check (CIBIL < 300 rejected by FastAPI validation)
            bad = await client.post(
                "/predict",
                json={**scenarios[0][1], "cibil_score": 150},
                headers={"X-CSRF-Token": csrf},
            )
            assert bad.status_code == 422

    asyncio.run(_run())
