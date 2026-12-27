import asyncio
import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from sqlalchemy.exc import OperationalError

import backend.main as backend_main
from backend.auth.security import auth_rate_limiter
from backend.database import (
    PredictionHistory,
    PredictionOwnership,
    SessionLocal,
    User,
    create_database,
)
from backend.main import app
from backend.validation import (
    FIELD_RULES,
    analyze_financial_consistency,
    format_indian_currency,
    format_indian_number,
)

BASE_DIR = Path(__file__).resolve().parent.parent

VALID_PAYLOAD = {
    "no_of_dependents": 2,
    "education": "Graduate",
    "self_employed": "No",
    "income_annum": 5000000,
    "loan_amount": 10000000,
    "loan_term": 10,
    "cibil_score": 750,
    "residential_assets_value": 5000000,
    "commercial_assets_value": 2500000,
    "bank_asset_value": 3000000,
}


@pytest.fixture(autouse=True)
def clean_validation_test_state():
    create_database()
    auth_rate_limiter._buckets.clear()
    yield
    db = SessionLocal()
    try:
        test_users = (
            db.query(User).filter(User.email.like("%@valtest.loanwise.ai")).all()
        )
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


def _make_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    )


async def _auth_headers(client: httpx.AsyncClient, email: str) -> dict[str, str]:
    reg = await client.post(
        "/auth/register",
        json={
            "full_name": "Validation Tester",
            "email": email,
            "password": "Str0ng!Pass123",
            "confirm_password": "Str0ng!Pass123",
            "terms_accepted": True,
        },
    )
    assert reg.status_code == 201
    return {"X-CSRF-Token": reg.json()["csrf_token"]}


def test_shared_and_frontend_validation_configs_are_identical():
    shared_path = BASE_DIR / "shared" / "loan_validation_config.json"
    frontend_path = (
        BASE_DIR / "frontend" / "src" / "config" / "loanValidationConfig.json"
    )
    assert shared_path.exists()
    assert frontend_path.exists()
    assert json.loads(shared_path.read_text(encoding="utf-8")) == json.loads(
        frontend_path.read_text(encoding="utf-8")
    )


def test_indian_currency_formatting_precision():
    assert format_indian_number(0) == "0"
    assert format_indian_currency(60000) == "₹60,000"
    assert format_indian_currency(100000) == "₹1,00,000"
    assert format_indian_currency(1000000) == "₹10,00,000"
    assert format_indian_currency(10000000) == "₹1,00,00,000"
    assert format_indian_currency(100000000) == "₹10,00,00,000"


def test_validation_config_endpoint_returns_limits_and_training_ranges():
    async def _run():
        async with _make_client() as client:
            res = await client.get("/validation-config")
            assert res.status_code == 200
            body = res.json()
            assert body["fields"]["income_annum"]["min"] == 60000
            assert body["fields"]["income_annum"]["max"] == 10000000
            assert body["fields"]["loan_amount"]["min"] == 10000
            assert body["fields"]["loan_amount"]["max"] == 50000000
            assert "training_ranges" in body
            assert "cibil_score" in body["training_ranges"]

    asyncio.run(_run())


@pytest.mark.parametrize(
    "field,low_bad,min_ok,mid_ok,max_ok,high_bad",
    [
        ("no_of_dependents", -1, 0, 3, 10, 11),
        ("income_annum", 59999, 60000, 500000, 10000000, 10000001),
        ("loan_amount", 9999, 10000, 5000000, 50000000, 50000001),
        ("loan_term", 0, 1, 15, 30, 31),
        ("cibil_score", 299, 300, 650, 900, 901),
        ("residential_assets_value", -1, 0, 5000000, 100000000, 100000001),
        ("commercial_assets_value", -1, 0, 2500000, 100000000, 100000001),
        ("bank_asset_value", -1, 0, 3000000, 100000000, 100000001),
    ],
)
def test_boundary_values_for_all_numerical_fields(
    field, low_bad, min_ok, mid_ok, max_ok, high_bad
):
    async def _run():
        async with _make_client() as client:
            headers = await _auth_headers(client, f"b_{field}@valtest.loanwise.ai")

            for bad_val in (low_bad, high_bad):
                res = await client.post(
                    "/predict",
                    json={**VALID_PAYLOAD, field: bad_val},
                    headers=headers,
                )
                assert res.status_code == 422
                err_body = res.json()
                assert err_body["error_code"] == "VALIDATION_ERROR"
                assert err_body["errors"][0]["field"] == field
                assert err_body["errors"][0]["limits"]["min"] == FIELD_RULES[field]["min"]
                assert err_body["errors"][0]["limits"]["max"] == FIELD_RULES[field]["max"]

            for ok_val in (min_ok, mid_ok, max_ok):
                res = await client.post(
                    "/predict",
                    json={**VALID_PAYLOAD, field: ok_val},
                    headers=headers,
                )
                assert res.status_code == 200, f"{field}={ok_val} failed: {res.text}"

    asyncio.run(_run())


def test_zero_rejected_for_income_loan_term_and_accepted_for_dependents_and_assets():
    async def _run():
        async with _make_client() as client:
            headers = await _auth_headers(client, "zeros@valtest.loanwise.ai")

            for required_positive in ("income_annum", "loan_amount", "loan_term"):
                res = await client.post(
                    "/predict",
                    json={**VALID_PAYLOAD, required_positive: 0},
                    headers=headers,
                )
                assert res.status_code == 422
                assert res.json()["errors"][0]["error_code"] == "BELOW_MINIMUM"

            zero_assets_payload = {
                **VALID_PAYLOAD,
                "no_of_dependents": 0,
                "residential_assets_value": 0,
                "commercial_assets_value": 0,
                "bank_asset_value": 0,
            }
            res_ok = await client.post(
                "/predict", json=zero_assets_payload, headers=headers
            )
            assert res_ok.status_code == 200
            body = res_ok.json()
            assert body["affordability_metrics"]["total_assets"] == 0.0
            assert body["affordability_metrics"]["loan_to_assets"] is None

    asyncio.run(_run())


def test_invalid_types_coercion_special_values_and_malformed_requests_rejected():
    async def _run():
        async with _make_client() as client:
            headers = await _auth_headers(client, "types@valtest.loanwise.ai")

            invalid_cases = [
                # Empty / missing mandatory field
                ({k: v for k, v in VALID_PAYLOAD.items() if k != "income_annum"}, "income_annum", "REQUIRED_FIELD"),
                ({**VALID_PAYLOAD, "income_annum": None}, "income_annum", "REQUIRED_FIELD"),
                ({**VALID_PAYLOAD, "education": ""}, "education", "REQUIRED_FIELD"),
                ({**VALID_PAYLOAD, "self_employed": "   "}, "self_employed", "REQUIRED_FIELD"),
                # Invalid categorical selections
                ({**VALID_PAYLOAD, "education": "PhD"}, "education", "INVALID_CHOICE"),
                ({**VALID_PAYLOAD, "self_employed": "Maybe"}, "self_employed", "INVALID_CHOICE"),
                ({**VALID_PAYLOAD, "education": 123}, "education", "INVALID_TYPE"),
                # Negative numerical values
                ({**VALID_PAYLOAD, "residential_assets_value": -500}, "residential_assets_value", "NEGATIVE_VALUE"),
                # Alphabetic / special chars / string coercion prevented
                ({**VALID_PAYLOAD, "income_annum": "abc"}, "income_annum", "INVALID_TYPE"),
                ({**VALID_PAYLOAD, "income_annum": "60000"}, "income_annum", "INVALID_TYPE"),
                ({**VALID_PAYLOAD, "loan_amount": "₹1,00,000"}, "loan_amount", "INVALID_TYPE"),
                # Decimal & scientific notation rejected
                ({**VALID_PAYLOAD, "income_annum": 60000.5}, "income_annum", "DECIMAL_NOT_ALLOWED"),
                ({**VALID_PAYLOAD, "income_annum": 60000.0}, "income_annum", "DECIMAL_NOT_ALLOWED"),
                ({**VALID_PAYLOAD, "loan_amount": 1e6}, "loan_amount", "DECIMAL_NOT_ALLOWED"),
                ({**VALID_PAYLOAD, "loan_amount": "1e6"}, "loan_amount", "DECIMAL_OR_SCIENTIFIC_NOT_ALLOWED"),
                # Boolean rejected
                ({**VALID_PAYLOAD, "no_of_dependents": True}, "no_of_dependents", "INVALID_TYPE"),
                ({**VALID_PAYLOAD, "loan_term": False}, "loan_term", "INVALID_TYPE"),
                # NaN / Infinity string rejected
                ({**VALID_PAYLOAD, "cibil_score": "NaN"}, "cibil_score", "NON_FINITE_VALUE"),
                ({**VALID_PAYLOAD, "loan_amount": "Infinity"}, "loan_amount", "NON_FINITE_VALUE"),
                # Extremely large integer rejected
                ({**VALID_PAYLOAD, "bank_asset_value": 10**25}, "bank_asset_value", "ABOVE_MAXIMUM"),
                # Unexpected extra field (including removed luxury_assets_value) rejected
                ({**VALID_PAYLOAD, "extra_hack": 1}, "extra_hack", "UNEXPECTED_FIELD"),
                ({**VALID_PAYLOAD, "luxury_assets_value": 5000000}, "luxury_assets_value", "UNEXPECTED_FIELD"),
            ]

            for payload, expected_field, expected_code in invalid_cases:
                res = await client.post("/predict", json=payload, headers=headers)
                assert res.status_code == 422, f"Expected 422 for {expected_field}/{expected_code}, got {res.status_code}: {res.text}"
                body = res.json()
                assert body["error_code"] == "VALIDATION_ERROR"
                assert any(
                    e["field"] == expected_field and e["error_code"] == expected_code
                    for e in body["errors"]
                ), f"Mismatch for {expected_field}/{expected_code}: {body['errors']}"

            # Raw JSON NaN / Infinity & malformed JSON
            for raw_json, expected_code in [
                ('{"no_of_dependents":0,"education":"Graduate","self_employed":"No","income_annum":NaN,"loan_amount":100000,"loan_term":5,"cibil_score":700,"residential_assets_value":0,"commercial_assets_value":0,"bank_asset_value":0}', "NON_FINITE_VALUE"),
                ('{"no_of_dependents":0,"education":"Graduate","self_employed":"No","income_annum":500000,"loan_amount":Infinity,"loan_term":5,"cibil_score":700,"residential_assets_value":0,"commercial_assets_value":0,"bank_asset_value":0}', "NON_FINITE_VALUE"),
                ("{bad json payload", "MALFORMED_JSON"),
            ]:
                res = await client.post(
                    "/predict",
                    content=raw_json,
                    headers={**headers, "Content-Type": "application/json"},
                )
                assert res.status_code == 422
                assert res.json()["errors"][0]["error_code"] == expected_code

    asyncio.run(_run())


def test_invalid_inputs_never_reach_ml_model():
    async def _run():
        async with _make_client() as client:
            headers = await _auth_headers(client, "nomodel@valtest.loanwise.ai")
            with patch.object(
                backend_main.model,
                "predict_proba",
                side_effect=AssertionError("Model should not be called on invalid input"),
            ):
                res = await client.post(
                    "/predict",
                    json={**VALID_PAYLOAD, "income_annum": 59999},
                    headers=headers,
                )
                assert res.status_code == 422

    asyncio.run(_run())


def test_financial_consistency_and_ood_warnings_are_non_blocking():
    consistency = analyze_financial_consistency(
        {
            **VALID_PAYLOAD,
            "income_annum": 60000,
            "loan_amount": 35000000,
            "loan_term": 30,
            "residential_assets_value": 0,
            "commercial_assets_value": 0,
            "bank_asset_value": 0,
        },
        reference_stats=backend_main.reference_stats,
    )
    assert consistency["financial_metrics"]["total_assets"] == 0.0
    assert consistency["financial_metrics"]["loan_to_assets"] is None
    assert len(consistency["financial_warnings"]) >= 3
    assert len(consistency["model_reliability_warnings"]) >= 2


def test_system_errors_model_unavailable_prediction_fail_db_fail_and_shap_fail():
    async def _run():
        async with _make_client() as client:
            headers = await _auth_headers(client, "syserr@valtest.loanwise.ai")

            # 1. Model unavailable -> 503 without internal paths
            with patch.object(backend_main, "MODEL_AVAILABLE", False):
                res_503 = await client.post("/predict", json=VALID_PAYLOAD, headers=headers)
                assert res_503.status_code == 503
                assert "traceback" not in res_503.text.lower()
                assert "d:\\" not in res_503.text.lower()

            # 2. Model prediction failure -> 500 user-friendly message
            with patch.object(
                backend_main.model,
                "predict_proba",
                side_effect=RuntimeError("Internal catboost path C:/secret/model.cbm"),
            ):
                res_500 = await client.post("/predict", json=VALID_PAYLOAD, headers=headers)
                assert res_500.status_code == 500
                assert "C:/secret" not in res_500.text
                assert "catboost" not in res_500.text.lower()

            # 3. Database failure -> 503 without credentials
            with patch.object(
                backend_main,
                "save_prediction",
                side_effect=OperationalError("stmt", {}, Exception("postgresql://user:secret@host/db")),
            ):
                res_db = await client.post("/predict", json=VALID_PAYLOAD, headers=headers)
                assert res_db.status_code == 503
                assert "secret" not in res_db.text

            # 4. SHAP / explanation failure -> /explain still returns valid 200 prediction!
            with patch.object(
                backend_main,
                "explain_loan",
                side_effect=RuntimeError("SHAP TreeExplainer crashed"),
            ):
                res_exp = await client.post("/explain", json=VALID_PAYLOAD, headers=headers)
                assert res_exp.status_code == 200
                exp_body = res_exp.json()
                assert exp_body["prediction"] in ("Approved", "Rejected")
                assert exp_body["explanation_status"] == "unavailable"
                assert exp_body["explanation_error"]
                assert exp_body["explanation"]["shap_explanation"] == []
                assert "crashed" not in exp_body["explanation_error"].lower()

    asyncio.run(_run())
