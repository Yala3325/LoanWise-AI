"""Integration tests for Platform Upgrade features (Reliability, XAI, Fairness, Admin, Demo)."""

import asyncio
import uuid

import httpx
from fastapi.testclient import TestClient

import backend.main as backend_main
from backend.database import PredictionHistory, SessionLocal, User
from backend.demo_router import SYNTHETIC_DEMO_PROFILES, demo_rate_limiter
from backend.main import app


def _make_client():
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(
        transport=transport,
        base_url="https://testserver",
        headers={"origin": "http://localhost:5173"},
    )


async def _register_user_headers(client: httpx.AsyncClient, role: str = "user") -> dict:
    uid = uuid.uuid4().hex[:8]
    email = f"plat_{role}_{uid}@mltest.loanwise.ai"
    password = "StrongPassword#2026!"
    res = await client.post(
        "/auth/register",
        json={
            "full_name": f"Platform {role.title()}",
            "email": email,
            "password": password,
            "confirm_password": password,
            "terms_accepted": True,
        },
    )
    assert res.status_code == 201, res.text

    if role == "admin":
        db = SessionLocal()
        try:
            u = db.query(User).filter(User.email == email).first()
            u.role = "admin"
            db.commit()
        finally:
            db.close()

    csrf = res.json()["csrf_token"]
    return {"X-CSRF-Token": csrf}


def test_prediction_reliability_indicators_and_enhanced_xai():
    async def _run():
        async with _make_client() as client:
            headers = await _register_user_headers(client, "user")

            strong_payload = SYNTHETIC_DEMO_PROFILES[0]["data"]
            res_strong = await client.post("/explain", json=strong_payload, headers=headers)
            assert res_strong.status_code == 200, res_strong.text
            body_strong = res_strong.json()

            assert body_strong["prediction"] == "Approved"
            assert body_strong["assessment_outcome"] == "Predicted Approval"
            assert body_strong["reliability_indicator"] in {
                "High Data Support",
                "Limited Data Support",
                "Outside Validated Range",
            }
            assert "prediction_latency_ms" in body_strong
            assert body_strong["prediction_latency_ms"] >= 0

            # Enhanced XAI fields
            expl = body_strong["explanation"]
            assert expl["shap_available"] is True
            assert expl["lime_available"] is True
            assert isinstance(expl["shap_base_value"], float)
            assert len(expl["shap_waterfall"]) >= 1
            assert expl["shap_lime_comparison"]["comparable_count"] >= 1
            assert len(expl["feature_sensitivity"]) >= 1

            # OOD zero-asset / extreme income-to-loan case must trigger Outside Validated Range
            ood_payload = {
                **strong_payload,
                "income_annum": 120000,
                "loan_amount": 35000000,
                "residential_assets_value": 0,
                "commercial_assets_value": 0,
                "bank_asset_value": 0,
            }
            res_ood = await client.post("/predict", json=ood_payload, headers=headers)
            assert res_ood.status_code == 200, res_ood.text
            assert res_ood.json()["reliability_indicator"] == "Outside Validated Range"

    asyncio.run(_run())


def test_enhanced_fairness_and_admin_dashboard_rbac():
    async def _run():
        async with _make_client() as client:
            user_headers = await _register_user_headers(client, "user")

            # Enhanced fairness endpoint works for signed-in users with 4 dimensions + EOD
            fair_res = await client.get("/fairness", headers=user_headers)
            assert fair_res.status_code == 200, fair_res.text
            fair = fair_res.json()
            attrs = {item["sensitive_attribute"] for item in fair["fairness_summary"]}
            assert {"education", "self_employed", "income_group", "asset_ownership_group"}.issubset(attrs)
            for summary_item in fair["fairness_summary"]:
                assert "equal_opportunity_difference" in summary_item
                assert "demographic_parity_difference" in summary_item
                assert "equalized_odds_difference" in summary_item
            for row in fair["group_results"]:
                assert row["sample_size"] > 0
                assert "true_positive_rate" in row

            # Non-admin user blocked from /admin/model-performance
            denied = await client.get("/admin/model-performance", headers=user_headers)
            assert denied.status_code == 403

            # Admin user receives real live stats + offline curves + comparison
            admin_headers = await _register_user_headers(client, "admin")
            perf_res = await client.get("/admin/model-performance", headers=admin_headers)
            assert perf_res.status_code == 200, perf_res.text
            perf = perf_res.json()

            assert "live_application_stats" in perf
            assert "total_applications" in perf["live_application_stats"]
            assert "latency_stats" in perf
            offline = perf["offline_evaluation"]
            assert offline["active_model"]["version"] == "v3.0.0"
            assert len(offline["model_comparison"]) >= 5
            assert len(offline["curves"]["roc_curve"]) >= 5
            assert len(offline["curves"]["calibration_curve"]) >= 3
            assert len(offline["global_shap_importance"]) >= 5

        db = SessionLocal()
        try:
            db.query(User).filter(User.email.like("plat_%@mltest.loanwise.ai")).delete(
                synchronize_session=False
            )
            db.commit()
        finally:
            db.close()

    asyncio.run(_run())


def test_guest_demo_isolation_real_inference_and_zero_db_writes():
    demo_rate_limiter._buckets.clear()
    db = SessionLocal()
    try:
        count_before = db.query(PredictionHistory).count()
    finally:
        db.close()

    with TestClient(app) as client:
        # 1. Public demo profiles endpoint works unauthenticated
        prof_res = client.get("/demo/profiles")
        assert prof_res.status_code == 200
        profiles = prof_res.json()["profiles"]
        assert len(profiles) == 5

        # 2. Protected routes stay inaccessible in guest mode
        assert client.get("/history").status_code == 401
        assert client.get("/admin/model-performance").status_code == 401

        # 3. Demo explain executes real model inference on Strong vs Low Credit profiles
        strong_res = client.post("/demo/explain", json=profiles[0]["data"])
        assert strong_res.status_code == 200, strong_res.text
        strong_body = strong_res.json()
        assert strong_body["demo_mode"] is True
        assert strong_body["history_id"] is None
        assert strong_body["prediction"] == "Approved"
        assert strong_body["explanation"]["shap_available"] is True
        assert strong_body["personalized_analysis"] is not None

        low_res = client.post("/demo/explain", json=profiles[2]["data"])
        assert low_res.status_code == 200, low_res.text
        low_body = low_res.json()
        assert low_body["prediction"] == "Rejected"
        assert low_body["approval_probability"] < strong_body["approval_probability"]

        # 4. Demo simulate matches direct inference and adds no DB records
        sim_res = client.post(
            "/demo/simulate",
            json={
                "original": profiles[2]["data"],
                "simulated": {
                    **profiles[2]["data"],
                    "cibil_score": 820,
                    "loan_amount": 1500000,
                },
            },
        )
        assert sim_res.status_code == 200
        sim_body = sim_res.json()
        assert sim_body["demo_mode"] is True
        assert sim_body["probability_difference"] > 0
        assert sim_body["status_changed"] is True

    db = SessionLocal()
    try:
        count_after = db.query(PredictionHistory).count()
    finally:
        db.close()

    assert count_after == count_before
