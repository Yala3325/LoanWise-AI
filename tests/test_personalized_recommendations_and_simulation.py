import asyncio
from unittest.mock import patch

import httpx
import pytest

import backend.main as backend_main
from backend.auth.security import auth_rate_limiter
from backend.counterfactual_engine import generate_counterfactual_scenarios
from backend.database import (
    PredictionHistory,
    PredictionOwnership,
    SessionLocal,
    User,
    create_database,
)
from backend.main import app, prepare_input, simulation_rate_limiter
from backend.recommendation_engine import (
    MANDATORY_DISCLAIMER,
    build_personalized_analysis,
)

APPROVED_PROFILE = {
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
}

REJECTED_PROFILE = {
    "no_of_dependents": 4,
    "education": "Not Graduate",
    "self_employed": "Yes",
    "income_annum": 1200000,
    "loan_amount": 18000000,
    "loan_term": 20,
    "cibil_score": 420,
    "residential_assets_value": 500000,
    "commercial_assets_value": 0,
    "bank_asset_value": 100000,
}


@pytest.fixture(autouse=True)
def clean_rec_test_state():
    create_database()
    auth_rate_limiter._buckets.clear()
    simulation_rate_limiter._buckets.clear()
    yield
    db = SessionLocal()
    try:
        test_users = (
            db.query(User).filter(User.email.like("%@rectest.loanwise.ai")).all()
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


async def _register_headers(client: httpx.AsyncClient, email: str) -> dict[str, str]:
    reg = await client.post(
        "/auth/register",
        json={
            "full_name": "Rec Tester",
            "email": email,
            "password": "Str0ng!Pass123",
            "confirm_password": "Str0ng!Pass123",
            "terms_accepted": True,
        },
    )
    assert reg.status_code == 201
    return {"X-CSRF-Token": reg.json()["csrf_token"]}


def test_approved_vs_rejected_profiles_produce_distinct_shap_backed_suggestions():
    async def _run():
        async with _make_client() as client:
            headers = await _register_headers(client, "profiles@rectest.loanwise.ai")

            res_app = await client.post("/explain", json=APPROVED_PROFILE, headers=headers)
            assert res_app.status_code == 200
            body_app = res_app.json()
            assert body_app["prediction"] == "Approved"
            pa_app = body_app["personalized_analysis"]
            assert pa_app is not None
            assert pa_app["disclaimer"] == MANDATORY_DISCLAIMER
            assert len(pa_app["financial_strengths"]) >= 1
            assert len(pa_app["recommendations"]) <= 5

            res_rej = await client.post("/explain", json=REJECTED_PROFILE, headers=headers)
            assert res_rej.status_code == 200
            body_rej = res_rej.json()
            assert body_rej["prediction"] == "Rejected"
            pa_rej = body_rej["personalized_analysis"]
            assert pa_rej is not None
            assert pa_rej["disclaimer"] == MANDATORY_DISCLAIMER
            assert len(pa_rej["key_improvements"]) >= 2
            assert 1 <= len(pa_rej["recommendations"]) <= 5

            # Profiles produce distinct titles/values and real counterfactuals for rejected profile
            app_titles = {item["title"] for item in pa_app["recommendations"]}
            rej_titles = {item["title"] for item in pa_rej["recommendations"]}
            assert app_titles != rej_titles
            assert pa_rej["beneficial_scenarios_found"] is True
            assert len(pa_rej["recommended_scenarios"]) >= 1

            for item in pa_rej["key_improvements"]:
                assert item["current_value"]
                assert item["reason"]
                assert item["priority"] in ("High", "Medium", "Low")
                assert item["actionable_suggestion"]

    asyncio.run(_run())


def test_simulation_matches_direct_model_inference_and_creates_no_history():
    async def _run():
        async with _make_client() as client:
            headers = await _register_headers(client, "sim@rectest.loanwise.ai")

            # Seed exactly one real prediction history row
            exp_res = await client.post("/explain", json=REJECTED_PROFILE, headers=headers)
            assert exp_res.status_code == 200
            initial_hist = (await client.get("/history", headers=headers)).json()
            initial_count = initial_hist["total_records"]
            assert initial_count == 1

            simulated_profile = {
                **REJECTED_PROFILE,
                "cibil_score": 780,
                "loan_amount": 3000000,
                "loan_term": 10,
            }

            sim_res = await client.post(
                "/simulate",
                json={"original": REJECTED_PROFILE, "simulated": simulated_profile},
                headers=headers,
            )
            assert sim_res.status_code == 200
            sim_body = sim_res.json()

            # Compare against direct model.predict_proba inference
            orig_direct = float(
                backend_main.model.predict_proba(prepare_input(REJECTED_PROFILE))[0][1]
            ) * 100.0
            sim_direct = float(
                backend_main.model.predict_proba(prepare_input(simulated_profile))[0][1]
            ) * 100.0

            assert sim_body["original"]["approval_probability"] == pytest.approx(
                round(orig_direct, 2), abs=0.01
            )
            assert sim_body["simulated"]["approval_probability"] == pytest.approx(
                round(sim_direct, 2), abs=0.01
            )
            assert sim_body["simulated"]["prediction"] == (
                "Approved" if sim_direct >= 50.0 else "Rejected"
            )
            assert sim_body["status_changed"] is True

            # Verify /recommend and /simulate did not create duplicate history rows
            rec_res = await client.post("/recommend", json=REJECTED_PROFILE, headers=headers)
            assert rec_res.status_code == 200
            after_hist = (await client.get("/history", headers=headers)).json()
            assert after_hist["total_records"] == initial_count

    asyncio.run(_run())


def test_no_beneficial_counterfactual_handled_gracefully():
    class FlatRejectedModel:
        def predict_proba(self, X):
            import numpy as np
            return np.tile([0.85, 0.15], (len(X), 1))

    res = generate_counterfactual_scenarios(
        model=FlatRejectedModel(),
        prepare_input_fn=prepare_input,
        original_data=REJECTED_PROFILE,
        reference_stats=backend_main.reference_stats,
    )
    assert res["beneficial_scenarios_found"] is False
    assert res["scenarios"] == []
    assert res["note"]


def test_missing_shap_and_recommendation_failure_preserve_prediction_and_handle_validation():
    # 1. Partial fallback when SHAP fails inside build_personalized_analysis
    processed_df = prepare_input(REJECTED_PROFILE)
    with patch(
        "backend.recommendation_engine.analyze_local_shap",
        side_effect=RuntimeError("SHAP unavailable"),
    ):
        partial = build_personalized_analysis(
            model=backend_main.model,
            prepare_input_fn=prepare_input,
            raw_data=REJECTED_PROFILE,
            processed_df=processed_df,
            feature_names=backend_main.ACTIVE_FEATURE_NAMES,
            approval_probability=41.7,
            prediction="Rejected",
            reference_stats=backend_main.reference_stats,
        )
        assert partial["analysis_status"] == "partial"
        assert partial["shap_summary"]["shap_available"] is False
        assert len(partial["key_improvements"]) >= 1
        assert partial["disclaimer"] == MANDATORY_DISCLAIMER

    async def _run():
        async with _make_client() as client:
            headers = await _register_headers(client, "resilience@rectest.loanwise.ai")

            # 2. If build_personalized_analysis raises, /explain still returns HTTP 200 prediction
            with patch(
                "backend.main.build_personalized_analysis",
                side_effect=RuntimeError("Recommendation crash"),
            ):
                res = await client.post("/explain", json=APPROVED_PROFILE, headers=headers)
                assert res.status_code == 200
                body = res.json()
                assert body["prediction"] == "Approved"
                assert body["personalized_analysis"] is None
                assert body["personalized_analysis_error"]

            # 3. Invalid simulation payload rejected with 422
            bad_sim = await client.post(
                "/simulate",
                json={
                    "original": REJECTED_PROFILE,
                    "simulated": {**REJECTED_PROFILE, "cibil_score": 250},
                },
                headers=headers,
            )
            assert bad_sim.status_code == 422

            # 4. Rate limit on excessive simulations returns 429
            simulation_rate_limiter._buckets.clear()
            for _ in range(60):
                ok_sim = await client.post(
                    "/simulate",
                    json={"original": REJECTED_PROFILE, "simulated": REJECTED_PROFILE},
                    headers=headers,
                )
                assert ok_sim.status_code == 200
            throttled = await client.post(
                "/simulate",
                json={"original": REJECTED_PROFILE, "simulated": REJECTED_PROFILE},
                headers=headers,
            )
            assert throttled.status_code == 429

    asyncio.run(_run())
