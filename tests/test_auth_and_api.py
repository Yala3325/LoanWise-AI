import asyncio
import re
import smtplib
from unittest.mock import patch

import httpx
import pytest
from sqlalchemy import inspect

from backend.auth.security import auth_rate_limiter, hash_password, verify_password
from backend.config import settings
from backend.database import (
    PredictionHistory,
    PredictionOwnership,
    SessionLocal,
    User,
    create_database,
    engine,
)
from backend.main import app
from backend.seed_admin import ensure_initial_admin


@pytest.fixture(autouse=True)
def clean_auth_state():
    """Keep test users/tokens isolated without touching pre-existing prediction_history rows."""
    create_database()
    auth_rate_limiter._buckets.clear()
    yield
    db = SessionLocal()
    try:
        test_users = db.query(User).filter(User.email.like("%@test.loanwise.ai")).all()
        test_user_ids = [u.id for u in test_users]
        if test_user_ids:
            owned_pred_ids = [
                row.prediction_id
                for row in db.query(PredictionOwnership)
                .filter(PredictionOwnership.user_id.in_(test_user_ids))
                .all()
            ]
            if owned_pred_ids:
                db.query(PredictionHistory).filter(
                    PredictionHistory.id.in_(owned_pred_ids)
                ).delete(synchronize_session=False)
            for user in test_users:
                db.delete(user)
            db.commit()
    finally:
        db.close()


def _make_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    )


async def _register_user(
    client: httpx.AsyncClient,
    email: str,
    full_name: str = "Test User",
    password: str = "Str0ng!Pass123",
):
    return await client.post(
        "/auth/register",
        json={
            "full_name": full_name,
            "email": email,
            "password": password,
            "confirm_password": password,
            "terms_accepted": True,
        },
    )


def test_password_hashing_uses_argon2():
    raw = "MyS3cure!Pass99"
    hashed = hash_password(raw)
    assert hashed.startswith("$argon2id$")
    assert raw not in hashed
    assert verify_password(hashed, raw) is True
    assert verify_password(hashed, "WrongPass!1") is False


def test_existing_prediction_history_schema_untouched():
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    assert {
        "prediction_history",
        "users",
        "refresh_tokens",
        "password_reset_tokens",
        "prediction_ownership",
    }.issubset(tables)
    cols = {c["name"] for c in inspector.get_columns("prediction_history")}
    assert "user_id" not in cols


def test_protected_routes_require_authentication():
    async def _run():
        async with _make_client() as client:
            assert (await client.get("/health")).status_code == 200
            assert (await client.get("/auth/me")).status_code == 401
            assert (await client.get("/history")).status_code == 401
            assert (await client.get("/analytics")).status_code == 401
            assert (await client.get("/fairness")).status_code == 401
            assert (await client.get("/admin/users")).status_code == 401
            assert (await client.post("/predict", json={})).status_code in (401, 403)

    asyncio.run(_run())


def test_registration_duplicate_and_role_enforcement():
    async def _run():
        async with _make_client() as client:
            res = await _register_user(client, "alice@test.loanwise.ai", "Alice Tester")
            assert res.status_code == 201
            body = res.json()
            assert body["user"]["email"] == "alice@test.loanwise.ai"
            assert body["user"]["role"] == "user"
            assert "password_hash" not in body["user"]
            assert body["csrf_token"]

            # Attempt registration passing role="admin" -> still must be "user"
            res2 = await client.post(
                "/auth/register",
                json={
                    "full_name": "Bob Tester",
                    "email": "bob@test.loanwise.ai",
                    "password": "Str0ng!Pass123",
                    "confirm_password": "Str0ng!Pass123",
                    "terms_accepted": True,
                    "role": "admin",
                },
            )
            assert res2.status_code == 201
            assert res2.json()["user"]["role"] == "user"

            # Duplicate email rejected with 409
            dup = await _register_user(client, "alice@test.loanwise.ai", "Alice Dup")
            assert dup.status_code == 409

    asyncio.run(_run())


def test_login_invalid_csrf_refresh_rotation_and_logout():
    async def _run():
        async with _make_client() as client:
            reg = await _register_user(client, "charlie@test.loanwise.ai", "Charlie Tester")
            assert reg.status_code == 201

            # Invalid login
            bad = await client.post(
                "/auth/login",
                json={
                    "email": "charlie@test.loanwise.ai",
                    "password": "WrongPassword!1",
                    "remember_me": False,
                },
            )
            assert bad.status_code == 401

            # Valid login with remember_me
            good = await client.post(
                "/auth/login",
                json={
                    "email": "charlie@test.loanwise.ai",
                    "password": "Str0ng!Pass123",
                    "remember_me": True,
                },
            )
            assert good.status_code == 200
            csrf1 = good.json()["csrf_token"]
            old_refresh = client.cookies.get(settings.REFRESH_COOKIE_NAME)
            assert old_refresh

            # Refresh without CSRF header fails with 403
            no_csrf = await client.post("/auth/refresh")
            assert no_csrf.status_code == 403

            # Refresh with CSRF succeeds & rotates token
            refreshed = await client.post(
                "/auth/refresh",
                headers={"X-CSRF-Token": csrf1},
            )
            assert refreshed.status_code == 200
            csrf2 = refreshed.json()["csrf_token"]
            new_refresh = client.cookies.get(settings.REFRESH_COOKIE_NAME)
            assert new_refresh and new_refresh != old_refresh

            # Reuse of old refresh token triggers family revocation (401)
            async with _make_client() as replay_client:
                replay = await replay_client.post(
                    "/auth/refresh",
                    headers={
                        "X-CSRF-Token": csrf2,
                        "Cookie": (
                            f"{settings.REFRESH_COOKIE_NAME}={old_refresh}; "
                            f"{settings.CSRF_COOKIE_NAME}={csrf2}"
                        ),
                    },
                )
                assert replay.status_code == 401

            # Re-login and test logout
            good2 = await client.post(
                "/auth/login",
                json={
                    "email": "charlie@test.loanwise.ai",
                    "password": "Str0ng!Pass123",
                    "remember_me": False,
                },
            )
            assert good2.status_code == 200
            csrf3 = good2.json()["csrf_token"]
            out = await client.post(
                "/auth/logout",
                headers={"X-CSRF-Token": csrf3},
            )
            assert out.status_code == 200
            assert (await client.get("/auth/me")).status_code == 401

    asyncio.run(_run())


def test_login_rate_limiting():
    async def _run():
        async with _make_client() as client:
            await _register_user(client, "ratelimit@test.loanwise.ai")
            for _ in range(settings.LOGIN_RATE_LIMIT_MAX):
                resp = await client.post(
                    "/auth/login",
                    json={
                        "email": "ratelimit@test.loanwise.ai",
                        "password": "Wrong!123",
                        "remember_me": False,
                    },
                )
                assert resp.status_code == 401

            blocked = await client.post(
                "/auth/login",
                json={
                    "email": "ratelimit@test.loanwise.ai",
                    "password": "Wrong!123",
                    "remember_me": False,
                },
            )
            assert blocked.status_code == 429

    asyncio.run(_run())


def test_predictions_xai_and_user_isolation_and_admin_permissions():
    sample_loan = {
        "no_of_dependents": 0,
        "education": "Graduate",
        "self_employed": "No",
        "income_annum": 5000000,
        "loan_amount": 10000000,
        "loan_term": 10,
        "cibil_score": 780,
        "residential_assets_value": 5000000,
        "commercial_assets_value": 2500000,
        "luxury_assets_value": 5000000,
        "bank_asset_value": 3000000,
    }

    async def _run():
        async with _make_client() as client_a, _make_client() as client_b, _make_client() as admin_client:
            reg_a = await _register_user(client_a, "usera@test.loanwise.ai", "User A")
            csrf_a = reg_a.json()["csrf_token"]

            reg_b = await _register_user(client_b, "userb@test.loanwise.ai", "User B")

            # User A runs /explain (prediction + SHAP + LIME)
            exp_resp = await client_a.post(
                "/explain",
                json=sample_loan,
                headers={"X-CSRF-Token": csrf_a},
            )
            assert exp_resp.status_code == 200
            exp_data = exp_resp.json()
            assert exp_data["prediction"] in ("Approved", "Rejected")
            assert len(exp_data["explanation"]["shap_explanation"]) > 0
            assert len(exp_data["explanation"]["lime_explanation"]) > 0
            pred_id_a = exp_data["history_id"]

            # User A sees their record in /history
            hist_a = (await client_a.get("/history")).json()
            assert any(r["id"] == pred_id_a for r in hist_a["history"])
            assert (await client_a.get(f"/history/{pred_id_a}")).status_code == 200

            # User B CANNOT see User A's record in /history and gets 403 on /history/{id}
            hist_b = (await client_b.get("/history")).json()
            assert all(r["id"] != pred_id_a for r in hist_b["history"])
            assert (await client_b.get(f"/history/{pred_id_a}")).status_code == 403

            # Normal user cannot access /admin/users
            assert (await client_a.get("/admin/users")).status_code == 403

            # Controlled environment-based admin setup
            with patch.object(settings, "INITIAL_ADMIN_EMAIL", "admin@test.loanwise.ai"), \
                 patch.object(settings, "INITIAL_ADMIN_PASSWORD", "Adm1n!Secret99"), \
                 patch.object(settings, "INITIAL_ADMIN_NAME", "Admin Tester"):
                assert ensure_initial_admin() is True

            adm_login = await admin_client.post(
                "/auth/login",
                json={
                    "email": "admin@test.loanwise.ai",
                    "password": "Adm1n!Secret99",
                    "remember_me": False,
                },
            )
            assert adm_login.status_code == 200
            adm_csrf = adm_login.json()["csrf_token"]
            assert adm_login.json()["user"]["role"] == "admin"

            # Admin sees all users & can view User A's history record & fairness
            users_resp = await admin_client.get("/admin/users")
            assert users_resp.status_code == 200
            assert any(u["email"] == "usera@test.loanwise.ai" for u in users_resp.json())
            assert (await admin_client.get(f"/history/{pred_id_a}")).status_code == 200
            assert (await admin_client.get("/fairness")).status_code == 200

            # Admin can deactivate User B (and User B loses access)
            user_b_id = reg_b.json()["user"]["id"]
            deact = await admin_client.patch(
                f"/admin/users/{user_b_id}/status",
                json={"is_active": False},
                headers={"X-CSRF-Token": adm_csrf},
            )
            assert deact.status_code == 200
            assert (await client_b.get("/auth/me")).status_code == 403

            react = await admin_client.patch(
                f"/admin/users/{user_b_id}/status",
                json={"is_active": True},
                headers={"X-CSRF-Token": adm_csrf},
            )
            assert react.status_code == 200

    asyncio.run(_run())


def test_forgot_and_reset_password_real_smtp_flow():
    sent_messages = []

    class FakeSMTP:
        def __init__(self, host, port, timeout=15):
            self.host = host
            self.port = port

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def starttls(self):
            pass

        def login(self, user, pwd):
            pass

        def send_message(self, msg):
            sent_messages.append(msg)

    async def _run():
        async with _make_client() as client:
            await _register_user(client, "reset@test.loanwise.ai", "Reset User")

            # Without email configured -> must NOT fake success (returns 503)
            with patch.object(settings, "RESEND_API_KEY", ""), \
                 patch.object(settings, "SMTP_HOST", ""), \
                 patch.object(settings, "EMAIL_FROM", ""):
                unconf = await client.post(
                    "/auth/forgot-password",
                    json={"email": "reset@test.loanwise.ai"},
                )
                assert unconf.status_code == 503

            # With SMTP configured -> sends real email containing single-use token
            with patch.object(settings, "SMTP_HOST", "smtp.example.com"), \
                 patch.object(settings, "EMAIL_FROM", "no-reply@loanwise.ai"), \
                 patch.object(smtplib, "SMTP", FakeSMTP):
                req = await client.post(
                    "/auth/forgot-password",
                    json={"email": "reset@test.loanwise.ai"},
                )
                assert req.status_code == 200
                assert len(sent_messages) == 1

            body_text = sent_messages[0].get_body(preferencelist=("plain",)).get_content()
            match = re.search(r"token=([A-Za-z0-9_\-%.]+)", body_text)
            assert match is not None
            raw_token = match.group(1)

            reset_res = await client.post(
                "/auth/reset-password",
                json={
                    "token": raw_token,
                    "password": "NewStr0ng!Password",
                    "confirm_password": "NewStr0ng!Password",
                },
            )
            assert reset_res.status_code == 200

            # Reusing same token fails
            reuse_res = await client.post(
                "/auth/reset-password",
                json={
                    "token": raw_token,
                    "password": "Another!Password1",
                    "confirm_password": "Another!Password1",
                },
            )
            assert reuse_res.status_code == 400

            # Old password fails, new password succeeds
            old_login = await client.post(
                "/auth/login",
                json={
                    "email": "reset@test.loanwise.ai",
                    "password": "Str0ng!Pass123",
                    "remember_me": False,
                },
            )
            assert old_login.status_code == 401

            new_login = await client.post(
                "/auth/login",
                json={
                    "email": "reset@test.loanwise.ai",
                    "password": "NewStr0ng!Password",
                    "remember_me": False,
                },
            )
            assert new_login.status_code == 200

    asyncio.run(_run())
