"""Permanent regression tests for BUG-002 through BUG-008 fixes."""

import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import joblib
import numpy as np
import pandas as pd

os.environ.setdefault("JWT_SECRET_KEY", "test-post-fix-regressions-secret-key-2026")

from backend.explanation_service import explain_loan
from backend.ml.calibration import unwrap_base_estimator
from backend.ml.preprocessing import RAW_FEATURE_COLUMNS, transform_to_dataframe
from backend.ml.registry import load_active_model_bundle, load_model_bundle
from backend.validation import analyze_financial_consistency
import backend.database as db_module
import backend.main as backend_main

BASE_DIR = Path(__file__).resolve().parent.parent


def _make_isolated_client():
    tmpdir = TemporaryDirectory()
    db_path = Path(tmpdir.name) / "regression_test.db"
    engine = db_module.sa_create_engine_for_tests(db_path) if hasattr(db_module, "sa_create_engine_for_tests") else None
    return tmpdir, db_path, engine


def test_bug002_v2_rollback_compatibility():
    test_csv = BASE_DIR / "dataset" / "splits_v2" / "original_test.csv"
    df_sample = pd.read_csv(test_csv).head(25)
    y_true = (
        df_sample["loan_status"].astype(str).str.strip().str.lower() == "approved"
    ).astype(int).values

    m2, p2, meta2, _ = load_model_bundle("v2.0.0")
    assert meta2["version"] == "v2.0.0"

    # Both v2 schema (with luxury_assets_value) and v3 schema (without) must transform cleanly
    x_v2 = p2.transform(df_sample[RAW_FEATURE_COLUMNS + ["luxury_assets_value"]])
    assert x_v2.shape == (25, 20)
    preds = (m2.predict_proba(x_v2)[:, 1] >= 0.5).astype(int)
    assert np.array_equal(preds, y_true)

    x_v3_shape = p2.transform(df_sample[RAW_FEATURE_COLUMNS])
    assert x_v3_shape.shape == (25, 20)

    # Direct joblib unpickling must also succeed cleanly
    direct_prep = joblib.load(BASE_DIR / "models" / "v2_0_0" / "preprocessor.joblib")
    x_direct = direct_prep.transform(df_sample[RAW_FEATURE_COLUMNS + ["luxury_assets_value"]])
    assert x_direct.shape == (25, 20)


def test_bug003_v3_inference_single_thread_and_parity():
    m3, p3, meta3, _ = load_active_model_bundle()
    assert meta3["version"] == "v3.0.0"
    base = unwrap_base_estimator(m3)
    assert getattr(base, "n_jobs", None) == 1

    raw_model = joblib.load(BASE_DIR / "models" / "v3_0_0" / "model.joblib")
    df_sample = pd.read_csv(BASE_DIR / "dataset" / "splits_v2" / "original_test.csv").head(25)
    x_df = transform_to_dataframe(p3, df_sample[RAW_FEATURE_COLUMNS])

    probs_serving = m3.predict_proba(x_df)[:, 1]
    probs_raw = raw_model.predict_proba(x_df)[:, 1]
    assert np.max(np.abs(probs_serving - probs_raw)) < 1e-12


def test_bug004_auth_session_no_401_and_strict_me():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    async def _run():
        with TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "auth_session_reg.db"
            engine = create_engine(
                f"sqlite:///{db_file.as_posix()}",
                connect_args={"check_same_thread": False},
            )
            TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
            db_module.Base.metadata.create_all(bind=engine)

            def override_get_db():
                session = TestingSession()
                try:
                    yield session
                finally:
                    session.close()

            backend_main.app.dependency_overrides[db_module.get_db] = override_get_db
            try:
                transport = httpx.ASGITransport(app=backend_main.app)
                async with httpx.AsyncClient(
                    transport=transport, base_url="http://testserver"
                ) as client:
                    # 1. Anonymous /auth/session must return 200 without 401 console error
                    sess_anon = await client.get("/auth/session")
                    assert sess_anon.status_code == 200
                    assert sess_anon.json()["authenticated"] is False
                    assert sess_anon.json()["user"] is None

                    # 2. Anonymous /auth/me must remain strict 401
                    me_anon = await client.get("/auth/me")
                    assert me_anon.status_code == 401

                    # 3. Authenticated /auth/session returns authenticated user + csrf
                    reg = await client.post(
                        "/auth/register",
                        json={
                            "full_name": "Session Probe User",
                            "email": "sessionprobe@regtest.loanwise.ai",
                            "password": "Password#2026!",
                            "confirm_password": "Password#2026!",
                            "terms_accepted": True,
                        },
                    )
                    assert reg.status_code == 201
                    sess_auth = await client.get("/auth/session")
                    assert sess_auth.status_code == 200
                    payload = sess_auth.json()
                    assert payload["authenticated"] is True
                    assert payload["user"]["email"] == "sessionprobe@regtest.loanwise.ai"
                    assert payload["csrf_token"]
            finally:
                backend_main.app.dependency_overrides.clear()
                engine.dispose()

    asyncio.run(_run())


def test_bug005_lime_fidelity_score_and_warning():
    sample = {
        "education": "Graduate",
        "self_employed": "No",
        "no_of_dependents": 1,
        "income_annum": 1800000,
        "loan_amount": 3500000,
        "loan_term": 10,
        "cibil_score": 560,
        "residential_assets_value": 2000000,
        "commercial_assets_value": 500000,
        "bank_asset_value": 800000,
    }
    x_df = backend_main.prepare_input(sample)
    expl = explain_loan(
        backend_main.model,
        x_df.values,
        raw_data=sample,
        prepare_input_fn=backend_main.prepare_input,
    )
    assert expl["lime_available"] is True
    assert isinstance(expl["lime_r2"], float)
    assert expl["lime_fidelity_warning"] is (expl["lime_r2"] < 0.50)


def test_bug006_cibil_boundary_and_ood_warnings():
    boundary_payload = {
        "education": "Graduate",
        "self_employed": "No",
        "no_of_dependents": 1,
        "income_annum": 2400000,
        "loan_amount": 45000000,
        "loan_term": 10,
        "cibil_score": 560,
        "residential_assets_value": 5000000,
        "commercial_assets_value": 1000000,
        "bank_asset_value": 1000000,
    }
    consistency = analyze_financial_consistency(
        boundary_payload,
        reference_stats=backend_main.reference_stats,
    )
    warnings_joined = " ".join(consistency["model_reliability_warnings"]).lower()
    assert "550" in warnings_joined
    assert "exceeds the training dataset range" in warnings_joined


def test_bug008_legacy_dead_files_removed():
    removed = [
        BASE_DIR / "backend" / "preprocess.py",
        BASE_DIR / "backend" / "train_models.py",
        BASE_DIR / "backend" / "explain.py",
        BASE_DIR / "backend" / "fairness.py",
        BASE_DIR / "frontend" / ".env.txt",
        BASE_DIR / "frontend" / "api.js.txt",
    ]
    for path in removed:
        assert not path.exists(), f"Legacy file should be removed: {path}"
