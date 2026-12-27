"""Phase 15 & 16: Independent Endpoint-Wise API, RBAC, Privacy & Error Handling Audit Tests."""

import json
from pathlib import Path
from fastapi.testclient import TestClient

from backend.demo_router import SYNTHETIC_DEMO_PROFILES, demo_rate_limiter
from backend.main import app


def test_audit_public_health_validation_config_and_demo_endpoints():
    demo_rate_limiter._buckets.clear()
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["model_available"] is True

        vc = client.get("/validation-config")
        assert vc.status_code == 200
        assert "fields" in vc.json()

        prof = client.get("/demo/profiles")
        assert prof.status_code == 200
        assert len(prof.json()["profiles"]) == 5

        res_exp = client.post("/demo/explain", json=SYNTHETIC_DEMO_PROFILES[0]["data"])
        assert res_exp.status_code == 200
        body = res_exp.json()
        assert body["history_id"] is None
        assert "password" not in json.dumps(body).lower()

        # Invalid payload on /demo/explain triggers standardized HTTP 422 without leaking tracebacks
        bad = client.post("/demo/explain", json={**SYNTHETIC_DEMO_PROFILES[0]["data"], "income_annum": 59999})
        assert bad.status_code == 422
        assert "traceback" not in bad.text.lower()
        assert bad.json()["error_code"] == "VALIDATION_ERROR"


def test_audit_protected_and_admin_endpoints_reject_unauthenticated():
    with TestClient(app) as client:
        for method, path in [
            ("GET", "/auth/me"),
            ("GET", "/history"),
            ("GET", "/analytics"),
            ("GET", "/fairness"),
            ("GET", "/admin/users"),
            ("GET", "/admin/model-performance"),
            ("POST", "/predict"),
            ("POST", "/explain"),
            ("POST", "/simulate"),
        ]:
            res = client.request(method, path)
            expected = {401, 403} if method == "POST" else {401}
            assert res.status_code in expected, f"{method} {path} returned {res.status_code}"
