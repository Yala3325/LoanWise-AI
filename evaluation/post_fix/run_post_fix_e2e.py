"""Post-fix End-to-End Playwright verification, BUG-001/004/005/007 regressions, and 7-viewport check."""

import json
import os
import shutil
import subprocess
import time
import urllib.request
import uuid
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE_DIR = Path(__file__).resolve().parent.parent.parent
POST_FIX_DIR = BASE_DIR / "evaluation" / "post_fix"
SCREENSHOTS_DIR = POST_FIX_DIR / "screenshots"
POST_FIX_DIR.mkdir(parents=True, exist_ok=True)
SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

VIEWPORTS = [320, 375, 400, 768, 1024, 1366, 1920]


def _wait_for_url(url: str, timeout: float = 35.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status < 500:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def main():
    run_uid = uuid.uuid4().hex[:6]
    audit_db_path = POST_FIX_DIR / f"post_fix_e2e_{run_uid}.db"
    if audit_db_path.exists():
        audit_db_path.unlink()

    env_be = os.environ.copy()
    env_be["DATABASE_URL"] = f"sqlite:///{audit_db_path.as_posix()}"
    env_be["JWT_SECRET_KEY"] = "post-fix-local-jwt-secret-key-2026-verify"
    env_be["INITIAL_ADMIN_EMAIL"] = "auditadmin@e2e.loanwise.ai"
    env_be["INITIAL_ADMIN_PASSWORD"] = "AuditAdmin#2026!"
    env_be["INITIAL_ADMIN_NAME"] = "Audit Admin"
    env_be["CORS_ORIGINS"] = "http://127.0.0.1:5179,http://localhost:5179"
    env_be["FRONTEND_URL"] = "http://127.0.0.1:5179"

    uvicorn_exe = BASE_DIR / "venv" / "Scripts" / "uvicorn.exe"
    node_exe = shutil.which("node") or "node"
    vite_js = BASE_DIR / "frontend" / "node_modules" / "vite" / "bin" / "vite.js"

    be_proc = subprocess.Popen(
        [str(uvicorn_exe), "backend.main:app", "--host", "127.0.0.1", "--port", "8012"],
        cwd=str(BASE_DIR),
        env=env_be,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    env_fe = os.environ.copy()
    env_fe["VITE_API_URL"] = "http://127.0.0.1:8012"
    fe_proc = subprocess.Popen(
        [node_exe, str(vite_js), "--host", "127.0.0.1", "--port", "5179", "--strictPort"],
        cwd=str(BASE_DIR / "frontend"),
        env=env_fe,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    console_errors = []
    page_errors = []
    http_401_urls = []
    explain_requests = []
    checks = {}
    responsive_report = []

    try:
        if not _wait_for_url("http://127.0.0.1:8012/health", 35):
            raise RuntimeError("Post-fix FastAPI server failed to start on :8012")
        if not _wait_for_url("http://127.0.0.1:5179/", 35):
            raise RuntimeError("Post-fix Vite dev server failed to start on :5179")

        p = sync_playwright().start()
        browser = p.chromium.launch(headless=True, channel="msedge")
        context = browser.new_context(viewport={"width": 1366, "height": 900}, accept_downloads=True)
        page = context.new_page()

        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        page.on(
            "response",
            lambda res: http_401_urls.append(res.url) if res.status == 401 else None,
        )
        page.on(
            "request",
            lambda req: explain_requests.append(req.url)
            if ("/explain" in req.url and req.method == "POST")
            else None,
        )

        # 1. Login Page & BUG-004 Zero-401 session probe check
        page.goto("http://127.0.0.1:5179/login", wait_until="networkidle")
        page.screenshot(path=str(SCREENSHOTS_DIR / "01_login_page.png"), full_page=True)
        checks["login_page_loaded"] = page.get_by_text("Try Live Demo").first.is_visible()
        checks["bug004_login_zero_401"] = len(http_401_urls) == 0

        # 2. Guest Demo Mode -> BUG-001 Regression Test (Enter & Next buttons must NOT submit!)
        page.get_by_text("Try Live Demo").first.click()
        page.wait_for_url("**/demo", timeout=15000)
        page.get_by_text("Strong Credit Profile").first.wait_for(timeout=15000)
        checks["guest_demo_profiles_loaded"] = page.get_by_text("Strong Credit Profile").first.is_visible()
        checks["bug004_demo_zero_401"] = len(http_401_urls) == 0

        # Press Enter inside Step 1 dependents input: must advance to Step 2, not submit
        dep_input = page.locator("#field-no_of_dependents")
        dep_input.focus()
        dep_input.press("Enter")
        page.wait_for_selector("text=Step 2 of 5", timeout=5000)
        checks["bug001_enter_advances_step_not_submit"] = (
            len(explain_requests) == 0 and page.get_by_text("Step 2 of 5").first.is_visible()
        )

        # Step 2 -> 3 -> 4 via Next Step buttons
        page.get_by_role("button", name="Next Step").click()
        page.wait_for_selector("text=Step 3 of 5", timeout=5000)
        page.get_by_role("button", name="Next Step").click()
        page.wait_for_selector("text=Step 4 of 5", timeout=5000)
        page.wait_for_timeout(400)
        page.screenshot(path=str(SCREENSHOTS_DIR / "02_wizard_step4_review.png"))

        predict_btn = page.get_by_role("button", name="Predict Loan Approval")
        checks["bug001_step4_paused_zero_requests"] = (
            len(explain_requests) == 0
            and predict_btn.count() == 1
            and predict_btn.first.is_visible()
        )

        # Test Previous Step preserves values and stays non-submitting
        page.get_by_role("button", name="Previous Step").click()
        page.wait_for_selector("text=Step 3 of 5", timeout=5000)
        page.get_by_role("button", name="Next Step").click()
        page.wait_for_selector("text=Step 4 of 5", timeout=5000)
        checks["bug001_prev_next_preserved_zero_requests"] = len(explain_requests) == 0

        # Explicit final submission must fire exactly 1 request
        predict_btn = page.get_by_role("button", name="Predict Loan Approval")
        predict_btn.scroll_into_view_if_needed()
        predict_btn.click()

        page.wait_for_selector("text=Loan Prediction Result", timeout=35000)
        checks["bug001_single_submit_request"] = len(explain_requests) == 1
        checks["demo_prediction_rendered"] = (
            page.get_by_text("High Data Support").first.is_visible()
            or page.get_by_text("Limited Data Support").first.is_visible()
        )
        checks["shap_waterfall_rendered"] = page.get_by_text("SHAP Cumulative Waterfall Progression").first.is_visible()
        checks["shap_lime_comparison_rendered"] = page.get_by_text("SHAP vs. LIME Consistency Comparison").first.is_visible()
        checks["bug005_lime_fidelity_badge_visible"] = page.get_by_text("Local Fidelity R²:").first.is_visible()
        checks["personalized_suggestions_rendered"] = page.get_by_text("Personalized Suggestions & Improvement Analysis").first.is_visible()
        checks["emi_calculator_rendered"] = page.get_by_text("EMI & Loan Affordability Calculator").first.is_visible()
        checks["stress_simulator_rendered"] = page.get_by_text("Financial Stress Analysis Simulator").first.is_visible()
        page.screenshot(path=str(SCREENSHOTS_DIR / "03_results_step5.png"))

        # Interactive What-If Simulation
        sim_btn = page.get_by_role("button", name="Simulate Prediction")
        sim_btn.scroll_into_view_if_needed()
        sim_btn.click()
        page.wait_for_selector("text=Updated Prediction Status", timeout=20000)
        checks["what_if_simulation_works"] = True

        # BUG-007 PDF Download + size verification
        dl_btn = page.get_by_role("button", name="Download PDF Report")
        dl_btn.scroll_into_view_if_needed()
        with page.expect_download(timeout=20000) as dl_info:
            dl_btn.click()
        download = dl_info.value
        pdf_dest = POST_FIX_DIR / "sample_downloaded_report.pdf"
        download.save_as(str(pdf_dest))
        pdf_bytes = pdf_dest.stat().st_size if pdf_dest.exists() else 0
        checks["pdf_download_ok"] = pdf_bytes > 50000
        checks["pdf_downloaded_filename"] = download.suggested_filename
        checks["pdf_downloaded_bytes"] = pdf_bytes
        checks["bug007_pdf_optimized_under_1mb"] = 0 < pdf_bytes < 1_000_000

        # 3. 7-Viewport Responsive Check
        for vw in VIEWPORTS:
            page.set_viewport_size({"width": vw, "height": 850})
            page.wait_for_timeout(200)
            scroll_w = page.evaluate("document.documentElement.scrollWidth")
            inner_w = page.evaluate("window.innerWidth")
            overflow_px = max(0, int(scroll_w) - int(inner_w))
            responsive_report.append({
                "viewport_px": vw,
                "scroll_width": int(scroll_w),
                "inner_width": int(inner_w),
                "horizontal_overflow_px": overflow_px,
                "passed_no_overflow": overflow_px <= 2,
            })
            if vw in (320, 768, 1920):
                page.screenshot(path=str(SCREENSHOTS_DIR / f"04_responsive_{vw}px.png"))

        page.set_viewport_size({"width": 1366, "height": 900})

        # 4. Authenticated Flow: Register -> Dashboard -> Fairness -> History -> Logout -> Admin
        page.goto("http://127.0.0.1:5179/register", wait_until="networkidle")
        page.fill("#register-name", "PostFix E2E User")
        page.fill("#register-email", f"e2e_{run_uid}@postfix.loanwise.ai")
        page.fill("#register-password", "PostFixPass#2026!")
        page.fill("#register-confirm", "PostFixPass#2026!")
        page.locator("#terms-accepted").click()
        page.get_by_role("button", name="Create Account").click()
        page.wait_for_selector("text=Total Applications", timeout=20000)
        checks["registration_and_dashboard_ok"] = True
        page.screenshot(path=str(SCREENSHOTS_DIR / "05_authenticated_dashboard.png"))

        page.get_by_role("button", name="Fairness Analysis").first.click()
        page.wait_for_selector("text=Fairness Disparity Summary", timeout=20000)
        checks["fairness_page_ok"] = page.get_by_text("Income Brackets").first.is_visible()

        page.get_by_role("button", name="Prediction History").first.click()
        page.wait_for_selector("text=All Prediction Records", timeout=15000)
        checks["history_page_ok"] = True

        page.get_by_role("button", name="Sign Out").first.click()
        page.wait_for_selector("#login-email", timeout=15000)

        page.fill("#login-email", "auditadmin@e2e.loanwise.ai")
        page.fill("#login-password", "AuditAdmin#2026!")
        page.get_by_role("button", name="Sign In").click()
        page.get_by_role("button", name="Model Performance").first.wait_for(timeout=15000)
        page.get_by_role("button", name="Model Performance").first.click()
        page.wait_for_selector("text=Offline Validation", timeout=20000)
        checks["admin_model_performance_ok"] = page.get_by_text("ROC Curve").first.is_visible()
        page.screenshot(path=str(SCREENSHOTS_DIR / "06_admin_model_performance.png"))

        browser.close()
        p.stop()
    finally:
        for proc in (be_proc, fe_proc):
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
            else:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
        if audit_db_path.exists():
            try:
                audit_db_path.unlink()
            except Exception:
                pass

    report = {
        "browser": "Microsoft Edge (Headless via Playwright)",
        "checks": checks,
        "responsive_viewports": responsive_report,
        "http_401_urls_count": len(http_401_urls),
        "http_401_urls": http_401_urls,
        "console_errors_count": len(console_errors),
        "console_errors": console_errors[:10],
        "page_errors_count": len(page_errors),
        "page_errors": page_errors[:10],
        "explain_requests_triggered": explain_requests,
    }
    (POST_FIX_DIR / "e2e_post_fix.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
