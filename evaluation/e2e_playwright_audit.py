"""Phase 14 & 17: Real Headless Edge Playwright E2E, Responsive Viewport, Accessibility & PDF Download Audit."""

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "evaluation" / "results"
SCREENSHOTS_DIR = BASE_DIR / "evaluation" / "screenshots"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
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
    audit_db_path = RESULTS_DIR / f"audit_e2e_{run_uid}.db"
    if audit_db_path.exists():
        audit_db_path.unlink()

    env_be = os.environ.copy()
    env_be["DATABASE_URL"] = f"sqlite:///{audit_db_path.as_posix()}"
    env_be["JWT_SECRET_KEY"] = "audit-local-jwt-secret-key-2026-verify"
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
    checks = {}
    responsive_report = []

    try:
        if not _wait_for_url("http://127.0.0.1:8012/health", 35):
            raise RuntimeError("Audit FastAPI server failed to start on :8012")
        if not _wait_for_url("http://127.0.0.1:5179/", 35):
            raise RuntimeError("Audit Vite dev server failed to start on :5179")

        p = sync_playwright().start()
        browser = p.chromium.launch(headless=True, channel="msedge")
        context = browser.new_context(viewport={"width": 1366, "height": 900}, accept_downloads=True)
        page = context.new_page()

        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        # 1. Login Page + Try Live Demo button + Dashboard Preview
        page.goto("http://127.0.0.1:5179/login", wait_until="networkidle")
        page.screenshot(path=str(SCREENSHOTS_DIR / "01_login_page.png"), full_page=True)
        checks["login_page_loaded"] = page.get_by_text("Try Live Demo").first.is_visible()

        # 2. Guest Demo Mode -> 5-Step Wizard -> Predict -> SHAP/LIME/Suggestions/WhatIf/EMI/Stress/PDF
        page.get_by_text("Try Live Demo").first.click()
        page.wait_for_url("**/demo", timeout=15000)
        page.get_by_text("Strong Credit Profile").first.wait_for(timeout=15000)
        checks["guest_demo_profiles_loaded"] = page.get_by_text("Strong Credit Profile").first.is_visible()
        page.screenshot(path=str(SCREENSHOTS_DIR / "02_guest_demo_step1.png"))

        # Step through 1 -> 2 -> 3 -> 4 -> Predict
        page.get_by_role("button", name="Next Step").click()
        page.get_by_role("button", name="Next Step").click()
        page.get_by_role("button", name="Next Step").click()
        page.wait_for_timeout(400)
        page.screenshot(path=str(SCREENSHOTS_DIR / "03_wizard_step4_review.png"))

        # Check if DOM button type swap auto-submitted Step 4 into Analyzing/Step 5 (genuine frontend bug)
        predict_btn = page.get_by_role("button", name="Predict Loan Approval")
        if predict_btn.count() > 0 and predict_btn.first.is_visible():
            checks["wizard_step4_review_pause_ok"] = True
            predict_btn.first.scroll_into_view_if_needed()
            predict_btn.first.click()
        else:
            checks["wizard_step4_review_pause_ok"] = False
            checks["wizard_step3_auto_submit_bug_reproduced"] = True

        page.wait_for_selector("text=Loan Prediction Result", timeout=35000)
        checks["demo_prediction_rendered"] = (
            page.get_by_text("High Data Support").first.is_visible()
            or page.get_by_text("Limited Data Support").first.is_visible()
        )
        checks["shap_waterfall_rendered"] = page.get_by_text("SHAP Cumulative Waterfall Progression").first.is_visible()
        checks["shap_lime_comparison_rendered"] = page.get_by_text("SHAP vs. LIME Consistency Comparison").first.is_visible()
        checks["personalized_suggestions_rendered"] = page.get_by_text("Personalized Suggestions & Improvement Analysis").first.is_visible()
        checks["emi_calculator_rendered"] = page.get_by_text("EMI & Loan Affordability Calculator").first.is_visible()
        checks["stress_simulator_rendered"] = page.get_by_text("Financial Stress Analysis Simulator").first.is_visible()

        page.screenshot(path=str(SCREENSHOTS_DIR / "04_results_overview.png"))

        # Run Interactive What-If Simulation in Guest Demo
        sim_btn = page.get_by_role("button", name="Simulate Prediction")
        sim_btn.scroll_into_view_if_needed()
        sim_btn.click()
        page.wait_for_selector("text=Updated Prediction Status", timeout=20000)
        checks["what_if_simulation_works"] = True

        # Trigger PDF Download (capture download or surface any DownloadReport error cleanly)
        dl_btn = page.get_by_role("button", name="Download PDF Report")
        dl_btn.scroll_into_view_if_needed()
        try:
            with page.expect_download(timeout=15000) as dl_info:
                dl_btn.click()
            download = dl_info.value
            pdf_dest = RESULTS_DIR / download.suggested_filename
            download.save_as(str(pdf_dest))
            checks["pdf_download_ok"] = True
            checks["pdf_downloaded_filename"] = download.suggested_filename
            checks["pdf_downloaded_bytes"] = pdf_dest.stat().st_size if pdf_dest.exists() else 0
        except Exception as dl_exc:
            checks["pdf_download_ok"] = False
            checks["pdf_download_error"] = str(dl_exc).splitlines()[0]
            alerts = [el.inner_text() for el in page.locator("[role='alert']").all()]
            checks["pdf_ui_alerts_observed"] = alerts
            page.screenshot(path=str(SCREENSHOTS_DIR / "04b_pdf_failure_state.png"))

        # 3. Responsive Viewport Audit on /demo across 320, 375, 400, 768, 1024, 1366, 1920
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
            if vw in (320, 375, 768, 1920):
                page.screenshot(path=str(SCREENSHOTS_DIR / f"05_responsive_{vw}px.png"))

        page.set_viewport_size({"width": 1366, "height": 900})

        # 4. Authenticated Flow: Register -> Dashboard -> New Application -> History -> Fairness -> Logout
        page.goto("http://127.0.0.1:5179/register", wait_until="networkidle")
        page.fill("#register-name", "E2E Auditor")
        page.fill("#register-email", f"e2e_{run_uid}@e2e.loanwise.ai")
        page.fill("#register-password", "AuditPass#2026!")
        page.fill("#register-confirm", "AuditPass#2026!")
        page.locator("#terms-accepted").click()
        page.get_by_role("button", name="Create Account").click()
        try:
            page.wait_for_selector("text=Total Applications", timeout=20000)
            checks["registration_and_dashboard_ok"] = True
            page.screenshot(path=str(SCREENSHOTS_DIR / "06_authenticated_dashboard.png"))
        except Exception:
            page.screenshot(path=str(SCREENSHOTS_DIR / "06_register_debug.png"))
            raise

        # Check Fairness page
        page.get_by_role("button", name="Fairness Analysis").first.click()
        page.wait_for_selector("text=Fairness Disparity Summary", timeout=20000)
        checks["fairness_page_ok"] = page.get_by_text("Income Brackets").first.is_visible()
        page.screenshot(path=str(SCREENSHOTS_DIR / "07_fairness_page.png"))

        # Check History page
        page.get_by_role("button", name="Prediction History").first.click()
        page.wait_for_selector("text=All Prediction Records", timeout=15000)
        checks["history_page_ok"] = True

        # Logout & Sign in as seeded Admin -> Admin Model Performance Dashboard
        page.get_by_role("button", name="Sign Out").first.click()
        page.wait_for_selector("#login-email", timeout=15000)

        page.fill("#login-email", "auditadmin@e2e.loanwise.ai")
        page.fill("#login-password", "AuditAdmin#2026!")
        page.get_by_role("button", name="Sign In").click()
        try:
            page.get_by_role("button", name="Model Performance").first.wait_for(timeout=15000)
        except Exception:
            page.screenshot(path=str(SCREENSHOTS_DIR / "08_admin_login_debug.png"))
            raise

        page.get_by_role("button", name="Model Performance").first.click()
        page.wait_for_selector("text=Offline Validation", timeout=20000)
        checks["admin_model_performance_ok"] = page.get_by_text("ROC Curve").first.is_visible()
        page.screenshot(path=str(SCREENSHOTS_DIR / "08_admin_model_performance.png"))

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
        "console_errors_count": len(console_errors),
        "console_errors": console_errors[:10],
        "page_errors_count": len(page_errors),
        "page_errors": page_errors[:10],
    }
    (RESULTS_DIR / "e2e_playwright_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Playwright E2E audit complete -> e2e_playwright_audit.json & screenshots saved.")


if __name__ == "__main__":
    main()
