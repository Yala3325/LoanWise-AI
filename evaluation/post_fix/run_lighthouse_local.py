"""Run local Google Lighthouse audit against built Vite preview (/login & /demo)."""

import json
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
POST_FIX_DIR = BASE_DIR / "evaluation" / "post_fix"
LIGHTHOUSE_BIN = Path(
    r"C:\Users\gurut\.gemini\antigravity\brain\574aed89-91b8-475d-8b41-59bfbbd117c7\scratch\lighthouse\node_modules\.bin\lighthouse.cmd"
)


def _wait(url: str, timeout: float = 30.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status < 500:
                    return
        except Exception:
            time.sleep(0.4)
    raise RuntimeError(f"Timeout waiting for {url}")


def main():
    db_file = POST_FIX_DIR / "lh_temp.db"
    if db_file.exists():
        db_file.unlink()

    env_be = os.environ.copy()
    env_be["DATABASE_URL"] = f"sqlite:///{db_file.as_posix()}"
    env_be["JWT_SECRET_KEY"] = "lighthouse-local-secret-2026"
    env_be["CORS_ORIGINS"] = "http://127.0.0.1:4179,http://localhost:4179"
    env_be["FRONTEND_URL"] = "http://127.0.0.1:4179"

    uvicorn_exe = BASE_DIR / "venv" / "Scripts" / "uvicorn.exe"
    node_exe = shutil.which("node") or "node"
    vite_js = BASE_DIR / "frontend" / "node_modules" / "vite" / "bin" / "vite.js"

    be_proc = subprocess.Popen(
        [str(uvicorn_exe), "backend.main:app", "--host", "127.0.0.1", "--port", "8013"],
        cwd=str(BASE_DIR),
        env=env_be,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    fe_proc = subprocess.Popen(
        [node_exe, str(vite_js), "preview", "--host", "127.0.0.1", "--port", "4179", "--strictPort"],
        cwd=str(BASE_DIR / "frontend"),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    edge_exe = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    if not Path(edge_exe).exists():
        edge_exe = r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"

    results = {}
    try:
        _wait("http://127.0.0.1:8013/health")
        _wait("http://127.0.0.1:4179/")

        env_lh = os.environ.copy()
        if Path(edge_exe).exists():
            env_lh["CHROME_PATH"] = edge_exe

        for slug, path in [("login", "/login"), ("demo", "/demo")]:
            out_json = POST_FIX_DIR / f"lighthouse_{slug}.json"
            cmd = [
                str(LIGHTHOUSE_BIN),
                f"http://127.0.0.1:4179{path}",
                "--output=json",
                f"--output-path={out_json}",
                "--chrome-flags=--headless=new --no-sandbox --disable-gpu",
                "--quiet",
            ]
            proc = subprocess.run(cmd, env=env_lh, capture_output=True, text=True, timeout=90)
            if out_json.exists():
                lh_data = json.loads(out_json.read_text(encoding="utf-8"))
                cats = lh_data.get("categories", {})
                results[slug] = {
                    k: round(float(v["score"]) * 100, 1)
                    for k, v in cats.items()
                    if v and v.get("score") is not None
                }
            else:
                results[slug] = {"error": proc.stderr[-500:]}
    finally:
        for proc in (be_proc, fe_proc):
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
        if db_file.exists():
            try:
                db_file.unlink()
            except Exception:
                pass

    (POST_FIX_DIR / "lighthouse_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
