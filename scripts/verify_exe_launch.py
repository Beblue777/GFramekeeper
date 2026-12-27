"""Live smoke test launching the staged Windows GFramekeep.exe and verifying worker readiness."""
import os
import re
import socket
import subprocess
import time
from pathlib import Path
import httpx
import psutil

ROOT = Path(__file__).resolve().parent.parent
init_text = (ROOT / "backend" / "framekeep" / "__init__.py").read_text(encoding="utf-8")
m = re.search(r'APP_VERSION\s*=\s*"([^"]+)"', init_text)
expected_version = m.group(1) if m else "1.0.3"

with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.bind(("127.0.0.1", 0))
    port = int(s.getsockname()[1])

stage = ROOT / "packaging" / "staging" / f"GFramekeep-{expected_version}"
env = os.environ.copy()
env["FRAMEKEEP_DATA_DIR"] = str(ROOT / ".toolchains" / "test_exe_launch")
env["FRAMEKEEP_IPC_PORT"] = str(port)

p = subprocess.Popen([str(stage / "GFramekeep.exe")], cwd=str(stage), env=env)
ok = False
resp = None
try:
    deadline = time.time() + 15.0
    while time.time() < deadline:
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/api/health", timeout=1.0)
            if r.status_code == 200:
                resp = r.json()
                ok = True
                break
        except Exception:
            pass
        time.sleep(0.25)
finally:
    try:
        proc = psutil.Process(p.pid)
        for child in proc.children(recursive=True):
            child.kill()
        proc.kill()
    except Exception:
        p.kill()
    p.wait(timeout=5)

print("LIVE_EXE_WORKER_OK:", ok, "app=" + str(resp.get("app") if resp else None), "version=" + str(resp.get("version") if resp else None), resp.get("pc_session") if resp else None)
if not ok or not resp or resp.get("version") != expected_version or resp.get("app") != "GFramekeep":
    raise SystemExit(1)
