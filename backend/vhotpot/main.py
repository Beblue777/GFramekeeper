"""Framekeep Python worker entrypoint.

Behavior on launch:
- Opens saved Default catalogue immediately.
- NEVER triggers folder scans, face scans, catalogue analysis, or model downloads on startup.
- Restores the LAN companion HTTPS listener ONLY if remote access was explicitly left ON.
- Cleanly stops the LAN listener on shutdown while preserving the saved remote preference.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
from pathlib import Path
from typing import Optional

import uvicorn

from . import APP_NAME, APP_VERSION
from .api import VHotpotRuntime


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=f"{APP_NAME} {APP_VERSION} backend worker")
    parser.add_argument("--host", default="127.0.0.1", help="Local IPC bind host")
    parser.add_argument("--port", type=int, default=int(os.environ.get("VHOTPOT_PORT") or os.environ.get("FRAMEKEEP_PORT") or "18421"), help="Local IPC bind port")
    parser.add_argument("--data-dir", default=os.environ.get("VHOTPOT_DATA_DIR") or os.environ.get("FRAMEKEEP_DATA_DIR"), help="Data directory override")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir).resolve() if args.data_dir else None
    rt = VHotpotRuntime(data_dir=data_dir)
    rt.config_store.config.last_local_port = args.port
    rt.config_store.save()

    # 0.15.2: Restore explicitly enabled companion listener independently of scanning
    lan_status = rt.lan_server.restore_on_startup()
    print(
        f"[{APP_NAME} {APP_VERSION}] Local IPC ready at http://{args.host}:{args.port} | "
        f"Profile=default | RemoteEnabled={lan_status['enabled_pref']} | RemoteRunning={lan_status['running']}",
        flush=True,
    )
    if lan_status.get("last_error"):
        print(f"[{APP_NAME}] Recoverable LAN listener notice: {lan_status['last_error']}", flush=True)

    def _handle_sig(_signum: int, _frame: object) -> None:
        rt.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    try:
        uvicorn.run(
            rt.app,
            host=args.host,
            port=args.port,
            log_level="warning",
            access_log=False,
        )
    finally:
        rt.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
