"""Optional LAN HTTPS companion listener with TLS pinning and Bonjour/mDNS advertisement.

0.15.2 persistence contract:
- Brand-new installs and older installs without an explicit setting start OFF.
- Toggling ON/OFF saves immediately and atomically.
- If ON when quitting (or killed), relaunch restores the LAN listener on the saved adapter & port
  independently of any catalogue scanning.
- Quitting stops the listener cleanly while preserving `remote.enabled = True`.
- An unavailable adapter or occupied port leaves the local catalogue 100% usable and reports
  a clear, recoverable error.
"""

from __future__ import annotations

import ctypes
import ipaddress
import json
import os
import socket
import subprocess
import threading
import time
from typing import Any, Optional

import psutil
import uvicorn
from zeroconf import ServiceInfo, Zeroconf

from . import APP_VERSION
from .config import ConfigStore
from .crypto import TLSCertInfo, ensure_tls_certificate

_VPN_OR_VIRTUAL_TOKENS = (
    "nordlynx",
    "wireguard",
    "tailscale",
    "zerotier",
    "openvpn",
    "proton",
    "mullvad",
    "expressvpn",
    "surfshark",
    "vethernet",
    "wsl",
    "hyper-v",
    "docker",
    "virtualbox",
    "vmware",
    "vbox",
    "loopback",
    "teredo",
    "isatap",
    "hamachi",
    "radmin",
    "tap-",
    "tun",
)
_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
_FIREWALL_RULE_NAME = "vHotpot Companion LAN"


def _is_virtual_or_vpn_adapter(name: str, ip: str) -> bool:
    lname = (name or "").lower()
    if any(tok in lname for tok in _VPN_OR_VIRTUAL_TOKENS):
        return True
    try:
        ip_obj = ipaddress.ip_address(ip)
        if isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in _CGNAT_NET:
            return True
    except ValueError:
        pass
    return False


def _rfc1918_rank(ip: str) -> int:
    if ip.startswith("192.168."):
        return 0
    if ip.startswith("172."):
        parts = ip.split(".")
        if len(parts) == 4 and parts[1].isdigit() and 16 <= int(parts[1]) <= 31:
            return 1
    if ip.startswith("10."):
        return 2
    return 3


def list_network_adapters() -> list[dict[str, Any]]:
    """Enumerate usable IPv4 network adapters on the Windows PC, prioritizing active physical LANs."""
    real_adapters: list[dict[str, Any]] = []
    stats = psutil.net_if_stats()
    for name, addrs in psutil.net_if_addrs().items():
        st = stats.get(name)
        is_up = bool(st.isup) if st else True
        for addr in addrs:
            if addr.family == socket.AF_INET and addr.address:
                ip = addr.address
                if ip.startswith("127.") or ip.startswith("169.254."):
                    continue
                is_virt = _is_virtual_or_vpn_adapter(name, ip)
                suffix = " [VPN/Virtual]" if is_virt else ""
                real_adapters.append({
                    "name": name,
                    "label": f"{name} ({ip}){suffix}",
                    "ip": ip,
                    "is_up": is_up,
                    "is_vpn_or_virtual": is_virt,
                })
    real_adapters.sort(
        key=lambda ad: (
            0 if ad["is_up"] else 1,
            1 if ad["is_vpn_or_virtual"] else 0,
            _rfc1918_rank(ad["ip"]),
            ad["name"].lower(),
            ad["ip"],
        )
    )
    return [
        {
            "name": "all",
            "label": "All local networks (0.0.0.0)",
            "ip": "0.0.0.0",
            "is_up": True,
            "is_vpn_or_virtual": False,
        },
        *real_adapters,
    ]


def list_reachable_lan_ips(bind_host: str) -> list[str]:
    """Return active physical RFC1918 IPv4 addresses sorted for iOS LAN pairing/Bonjour."""
    if bind_host and bind_host not in ("0.0.0.0", "::"):
        return [bind_host]
    candidates: list[str] = []
    seen: set[str] = set()
    for ad in list_network_adapters():
        ip = ad["ip"]
        if ip == "0.0.0.0" or not ad["is_up"] or ad.get("is_vpn_or_virtual"):
            continue
        if _rfc1918_rank(ip) <= 2 and ip not in seen:
            seen.add(ip)
            candidates.append(ip)
    return candidates


def pick_primary_lan_ip(bind_host: str) -> str:
    if bind_host and bind_host not in ("0.0.0.0", "::"):
        return bind_host
    # Prefer active physical RFC1918 LAN interfaces over VPN/virtual default routes!
    lan_ips = list_reachable_lan_ips(bind_host)
    if lan_ips:
        return lan_ips[0]
    # Fallback: default outbound interface IP without sending any packet
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except Exception:
        pass
    for ad in list_network_adapters():
        if ad["ip"] != "0.0.0.0" and ad["is_up"] and not ad.get("is_vpn_or_virtual"):
            return ad["ip"]
    for ad in list_network_adapters():
        if ad["ip"] != "0.0.0.0" and ad["is_up"]:
            return ad["ip"]
    return "127.0.0.1"


def check_windows_firewall_rule(port: int, http_compat_port: Optional[int] = None) -> dict[str, Any]:
    """Check whether the vHotpot Companion LAN inbound TCP firewall rule is configured."""
    ports = [int(port)]
    if http_compat_port:
        ports.append(int(http_compat_port))
    if os.name != "nt":
        return {"supported": False, "configured": True, "ports": ports, "rule_name": _FIREWALL_RULE_NAME}
    try:
        res = subprocess.run(
            ["netsh", "advfirewall", "firewall", "show", "rule", f"name={_FIREWALL_RULE_NAME}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=4.0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
        )
        out = (res.stdout or b"").decode("utf-8", errors="ignore")
        configured = res.returncode == 0 and all(str(p) in out for p in ports)
        return {
            "supported": True,
            "configured": configured,
            "ports": ports,
            "rule_name": _FIREWALL_RULE_NAME,
        }
    except Exception as exc:
        return {
            "supported": True,
            "configured": False,
            "ports": ports,
            "rule_name": _FIREWALL_RULE_NAME,
            "error": str(exc),
        }


def request_windows_firewall_allow(port: int, http_compat_port: Optional[int] = None) -> dict[str, Any]:
    """Prompt UAC elevation to add/update private-profile inbound TCP allow rules for Companion LAN ports."""
    ports = [int(port)]
    if http_compat_port:
        ports.append(int(http_compat_port))
    if os.name != "nt":
        return {"supported": False, "requested": False, "ports": ports, "rule_name": _FIREWALL_RULE_NAME}
    port_list = ",".join(str(p) for p in ports)
    ps_cmd = (
        f'Remove-NetFirewallRule -DisplayName "{_FIREWALL_RULE_NAME}" -ErrorAction SilentlyContinue; '
        f'New-NetFirewallRule -DisplayName "{_FIREWALL_RULE_NAME}" -Direction Inbound '
        f'-Protocol TCP -LocalPort {port_list} -Action Allow -Profile Private,Domain '
        f'-Description "Allow vHotpot iOS/iPadOS Companion HTTPS/HLS streaming on local network."'
    )
    ret = ctypes.windll.shell32.ShellExecuteW(
        None,
        "runas",
        "powershell.exe",
        f'-NoProfile -WindowStyle Hidden -Command "{ps_cmd}"',
        None,
        0,
    )
    # ShellExecuteW returns >32 on successful launch
    ok = int(ret) > 32
    return {
        "supported": True,
        "requested": ok,
        "ports": ports,
        "rule_name": _FIREWALL_RULE_NAME,
        "status_code": int(ret),
    }


class _HTTPStreamOnlyASGIWrapper:
    """Restricts the optional unencrypted HTTP compatibility listener strictly to GET/HEAD /api/stream/*."""

    def __init__(self, inner_app: Any):
        self.inner_app = inner_app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http":
            method = str(scope.get("method", "")).upper()
            path = str(scope.get("path", ""))
            allowed = (
                method in ("GET", "HEAD")
                and path.startswith("/api/stream/")
                and not path.rstrip("/").endswith("/revoke")
            )
            if not allowed:
                body = json.dumps(
                    {"detail": "HTTPS is required for all non-streaming Companion API endpoints."}
                ).encode("utf-8")
                await send({
                    "type": "http.response.start",
                    "status": 403,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode("ascii")),
                        (b"cache-control", b"no-store"),
                    ],
                })
                await send({"type": "http.response.body", "body": body if method != "HEAD" else b""})
                return
        await self.inner_app(scope, receive, send)


def _verify_bindable(host: str, port: int) -> tuple[bool, Optional[str]]:
    """Test whether `(host, port)` can be bound right now before launching uvicorn."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        return True, None
    except OSError as exc:
        return False, f"Cannot bind {host}:{port} ({exc}). Choose another adapter or port."
    finally:
        sock.close()


class CompanionLANServer:
    """Manages the LAN HTTPS companion Uvicorn instance, optional HTTP stream compat port, and Bonjour."""

    def __init__(self, config_store: ConfigStore, asgi_app: Any):
        self.config_store = config_store
        self.asgi_app = asgi_app
        self._lock = threading.RLock()
        self._server: Optional[uvicorn.Server] = None
        self._thread: Optional[threading.Thread] = None
        self._http_server: Optional[uvicorn.Server] = None
        self._http_thread: Optional[threading.Thread] = None
        self._zeroconf: Optional[Zeroconf] = None
        self._zc_info: Optional[ServiceInfo] = None
        self._running: bool = False
        self._last_error: Optional[str] = None
        self._active_host: str = ""
        self._active_port: int = 0
        self._http_compat_port: Optional[int] = None
        self._tls_info: TLSCertInfo = ensure_tls_certificate(config_store.tls_dir())

    @property
    def tls_info(self) -> TLSCertInfo:
        return self._tls_info

    def status(self) -> dict[str, Any]:
        cfg = self.config_store.config.remote
        with self._lock:
            return {
                "enabled_pref": cfg.enabled,
                "recorded_explicitly": cfg.recorded_explicitly,
                "running": self._running,
                "bind_host": cfg.bind_host,
                "adapter_name": cfg.adapter_name,
                "port": cfg.port,
                "active_host": self._active_host or pick_primary_lan_ip(cfg.bind_host),
                "active_port": self._active_port or cfg.port,
                "reachable_ips": list_reachable_lan_ips(cfg.bind_host),
                "allow_insecure_http_stream": cfg.allow_insecure_http_stream,
                "minimize_to_tray": cfg.minimize_to_tray,
                "http_compat_port": self._http_compat_port,
                "bonjour_name": cfg.bonjour_name,
                "username": cfg.username,
                "credentials_configured": bool(cfg.username and cfg.password_hash),
                "cert_sha256": self._tls_info.cert_sha256,
                "spki_sha256": self._tls_info.spki_sha256,
                "last_error": self._last_error,
                "adapters": list_network_adapters(),
            }

    def restore_on_startup(self) -> dict[str, Any]:
        """Restore LAN listener on launch ONLY if previously enabled; never triggers scans."""
        cfg = self.config_store.config.remote
        if not cfg.enabled:
            return self.status()
        return self.start()

    def start(self) -> dict[str, Any]:
        with self._lock:
            if self._running:
                return self.status()
            cfg = self.config_store.config.remote
            host = cfg.bind_host or "0.0.0.0"
            port = int(cfg.port or 8443)

            # Validate chosen adapter IP still exists if not 0.0.0.0
            ok, err = _verify_bindable(host, port)
            if not ok:
                self._last_error = err
                self._running = False
                return self.status()

            lan_ips = list_reachable_lan_ips(host)
            lan_ip = lan_ips[0] if lan_ips else pick_primary_lan_ip(host)
            if lan_ip not in lan_ips:
                lan_ips = [lan_ip, *lan_ips]
            self._tls_info = ensure_tls_certificate(self.config_store.tls_dir(), extra_ips=lan_ips)

            uv_cfg = uvicorn.Config(
                app=self.asgi_app,
                host=host,
                port=port,
                ssl_certfile=str(self._tls_info.cert_path),
                ssl_keyfile=str(self._tls_info.key_path),
                log_level="warning",
                access_log=False,
            )
            server = uvicorn.Server(uv_cfg)
            server.install_signal_handlers = lambda: None  # type: ignore[method-assign]

            def _serve() -> None:
                try:
                    server.run()
                except Exception as exc:
                    with self._lock:
                        self._last_error = str(exc)
                finally:
                    with self._lock:
                        self._running = False

            th = threading.Thread(target=_serve, name=f"fk-lan-{port}", daemon=True)
            th.start()

            # Wait briefly for listener startup
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline and not server.started:
                if not th.is_alive():
                    break
                time.sleep(0.05)

            if not server.started:
                server.should_exit = True
                th.join(timeout=2.0)
                self._last_error = self._last_error or f"Failed to start LAN HTTPS listener on {host}:{port}"
                self._running = False
                return self.status()

            self._server = server
            self._thread = th
            self._running = True
            self._active_host = lan_ip
            self._active_port = port
            self._last_error = None

            # Optional explicit unencrypted HTTP stream compatibility listener (port + 1),
            # strictly guarded to GET/HEAD /api/stream/* (never exposes login/catalogue/delete routes!).
            self._http_compat_port = None
            if cfg.allow_insecure_http_stream and port < 65535:
                http_port = port + 1
                ok_http, http_err = _verify_bindable(host, http_port)
                if ok_http:
                    h_cfg = uvicorn.Config(
                        app=_HTTPStreamOnlyASGIWrapper(self.asgi_app),
                        host=host,
                        port=http_port,
                        log_level="warning",
                        access_log=False,
                    )
                    h_srv = uvicorn.Server(h_cfg)
                    h_srv.install_signal_handlers = lambda: None  # type: ignore[method-assign]
                    h_th = threading.Thread(target=h_srv.run, name=f"fk-lan-http-{http_port}", daemon=True)
                    h_th.start()
                    h_deadline = time.monotonic() + 3.0
                    while time.monotonic() < h_deadline and not h_srv.started:
                        if not h_th.is_alive():
                            break
                        time.sleep(0.05)
                    if h_srv.started:
                        self._http_server = h_srv
                        self._http_thread = h_th
                        self._http_compat_port = http_port
                    else:
                        h_srv.should_exit = True
                        h_th.join(timeout=2.0)
                        self._last_error = f"HTTPS is active, but HTTP stream compat port {http_port} failed to start."
                elif http_err:
                    self._last_error = f"HTTPS is active, but HTTP stream compat port {http_port} is unavailable: {http_err}"

            self._register_bonjour_locked(lan_ips, port, cfg.bonjour_name)
            return self.status()

    def _register_bonjour_locked(self, lan_ips: list[str], port: int, name: str) -> None:
        try:
            self._unregister_bonjour_locked()
            zc = Zeroconf()
            hostname = socket.gethostname() or "gframekeep"
            safe_name = (name or "vHotpot PC").replace(".", "-")
            primary_ip = lan_ips[0] if lan_ips else "127.0.0.1"
            addr_bytes: list[bytes] = []
            for ip in lan_ips:
                try:
                    addr_bytes.append(socket.inet_aton(ip))
                except OSError:
                    pass
            if not addr_bytes:
                addr_bytes = [socket.inet_aton(primary_ip)]
            info = ServiceInfo(
                "_vhotpot._tcp.local.",
                f"{safe_name}._vhotpot._tcp.local.",
                addresses=addr_bytes,
                port=port,
                properties={
                    "version": APP_VERSION,
                    "cert_sha256": self._tls_info.cert_sha256[:32],
                    "spki_sha256": self._tls_info.spki_sha256[:24],
                    "host": primary_ip,
                    "port": str(port),
                },
                server=f"{hostname}.local.",
            )
            zc.register_service(info, allow_name_change=True)
            self._zeroconf = zc
            self._zc_info = info
        except Exception:
            # Bonjour advertisement is best-effort; direct saved IP route still works!
            pass

    def _unregister_bonjour_locked(self) -> None:
        if self._zeroconf is not None:
            try:
                if self._zc_info is not None:
                    self._zeroconf.unregister_service(self._zc_info)
                self._zeroconf.close()
            except Exception:
                pass
            self._zeroconf = None
            self._zc_info = None

    def stop(self, *, preserve_preference: bool = True) -> dict[str, Any]:
        """Stop the LAN listener. When quitting, preserve_preference=True keeps remote.enabled intact."""
        with self._lock:
            self._unregister_bonjour_locked()
            if self._server is not None:
                self._server.should_exit = True
                if self._thread and self._thread.is_alive():
                    self._thread.join(timeout=4.0)
                self._server = None
                self._thread = None
            if self._http_server is not None:
                self._http_server.should_exit = True
                if self._http_thread and self._http_thread.is_alive():
                    self._http_thread.join(timeout=3.0)
                self._http_server = None
                self._http_thread = None
            self._running = False
            self._http_compat_port = None
            if not preserve_preference:
                self.config_store.update_remote(enabled=False)
            return self.status()
