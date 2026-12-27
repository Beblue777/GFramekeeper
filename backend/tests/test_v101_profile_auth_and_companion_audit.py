"""GFramekeep 1.0.1 audit tests: user switching security, companion session lifecycle,
Super User DB/HLS/job cleanup, rate limiting, pair/complete username hint, and Bonjour port TXT.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from framekeep.api import FramekeepRuntime


def _setup_su_and_companion(client: TestClient) -> tuple[dict, str]:
    r_su = client.post(
        "/api/profiles/superuser/setup",
        json={"password": "VaultPassword123!", "confirm_password": "VaultPassword123!"},
    )
    assert r_su.status_code == 200
    assert client.post("/api/profiles/switch", json={"profile": "default"}).status_code == 200
    r_creds = client.post(
        "/api/companion/credentials",
        json={"username": "guser", "password": "CompanionPass99!"},
    )
    assert r_creds.status_code == 200
    p = client.post("/api/companion/pair/start").json()["pairing"]
    dev = client.post(
        "/api/companion/pair/complete",
        json={"token": p["token"], "device_name": "iPhone Test", "device_model": "iPhone"},
    )
    assert dev.status_code == 200
    dev_json = dev.json()
    # pair/complete MUST include non-secret configured_username & credentials_configured
    assert dev_json["configured_username"] == "guser"
    assert dev_json["credentials_configured"] is True

    login = client.post(
        "/api/companion/login",
        json={
            "device_id": dev_json["device_id"],
            "device_secret": dev_json["device_secret"],
            "username": "guser",
            "password": "CompanionPass99!",
        },
    )
    assert login.status_code == 200
    return dev_json, login.json()["token"]


def test_unauthenticated_lan_profile_switch_rejected_before_kdf_or_db_open(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "fk_unauth")
    try:
        client = TestClient(rt.app)
        r_su = client.post(
            "/api/profiles/superuser/setup",
            json={"password": "VaultPassword123!", "confirm_password": "VaultPassword123!"},
        )
        assert r_su.status_code == 200
        client.post("/api/profiles/superuser/lock")
        assert "superuser" not in rt.db_manager._dbs

        # Simulate non-loopback LAN caller with NO Authorization Bearer token
        with patch("framekeep.api._is_loopback_request", return_value=False), patch(
            "framekeep.api.derive_superuser_keys", side_effect=AssertionError("KDF must NOT run before auth!")
        ):
            r_unauth = client.post(
                "/api/profiles/switch",
                json={"profile": "superuser", "password": "VaultPassword123!"},
            )
            assert r_unauth.status_code == 401
            assert "superuser" not in rt.db_manager._dbs

        # Invalid Bearer token must also be rejected BEFORE KDF
        with patch(
            "framekeep.api.derive_superuser_keys", side_effect=AssertionError("KDF must NOT run for invalid token!")
        ):
            r_bad_tok = client.post(
                "/api/profiles/switch",
                headers={"Authorization": "Bearer totally-invalid-token"},
                json={"profile": "superuser", "password": "VaultPassword123!"},
            )
            assert r_bad_tok.status_code == 401
            assert "superuser" not in rt.db_manager._dbs
    finally:
        rt.shutdown()


def test_companion_exit_paths_close_superuser_db_and_clear_hls_cache(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "fk_cleanup")
    try:
        client = TestClient(rt.app)
        dev, tok = _setup_su_and_companion(client)
        headers = {"Authorization": f"Bearer {tok}", "X-Framekeep-Client": "companion"}

        def _seed_su_hls():
            p = rt.stream_cache.cache_root / "superuser" / "dummy.ts"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"secret-hls-bytes")
            return p

        # 1. Companion switch Super User -> Default closes DB & clears HLS cache
        assert client.post(
            "/api/profiles/switch",
            headers=headers,
            json={"profile": "superuser", "password": "VaultPassword123!"},
        ).status_code == 200
        assert "superuser" in rt.db_manager._dbs
        hls1 = _seed_su_hls()
        assert client.post("/api/profiles/switch", headers=headers, json={"profile": "default"}).status_code == 200
        assert "superuser" not in rt.db_manager._dbs
        assert rt.sessions.get_superuser_keys() is None
        assert not hls1.exists()

        # 2. Companion logout closes DB & clears HLS cache
        assert client.post(
            "/api/profiles/switch",
            headers=headers,
            json={"profile": "superuser", "password": "VaultPassword123!"},
        ).status_code == 200
        assert "superuser" in rt.db_manager._dbs
        hls2 = _seed_su_hls()
        assert client.post("/api/companion/logout", headers=headers).status_code == 200
        assert "superuser" not in rt.db_manager._dbs
        assert not hls2.exists()

        # 3. Re-login -> unlock SU -> revoke device closes DB & clears HLS cache
        tok2 = client.post(
            "/api/companion/login",
            json={
                "device_id": dev["device_id"],
                "device_secret": dev["device_secret"],
                "username": "guser",
                "password": "CompanionPass99!",
            },
        ).json()["token"]
        headers2 = {"Authorization": f"Bearer {tok2}", "X-Framekeep-Client": "companion"}
        assert client.post(
            "/api/profiles/switch",
            headers=headers2,
            json={"profile": "superuser", "password": "VaultPassword123!"},
        ).status_code == 200
        assert "superuser" in rt.db_manager._dbs
        hls3 = _seed_su_hls()
        assert client.post(f"/api/companion/devices/{dev['device_id']}/revoke").status_code == 200
        assert "superuser" not in rt.db_manager._dbs
        assert not hls3.exists()

        # 4. Pair second device -> unlock SU -> disable remote access closes DB & clears HLS cache
        p2 = client.post("/api/companion/pair/start").json()["pairing"]
        dev2 = client.post(
            "/api/companion/pair/complete",
            json={"token": p2["token"], "device_name": "iPad Test", "device_model": "iPad"},
        ).json()
        tok3 = client.post(
            "/api/companion/login",
            json={
                "device_id": dev2["device_id"],
                "device_secret": dev2["device_secret"],
                "username": "guser",
                "password": "CompanionPass99!",
            },
        ).json()["token"]
        headers3 = {"Authorization": f"Bearer {tok3}", "X-Framekeep-Client": "companion"}
        assert client.post(
            "/api/profiles/switch",
            headers=headers3,
            json={"profile": "superuser", "password": "VaultPassword123!"},
        ).status_code == 200
        assert "superuser" in rt.db_manager._dbs
        hls4 = _seed_su_hls()
        assert client.put("/api/companion/settings", json={"enabled": False}).status_code == 200
        assert "superuser" not in rt.db_manager._dbs
        assert not hls4.exists()
    finally:
        rt.shutdown()


def test_companion_relogin_replaces_old_session_and_releases_superuser_keys(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "fk_relogin")
    try:
        client = TestClient(rt.app)
        dev, tok1 = _setup_su_and_companion(client)
        h1 = {"Authorization": f"Bearer {tok1}", "X-Framekeep-Client": "companion"}

        # First session unlocks Super User (simulates iOS killed while in Super User)
        assert client.post(
            "/api/profiles/switch",
            headers=h1,
            json={"profile": "superuser", "password": "VaultPassword123!"},
        ).status_code == 200
        assert rt.sessions.get_superuser_keys() is not None
        assert "superuser" in rt.db_manager._dbs

        # Same device logs in again -> old session MUST be superseded & SU keys/DB released
        tok2 = client.post(
            "/api/companion/login",
            json={
                "device_id": dev["device_id"],
                "device_secret": dev["device_secret"],
                "username": "guser",
                "password": "CompanionPass99!",
            },
        ).json()["token"]
        assert tok2 != tok1
        assert rt.sessions.get_superuser_keys() is None
        assert "superuser" not in rt.db_manager._dbs

        # Old token must now be invalid (401), new token stays valid in Default
        assert client.get("/api/companion/session", headers=h1).status_code == 401
        h2 = {"Authorization": f"Bearer {tok2}", "X-Framekeep-Client": "companion"}
        s2 = client.get("/api/companion/session", headers=h2)
        assert s2.status_code == 200
        assert s2.json()["profile"] == "default"
    finally:
        rt.shutdown()


def test_pc_lock_superuser_cancels_running_superuser_job_cleanly(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "fk_job_cancel")
    try:
        client = TestClient(rt.app)
        r_su = client.post(
            "/api/profiles/superuser/setup",
            json={"password": "VaultPassword123!", "confirm_password": "VaultPassword123!"},
        )
        assert r_su.status_code == 200
        su_db = rt.db_for("superuser")
        started = threading.Event()
        cancelled_seen = threading.Event()

        def _worker(progress, is_cancelled):
            started.set()
            while not is_cancelled():
                time.sleep(0.02)
            cancelled_seen.set()
            return {"cancelled_gracefully": True}

        rt.jobs.submit(profile="superuser", job_type="test_su_task", db=su_db, fn=_worker, blocking=False)
        assert started.wait(timeout=3.0)
        assert client.get("/api/profiles/status").json()["active_job_count"] >= 1

        lock_res = client.post("/api/profiles/superuser/lock")
        assert lock_res.status_code == 200
        assert lock_res.json()["cancelled_jobs"] >= 1
        assert cancelled_seen.is_set()
        assert "superuser" not in rt.db_manager._dbs
    finally:
        rt.shutdown()


def test_auth_rate_limiting_429_and_reset_on_success(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "fk_ratelimit")
    try:
        client = TestClient(rt.app)
        dev, _ = _setup_su_and_companion(client)

        # 5 wrong login passwords -> 401; 6th -> 429 with Retry-After
        for _ in range(5):
            r = client.post(
                "/api/companion/login",
                json={
                    "device_id": dev["device_id"],
                    "device_secret": dev["device_secret"],
                    "username": "guser",
                    "password": "WrongPassword!",
                },
            )
            assert r.status_code == 401
        r6 = client.post(
            "/api/companion/login",
            json={
                "device_id": dev["device_id"],
                "device_secret": dev["device_secret"],
                "username": "guser",
                "password": "WrongPassword!",
            },
        )
        assert r6.status_code == 429
        assert int(r6.headers.get("Retry-After", "0")) >= 1

        # Reset via SessionManager test hook equivalent (PC switch rate-limit tested separately)
        rt.sessions.reset_auth_failures(f"login:{dev['device_id']}")
        r_ok = client.post(
            "/api/companion/login",
            json={
                "device_id": dev["device_id"],
                "device_secret": dev["device_secret"],
                "username": "guser",
                "password": "CompanionPass99!",
            },
        )
        assert r_ok.status_code == 200

        # Super User switch rate limiting on PC
        for _ in range(5):
            r = client.post("/api/profiles/switch", json={"profile": "superuser", "password": "BadPassword!"})
            assert r.status_code == 401
        r_su6 = client.post("/api/profiles/switch", json={"profile": "superuser", "password": "BadPassword!"})
        assert r_su6.status_code == 429
        assert int(r_su6.headers.get("Retry-After", "0")) >= 1
    finally:
        rt.shutdown()


def test_bonjour_txt_record_includes_port(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "fk_bonjour")
    captured: dict = {}

    class _FakeZeroconf:
        def register_service(self, info, allow_name_change=True):
            captured["info"] = info

        def unregister_service(self, info):
            pass

        def close(self):
            pass

    try:
        with patch("framekeep.lan_server.Zeroconf", _FakeZeroconf):
            rt.lan_server._register_bonjour_locked(["192.168.1.50"], 9443, "Test PC")
        info = captured["info"]
        props = {
            (k.decode("utf-8") if isinstance(k, bytes) else k): (v.decode("utf-8") if isinstance(v, bytes) else v)
            for k, v in info.properties.items()
        }
        assert props["port"] == "9443"
        assert props["host"] == "192.168.1.50"
        assert "cert_sha256" in props
    finally:
        rt.shutdown()
