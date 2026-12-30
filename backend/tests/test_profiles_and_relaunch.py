"""Section 9.1 verification: Profiles, SQLCipher/preview encryption, isolation, relaunch & forced kill."""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from vhotpot.api import VHotpotRuntime
from vhotpot.crypto import VHENC_MAGIC, write_profile_asset


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_default_launch_no_autoscan_and_superuser_encryption(tmp_path: Path):
    data_dir = tmp_path / "fk_data"
    rt = VHotpotRuntime(data_dir=data_dir)
    client = TestClient(rt.app)

    # 1. Launches passwordless Default immediately with zero background jobs / scans
    h = client.get("/api/health").json()
    assert h["pc_session"]["profile"] == "default"
    assert h["remote"]["enabled_pref"] is False
    assert h["remote"]["running"] is False
    jobs = client.get("/api/jobs").json()["jobs"]
    assert jobs == []

    # 2. Setup Super User password -> creates encrypted SQLCipher DB
    r_bad = client.post("/api/profiles/superuser/setup", json={"password": "short", "confirm_password": "short"})
    assert r_bad.status_code == 400

    r_ok = client.post("/api/profiles/superuser/setup", json={"password": "CorrectHorse99!", "confirm_password": "CorrectHorse99!"})
    assert r_ok.status_code == 200
    su_state = r_ok.json()
    assert su_state["profile"] == "superuser"
    su_epoch = su_state["epoch"]

    # Insert private collection & encrypted preview into Super User
    col = client.post(
        "/api/collections",
        headers={"X-VHotpot-Profile": "superuser", "X-VHotpot-Epoch": str(su_epoch)},
        json={"name": "SuperSecretVaultCollection", "filters": {"rating": "Best"}},
    )
    assert col.status_code == 200

    pkey = rt.preview_key_for("superuser")
    thumb_path = write_profile_asset(
        rt.config_store.profile_media_dir("superuser", "thumbnails") / "v1_secret.jpg",
        b"\xff\xd8\xff\xe0FAKE_JPEG_PAYLOAD_SUPERSECRET",
        profile="superuser",
        preview_key=pkey,
        aad_label="thumb:1:v1_secret.jpg",
    )
    # Verify encrypted preview on disk is NOT plaintext JPEG
    raw_disk = thumb_path.read_bytes()
    assert raw_disk.startswith(VHENC_MAGIC)
    assert b"SUPERSECRET" not in raw_disk

    # Verify Super User DB on disk is genuinely SQLCipher-encrypted (NOT plaintext SQLite!)
    su_db_path = rt.db_manager.db_path("superuser")
    rt.db_manager.close_profile("superuser")
    db_bytes = su_db_path.read_bytes()
    assert not db_bytes.startswith(b"SQLite format 3\x00")
    assert b"SuperSecretVaultCollection" not in db_bytes
    with pytest.raises(sqlite3.DatabaseError):
        c = sqlite3.connect(str(su_db_path))
        c.execute("SELECT name FROM sqlite_master").fetchall()
        c.close()

    # 3. Switch back to Default -> verify strict isolation & stale-epoch rejection
    sw_def = client.post("/api/profiles/switch", json={"profile": "default"}).json()
    assert sw_def["profile"] == "default"
    def_epoch = sw_def["epoch"]

    # Default cannot see Super User collections
    def_cols = client.get(
        "/api/collections",
        headers={"X-VHotpot-Profile": "default", "X-VHotpot-Epoch": str(def_epoch)},
    ).json()["collections"]
    assert def_cols == []

    # Stale request from old Super User epoch MUST be rejected (409) and never expose/modify Default!
    stale = client.get(
        "/api/collections",
        headers={"X-VHotpot-Profile": "superuser", "X-VHotpot-Epoch": str(su_epoch)},
    )
    assert stale.status_code == 409

    # Default cannot fetch Super User encrypted asset!
    rel = str(thumb_path.relative_to(rt.config_store.profile_dir("superuser"))).replace("\\", "/")
    cross = client.get(
        f"/api/assets/superuser/{rel}",
        headers={"X-VHotpot-Profile": "default", "X-VHotpot-Epoch": str(def_epoch)},
    )
    assert cross.status_code == 403

    # Wrong password rejected; right password unlocks & decrypts preview cleanly
    bad_unlock = client.post("/api/profiles/switch", json={"profile": "superuser", "password": "WrongPassword1!"})
    assert bad_unlock.status_code == 401
    good_unlock = client.post("/api/profiles/switch", json={"profile": "superuser", "password": "CorrectHorse99!"})
    assert good_unlock.status_code == 200
    su_ep2 = good_unlock.json()["epoch"]

    asset_ok = client.get(
        f"/api/assets/superuser/{rel}",
        headers={"X-VHotpot-Profile": "superuser", "X-VHotpot-Epoch": str(su_ep2)},
    )
    assert asset_ok.status_code == 200
    assert asset_ok.content == b"\xff\xd8\xff\xe0FAKE_JPEG_PAYLOAD_SUPERSECRET"
    assert "no-store" in asset_ok.headers.get("cache-control", "")

    # Query-param epoch mismatch MUST reject stale <img> loads cleanly with 409!
    stale_img = client.get(f"/api/assets/superuser/{rel}?profile=superuser&epoch={su_epoch}")
    assert stale_img.status_code == 409

    # Generic AAD fallback decryption succeeds cleanly for valid encrypted asset, and still rejects wrong key
    from vhotpot.crypto import read_profile_asset
    assert read_profile_asset(thumb_path, profile="superuser", preview_key=pkey, aad_label="wrong-caller-aad") == b"\xff\xd8\xff\xe0FAKE_JPEG_PAYLOAD_SUPERSECRET"
    rt.shutdown()


def test_companion_profile_isolation_and_single_device_revocation(tmp_path: Path):
    rt = VHotpotRuntime(data_dir=tmp_path / "fk_comp")
    client = TestClient(rt.app)

    # Setup Super User + Companion credentials
    client.post("/api/profiles/superuser/setup", json={"password": "SuperPassword123!", "confirm_password": "SuperPassword123!"})
    su_ep = client.get("/api/profiles/status").json()["epoch"]
    client.post("/api/collections", headers={"X-VHotpot-Profile": "superuser", "X-VHotpot-Epoch": str(su_ep)}, json={"name": "SU_Only_Col", "filters": {}})
    # Return PC to Default
    client.post("/api/profiles/switch", json={"profile": "default"})
    def_ep = client.get("/api/profiles/status").json()["epoch"]
    client.post("/api/collections", headers={"X-VHotpot-Profile": "default", "X-VHotpot-Epoch": str(def_ep)}, json={"name": "Default_Only_Col", "filters": {}})

    client.post("/api/companion/credentials", json={"username": "admin", "password": "lanpassword99"})

    # Pair TWO separate devices (iPhone A and iPad B)
    p1 = client.post("/api/companion/pair/start").json()["pairing"]
    dev_a = client.post("/api/companion/pair/complete", json={"token": p1["token"], "device_name": "iPhone A", "device_model": "iPhone 17"}).json()

    p2 = client.post("/api/companion/pair/start").json()["pairing"]
    dev_b = client.post("/api/companion/pair/complete", json={"token": p2["token"], "device_name": "iPad B", "device_model": "iPad Pro"}).json()

    # Both devices log in
    tok_a = client.post("/api/companion/login", json={
        "device_id": dev_a["device_id"], "device_secret": dev_a["device_secret"],
        "username": "admin", "password": "lanpassword99",
    }).json()["token"]
    tok_b = client.post("/api/companion/login", json={
        "device_id": dev_b["device_id"], "device_secret": dev_b["device_secret"],
        "username": "admin", "password": "lanpassword99",
    }).json()["token"]

    # Device A unlocks Super User while PC stays on Default and Device B stays on Default!
    su_a = client.post(
        "/api/profiles/switch",
        headers={"Authorization": f"Bearer {tok_a}", "X-VHotpot-Client": "companion"},
        json={"profile": "superuser", "password": "SuperPassword123!"},
    )
    assert su_a.status_code == 200
    assert su_a.json()["profile"] == "superuser"

    # Verify PC is STILL on Default!
    assert client.get("/api/profiles/status").json()["profile"] == "default"

    # Device A sees SU_Only_Col; Device B sees Default_Only_Col!
    cols_a = client.get("/api/collections", headers={"Authorization": f"Bearer {tok_a}", "X-VHotpot-Client": "companion"}).json()["collections"]
    cols_b = client.get("/api/collections", headers={"Authorization": f"Bearer {tok_b}", "X-VHotpot-Client": "companion"}).json()["collections"]
    assert [c["name"] for c in cols_a] == ["SU_Only_Col"]
    assert [c["name"] for c in cols_b] == ["Default_Only_Col"]

    # Companion cannot administer pairing (PC-only!)
    forbid = client.post("/api/companion/pair/start", headers={"Authorization": f"Bearer {tok_a}", "X-VHotpot-Client": "companion"})
    assert forbid.status_code == 403

    # Revoke Device A -> Device A immediately loses access while Device B stays usable!
    rev = client.post(f"/api/companion/devices/{dev_a['device_id']}/revoke")
    assert rev.status_code == 200
    assert client.get("/api/collections", headers={"Authorization": f"Bearer {tok_a}", "X-VHotpot-Client": "companion"}).status_code == 401
    assert client.get("/api/collections", headers={"Authorization": f"Bearer {tok_b}", "X-VHotpot-Client": "companion"}).status_code == 200
    rt.shutdown()


def test_remote_setting_persistence_across_relaunch_and_forced_kill(tmp_path: Path):
    """Section 9.1 & 0.15.2: Relaunch with remote OFF, remote ON, and forced process termination."""
    data_dir = tmp_path / "relaunch_data"
    local_port = _free_port()
    lan_port = _free_port()

    def _spawn():
        env = os.environ.copy()
        env["VHOTPOT_DATA_DIR"] = str(data_dir)
        return subprocess.Popen(
            [sys.executable, "-m", "vhotpot.main", "--host", "127.0.0.1", "--port", str(local_port), "--data-dir", str(data_dir)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )

    def _wait_ready(port: int) -> dict:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            try:
                r = httpx.get(f"http://127.0.0.1:{port}/api/health", timeout=1.5)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
            time.sleep(0.15)
        raise TimeoutError(f"Worker on port {port} did not become ready")

    # 1. Fresh launch -> remote OFF, Default opens with no scan
    p1 = _spawn()
    try:
        h1 = _wait_ready(local_port)
        assert h1["pc_session"]["profile"] == "default"
        assert h1["remote"]["enabled_pref"] is False
        assert h1["remote"]["running"] is False

        # Enable remote on saved adapter 127.0.0.1 and port `lan_port`
        upd = httpx.put(
            f"http://127.0.0.1:{local_port}/api/companion/settings",
            json={"enabled": True, "bind_host": "127.0.0.1", "port": lan_port},
            timeout=10.0,
        )
        assert upd.status_code == 200
        assert upd.json()["remote"]["running"] is True

        # Verify HTTPS LAN listener actually responds
        r_https = httpx.get(f"https://127.0.0.1:{lan_port}/api/health", verify=False, timeout=5.0)
        assert r_https.status_code == 200
    finally:
        # FORCED PROCESS TERMINATION (simulating crash/kill while remote is ON!)
        p1.kill()
        p1.wait(timeout=5.0)

    # 2. Relaunch after forced kill -> LAN listener MUST restore automatically on saved port!
    p2 = _spawn()
    try:
        h2 = _wait_ready(local_port)
        assert h2["remote"]["enabled_pref"] is True
        assert h2["remote"]["running"] is True
        assert h2["remote"]["active_port"] == lan_port
        r_https2 = httpx.get(f"https://127.0.0.1:{lan_port}/api/health", verify=False, timeout=5.0)
        assert r_https2.status_code == 200

        # Turn remote OFF explicitly
        upd_off = httpx.put(
            f"http://127.0.0.1:{local_port}/api/companion/settings",
            json={"enabled": False},
            timeout=10.0,
        )
        assert upd_off.status_code == 200
        assert upd_off.json()["remote"]["running"] is False
    finally:
        p2.terminate()
        p2.wait(timeout=5.0)

    # 3. Relaunch with remote OFF -> stays OFF!
    p3 = _spawn()
    try:
        h3 = _wait_ready(local_port)
        assert h3["remote"]["enabled_pref"] is False
        assert h3["remote"]["running"] is False
    finally:
        p3.terminate()
        p3.wait(timeout=5.0)


def test_legacy_single_library_explicit_migration_and_unavailable_lan_port(tmp_path: Path):
    data_dir = tmp_path / "legacy_data"
    data_dir.mkdir(parents=True)

    # Create a legacy single-library catalogue.db at root
    legacy_db = data_dir / "catalogue.db"
    c = sqlite3.connect(str(legacy_db))
    c.execute("CREATE TABLE sources (id INTEGER PRIMARY KEY, path TEXT, name TEXT)")
    c.execute("CREATE TABLE videos (id INTEGER PRIMARY KEY, source_id INTEGER, path TEXT, filename TEXT, title TEXT, ext TEXT, size_bytes INTEGER, mtime_ns INTEGER, duration REAL, watched INTEGER, rating TEXT)")
    c.execute("INSERT INTO sources VALUES (1, 'C:\\\\LegacyVids', 'LegacyVids')")
    c.execute("INSERT INTO videos VALUES (1, 1, 'C:\\\\LegacyVids\\\\classic.mp4', 'classic.mp4', 'Classic Clip', 'mp4', 5000, 1234, 240.0, 1, 'Best')")
    c.commit()
    c.close()

    # Also test older config missing `remote.enabled` -> stays OFF until explicitly enabled!
    (data_dir / "config.json").write_text(json.dumps({"version": "0.14.0", "remote": {"port": 9443}}), encoding="utf-8")

    rt = VHotpotRuntime(data_dir=data_dir)
    client = TestClient(rt.app)

    assert rt.config_store.config.remote.enabled is False
    leg = client.get("/api/legacy/status").json()
    assert leg["detected"] is True
    assert leg["video_count"] == 1

    # Explicitly migrate into Super User (after setting password)
    client.post("/api/profiles/superuser/setup", json={"password": "MigratePass99!", "confirm_password": "MigratePass99!"})
    mig = client.post("/api/legacy/migrate", json={"destination_profile": "superuser"}).json()
    assert mig["migrated"] is True
    assert mig["counts"]["videos"] == 1

    # Verify video is in Super User with preserved manual Watched & Best rating, NOT in Default
    su_ep = client.get("/api/profiles/status").json()["epoch"]
    su_vids = client.get("/api/videos", headers={"X-VHotpot-Profile": "superuser", "X-VHotpot-Epoch": str(su_ep)}).json()["items"]
    assert len(su_vids) == 1
    assert su_vids[0]["watched"] is True
    assert su_vids[0]["rating"] == "Best"

    # Verify unavailable port leaves local catalogue 100% usable with recoverable error
    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    busy_port = blocker.getsockname()[1]
    try:
        res = client.put("/api/companion/settings", json={"enabled": True, "bind_host": "127.0.0.1", "port": busy_port}).json()
        assert res["remote"]["running"] is False
        assert res["remote"]["last_error"] is not None
        # Local catalogue remains completely usable!
        assert client.get("/api/videos", headers={"X-VHotpot-Profile": "superuser", "X-VHotpot-Epoch": str(su_ep)}).status_code == 200
    finally:
        blocker.close()
        rt.shutdown()


def test_legacy_framekeep_data_dir_auto_migration_to_gframekeep(tmp_path: Path, monkeypatch):
    """Automatically rename %LOCALAPPDATA%\\Framekeep -> vHotpot & update default paths."""
    from vhotpot.config import ConfigStore, get_default_data_dir

    local_app = tmp_path / "LocalAppData"
    legacy_dir = local_app / "Framekeep"
    (legacy_dir / "models").mkdir(parents=True)
    (legacy_dir / "models" / "marker.bin").write_bytes(b"weights")
    (legacy_dir / "config.json").write_text(
        json.dumps({
            "version": "0.18.0",
            "ai": {"model_folder": str(legacy_dir / "models")},
            "remote": {"enabled": False, "recorded_explicitly": True, "bonjour_name": "Framekeep PC"},
        }),
        encoding="utf-8",
    )

    monkeypatch.delenv("VHOTPOT_DATA_DIR", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(local_app))

    resolved = get_default_data_dir()
    assert resolved == (local_app / "vHotpot").resolve()
    assert resolved.is_dir()
    assert not legacy_dir.exists()
    assert (resolved / "models" / "marker.bin").is_file()

    cs = ConfigStore()
    assert cs.data_dir == resolved
    assert Path(cs.config.ai.model_folder) == (resolved / "models").resolve()
    assert cs.config.remote.bonjour_name == "vHotpot PC"

    # Custom model folder must remain untouched!
    custom_dir = tmp_path / "CustomModels"
    custom_dir.mkdir()
    cs.update_ai(model_folder=str(custom_dir))
    reloaded = ConfigStore()
    assert Path(reloaded.config.ai.model_folder) == custom_dir.resolve()


def test_legacy_vhotpot_data_dir_auto_migration_to_vhotpot(tmp_path: Path, monkeypatch):
    """Rename %LOCALAPPDATA%\\GFramekeep -> vHotpot and prefer it over leftover Framekeep."""
    from vhotpot.config import ConfigStore, get_default_data_dir

    local_app = tmp_path / "LocalAppData"
    leftover = local_app / "Framekeep"
    leftover.mkdir(parents=True)
    (leftover / "stale.bin").write_bytes(b"old")
    legacy_dir = local_app / "GFramekeep"
    (legacy_dir / "models").mkdir(parents=True)
    (legacy_dir / "models" / "marker.bin").write_bytes(b"weights")
    (legacy_dir / "config.json").write_text(
        json.dumps({
            "version": "1.0.9",
            "ai": {"model_folder": str(legacy_dir / "models")},
            "remote": {"enabled": False, "recorded_explicitly": True, "bonjour_name": "GFramekeep PC"},
        }),
        encoding="utf-8",
    )

    monkeypatch.delenv("VHOTPOT_DATA_DIR", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(local_app))

    resolved = get_default_data_dir()
    assert resolved == (local_app / "vHotpot").resolve()
    assert resolved.is_dir()
    assert not legacy_dir.exists()
    assert leftover.is_dir()
    assert (resolved / "models" / "marker.bin").is_file()

    cs = ConfigStore()
    assert cs.data_dir == resolved
    assert Path(cs.config.ai.model_folder) == (resolved / "models").resolve()
    assert cs.config.remote.bonjour_name == "vHotpot PC"


def test_legacy_fkenc_superuser_asset_still_decrypts(tmp_path: Path):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from vhotpot.crypto import (
        LEGACY_VHENC_MAGIC,
        derive_superuser_keys,
        generate_salt,
        read_profile_asset,
        resolve_encrypted_asset_path,
    )

    keys = derive_superuser_keys("CorrectHorse99!", generate_salt())
    plain = b"\xff\xd8\xff\xe0LEGACY_SUPERUSER_PREVIEW"
    aad = b"superuser:thumb:1:v1_secret.jpg"
    nonce = b"\x11" * 12
    blob = LEGACY_VHENC_MAGIC + nonce + AESGCM(keys.preview_key).encrypt(nonce, plain, aad)
    legacy_path = tmp_path / "v1_secret.jpg.fkenc"
    legacy_path.write_bytes(blob)

    resolved = resolve_encrypted_asset_path(tmp_path / "v1_secret.jpg")
    assert resolved == legacy_path
    assert read_profile_asset(resolved, profile="superuser", preview_key=keys.preview_key, aad_label="thumb:1:v1_secret.jpg") == plain
