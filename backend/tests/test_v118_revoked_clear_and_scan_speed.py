"""Revoked companion devices can be cleared, and Folder Scan keeps sidecar detection
while skipping repeated image opens for unchanged sidecars.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from vhotpot.api import VHotpotRuntime
from vhotpot.thumbnails import discover_sidecars_for_video

from test_ingestion_and_sheets import _make_video


def _pair(client: TestClient, name: str) -> dict:
    offer = client.post("/api/companion/pair/start").json()["pairing"]
    return client.post(
        "/api/companion/pair/complete",
        json={"token": offer["token"], "device_name": name, "device_model": "iPhone"},
    ).json()


def test_revoked_device_can_be_removed_and_old_receipt_stays_denied(tmp_path: Path):
    rt = VHotpotRuntime(data_dir=tmp_path / "vh_clear")
    client = TestClient(rt.app)
    client.post("/api/companion/credentials", json={"username": "admin", "password": "lanpassword99"})

    active = _pair(client, "Keep Phone")
    revoked = _pair(client, "Old Phone")
    assert client.post(f"/api/companion/devices/{active['device_id']}/forget").status_code == 409

    assert client.post(f"/api/companion/devices/{revoked['device_id']}/revoke").status_code == 200
    listed = client.get("/api/companion/devices").json()["devices"]
    assert any(d["device_id"] == revoked["device_id"] and d["revoked"] for d in listed)

    forgotten = client.post(f"/api/companion/devices/{revoked['device_id']}/forget")
    assert forgotten.status_code == 200
    remaining = forgotten.json()["devices"]
    assert [d["device_id"] for d in remaining] == [active["device_id"]]
    assert remaining[0]["revoked"] is False

    login = client.post(
        "/api/companion/login",
        json={
            "device_id": revoked["device_id"],
            "device_secret": revoked["device_secret"],
            "username": "admin",
            "password": "lanpassword99",
        },
    )
    assert login.status_code == 401
    assert "DEVICE_UNKNOWN" in str(login.json().get("detail", ""))

    still_ok = client.post(
        "/api/companion/login",
        json={
            "device_id": active["device_id"],
            "device_secret": active["device_secret"],
            "username": "admin",
            "password": "lanpassword99",
        },
    )
    assert still_ok.status_code == 200
    rt.shutdown()


def test_clear_revoked_devices_leaves_trusted_rows(tmp_path: Path):
    rt = VHotpotRuntime(data_dir=tmp_path / "vh_clear_all")
    client = TestClient(rt.app)
    client.post("/api/companion/credentials", json={"username": "admin", "password": "lanpassword99"})
    keep = _pair(client, "Keep")
    gone_a = _pair(client, "Gone A")
    gone_b = _pair(client, "Gone B")
    client.post(f"/api/companion/devices/{gone_a['device_id']}/revoke")
    client.post(f"/api/companion/devices/{gone_b['device_id']}/revoke")

    cleared = client.post("/api/companion/devices/forget-revoked")
    assert cleared.status_code == 200
    ids = {d["device_id"] for d in cleared.json()["devices"]}
    assert ids == {keep["device_id"]}
    assert {d["device_id"] for d in cleared.json()["forgotten"]} == {gone_a["device_id"], gone_b["device_id"]}
    rt.shutdown()


def test_incremental_scan_still_detects_new_sidecar_and_reuses_unchanged_image(tmp_path: Path):
    src_dir = tmp_path / "library"
    src_dir.mkdir()
    video = src_dir / "feature_clip.mp4"
    _make_video(video, 121.0)
    cover = src_dir / "feature_clip-cover.jpg"
    Image.new("RGB", (640, 360), (40, 90, 65)).save(cover, format="JPEG")

    rt = VHotpotRuntime(data_dir=tmp_path / "vh_scan")
    client = TestClient(rt.app)
    client.post("/api/sources", json={"path": str(src_dir), "name": "Library"})
    scan1 = client.post("/api/scan/incremental", json={"blocking": True}).json()["job"]["summary"]
    assert scan1["added"] == 1
    video_id = client.get("/api/videos").json()["items"][0]["id"]
    assert client.get(f"/api/videos/{video_id}").json()["video"]["has_still"] is True

    opens = {"count": 0}
    real_open = Image.open

    def _counting_open(*args, **kwargs):
        opens["count"] += 1
        return real_open(*args, **kwargs)

    with patch("vhotpot.thumbnails.Image.open", side_effect=_counting_open):
        scan2 = client.post("/api/scan/incremental", json={"blocking": True}).json()["job"]["summary"]
    assert scan2["skipped_unchanged"] >= 1
    assert opens["count"] == 0
    assert client.get(f"/api/videos/{video_id}").json()["video"]["still_kind"] == "cover"

    extra = src_dir / "feature_clip-sheet.jpg"
    Image.new("RGB", (400, 1200), (12, 12, 12)).save(extra, format="JPEG")
    scan3 = client.post("/api/scan/incremental", json={"blocking": True}).json()["job"]["summary"]
    assert scan3["sidecars_added"] >= 1
    detail = client.get(f"/api/videos/{video_id}").json()["video"]
    sidecar_names = {Path(item["path"]).name for item in detail.get("sidecars") or []}
    assert "feature_clip-cover.jpg" in sidecar_names
    assert "feature_clip-sheet.jpg" in sidecar_names
    rt.shutdown()


def test_known_sidecar_reuse_still_honors_sibling_prefix_rules(tmp_path: Path):
    folder = tmp_path / "sibs"
    folder.mkdir()
    (folder / "video1.mp4").write_bytes(b"x")
    (folder / "video1_2.mp4").write_bytes(b"x")
    Image.new("RGB", (320, 180), (20, 40, 60)).save(folder / "video1.jpg", format="JPEG")
    Image.new("RGB", (320, 180), (80, 40, 20)).save(folder / "video1_2.jpg", format="JPEG")

    found_v1 = discover_sidecars_for_video(folder / "video1.mp4")
    found_v12 = discover_sidecars_for_video(folder / "video1_2.mp4")
    known = [
        {
            "path": item["path"],
            "size_bytes": item["size_bytes"],
            "mtime_ns": item["mtime_ns"],
            "kind": item["kind"],
            "width": item["width"],
            "height": item["height"],
        }
        for item in found_v1 + found_v12
    ]
    reused_v1 = [Path(item["path"]).name for item in discover_sidecars_for_video(folder / "video1.mp4", known_sidecars=known)]
    reused_v12 = [Path(item["path"]).name for item in discover_sidecars_for_video(folder / "video1_2.mp4", known_sidecars=known)]
    assert reused_v1 == ["video1.jpg"]
    assert reused_v12 == ["video1_2.jpg"]
