"""0.27.0 verification: Activity clearing, minimize_to_tray persistence, same-folder
screenshot sheet & cover auto-detection (incl. landscape grids & live Video Details sync),
anti-duplication guards, and AI cover generation across Default and Super User profiles.
"""

from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from framekeep.api import FramekeepRuntime
from framekeep.config import ConfigStore
from framekeep.media import find_ffmpeg_binary
from framekeep.thumbnails import discover_sidecars_for_video


def _make_video(path: Path, duration_sec: float = 122.0, width: int = 320, height: int = 180) -> None:
    ffmpeg = find_ffmpeg_binary("ffmpeg")
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc2=size={width}x{height}:rate=2:duration={duration_sec}",
        "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration_sec}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "64k", "-shortest",
        str(path),
    ]
    subprocess.run(cmd, check=True, timeout=60)


def _make_landscape_grid_sheet(path: Path, width: int = 1200, height: int = 900, cols: int = 3, rows: int = 3) -> None:
    """Create a synthetic 3x3 landscape contact sheet with crisp dark grid gutters."""
    img = Image.new("RGB", (width, height), (12, 12, 12))
    draw = ImageDraw.Draw(img)
    pad = 12
    cell_w = (width - pad * (cols + 1)) // cols
    cell_h = (height - pad * (rows + 1)) // rows
    for r in range(rows):
        for c in range(cols):
            x0 = pad + c * (cell_w + pad)
            y0 = pad + r * (cell_h + pad)
            color = ((55 * r + 70) % 240, (65 * c + 80) % 240, (40 * (r + c) + 90) % 240)
            draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], fill=color)
            draw.ellipse([x0 + 25, y0 + 20, x0 + cell_w - 25, y0 + cell_h - 20], fill=(220, 190, 160))
    img.save(path, format="JPEG", quality=88)


def _make_cover_image(path: Path, width: int = 800, height: int = 1100) -> None:
    img = Image.new("RGB", (width, height), (45, 95, 72))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, width - 40, height - 40], fill=(170, 120, 95))
    img.save(path, format="JPEG", quality=90)


def test_clear_jobs_preserves_active_and_isolates_profiles(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "fk_jobs")
    client = TestClient(rt.app)

    # Set up Super User and record a Super User job while it is unlocked
    assert client.post("/api/profiles/superuser/setup", json={"password": "StrongPassword!1", "confirm_password": "StrongPassword!1"}).status_code == 200
    db_su = rt.db_for("superuser")
    su_job = rt.jobs.submit(profile="superuser", job_type="scan_incremental", db=db_su, blocking=True, fn=lambda cb, c: {"added": 5})

    # Switch back to Default and exercise Default job clearing
    assert client.post("/api/profiles/switch", json={"profile": "default"}).status_code == 200
    db_def = rt.db_for("default")

    # Submit a completed job and a failed job in Default
    done_job = rt.jobs.submit(profile="default", job_type="scan_incremental", db=db_def, blocking=True, fn=lambda cb, c: {"added": 2})
    def _fail(cb, c):
        raise RuntimeError("boom")
    failed_job = rt.jobs.submit(profile="default", job_type="duplicate_index", db=db_def, blocking=True, fn=_fail)
    done_job_2 = rt.jobs.submit(profile="default", job_type="bulk_stills", db=db_def, blocking=True, fn=lambda cb, c: {"generated": 1})

    # Start an active job in Default
    release = threading.Event()
    started = threading.Event()
    def _hold(cb, c):
        started.set()
        cb("Holding active task", 0.5, {})
        release.wait(timeout=5.0)
        return {"ok": True}

    active_job = rt.jobs.submit(profile="default", job_type="auto_group_faces", db=db_def, blocking=False, fn=_hold)
    assert started.wait(timeout=2.0)

    try:
        # Dismissing a single active job MUST fail with 409
        r_active = client.delete(f"/api/jobs/{active_job['id']}")
        assert r_active.status_code == 409

        # Dismissing an unknown job returns 404
        assert client.delete("/api/jobs/nonexistent-id").status_code == 404

        # Dismiss one finished job
        r_one = client.delete(f"/api/jobs/{done_job['id']}")
        assert r_one.status_code == 200
        assert r_one.json()["cleared"] == 1
        remaining_ids = {j["id"] for j in client.get("/api/jobs").json()["jobs"]}
        assert done_job["id"] not in remaining_ids
        assert failed_job["id"] in remaining_ids
        assert done_job_2["id"] in remaining_ids
        assert active_job["id"] in remaining_ids

        # Clear all finished -> removes failed_job & done_job_2, preserves active_job!
        r_clear = client.post("/api/jobs/clear")
        assert r_clear.status_code == 200
        body = r_clear.json()
        assert body["cleared"] == 2
        assert body["remaining_active"] == 1
        remaining_after = client.get("/api/jobs").json()["jobs"]
        assert [j["id"] for j in remaining_after] == [active_job["id"]]

        # Re-unlock Super User and verify its job history is completely untouched
        assert client.post("/api/profiles/switch", json={"profile": "superuser", "password": "StrongPassword!1"}).status_code == 200
        assert any(j["id"] == su_job["id"] for j in client.get("/api/jobs").json()["jobs"])
        assert client.post("/api/profiles/switch", json={"profile": "default"}).status_code == 200
    finally:
        release.set()
        deadline = time.time() + 3.0
        while time.time() < deadline:
            cur = rt.jobs.get(active_job["id"], "default", db_def)
            if cur and cur["status"] == "completed":
                break
            time.sleep(0.05)


def test_minimize_to_tray_setting_persists_across_reload(tmp_path: Path):
    data_dir = tmp_path / "fk_tray"
    rt = FramekeepRuntime(data_dir=data_dir)
    client = TestClient(rt.app)

    s0 = client.get("/api/companion/settings").json()["remote"]
    assert s0["minimize_to_tray"] is False

    r1 = client.put("/api/companion/settings", json={"minimize_to_tray": True})
    assert r1.status_code == 200
    assert r1.json()["remote"]["minimize_to_tray"] is True

    # Reload ConfigStore from disk to prove persistence
    reloaded = ConfigStore(data_dir)
    assert reloaded.config.remote.minimize_to_tray is True

    r2 = client.put("/api/companion/settings", json={"minimize_to_tray": False})
    assert r2.status_code == 200
    assert r2.json()["remote"]["minimize_to_tray"] is False
    assert ConfigStore(data_dir).config.remote.minimize_to_tray is False


def test_same_folder_sheet_and_cover_detection_and_live_detail_sync(tmp_path: Path):
    # Case 1: Single-video folder with generic `sheet.jpg` and `cover.jpg`
    single_dir = tmp_path / "single_video_folder"
    single_dir.mkdir()
    vid_single = single_dir / "MyScene.mp4"
    _make_video(vid_single, 122.0)

    # Case 2: Multi-video folder with landscape 3x3 grid contact sheet (named ambiguously as `ClipB_01.jpg`)
    #         and explicit `ClipB-cover.jpg` + `ClipA_contact.jpg`
    multi_dir = tmp_path / "multi_folder"
    multi_dir.mkdir()
    vid_a = multi_dir / "ClipA.mp4"
    vid_b = multi_dir / "ClipB.mp4"
    _make_video(vid_a, 122.0)
    _make_video(vid_b, 122.0)

    _make_landscape_grid_sheet(multi_dir / "ClipA_contact.jpg")
    _make_landscape_grid_sheet(multi_dir / "ClipB_01.jpg")
    _make_cover_image(multi_dir / "ClipB-cover.jpg")

    found_b = discover_sidecars_for_video(vid_b)
    kinds_b = {Path(x["path"]).name: x["kind"] for x in found_b}
    assert kinds_b.get("ClipB_01.jpg") == "sheet"
    assert kinds_b.get("ClipB-cover.jpg") == "cover"

    rt = FramekeepRuntime(data_dir=tmp_path / "fk_sidecars")
    client = TestClient(rt.app)
    client.post("/api/sources", json={"path": str(single_dir), "name": "Single"})
    client.post("/api/sources", json={"path": str(multi_dir), "name": "Multi"})
    client.post("/api/scan/incremental", json={"blocking": True})

    items = {v["filename"]: v for v in client.get("/api/videos").json()["items"]}
    single_v = items["MyScene.mp4"]
    clip_a = items["ClipA.mp4"]
    clip_b = items["ClipB.mp4"]

    # Initially single_dir has no cover/sheet
    assert single_v["has_sheet"] is False
    assert single_v["has_still"] is False

    # Multi-video folder: sheets go ONLY into sheet_path; cover goes ONLY into still_path!
    assert clip_a["has_sheet"] is True
    assert Path(clip_a["sheet_path"]).name == "ClipA_contact.jpg"
    assert clip_a["has_still"] is False  # NEVER duplicate contact sheet into Cover!

    assert clip_b["has_sheet"] is True
    assert Path(clip_b["sheet_path"]).name == "ClipB_01.jpg"
    assert clip_b["has_still"] is True
    assert clip_b["still_kind"] == "cover"
    assert Path(clip_b["still_path"]).name == "ClipB-cover.jpg"
    assert clip_b["still_path"] != clip_b["sheet_path"]

    # Drop generic `sheet.jpg` and `cover.jpg` into single-video folder AFTER scan ->
    # opening GET /api/videos/{id} MUST auto-detect both immediately!
    _make_landscape_grid_sheet(single_dir / "sheet.jpg")
    _make_cover_image(single_dir / "cover.jpg")

    detail = client.get(f"/api/videos/{single_v['id']}").json()["video"]
    assert detail["has_sheet"] is True
    assert Path(detail["sheet_path"]).name == "sheet.jpg"
    assert detail["has_still"] is True
    assert detail["still_kind"] == "cover"
    assert Path(detail["still_path"]).name == "cover.jpg"
    assert detail["still_path"] != detail["sheet_path"]

    # Both images serve cleanly
    assert client.get(f"/api/videos/{single_v['id']}/sheet-image?preview=1").status_code == 200
    assert client.get(f"/api/videos/{single_v['id']}/still-image").status_code == 200


def test_ai_cover_generation_default_and_superuser(tmp_path: Path):
    src = tmp_path / "ai_cover_src"
    src.mkdir()
    vid_path = src / "DemoClip.mp4"
    _make_video(vid_path, 122.0)

    rt = FramekeepRuntime(data_dir=tmp_path / "fk_ai_cover")
    client = TestClient(rt.app)

    # Default profile
    client.post("/api/sources", json={"path": str(src), "name": "Demo"})
    client.post("/api/scan/incremental", json={"blocking": True})
    vid = client.get("/api/videos").json()["items"][0]

    res = client.post(f"/api/videos/{vid['id']}/cover/generate-ai")
    assert res.status_code == 200, res.text
    payload = res.json()
    assert payload["still_kind"] == "ai_cover"
    assert payload["timestamp_sec"] >= 0
    assert payload["model_used"]
    assert payload["score"] > 0

    img_resp = client.get(f"/api/videos/{vid['id']}/still-image")
    assert img_resp.status_code == 200
    assert img_resp.content[:2] == b"\xff\xd8"  # Valid JPEG SOI

    # Super User encrypted profile
    assert client.post("/api/profiles/superuser/setup", json={"password": "StrongPassword!9", "confirm_password": "StrongPassword!9"}).status_code == 200
    client.post("/api/sources", json={"path": str(src), "name": "PrivateDemo"})
    client.post("/api/scan/incremental", json={"blocking": True})
    su_vid = client.get("/api/videos").json()["items"][0]

    su_res = client.post(f"/api/videos/{su_vid['id']}/cover/generate-ai")
    assert su_res.status_code == 200, su_res.text
    assert su_res.json()["still_kind"] == "ai_cover"
    su_img = client.get(f"/api/videos/{su_vid['id']}/still-image")
    assert su_img.status_code == 200
    assert su_img.content[:2] == b"\xff\xd8"


def test_orphaned_running_jobs_auto_reconciled_on_startup_and_cancel_clear(tmp_path: Path):
    data_dir = tmp_path / "fk_orphan_jobs"
    rt1 = FramekeepRuntime(data_dir=data_dir)
    c1 = TestClient(rt1.app)
    assert c1.post("/api/profiles/superuser/setup", json={"password": "StrongPassword!1", "confirm_password": "StrongPassword!1"}).status_code == 200

    # Inject raw zombie 'running' rows directly into Default & Super User DBs simulating a crash/upgrade
    now = time.time()
    for prof in ("default", "superuser"):
        with rt1.db_for(prof).tx() as conn:
            conn.execute(
                """
                INSERT INTO job_history (id, job_type, status, stage, progress, summary_json, error, started_at, finished_at)
                VALUES (?, 'scan_faces_folder', 'running', 'Scanning faces...', 0.3, '{}', NULL, ?, NULL)
                """,
                (f"zombie_{prof}", now - 600),
            )
    # Close DBs directly WITHOUT calling shutdown_all so zombie rows survive into the next launch (like a crash)
    rt1.lan_server.stop(preserve_preference=True)
    rt1.db_manager.close_all()

    # Launch fresh runtime -> startup reconciliation MUST auto-heal both profiles!
    rt2 = FramekeepRuntime(data_dir=data_dir)
    c2 = TestClient(rt2.app)

    def_jobs = c2.get("/api/jobs").json()["jobs"]
    assert len(def_jobs) == 1
    assert def_jobs[0]["id"] == "zombie_default"
    assert def_jobs[0]["status"] == "failed"
    assert def_jobs[0]["finished_at"] is not None

    # Can clear healed job immediately
    r_clr = c2.post("/api/jobs/clear")
    assert r_clr.status_code == 200
    assert r_clr.json()["cleared"] == 1
    assert c2.get("/api/jobs").json()["jobs"] == []

    # Unlock Super User -> its zombie row MUST also be auto-healed!
    assert c2.post("/api/profiles/switch", json={"profile": "superuser", "password": "StrongPassword!1"}).status_code == 200
    su_jobs = c2.get("/api/jobs").json()["jobs"]
    assert len(su_jobs) == 1
    assert su_jobs[0]["id"] == "zombie_superuser"
    assert su_jobs[0]["status"] == "failed"
    assert c2.post("/api/profiles/switch", json={"profile": "default"}).status_code == 200

    # Simulate mid-run orphaned DB rows (no live worker in memory):
    with rt2.db_for("default").tx() as conn:
        for oid in ("orphan_cancel", "orphan_dismiss"):
            conn.execute(
                """
                INSERT INTO job_history (id, job_type, status, stage, progress, summary_json, error, started_at, finished_at)
                VALUES (?, 'auto_group_faces', 'running', 'Stuck...', 0.1, '{}', NULL, ?, NULL)
                """,
                (oid, now - 120),
            )

    # Cancel MUST heal the orphaned DB row cleanly instead of returning False
    r_cancel = c2.post("/api/jobs/orphan_cancel/cancel")
    assert r_cancel.status_code == 200
    assert r_cancel.json()["cancelled"] is True
    assert rt2.jobs.get("orphan_cancel", "default", rt2.db_for("default"))["status"] == "cancelled"

    # Dismiss MUST delete the orphaned DB row cleanly (HTTP 200, NOT 409!)
    r_dismiss = c2.delete("/api/jobs/orphan_dismiss")
    assert r_dismiss.status_code == 200
    assert r_dismiss.json()["cleared"] == 1

    # Clear remaining cancelled row cleanly
    assert c2.post("/api/jobs/clear").status_code == 200
    assert c2.get("/api/jobs").json()["jobs"] == []

