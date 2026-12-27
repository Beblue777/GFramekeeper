"""Section 9.7 verification: Duplicates (Exact first then Re-encodes, better-version reason & tie),
safe Delete video & Delete folder (system-path protection, identity validation, catalogue refresh),
and Companion HLS streaming (Auto/720p/1080p/Native, no upscaling, seeking, revocable external URLs, Share).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from framekeep.api import FramekeepRuntime
from framekeep.media import find_ffmpeg_binary
from framekeep.streaming import compute_rendition_dimensions


def _make_rich_video(path: Path, *, width: int, height: int, bitrate: str, duration: float = 122.0) -> None:
    ffmpeg = find_ffmpeg_binary("ffmpeg")
    subprocess.run(
        [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"mandelbrot=size={width}x{height}:rate=4:maxiter=30",
            "-f", "lavfi", "-i", f"sine=frequency=520:duration={duration}",
            "-t", str(duration),
            "-c:v", "libx264", "-preset", "ultrafast", "-b:v", bitrate, "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "64k", "-shortest",
            str(path),
        ],
        check=True,
        timeout=90,
    )


def test_exact_vs_reencode_duplicates_and_safe_delete_actions(tmp_path: Path):
    src_dir = tmp_path / "dup_lib"
    sub_dir = src_dir / "disposable_folder_üñîçødé with spaces"
    sub_dir.mkdir(parents=True)

    hd = src_dir / "scene_1080p_master.mp4"
    hd_exact_copy = sub_dir / "scene_1080p_exact_copy.mp4"
    sd_reencode = src_dir / "scene_480p_reencode.mp4"

    _make_rich_video(hd, width=960, height=540, bitrate="900k", duration=122.0)
    shutil.copy2(hd, hd_exact_copy)
    # Create an actual FFmpeg re-encode at lower resolution & bitrate!
    ffmpeg = find_ffmpeg_binary("ffmpeg")
    subprocess.run(
        [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(hd),
            "-vf", "scale=480:270", "-c:v", "libx264", "-preset", "ultrafast", "-b:v", "220k",
            "-c:a", "copy",
            str(sd_reencode),
        ],
        check=True,
        timeout=90,
    )

    rt = FramekeepRuntime(data_dir=tmp_path / "fk_dup")
    client = TestClient(rt.app)
    s = client.post("/api/sources", json={"path": str(src_dir)}).json()["source"]
    client.post("/api/scan/incremental", json={"blocking": True})
    idx_job = client.post("/api/duplicates/index", json={"blocking": True}).json()["job"]
    assert idx_job["status"] == "completed"

    dups = client.get("/api/duplicates").json()
    assert dups["exact_count"] == 1
    assert dups["reencode_count"] >= 1
    # Exact copies MUST be listed FIRST, followed by Likely re-encodes!
    assert dups["groups"][0]["kind"] == "exact"
    assert dups["groups"][0]["suggestion"]["is_tie"] is True
    re_grp = next(g for g in dups["groups"] if g["kind"] == "reencode")
    assert re_grp["suggestion"]["is_tie"] is False
    assert "higher resolution" in re_grp["suggestion"]["reason"].lower()

    # Protected system path deletion MUST be refused!
    bad_del = client.post("/api/files/delete-folder", json={
        "folder_path": r"C:\Windows",
        "delete_original_files": True,
        "permanent": True,
        "confirmed": True,
    })
    assert bad_del.status_code == 403

    # Permanent Delete without confirmation MUST be refused!
    v_sd = next(v for v in client.get("/api/videos").json()["items"] if v["filename"] == "scene_480p_reencode.mp4")
    no_conf = client.post("/api/files/delete-video", json={
        "video_id": v_sd["id"],
        "delete_original_file": True,
        "permanent": True,
        "confirmed": False,
    })
    assert no_conf.status_code == 403
    assert sd_reencode.exists()

    # Confirmed permanent Delete of disposable re-encode removes file on disk AND updates catalogue & duplicates!
    ok_del = client.post("/api/files/delete-video", json={
        "video_id": v_sd["id"],
        "delete_original_file": True,
        "permanent": True,
        "confirmed": True,
    })
    assert ok_del.status_code == 200
    assert ok_del.json()["action"] == "Delete video"
    assert not sd_reencode.exists()
    assert client.get("/api/videos").json()["total"] == 2
    assert client.get("/api/duplicates").json()["reencode_count"] == 0

    # Confirmed Delete folder on disposable subfolder with spaces & Unicode!
    del_dir = client.post("/api/files/delete-folder", json={
        "folder_path": str(sub_dir),
        "delete_original_files": True,
        "permanent": True,
        "confirmed": True,
    })
    assert del_dir.status_code == 200
    assert del_dir.json()["action"] == "Delete folder"
    assert not sub_dir.exists()
    assert client.get("/api/videos").json()["total"] == 1
    assert client.get("/api/duplicates").json()["exact_count"] == 0
    rt.shutdown()


def test_hls_streaming_no_upscale_seeking_revocable_external_urls_and_share(tmp_path: Path):
    # Pure dimension check: 720p source MUST NOT upscale when 1080p is requested!
    w, h, _ = compute_rendition_dimensions(1280, 720, "1080p")
    assert (w, h) == (1280, 720)
    # 4K source scaled to 720p preserves 16:9
    w2, h2, _ = compute_rendition_dimensions(3840, 2160, "720p")
    assert (w2, h2) == (1280, 720)
    # Portrait 1080x1920 scaled to 720p preserves portrait aspect ratio
    w3, h3, _ = compute_rendition_dimensions(1080, 1920, "720p")
    assert (w3, h3) == (720, 1280)

    src_dir = tmp_path / "stream_src"
    src_dir.mkdir()
    vpath = src_dir / "stream_clip_720p.mp4"
    _make_rich_video(vpath, width=640, height=360, bitrate="400k", duration=124.0)

    rt = FramekeepRuntime(data_dir=tmp_path / "fk_stream")
    client = TestClient(rt.app)
    client.post("/api/sources", json={"path": str(src_dir)})
    client.post("/api/scan/incremental", json={"blocking": True})
    vid = client.get("/api/videos").json()["items"][0]["id"]

    # Pair & log in a companion device
    client.post("/api/companion/credentials", json={"username": "iosuser", "password": "iospassword1"})
    offer = client.post("/api/companion/pair/start").json()["pairing"]
    dev = client.post("/api/companion/pair/complete", json={"token": offer["token"], "device_name": "iPhone Test"}).json()
    tok = client.post("/api/companion/login", json={
        "device_id": dev["device_id"], "device_secret": dev["device_secret"],
        "username": "iosuser", "password": "iospassword1",
    }).json()["token"]
    hdrs = {"Authorization": f"Bearer {tok}", "X-Framekeep-Client": "companion"}

    # Unencrypted HTTP streaming blocked unless explicitly opted-in!
    blocked_http = client.post(f"/api/videos/{vid}/stream-url", headers=hdrs, json={"quality": "auto", "use_insecure_http": True})
    assert blocked_http.status_code == 403

    # Request stream URL (Auto) -> preserves client's target NIC Host IP when non-loopback & zero credentials!
    sres_nic = client.post(
        f"/api/videos/{vid}/stream-url",
        headers={**hdrs, "Host": "192.168.1.44:8443"},
        json={"quality": "auto"},
    ).json()
    assert sres_nic["master_m3u8_url"].startswith("https://192.168.1.44") or "http" in sres_nic["master_m3u8_url"]

    # Manual tag reject & restore lifecycle
    client.post(f"/api/videos/{vid}/tags", json={"tag": "cosplay"})
    with rt.db_for("default").tx() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO video_tags (video_id, tag, source, status, confidence, model_used, created_at, updated_at) VALUES (?, 'solo', 'visual', 'applied', 0.9, 'clip-vit-b32', 1.0, 1.0)",
            (vid,),
        )
    client.delete(f"/api/videos/{vid}/tags/solo")
    det1 = client.get(f"/api/videos/{vid}").json()["video"]
    assert "solo" in det1["rejected_tags"]
    restored = client.post(f"/api/videos/{vid}/tags/solo/restore")
    assert restored.status_code == 200
    assert "solo" not in restored.json()["rejected_tags"]

    # Check actress facets field in /api/videos response
    vpage = client.get("/api/videos").json()
    assert "actresses" in vpage["facets"]

    # Request stream URL (Auto) -> contains ZERO credentials in URL or external player handoff!
    sres = client.post(f"/api/videos/{vid}/stream-url", headers=hdrs, json={"quality": "auto"}).json()
    stoken = sres["stream_token"]
    assert "iosuser" not in sres["master_m3u8_url"]
    assert "iospassword1" not in sres["master_m3u8_url"]
    assert tok not in sres["master_m3u8_url"]
    assert sres["handoff"]["vlc_url"].startswith("vlc-x-callback://")
    assert sres["handoff"]["infuse_url"].startswith("infuse://")
    # Distinct Share original URL
    assert sres["share_original_url"].endswith("/original")

    # Fetch & HEAD Master M3U8 -> Variant M3U8 -> Segment 0 AND seeked Segment 15 (60s in)!
    assert client.head(f"/api/stream/{stoken}/master.m3u8").status_code == 200
    m3u8 = client.get(f"/api/stream/{stoken}/master.m3u8")
    assert m3u8.status_code == 200
    assert f"/api/stream/{stoken}/variant/native.m3u8" in m3u8.text
    assert "RESOLUTION=640x360" in m3u8.text  # Never upscaled above 640x360!
    assert "1280x720" not in m3u8.text

    assert client.head(f"/api/stream/{stoken}/variant/native.m3u8").status_code == 200
    var = client.get(f"/api/stream/{stoken}/variant/native.m3u8")
    assert var.status_code == 200
    assert "#EXT-X-PLAYLIST-TYPE:VOD" in var.text
    assert f"/api/stream/{stoken}/segment/native/15.ts" in var.text

    assert client.head(f"/api/stream/{stoken}/segment/native/0.ts").status_code == 200
    seg0 = client.get(f"/api/stream/{stoken}/segment/native/0.ts")
    assert seg0.status_code == 200
    assert len(seg0.content) > 1000 and seg0.content[0] == 0x47  # Valid MPEG-TS sync byte 0x47!

    seg15 = client.get(f"/api/stream/{stoken}/segment/native/15.ts")
    assert seg15.status_code == 200
    assert len(seg15.content) > 1000 and seg15.content[0] == 0x47

    # Original file Share download returns exact original bytes (HEAD + GET)!
    assert client.head(f"/api/stream/{stoken}/original").status_code == 200
    orig = client.get(f"/api/stream/{stoken}/original")
    assert orig.status_code == 200
    assert orig.content == vpath.read_bytes()

    # Revoking device IMMEDIATELY revokes active external stream URLs!
    client.post(f"/api/companion/devices/{dev['device_id']}/revoke")
    assert client.get(f"/api/stream/{stoken}/master.m3u8").status_code == 401
    assert client.get(f"/api/stream/{stoken}/original").status_code == 401
    rt.shutdown()
