"""iOS in-app playback contract: stream-url JSON, Direct Play, and uncompressed HLS."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

from fastapi.testclient import TestClient

from framekeep.api import FramekeepRuntime
from framekeep.media import find_ffmpeg_binary
from framekeep.streaming import HLSStreamCache, build_variant_playlist


IOS_AUTO_PAYLOAD = {
    "quality": "auto",
    "use_insecure_http": False,
    "codec": "auto",
    "supported_codecs": ["hevc", "h264"],
    "container": "fmp4",
    "for_share": False,
}

IOS_STREAM_URL_KEYS = (
    "stream_token",
    "expires_at",
    "quality",
    "codec",
    "container",
    "direct_play",
    "direct_play_url",
    "available_qualities",
    "encrypted",
    "master_m3u8_url",
    "share_original_url",
    "handoff",
    "size_bytes",
)


def _make_mp4(path: Path, *, codec: str = "libx264", duration: float = 8.0, tag: str | None = None) -> None:
    ffmpeg = find_ffmpeg_binary("ffmpeg")
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc2=size=1280x720:rate=30:duration={duration}",
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={duration}",
        "-c:v", codec, "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
    ]
    if codec == "libx264":
        cmd.extend(["-preset", "veryfast", "-profile:v", "high"])
    if codec == "libx265":
        cmd.extend(["-preset", "ultrafast", "-tag:v", "hvc1"])
    if tag:
        cmd.extend(["-tag:v", tag])
    cmd.append(str(path))
    subprocess.run(cmd, check=True)


def _seed_video(
    rt: FramekeepRuntime,
    src_dir: Path,
    vpath: Path,
    *,
    duration: float,
    ext: str,
    video_codec: str,
    audio_codec: str = "aac",
) -> int:
    db = rt.db_for("default")
    now = time.time()
    with db.tx() as conn:
        row = conn.execute("SELECT id FROM sources WHERE path = ?", (str(src_dir),)).fetchone()
        if row:
            sid = int(row["id"])
        else:
            conn.execute(
                "INSERT INTO sources(path, name, status, created_at) VALUES (?, 'Library', 'online', ?)",
                (str(src_dir), now),
            )
            sid = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        conn.execute(
            """
            INSERT INTO videos(
                source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash,
                duration, width, height, bitrate, video_codec, audio_codec,
                probe_status, is_missing, res_bucket, added_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, 1280, 720, 2500000, ?, ?, 'ok', 0, '720p', ?, ?)
            """,
            (
                sid,
                str(vpath),
                vpath.name,
                vpath.stem,
                ext,
                vpath.stat().st_size,
                f"q-{vpath.name}",
                duration,
                video_codec,
                audio_codec,
                now,
                now,
            ),
        )
        return int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])


def _companion_headers(client: TestClient) -> dict[str, str]:
    client.post("/api/companion/credentials", json={"username": "iosuser", "password": "iospassword1"})
    offer = client.post("/api/companion/pair/start").json()["pairing"]
    dev = client.post(
        "/api/companion/pair/complete",
        json={"token": offer["token"], "device_name": "iPhone Test"},
    ).json()
    login = client.post(
        "/api/companion/login",
        json={
            "device_id": dev["device_id"],
            "device_secret": dev["device_secret"],
            "username": "iosuser",
            "password": "iospassword1",
        },
    ).json()
    return {
        "Authorization": f"Bearer {login['token']}",
        "X-Framekeep-Client": "companion",
        "X-Framekeep-Profile": "default",
        "X-Framekeep-Epoch": str(login.get("epoch", 1)),
        "Host": "192.168.10.20:8443",
    }


def test_ios_auto_direct_play_h264_and_hevc_mp4(tmp_path: Path) -> None:
    src = tmp_path / "lib"
    src.mkdir()
    h264 = src / "h264.mp4"
    hevc = src / "hevc.mp4"
    _make_mp4(h264, codec="libx264")
    _make_mp4(hevc, codec="libx265")

    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        client = TestClient(rt.app)
        hdrs = _companion_headers(client)
        h264_id = _seed_video(rt, src, h264, duration=180.0, ext="mp4", video_codec="h264")
        hevc_id = _seed_video(rt, src, hevc, duration=180.0, ext="mp4", video_codec="hevc")

        cache = HLSStreamCache(cache_root=tmp_path / "neg")
        auto_h264 = cache.negotiate_stream_profile(
            requested_codec="auto",
            supported_codecs=["hevc", "h264"],
            requested_container="fmp4",
            src_video_codec="h264",
            src_audio_codec="aac",
            src_ext="mp4",
            quality="auto",
        )
        assert auto_h264["direct_play"] is True
        explicit_h264 = cache.negotiate_stream_profile(
            requested_codec="h264",
            supported_codecs=["hevc", "h264"],
            requested_container="fmp4",
            src_video_codec="hevc",
            src_audio_codec="aac",
            src_ext="mp4",
            quality="auto",
        )
        assert explicit_h264["direct_play"] is False

        for vid, codec in ((h264_id, "h264"), (hevc_id, "hevc")):
            res = client.post(f"/api/videos/{vid}/stream-url", headers=hdrs, json=IOS_AUTO_PAYLOAD)
            assert res.status_code == 200, res.text
            body = res.json()
            for key in IOS_STREAM_URL_KEYS:
                assert key in body
            assert isinstance(body["expires_at"], (int, float))
            assert body["direct_play"] is True
            assert body["direct_play_url"]
            assert body["direct_play_url"].endswith("/direct")
            assert "/api/stream/" in body["master_m3u8_url"]
            assert body["stream_token"] in body["master_m3u8_url"]
            assert "iosuser" not in body["master_m3u8_url"]
            assert hdrs["Authorization"].split(" ", 1)[1] not in body["master_m3u8_url"]
            assert body["handoff"]["vlc_url"].startswith("vlc-x-callback://")
            assert body["handoff"]["infuse_url"].startswith("infuse://")
            tok = body["stream_token"]
            ranged = client.get(
                f"/api/stream/{tok}/direct",
                headers={"Range": "bytes=0-2047", "Accept-Encoding": "gzip"},
            )
            assert ranged.status_code == 206
            assert len(ranged.content) == 2048
            assert ranged.headers.get("content-encoding") in (None, "identity")
            head = client.head(f"/api/stream/{tok}/direct")
            assert head.status_code == 200
            assert head.headers.get("accept-ranges") == "bytes"
            # Stream GETs are token-scoped and must not require the companion session header.
            assert client.get(f"/api/stream/{tok}/direct").status_code == 200
            _ = codec
    finally:
        rt.shutdown()


def test_ios_hls_for_incompatible_container_and_transcode_quality(tmp_path: Path) -> None:
    src = tmp_path / "lib"
    src.mkdir()
    mkv = src / "clip.mkv"
    ffmpeg = find_ffmpeg_binary("ffmpeg")
    subprocess.run(
        [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:duration=8",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=8",
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", str(mkv),
        ],
        check=True,
    )
    mp4 = src / "clip.mp4"
    _make_mp4(mp4)

    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        client = TestClient(rt.app)
        hdrs = _companion_headers(client)
        mkv_id = _seed_video(rt, src, mkv, duration=180.0, ext="mkv", video_codec="h264")
        mp4_id = _seed_video(rt, src, mp4, duration=180.0, ext="mp4", video_codec="h264")

        mkv_res = client.post(f"/api/videos/{mkv_id}/stream-url", headers=hdrs, json=IOS_AUTO_PAYLOAD)
        assert mkv_res.status_code == 200, mkv_res.text
        mkv_body = mkv_res.json()
        assert mkv_body["direct_play"] is False
        assert mkv_body["direct_play_url"] is None
        assert mkv_body["container"] == "fmp4"
        tok = mkv_body["stream_token"]

        master = client.get(
            f"/api/stream/{tok}/master.m3u8",
            headers={"Accept-Encoding": "gzip"},
        )
        assert master.status_code == 200
        assert "mpegurl" in (master.headers.get("content-type") or "")
        assert master.headers.get("content-encoding") in (None, "identity")
        assert master.text.startswith("#EXTM3U")
        variant_uri = [ln for ln in master.text.splitlines() if ln and not ln.startswith("#")][0]
        assert variant_uri.startswith("/api/stream/")

        variant = client.get(variant_uri, headers={"Accept-Encoding": "gzip"})
        assert variant.status_code == 200
        assert variant.headers.get("content-encoding") in (None, "identity")
        assert variant.text.startswith("#EXTM3U")
        assert "#EXT-X-MAP:URI=" in variant.text
        assert int(variant.headers.get("content-length") or len(variant.content)) == len(variant.content)
        # Catalogue videos are at least 120s, so the variant playlist exceeds gzip's 1 KiB floor.
        assert len(variant.content) > 1024

        init = client.get(f"/api/stream/{tok}/init/native/init.mp4", headers={"Accept-Encoding": "gzip"})
        assert init.status_code == 200
        assert init.headers.get("content-type", "").startswith("video/")
        assert init.content[4:8] == b"ftyp"
        seg = client.get(f"/api/stream/{tok}/segment/native/0.m4s")
        assert seg.status_code == 200
        assert len(seg.content) > 1000

        q720 = client.post(
            f"/api/videos/{mp4_id}/stream-url",
            headers=hdrs,
            json={**IOS_AUTO_PAYLOAD, "quality": "720p"},
        ).json()
        assert q720["direct_play"] is False
        assert q720["direct_play_url"] is None

        forced = client.post(
            f"/api/videos/{mp4_id}/stream-url",
            headers=hdrs,
            json={**IOS_AUTO_PAYLOAD, "force_hls": True, "codec": "h264", "supported_codecs": ["h264"]},
        ).json()
        assert forced["direct_play"] is False
        assert forced["codec"] == "h264"
    finally:
        rt.shutdown()


def test_hls_variant_playlist_is_not_gzipped_and_h264_matches_high_codecs(tmp_path: Path) -> None:
    body = build_variant_playlist(180.0, "native", token="tok", container="fmp4")
    assert len(body.encode("utf-8")) > 1024

    src = tmp_path / "clip.mp4"
    _make_mp4(src, duration=8.0)
    cache = HLSStreamCache(cache_root=tmp_path / "hls")
    seg = cache.get_or_build_segment(
        video_id=1,
        video_path=src,
        video_sig="sig",
        duration=8.0,
        src_w=1280,
        src_h=720,
        quality="native",
        segment_index=0,
        codec="h264",
        container="fmp4",
    )
    init = seg.parent / "init.mp4"
    data = init.read_bytes()
    idx = data.find(b"avcC")
    assert idx > 0
    profile_idc = data[idx + 5]
    # High profile is 100 (0x64). ultrafast previously emitted Baseline 66 while
    # the master playlist advertised avc1.640029.
    assert profile_idc == 100
