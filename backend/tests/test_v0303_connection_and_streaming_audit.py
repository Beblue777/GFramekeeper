"""Comprehensive tests for GFramekeep 0.30.3 iOS<->PC connection, security, TLS, and AV1/HEVC fMP4 HLS fixes."""

from __future__ import annotations

import datetime
import json
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from fastapi.testclient import TestClient

from framekeep.api import FramekeepRuntime
from framekeep.crypto import compute_cert_pins, ensure_tls_certificate
from framekeep.lan_server import (
    _HTTPStreamOnlyASGIWrapper,
    list_network_adapters,
    pick_primary_lan_ip,
)
from framekeep.media import find_ffmpeg_binary
from framekeep.streaming import compute_rendition_dimensions


def _make_video(path: Path, *, width: int = 1280, height: int = 720, duration: float = 20.0) -> None:
    ffmpeg = find_ffmpeg_binary("ffmpeg")
    subprocess.run(
        [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc2=size={width}x{height}:rate=30:duration={duration}",
            "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={duration}",
            "-c:v", "h264_nvenc", "-preset", "p1", "-b:v", "2500k", "-g", "60",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
            str(path),
        ],
        check=True,
    )


def _probe_streams(path: Path) -> list[dict]:
    ffprobe = find_ffmpeg_binary("ffprobe")
    res = subprocess.run(
        [ffprobe, "-v", "quiet", "-print_format", "json", "-show_streams", str(path)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(res.stdout)["streams"]


def _seed_video(rt: FramekeepRuntime, src_dir: Path, vpath: Path, *, duration: float = 124.0, width: int = 1280, height: int = 720, ext: str = "mp4", video_codec: str = "h264", audio_codec: str = "aac", bitrate: int = 2_600_000, profile: str = "default") -> int:
    db = rt.db_for(profile)
    now = time.time()
    with db.tx() as conn:
        row = conn.execute("SELECT id FROM sources WHERE path = ?", (str(src_dir),)).fetchone()
        if row:
            sid = int(row["id"])
        else:
            conn.execute(
                "INSERT INTO sources(path, name, status, created_at) VALUES (?, 'src', 'online', ?)",
                (str(src_dir), now),
            )
            sid = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        conn.execute(
            """
            INSERT INTO videos(
                source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash,
                duration, width, height, bitrate, video_codec, audio_codec,
                probe_status, is_missing, res_bucket, added_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 1, 'qhash1', ?, ?, ?, ?, ?, ?, 'ok', 0, '720p', ?, ?)
            """,
            (sid, str(vpath), vpath.name, vpath.stem, ext, vpath.stat().st_size, duration, width, height, bitrate, video_codec, audio_codec, now, now),
        )
        return int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])


def test_tls_cert_validity_730_days_and_upgrades_legacy_3650_preserving_spki(tmp_path: Path):
    tls_dir = tmp_path / "tls"
    tls_dir.mkdir()
    # Create a legacy 3650-day cert first
    priv = ec.generate_private_key(ec.SECP256R1())
    subj = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Legacy")])
    now = datetime.datetime.now(datetime.timezone.utc)
    legacy_cert = (
        x509.CertificateBuilder()
        .subject_name(subj).issuer_name(subj)
        .public_key(priv.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=3650))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost"), x509.IPAddress(__import__("ipaddress").ip_address("127.0.0.1"))]), critical=False)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(priv, hashes.SHA256())
    )
    legacy_pem = legacy_cert.public_bytes(serialization.Encoding.PEM)
    (tls_dir / "framekeep-lan.crt.pem").write_bytes(legacy_pem)
    (tls_dir / "framekeep-lan.key.pem").write_bytes(
        priv.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    _, legacy_spki = compute_cert_pins(legacy_pem)

    info = ensure_tls_certificate(tls_dir)
    new_cert = x509.load_pem_x509_certificate(info.cert_path.read_bytes())
    span_days = (new_cert.not_valid_after_utc - new_cert.not_valid_before_utc).days
    assert span_days <= 731
    assert info.spki_sha256 == legacy_spki
    dns_names = set(new_cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value.get_values_for_type(x509.DNSName))
    assert "gframekeep.local" in dns_names


def test_http_compat_wrapper_allows_only_stream_get_head(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "fk_wrap")
    try:
        wrapped = _HTTPStreamOnlyASGIWrapper(rt.app)
        c = TestClient(wrapped)
        # Non-streaming sensitive routes MUST return 403 on HTTP compat port
        assert c.post("/api/companion/login", json={}).status_code == 403
        assert c.get("/api/videos").status_code == 403
        assert c.post("/api/profiles/switch", json={"profile": "superuser"}).status_code == 403
        assert c.post("/api/stream/sometok/revoke").status_code == 403
        assert c.get("/api/stream/sometok/revoke").status_code == 403
        # Stream GET/HEAD passes through to FastAPI (401 invalid token, NOT 403 guard)
        assert c.get("/api/stream/invalidtok/master.m3u8").status_code == 401
        assert c.head("/api/stream/invalidtok/master.m3u8").status_code == 401
    finally:
        rt.shutdown()


def test_vpn_adapter_deprioritized_over_physical_lan():
    import socket
    from types import SimpleNamespace

    fake_addrs = {
        "NordLynx": [SimpleNamespace(family=socket.AF_INET, address="10.5.0.2")],
        "Tailscale": [SimpleNamespace(family=socket.AF_INET, address="100.64.10.5")],
        "Ethernet": [SimpleNamespace(family=socket.AF_INET, address="192.168.10.2")],
    }
    fake_stats = {
        "NordLynx": SimpleNamespace(isup=True),
        "Tailscale": SimpleNamespace(isup=True),
        "Ethernet": SimpleNamespace(isup=True),
    }
    with patch("framekeep.lan_server.psutil.net_if_addrs", return_value=fake_addrs), patch(
        "framekeep.lan_server.psutil.net_if_stats", return_value=fake_stats
    ):
        adapters = list_network_adapters()
        assert adapters[1]["name"] == "Ethernet"
        assert adapters[1]["is_vpn_or_virtual"] is False
        assert any(a["name"] == "NordLynx" and a["is_vpn_or_virtual"] is True for a in adapters)
        assert pick_primary_lan_ip("0.0.0.0") == "192.168.10.2"


def test_profiles_status_returns_401_not_500_and_port_bounds_checked(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "fk_status")
    try:
        c = TestClient(rt.app)
        r = c.get("/api/profiles/status", headers={"Authorization": "Bearer dead-token", "X-Framekeep-Client": "companion"})
        assert r.status_code == 401
        assert c.put("/api/companion/settings", json={"port": 65535}).status_code == 400
        assert c.put("/api/companion/settings", json={"port": 0}).status_code == 400
    finally:
        rt.shutdown()


def test_sd_native_bandwidth_not_inflated():
    _, _, br_h264 = compute_rendition_dimensions(640, 360, "native", codec="h264", src_bitrate_bps=1_000_000)
    _, _, br_av1 = compute_rendition_dimensions(640, 360, "native", codec="av1", src_bitrate_bps=1_000_000)
    assert br_h264 <= 1500
    assert br_av1 < br_h264


def test_mpegts_pts_continuity_monotonic(tmp_path: Path):
    src_dir = tmp_path / "ts_src"
    src_dir.mkdir()
    vpath = src_dir / "clip.mp4"
    _make_video(vpath, width=640, height=360, duration=14.0)

    rt = FramekeepRuntime(data_dir=tmp_path / "fk_ts")
    try:
        vid = _seed_video(rt, src_dir, vpath, duration=14.0, width=640, height=360)
        c = TestClient(rt.app)
        sres = c.post(f"/api/videos/{vid}/stream-url", json={"quality": "native"}).json()
        tok = sres["stream_token"]
        starts = []
        for idx in (0, 1, 2):
            seg = c.get(f"/api/stream/{tok}/segment/native/{idx}.ts")
            assert seg.status_code == 200
            tmp_seg = tmp_path / f"check_{idx}.ts"
            tmp_seg.write_bytes(seg.content)
            vstream = next(s for s in _probe_streams(tmp_seg) if s["codec_type"] == "video")
            starts.append(float(vstream["start_time"]))
        assert starts[0] < 0.5
        assert 3.8 <= starts[1] <= 4.3
        assert 7.8 <= starts[2] <= 8.3
    finally:
        rt.shutdown()


def test_av1_and_hevc_fmp4_hls_end_to_end_and_seek(tmp_path: Path):
    src_dir = tmp_path / "fmp4_src"
    src_dir.mkdir()
    vpath = src_dir / "hd.mp4"
    _make_video(vpath, width=1280, height=720, duration=20.0)

    rt = FramekeepRuntime(data_dir=tmp_path / "fk_fmp4")
    try:
        vid = _seed_video(rt, src_dir, vpath, duration=20.0, width=1280, height=720)
        c = TestClient(rt.app)

        for requested_codec, expected_tag in (("av1", "av01"), ("hevc", "hvc1")):
            resp = c.post(
                f"/api/videos/{vid}/stream-url",
                json={
                    "quality": "auto",
                    "codec": requested_codec,
                    "supported_codecs": ["av1", "hevc", "h264"],
                    "container": "fmp4",
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["codec"] == requested_codec
            assert data["container"] == "fmp4"
            assert data["direct_play_url"] is None
            tok = data["stream_token"]

            master = c.get(f"/api/stream/{tok}/master.m3u8")
            assert master.status_code == 200
            assert "#EXT-X-VERSION:7" in master.text
            assert expected_tag in master.text

            variant = c.get(f"/api/stream/{tok}/variant/native.m3u8")
            assert variant.status_code == 200
            assert "#EXT-X-MAP:URI=" in variant.text
            assert ".m4s" in variant.text

            init_resp = c.get(f"/api/stream/{tok}/init/native/init.mp4")
            assert init_resp.status_code == 200
            seg0 = c.get(f"/api/stream/{tok}/segment/native/0.m4s")
            assert seg0.status_code == 200
            seg3 = c.get(f"/api/stream/{tok}/segment/native/3.m4s")  # 12s seek!
            assert seg3.status_code == 200

            comb = tmp_path / f"{requested_codec}_seek3.mp4"
            comb.write_bytes(init_resp.content + seg3.content)
            streams = _probe_streams(comb)
            vstream = next(s for s in streams if s["codec_type"] == "video")
            assert vstream["codec_tag_string"] == expected_tag
            assert float(vstream["start_time"]) >= 11.8
    finally:
        rt.shutdown()


def test_direct_play_for_share_no_prewarm_and_token_ttl_sliding(tmp_path: Path):
    src_dir = tmp_path / "dp_src"
    src_dir.mkdir()
    vpath = src_dir / "native_h264.mp4"
    _make_video(vpath, width=640, height=360, duration=12.0)

    rt = FramekeepRuntime(data_dir=tmp_path / "fk_dp")
    try:
        vid = _seed_video(rt, src_dir, vpath, duration=3600.0, width=640, height=360, ext="mp4", video_codec="h264", audio_codec="aac")
        c = TestClient(rt.app)

        # for_share=True must NOT trigger HLS prewarming
        sh_res = c.post(f"/api/videos/{vid}/stream-url", json={"quality": "native", "for_share": True}).json()
        assert sh_res["direct_play_url"] is None
        time.sleep(0.2)
        assert list((tmp_path / "fk_dp" / "hls_cache").rglob("*.ts")) == []
        assert list((tmp_path / "fk_dp" / "hls_cache").rglob("*.m4s")) == []

        # Native compatible MP4 returns Direct Play URL with HTTP Range 206 support and long TTL
        dp_res = c.post(
            f"/api/videos/{vid}/stream-url",
            json={"quality": "native", "supported_codecs": ["av1", "hevc", "h264"], "container": "fmp4"},
        ).json()
        assert dp_res["direct_play_url"] is not None
        assert dp_res["expires_at"] - time.time() > 3500
        tok = dp_res["stream_token"]
        r206 = c.get(f"/api/stream/{tok}/direct", headers={"Range": "bytes=0-2047"})
        assert r206.status_code == 206
        assert len(r206.content) == 2048

        # Sliding TTL refresh check
        st_obj = rt.sessions._stream_tokens[tok]
        st_obj.expires_at = time.time() + 100
        rt.sessions.validate_stream_token(tok, slide_ttl=True)
        assert st_obj.expires_at > time.time() + 1500

        # Non-native quality does NOT return Direct Play URL
        q720 = c.post(
            f"/api/videos/{vid}/stream-url",
            json={"quality": "720p", "supported_codecs": ["hevc", "h264"], "container": "fmp4"},
        ).json()
        assert q720["direct_play_url"] is None
    finally:
        rt.shutdown()


def test_superuser_hls_cache_isolated_and_purged_on_lock(tmp_path: Path):
    src_dir = tmp_path / "su_src"
    src_dir.mkdir()
    vpath = src_dir / "private.mp4"
    _make_video(vpath, width=640, height=360, duration=8.0)

    rt = FramekeepRuntime(data_dir=tmp_path / "fk_su")
    try:
        c = TestClient(rt.app)
        setup = c.post("/api/profiles/superuser/setup", json={"password": "SuperSecretPassword1!", "confirm_password": "SuperSecretPassword1!"})
        assert setup.status_code == 200
        su_vid = _seed_video(rt, src_dir, vpath, duration=8.0, width=640, height=360, profile="superuser")

        su_res = c.post(f"/api/videos/{su_vid}/stream-url", json={"quality": "native"}).json()
        seg0 = c.get(f"/api/stream/{su_res['stream_token']}/segment/native/0.ts")
        assert seg0.status_code == 200
        su_cache_dir = tmp_path / "fk_su" / "hls_cache" / "superuser"
        assert su_cache_dir.is_dir() and any(su_cache_dir.rglob("*.ts"))

        # Locking Super User immediately wipes plaintext Super User HLS segments
        lock = c.post("/api/profiles/superuser/lock")
        assert lock.status_code == 200
        assert not su_cache_dir.exists()
    finally:
        rt.shutdown()
