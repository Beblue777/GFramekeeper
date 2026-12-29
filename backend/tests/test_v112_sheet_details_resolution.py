"""Video Details must be able to fetch the native Screenshot Sheet, not only the preview."""

from __future__ import annotations

import io
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from framekeep.api import FramekeepRuntime
from framekeep.media import find_ffmpeg_binary


def _make_video(path: Path, duration_sec: float = 280.0) -> None:
    ffmpeg = find_ffmpeg_binary("ffmpeg")
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc2=size=1280x720:rate=2:duration={duration_sec}",
        "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration_sec}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "64k", "-shortest",
        str(path),
    ]
    subprocess.run(cmd, check=True, timeout=60)


def test_sheet_image_full_resolution_is_native_and_preview_stays_capped(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    _make_video(src_dir / "detail_sheet.mp4")

    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    client = TestClient(rt.app)
    try:
        client.post("/api/sources", json={"path": str(src_dir)})
        client.post("/api/scan/incremental", json={"blocking": True})
        video = client.get("/api/videos").json()["items"][0]
        vid = video["id"]
        generated = client.post(f"/api/videos/{vid}/sheet/generate").json()
        meta = generated["meta"]

        full_resp = client.get(f"/api/videos/{vid}/sheet-image")
        preview_resp = client.get(f"/api/videos/{vid}/sheet-image?preview=1")
        assert full_resp.status_code == 200
        assert preview_resp.status_code == 200

        full_im = Image.open(io.BytesIO(full_resp.content))
        preview_im = Image.open(io.BytesIO(preview_resp.content))
        assert full_im.size == (meta["total_w"], meta["total_h"])
        assert preview_im.size[0] <= 960
        assert preview_im.size[1] <= 3200
        assert preview_im.size != full_im.size
        assert len(preview_resp.content) < len(full_resp.content)

        detail = client.get(f"/api/videos/{vid}").json()["video"]
        assert detail["has_sheet"] is True
        assert detail["sheet_preview_rel"]
        preview_asset = client.get(f"/api/assets/default/{detail['sheet_preview_rel']}")
        assert preview_asset.status_code == 200
        asset_im = Image.open(io.BytesIO(preview_asset.content))
        assert asset_im.size == preview_im.size
    finally:
        rt.shutdown()
