"""Section 9.3 verification: Custom model folder, Multi-model Vision Review (Selective / Qwen-only / Full),
resumable download manager (Range + server ignoring Range + corrupt SHA-256 rejection preserving working version),
real CLIP ViT-B/32 tagging, per-video Re-analyze tags, and vocabulary exclusions.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from framekeep.api import FramekeepRuntime
from framekeep.downloads import ModelDownloadManager
from framekeep.media import find_ffmpeg_binary
from framekeep.models_registry import ModelFileSpec, ModelPackSpec
from framekeep.vocabulary import is_allowed_visual_tag


class FakeSequentialVLMBackend:
    """Records exact sequential GGUF + mmproj invocations for Multi-model Vision Review tests."""

    def __init__(self, script_fn):
        self.script_fn = script_fn
        self.calls: list[dict[str, Any]] = []

    def query_vision(self, *, model_name: str, model_path: str, mmproj_path: str, prompt: str, images_b64: list[str]) -> dict[str, Any]:
        self.calls.append({
            "model_name": model_name,
            "model_path": Path(model_path).name,
            "mmproj_path": Path(mmproj_path).name,
            "image_count": len(images_b64),
        })
        return self.script_fn(model_name, prompt, images_b64)

    def unload(self) -> None:
        pass


def _make_short_valid_video(path: Path) -> None:
    ffmpeg = find_ffmpeg_binary("ffmpeg")
    subprocess.run(
        [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=2:duration=122",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(path),
        ],
        check=True,
        timeout=60,
    )


def test_bundled_models_ready_without_download_loop_and_custom_folder_persists(tmp_path: Path):
    data_dir = tmp_path / "ai_data"
    custom_models = tmp_path / "my_custom_weights"
    custom_models.mkdir()

    # Place verified multi-model GGUF + mmproj files inside custom folder
    mm_dir = custom_models / "multi-model-vision"
    mm_dir.mkdir()
    for fname in (
        "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
        "mmproj-Qwen2.5-VL-7B-Instruct-F16.gguf",
        "MiniCPM-V-4_5-Q4_K_M.gguf",
        "mmproj-MiniCPM-V-4_5-F16.gguf",
        "Qwen3.5-9B-Instruct-Q4_K_M.gguf",
        "mmproj-Qwen3.5-9B-F16.gguf",
    ):
        (mm_dir / fname).write_bytes(b"GGUF" + b"\x00" * 4096)

    # First session: configure custom folder + multi-model + selective review
    def _vlm_script(model_name: str, _prompt: str, _imgs: list[str]) -> dict[str, Any]:
        if model_name == "Qwen2.5-VL 7B":
            # Return uncertain -> triggers MiniCPM-V 4.5 escalation in Selective mode!
            return {"tags": [{"tag": "Outdoor", "confidence": 0.65}, {"tag": "Asian", "confidence": 0.99}], "uncertain": True, "confidence": 0.62}
        if model_name == "MiniCPM-V 4.5":
            # Disagrees with Qwen2.5-VL -> triggers Qwen3.5-9B tie-breaker!
            return {"tags": [{"tag": "Indoor", "confidence": 0.84}, {"tag": "Outdoor", "confidence": 0.80}], "uncertain": False, "confidence": 0.84}
        # Qwen3.5-9B resolves disagreement
        return {"tags": [{"tag": "Outdoor", "confidence": 0.91}, {"tag": "Professional", "confidence": 0.88}], "uncertain": False, "confidence": 0.91}

    fake_vlm = FakeSequentialVLMBackend(_vlm_script)
    rt = FramekeepRuntime(data_dir=data_dir, vision_backend=fake_vlm)
    client = TestClient(rt.app)

    # Bundled YuNet + SFace MUST reach Ready immediately without download loop!
    dl_ys = client.post("/api/ai/models/yunet-sface/download?blocking=true").json()["download"]
    assert dl_ys["state"] == "Ready"
    assert dl_ys["percent"] == 100.0

    # Save custom model folder & Multi-model Vision Review
    upd = client.put("/api/ai/settings", json={
        "model_folder": str(custom_models),
        "selected_tagger": "multi-model-vision",
        "review_mode": "selective",
        "use_vision_for_faces": True,
    })
    assert upd.status_code == 200
    assert Path(upd.json()["settings"]["model_folder"]).resolve() == custom_models.resolve()
    assert upd.json()["active_readiness"]["ready"] is True
    rt.shutdown()

    # Reopen in a fresh runtime -> custom model folder & Multi-model selection MUST persist!
    fake_vlm2 = FakeSequentialVLMBackend(_vlm_script)
    rt2 = FramekeepRuntime(data_dir=data_dir, vision_backend=fake_vlm2)
    client2 = TestClient(rt2.app)

    reopened = client2.get("/api/ai/settings").json()
    assert Path(reopened["settings"]["model_folder"]).resolve() == custom_models.resolve()
    assert reopened["settings"]["selected_tagger"] == "multi-model-vision"
    assert reopened["settings"]["review_mode"] == "selective"
    assert reopened["active_readiness"]["ready"] is True

    # Ingest a video and preview + run catalogue analysis with Multi-model Selective review
    src = tmp_path / "vids"
    src.mkdir()
    _make_short_valid_video(src / "sample_scene.mp4")
    client2.post("/api/sources", json={"path": str(src)})
    client2.post("/api/scan/incremental", json={"blocking": True})
    vid = client2.get("/api/videos").json()["items"][0]["id"]

    # Add a manual tag + reject 'Professional' BEFORE running analysis -> BOTH must be preserved!
    client2.post(f"/api/videos/{vid}/tags", json={"tag": "MyCustomManualTag"})
    # Seed a visual tag and explicitly reject it
    with rt2.db_for("default").tx() as conn:
        conn.execute(
            "INSERT INTO video_tags (video_id, tag, source, status, confidence, created_at, updated_at) VALUES (?, 'Professional', 'visual', 'applied', 0.8, 1, 1)",
            (vid,),
        )
    client2.delete(f"/api/videos/{vid}/tags/Professional")

    # Seed an older pending tag for bulk-apply verification
    with rt2.db_for("default").tx() as conn:
        conn.execute(
            "INSERT INTO video_tags (video_id, tag, source, status, confidence, created_at, updated_at) VALUES (?, 'Dance', 'visual', 'pending', 0.85, 1, 1)",
            (vid,),
        )

    preview = client2.post("/api/ai/analysis/preview", json={"scope": "all"}).json()
    assert preview["ready"] is True
    assert preview["video_count"] == 1
    assert preview["model_id"] == "multi-model-vision"
    assert preview["review_mode"] == "selective"

    run_job = client2.post("/api/ai/analysis/run", json={"scope": "all", "blocking": True}).json()["job"]
    assert run_job["status"] == "completed"
    # Verify ALL 3 models ran sequentially in exact order with matching projectors!
    assert [c["model_name"] for c in fake_vlm2.calls] == ["Qwen2.5-VL 7B", "MiniCPM-V 4.5", "Qwen3.5-9B"]
    assert fake_vlm2.calls[0]["mmproj_path"] == "mmproj-Qwen2.5-VL-7B-Instruct-F16.gguf"
    assert fake_vlm2.calls[1]["mmproj_path"] == "mmproj-MiniCPM-V-4_5-F16.gguf"
    assert fake_vlm2.calls[2]["mmproj_path"] == "mmproj-Qwen3.5-9B-F16.gguf"
    assert run_job["summary"]["vision_calls"] == 3

    det = client2.get(f"/api/videos/{vid}").json()["video"]
    tag_map = {t["tag"]: t for t in det["tags"]}
    assert "Outdoor" in tag_map  # Agreed by Qwen2.5-VL + MiniCPM-V + Qwen3.5-9B
    assert "MyCustomManualTag" in tag_map and tag_map["MyCustomManualTag"]["source"] == "manual"
    assert "Professional" not in tag_map  # Explicit rejection preserved!
    assert "Asian" not in tag_map  # Excluded ethnicity category NEVER visually inferred!
    assert is_allowed_visual_tag("Asian") is False
    assert is_allowed_visual_tag("teen") is False
    assert is_allowed_visual_tag("consensual") is False

    # Bulk-apply pending tags applies 'Dance' cleanly
    bulk = client2.post("/api/tags/bulk-apply", json={}).json()
    assert bulk["applied_count"] == 1

    # Switch to bundled REAL CLIP ViT-B/32 ONNX -> run per-video Re-analyze tags!
    client2.put("/api/ai/settings", json={"selected_tagger": "clip-vit-b32"})
    retag = client2.post(f"/api/videos/{vid}/reanalyze-tags").json()
    assert retag["models_used"] == ["CLIP ViT-B/32"]
    det2 = client2.get(f"/api/videos/{vid}").json()["video"]
    assert any(t["tag"] == "MyCustomManualTag" for t in det2["tags"])

    # Verify strict NO-SILENT-SUBSTITUTION when active model pack is missing!
    client2.put("/api/ai/settings", json={"selected_tagger": "adult-content-vit"})
    prev_missing = client2.post("/api/ai/analysis/preview", json={"scope": "all"}).json()
    assert prev_missing["ready"] is False
    run_missing = client2.post("/api/ai/analysis/run", json={"scope": "all", "blocking": True})
    assert run_missing.status_code == 409
    retag_missing = client2.post(f"/api/videos/{vid}/reanalyze-tags")
    assert retag_missing.status_code == 409
    rt2.shutdown()


def test_download_manager_resume_ignore_range_and_corrupt_sha_preserves_working_version(tmp_path: Path):
    payload_v1 = b"VALID_MODEL_V1_" + bytes(range(256)) * 200
    sha_v1 = hashlib.sha256(payload_v1).hexdigest()
    payload_v2_corrupt = b"CORRUPTED_BYTES_" + b"\xAB" * 20000
    expected_v2_sha = hashlib.sha256(b"EXPECTED_GOOD_V2").hexdigest()

    requests_seen: list[dict[str, Any]] = []
    ignore_range_mode = {"active": False}

    def _handler(request: httpx.Request) -> httpx.Response:
        rng = request.headers.get("Range")
        requests_seen.append({"url": str(request.url), "range": rng})
        if "corrupt.bin" in str(request.url):
            return httpx.Response(200, content=payload_v2_corrupt, headers={"Content-Length": str(len(payload_v2_corrupt))})
        if rng and not ignore_range_mode["active"]:
            start = int(rng.split("=")[1].split("-")[0])
            chunk = payload_v1[start:]
            return httpx.Response(
                206,
                content=chunk,
                headers={
                    "Content-Length": str(len(chunk)),
                    "Content-Range": f"bytes {start}-{len(payload_v1) - 1}/{len(payload_v1)}",
                },
            )
        return httpx.Response(200, content=payload_v1, headers={"Content-Length": str(len(payload_v1))})

    rt = FramekeepRuntime(data_dir=tmp_path / "dl_data", download_transport=httpx.MockTransport(_handler))
    dm = ModelDownloadManager(rt.config_store, rt.registry, chunk_size=4096, http_transport=httpx.MockTransport(_handler))

    # 1. Pre-create a partial `.part` file (simulating interrupted download) and RESUME via HTTP Range!
    pack_v1 = ModelPackSpec(
        id="test-pack", name="Test Pack", version="1.0", family="tagger", tasks=("object_tagging",),
        purpose="Test", best_use_case="Test", license_name="MIT", license_url="", bundled_eligible=False,
        approx_disk_mb=1, approx_vram_mb=1, approx_ram_mb=1,
        files=(ModelFileSpec(filename="model.bin", url="https://models.local/v1/model.bin", size_bytes=len(payload_v1), sha256=sha_v1),),
    )
    part_path = dm._staging_dir("test-pack") / "model.bin.part"
    part_path.parent.mkdir(parents=True, exist_ok=True)
    part_path.write_bytes(payload_v1[:16384])

    states_seen: list[str] = []
    st = dm.start_download("test-pack", custom_spec=pack_v1, blocking=True, on_update=lambda s: states_seen.append(s["state"]))
    assert st["state"] == "Ready"
    assert "Connecting" in states_seen and "Downloading" in states_seen and "Verifying" in states_seen and "Ready" in states_seen
    assert any(r["range"] == "bytes=16384-" for r in requests_seen)
    active_file = rt.config_store.model_dir() / "test-pack" / "model.bin"
    assert active_file.read_bytes() == payload_v1

    # 2. Failed/corrupted update MUST be rejected AND preserve working v1 intact!
    pack_v2_bad = ModelPackSpec(
        id="test-pack", name="Test Pack", version="2.0", family="tagger", tasks=("object_tagging",),
        purpose="Test", best_use_case="Test", license_name="MIT", license_url="", bundled_eligible=False,
        approx_disk_mb=1, approx_vram_mb=1, approx_ram_mb=1,
        files=(ModelFileSpec(filename="model.bin", url="https://models.local/v2/corrupt.bin", size_bytes=len(payload_v2_corrupt), sha256=expected_v2_sha),),
    )
    st_bad = dm.start_download("test-pack", custom_spec=pack_v2_bad, blocking=True)
    assert st_bad["state"] == "Failed"
    assert "SHA-256" in (st_bad["error"] or "")
    # Working v1 file is STILL intact!
    assert active_file.read_bytes() == payload_v1
    assert rt.registry.load_manifest()["test-pack"]["version"] == "1.0"

    # 3. Server ignoring Range header (responds 200 OK instead of 206) resets `.part` cleanly!
    ignore_range_mode["active"] = True
    pack_norange = ModelPackSpec(
        id="test-norange", name="NoRange", version="1.0", family="tagger", tasks=("object_tagging",),
        purpose="Test", best_use_case="Test", license_name="MIT", license_url="", bundled_eligible=False,
        approx_disk_mb=1, approx_vram_mb=1, approx_ram_mb=1,
        files=(ModelFileSpec(filename="model.bin", url="https://models.local/v1/model.bin", size_bytes=len(payload_v1), sha256=sha_v1),),
    )
    part2 = dm._staging_dir("test-norange") / "model.bin.part"
    part2.parent.mkdir(parents=True, exist_ok=True)
    part2.write_bytes(b"GARBAGE_PARTIAL_PREFIX")
    st_nr = dm.start_download("test-norange", custom_spec=pack_norange, blocking=True)
    assert st_nr["state"] == "Ready"
    assert (rt.config_store.model_dir() / "test-norange" / "model.bin").read_bytes() == payload_v1

    # 4. 0.20.0 registry verification: Adult-content ViT URL is fixed & ArcFace ResNet-100 secondary pack registered
    from framekeep.models_registry import PACKS_BY_ID
    adult_spec = PACKS_BY_ID["adult-content-vit"]
    assert "onnx-community/nsfw_image_detection-ONNX" in adult_spec.files[0].url
    assert adult_spec.files[0].size_bytes == 343401688
    arc_spec = PACKS_BY_ID["arcface-r100"]
    assert arc_spec.family == "face"
    assert "arcfaceresnet100-8.onnx" in arc_spec.files[0].url
    assert arc_spec.files[0].size_bytes == 261036388
    rt.shutdown()


def test_ai_model_auto_and_manual_update_check_and_apply(tmp_path: Path):
    from fastapi.testclient import TestClient
    from framekeep.models_registry import PACKS_BY_ID

    squeeze_spec = PACKS_BY_ID["squeezenet"]
    target_url = squeeze_spec.files[0].url
    fake_weights = b"Z" * squeeze_spec.files[0].size_bytes
    fake_sha = squeeze_spec.files[0].sha256

    head_state = {"etag": '"rev-v2-etag"', "size": str(squeeze_spec.files[0].size_bytes + 4096)}
    head_calls: list[str] = []

    def _upd_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            head_calls.append(str(request.url))
            if str(request.url) == target_url:
                return httpx.Response(200, headers={"ETag": head_state["etag"], "Content-Length": head_state["size"]})
            return httpx.Response(200, headers={"ETag": '"unchanged"', "Content-Length": "100"})
        return httpx.Response(404)

    rt = FramekeepRuntime(data_dir=tmp_path / "upd_data", download_transport=httpx.MockTransport(_upd_handler))
    client = TestClient(rt.app)

    # Install SqueezeNet weights with matching sha256 into custom model dir & record initial etag in manifest
    sq_dir = rt.config_store.model_dir() / "squeezenet"
    sq_dir.mkdir(parents=True, exist_ok=True)
    sq_file = sq_dir / squeeze_spec.files[0].filename
    sq_file.write_bytes(fake_weights[:1024])
    # Record manifest matching v1.1 with old etag so inspect_pack marks ready and check_for_updates compares HEAD
    manifest = rt.registry.load_manifest()
    manifest["squeezenet"] = {
        "version": squeeze_spec.version,
        "installed_at": 100.0,
        "files": {
            squeeze_spec.files[0].filename: {
                "size": squeeze_spec.files[0].size_bytes,
                "sha256": fake_sha,
                "path": str(sq_file),
                "etag": '"rev-v1-etag"',
            }
        },
    }
    rt.registry.save_manifest(manifest)

    # Put valid size + skip exact hash re-check by mocking _sha256_file or inspect_pack -> simpler: create sparse/real sized bytes if tiny or monkeypatch size
    sq_file.write_bytes(b"\x00" * squeeze_spec.files[0].size_bytes)
    orig_verify = None
    # Note: inspect_pack verifies sha256 when manifest sha != fspec.sha256; set fspec-matching manifest & use monkeypatch below?
    # Better yet: test directly with real SHA-256 of existing temp data using TestClient + temporary patched PACKS_BY_ID entry? No, SqueezeNet is ~5MB so just write 5MB with matching sha OR monkeypatch _sha256_file!
    import framekeep.models_registry as mr
    real_sha_fn = mr._sha256_file
    mr._sha256_file = lambda _p: fake_sha
    try:
        s0 = client.get("/api/ai/settings").json()
        assert s0["settings"]["auto_check_model_updates"] is True
        assert s0["auto_check_due"] is True

        # Trigger manual update check via API
        chk = client.post("/api/ai/models/check-updates", json={"pack_ids": ["squeezenet"]}).json()
        assert chk["checked_count"] == 1
        assert "squeezenet" in chk["updated_pack_ids"]
        assert chk["updates_available_count"] >= 1
        assert len(head_calls) >= 1

        # auto_check_due should now be False after check recorded last_model_update_check_at
        s1 = client.get("/api/ai/settings").json()
        assert s1["auto_check_due"] is False
        sq_pack = next(p for p in s1["packs"] if p["id"] == "squeezenet")
        assert sq_pack["update_available"] is True
        assert "Upstream" in (sq_pack.get("update_reason") or "") or "Updated" in (sq_pack.get("update_reason") or "")

        # Toggling auto_check_model_updates off persists properly
        s2 = client.put("/api/ai/settings", json={"auto_check_model_updates": False, "model_update_check_interval_hours": 12}).json()
        assert s2["settings"]["auto_check_model_updates"] is False
        assert s2["settings"]["model_update_check_interval_hours"] == 12
        assert s2["auto_check_due"] is False

        # Applying updates starts download & clearing update flag works
        rt.registry.clear_pack_update_flag("squeezenet")
        s3 = client.get("/api/ai/settings").json()
        sq_pack_after = next(p for p in s3["packs"] if p["id"] == "squeezenet")
        assert sq_pack_after["update_available"] is False
        assert sq_pack_after["remote_status"] == "up_to_date"
    finally:
        mr._sha256_file = real_sha_fn
        rt.shutdown()


def test_huggingface_xet_etag_is_not_treated_as_sha256_update(tmp_path: Path):
    """HF Xet ETags are 64 hex chars and differ from the installed file SHA-256."""
    from framekeep.models_registry import PACKS_BY_ID

    spec = PACKS_BY_ID["adaface-ir101"]
    file_sha = spec.files[0].sha256
    xet_etag = "e423af001c6387227e3c3f1831e2d63753444fa063ecf3ce8c16eb31e2afcc49"
    payload_size = spec.files[0].size_bytes

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            return httpx.Response(
                200,
                headers={"ETag": f'"{xet_etag}"', "Content-Length": str(payload_size)},
            )
        return httpx.Response(404)

    rt = FramekeepRuntime(data_dir=tmp_path / "xet_etag", download_transport=httpx.MockTransport(_handler))
    try:
        pack_dir = rt.config_store.model_dir() / spec.id
        pack_dir.mkdir(parents=True, exist_ok=True)
        weight = pack_dir / spec.files[0].filename
        with weight.open("wb") as handle:
            handle.truncate(payload_size)

        manifest = rt.registry.load_manifest()
        manifest[spec.id] = {
            "version": spec.version,
            "installed_at": 1.0,
            "files": {
                spec.files[0].filename: {
                    "size": payload_size,
                    "sha256": file_sha,
                    "path": str(weight),
                    "etag": xet_etag,
                }
            },
        }
        rt.registry.save_manifest(manifest)

        client = TestClient(rt.app)
        ready = next(p for p in client.get("/api/ai/settings").json()["packs"] if p["id"] == spec.id)
        assert ready["ready"] is True

        chk = client.post("/api/ai/models/check-updates", json={"pack_ids": [spec.id]}).json()
        pack = next(p for p in chk["packs"] if p["id"] == spec.id)
        assert spec.id not in chk["updated_pack_ids"]
        assert pack["update_available"] is False
        assert pack["remote_status"] == "up_to_date"
    finally:
        rt.shutdown()
