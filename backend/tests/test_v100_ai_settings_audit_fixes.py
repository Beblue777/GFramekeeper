"""Regression tests for GFramekeep 1.0.0 AI Settings audit fixes."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from framekeep import APP_VERSION
from framekeep.api import FramekeepRuntime
from framekeep.config import ConfigStore
from framekeep.models_registry import PACKS_BY_ID, detect_hardware
from framekeep.vision_ai import LlamaServerBackend


def test_v100_settings_validation_deprecated_and_reset_folder(tmp_path: Path):
    assert APP_VERSION == "1.0.8"
    rt = FramekeepRuntime(data_dir=tmp_path / "d100")
    try:
        c = TestClient(rt.app)
        s0 = c.get("/api/ai/settings").json()
        assert "vision_enabled" not in s0["settings"]
        assert "default_model_folder" in s0
        assert "vision_runtime_available" in s0
        assert "installed_models_bytes" in s0

        # Legacy arcface-r100 remains in PACKS_BY_ID for compatibility, flagged deprecated
        assert "arcface-r100" in PACKS_BY_ID
        r100 = next(p for p in s0["packs"] if p["id"] == "arcface-r100")
        assert r100["deprecated"] is True

        # Reject nonexistent tagger and face pack as tagger
        assert c.put("/api/ai/settings", json={"selected_tagger": "nonexistent-pack"}).status_code == 400
        assert c.put("/api/ai/settings", json={"selected_tagger": "yunet-sface"}).status_code == 400

        # Reject blank or file path as model_folder (400 instead of 500!)
        assert c.put("/api/ai/settings", json={"model_folder": "   "}).status_code == 400
        bad_file = tmp_path / "not_a_dir.txt"
        bad_file.write_text("x", encoding="utf-8")
        assert c.put("/api/ai/settings", json={"model_folder": str(bad_file)}).status_code == 400

        # Valid custom folder + reset_model_folder
        custom = tmp_path / "custom_weights"
        r_ok = c.put("/api/ai/settings", json={"model_folder": str(custom)})
        assert r_ok.status_code == 200
        assert Path(r_ok.json()["settings"]["model_folder"]).resolve() == custom.resolve()

        r_reset = c.put("/api/ai/settings", json={"reset_model_folder": True})
        assert r_reset.status_code == 200
        assert Path(r_reset.json()["settings"]["model_folder"]).resolve() == rt.config_store.default_model_dir.resolve()
    finally:
        rt.shutdown()


def test_v100_analysis_scope_validation_and_scoped_previously_analyzed_count(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "d100_scope")
    try:
        c = TestClient(rt.app)
        db = rt.db_for("default")
        now = time.time()
        with db.tx() as conn:
            conn.execute("INSERT INTO sources (id, path, name, created_at) VALUES (1, ?, 'S1', ?)", (str(tmp_path / "s1"), now))
            conn.execute("INSERT INTO sources (id, path, name, created_at) VALUES (2, ?, 'S2', ?)", (str(tmp_path / "s2"), now))
            # S1: 1 analyzed by clip-vit-b32, 1 unanalyzed
            conn.execute(
                "INSERT INTO videos (id, source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, duration, probe_status, is_missing, analyzed_model_id, added_at, updated_at) VALUES (1, 1, 'a.mp4', 'a.mp4', 'A', 'mp4', 100, 1, 'q1', 150, 'ok', 0, 'clip-vit-b32', ?, ?)",
                (now, now),
            )
            conn.execute(
                "INSERT INTO videos (id, source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, duration, probe_status, is_missing, analyzed_model_id, added_at, updated_at) VALUES (2, 1, 'b.mp4', 'b.mp4', 'B', 'mp4', 100, 1, 'q2', 150, 'ok', 0, NULL, ?, ?)",
                (now, now),
            )
            # S2: 1 analyzed by adult-content-vit
            conn.execute(
                "INSERT INTO videos (id, source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, duration, probe_status, is_missing, analyzed_model_id, added_at, updated_at) VALUES (3, 2, 'c.mp4', 'c.mp4', 'C', 'mp4', 100, 1, 'q3', 150, 'ok', 0, 'adult-content-vit', ?, ?)",
                (now, now),
            )

        # scope="source" with source_id=None MUST return 400 on both preview and run!
        assert c.post("/api/ai/analysis/preview", json={"scope": "source", "source_id": None}).status_code == 400
        assert c.post("/api/ai/analysis/run", json={"scope": "source", "source_id": None}).status_code == 400

        # Active model clip-vit-b32 scoped to S1: 1 unanalyzed, 1 previously analyzed by clip-vit-b32
        p_s1 = c.post("/api/ai/analysis/preview", json={"scope": "source", "source_id": 1, "include_previously_analyzed": False}).json()
        assert p_s1["video_count"] == 1
        assert p_s1["previously_analyzed_count"] == 1

        # Scoped to S2: video 3 was analyzed by adult-content-vit, NOT clip-vit-b32 -> prev=0, eligible=1
        p_s2 = c.post("/api/ai/analysis/preview", json={"scope": "source", "source_id": 2, "include_previously_analyzed": False}).json()
        assert p_s2["video_count"] == 1
        assert p_s2["previously_analyzed_count"] == 0
    finally:
        rt.shutdown()


def test_v100_llama_server_honors_prefer_gpu_and_analyze_video_checks_runtime(tmp_path: Path):
    backend = LlamaServerBackend(gpu_layers=99)
    seen_cmds: list[list[str]] = []

    class FakeProc:
        def poll(self):
            return None
        def terminate(self):
            pass
        def wait(self, timeout=None):
            return 0
        def kill(self):
            pass

    def fake_popen(cmd, **_kw):
        seen_cmds.append(list(cmd))
        return FakeProc()

    fake_bin = tmp_path / "llama-server.exe"
    fake_bin.write_bytes(b"bin")
    fake_m = tmp_path / "m.gguf"
    fake_m.write_bytes(b"m")
    fake_mm = tmp_path / "mm.gguf"
    fake_mm.write_bytes(b"mm")

    fake_health = httpx.Response(200, text="ok")
    with (
        patch.object(backend, "find_llama_server", return_value=str(fake_bin)),
        patch("framekeep.vision_ai.subprocess.Popen", side_effect=fake_popen),
        patch("framekeep.vision_ai.httpx.Client.get", return_value=fake_health),
    ):
        backend._ensure_loaded(str(fake_m), str(fake_mm), prefer_gpu=True)
        backend._ensure_loaded(str(fake_m), str(fake_mm), prefer_gpu=False)
        backend.unload()

    assert len(seen_cmds) == 2
    ngl1 = seen_cmds[0][seen_cmds[0].index("-ngl") + 1]
    ngl2 = seen_cmds[1][seen_cmds[1].index("-ngl") + 1]
    assert ngl1 == "99"
    assert ngl2 == "0"

    # Verify analyze_video() refuses immediately when llama-server runtime is missing (before frame decoding!)
    rt = FramekeepRuntime(data_dir=tmp_path / "d100_rt_check")
    try:
        mm_dir = rt.config_store.model_dir() / "multi-model-vision"
        mm_dir.mkdir(parents=True, exist_ok=True)
        for fn in (
            "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
            "mmproj-Qwen2.5-VL-7B-Instruct-F16.gguf",
        ):
            (mm_dir / fn).write_bytes(b"GGUF" + b"\x00" * 4096)

        rt.config_store.update_ai(selected_tagger="multi-model-vision", review_mode="qwen_only")
        with (
            patch.object(rt.vision_reviewer, "is_runtime_available", return_value=False),
            patch("framekeep.vision_ai._sample_video_frames") as mock_sample,
        ):
            c = TestClient(rt.app)
            assert c.get("/api/ai/settings").json()["active_readiness"]["ready"] is False
            assert c.post("/api/ai/analysis/preview", json={"scope": "all"}).json()["ready"] is False
            try:
                rt.analyzer.analyze_video(rt.db_for("default"), 1, is_reanalyze=True)
                assert False, "Expected RuntimeError when llama-server runtime is missing"
            except RuntimeError as exc:
                assert "llama-server" in str(exc)
            mock_sample.assert_not_called()
    finally:
        rt.shutdown()


def test_v100_uninstall_pack_and_revert_bundled_override(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "d100_uninst")
    try:
        c = TestClient(rt.app)
        assert c.delete("/api/ai/models/does-not-exist").status_code == 404

        # Optional pack installed under custom model_dir -> DELETE removes it & frees bytes
        sq_dir = rt.config_store.model_dir() / "squeezenet"
        sq_dir.mkdir(parents=True, exist_ok=True)
        sq_file = sq_dir / "squeezenet1.1-7.onnx"
        sq_file.write_bytes(b"\x01" * 4_500_000)
        assert c.get("/api/ai/settings").json()["packs"][0]["id"] == "yunet-sface"

        r_del = c.delete("/api/ai/models/squeezenet")
        assert r_del.status_code == 200, r_del.text
        assert r_del.json()["action"] == "uninstalled"
        assert r_del.json()["freed_bytes"] >= 4_500_000
        assert not sq_file.exists()

        # Override placed for bundled pack (clip-vit-b32) -> DELETE reverts to bundled without deleting repo weights!
        clip_dir = rt.config_store.model_dir() / "clip-vit-b32"
        clip_dir.mkdir(parents=True, exist_ok=True)
        override_file = clip_dir / "clip-vit-b32-visual.onnx"
        override_file.write_bytes(b"\x02" * 2048)
        r_rev = c.delete("/api/ai/models/clip-vit-b32")
        assert r_rev.status_code == 200, r_rev.text
        assert r_rev.json()["action"] == "reverted_to_bundled"
        assert not override_file.exists()
        assert r_rev.json()["pack"]["ready"] is True
        assert r_rev.json()["pack"]["source_location"] == "bundled"
    finally:
        rt.shutdown()


def test_v100_cancel_preserves_ready_and_expanding_multimodel_reuses_verified_files(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "d100_reuse")
    try:
        # 1. Pre-populate verified Qwen2.5-VL files (qwen_only mode)
        mm_dir = rt.config_store.model_dir() / "multi-model-vision"
        mm_dir.mkdir(parents=True, exist_ok=True)
        qwen_w = mm_dir / "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"
        qwen_p = mm_dir / "mmproj-Qwen2.5-VL-7B-Instruct-F16.gguf"
        qwen_w.write_bytes(b"GGUF_QWEN_W" + b"\x00" * 4096)
        qwen_p.write_bytes(b"GGUF_QWEN_P" + b"\x00" * 4096)

        rt.config_store.update_ai(selected_tagger="multi-model-vision", review_mode="qwen_only")
        assert rt.registry.inspect_pack("multi-model-vision", review_mode="qwen_only")["ready"] is True

        # Cancel on an already-Ready pack must preserve Ready state!
        events: list[dict] = []
        cancel_res = rt.downloads.cancel("multi-model-vision", on_update=events.append)
        assert cancel_res["state"] == "Ready"
        assert events and events[-1]["state"] == "Ready"

        # 2. Expand to selective -> must NOT issue HTTP GET for already-verified Qwen2.5-VL files!
        requested_urls: list[str] = []

        def _handler(req: httpx.Request) -> httpx.Response:
            requested_urls.append(str(req.url))
            return httpx.Response(200, content=b"GGUF_OTHER" + b"\x00" * 4096)

        rt.downloads.http_transport = httpx.MockTransport(_handler)
        rt.config_store.update_ai(review_mode="selective")
        dl_st = rt.downloads.start_download("multi-model-vision", review_mode="selective", blocking=True)
        assert dl_st["state"] == "Ready"
        assert not any("Qwen2.5-VL" in u for u in requested_urls), f"Should have reused Qwen2.5-VL, got: {requested_urls}"
        assert any("MiniCPM" in u for u in requested_urls)
        assert any("Qwen3.5" in u for u in requested_urls)

        # 3. Cancel during an in-flight download on an already-Ready pack emits Ready via _execute_download too
        pause_ev = threading.Event()
        cancel_ev = threading.Event()
        cancel_ev.set()
        rt.downloads._execute_download(
            PACKS_BY_ID["multi-model-vision"],
            PACKS_BY_ID["multi-model-vision"].files,
            pause_ev,
            cancel_ev,
            events.append,
            allow_upstream_override=True,
            force=True,
            review_mode="selective",
        )
        assert events[-1]["state"] == "Ready"
    finally:
        rt.shutdown()


def test_hardware_recommends_clip_tagging_and_selective_grouping_review(tmp_path: Path):
    with patch("framekeep.models_registry._detect_gpus_cached", return_value=[
        {"name": "NVIDIA GeForce RTX 5090", "vram_total_mb": 32607, "vram_free_mb": 28000},
    ]):
        hw = detect_hardware(tmp_path)
    assert hw["recommended_pack"] == "clip-vit-b32"
    assert hw["recommended_review_mode"] == "selective"
    assert "StashTag" in hw["recommendation_note"]
    assert "Auto Grouping" in hw["recommendation_note"]

    with patch("framekeep.models_registry._detect_gpus_cached", return_value=[
        {"name": "Mid GPU", "vram_total_mb": 12288, "vram_free_mb": 8000},
    ]):
        mid = detect_hardware(tmp_path)
    assert mid["recommended_pack"] == "clip-vit-b32"
    assert mid["recommended_review_mode"] == "qwen_only"


def test_schema3_migrates_vlm_tagger_to_clip_but_keeps_later_manual_choice(tmp_path: Path):
    data_dir = tmp_path / "cfg_migrate"
    data_dir.mkdir()
    cfg_path = data_dir / "config.json"
    cfg_path.write_text(
        """
        {
          "config_schema": 2,
          "ai": {
            "selected_tagger": "multi-model-vision",
            "review_mode": "selective",
            "use_vision_for_faces": true,
            "combine_adult_with_clip": false
          }
        }
        """.strip(),
        encoding="utf-8",
    )
    store = ConfigStore(data_dir)
    assert store.config.config_schema == 4
    assert store.config.ai.selected_tagger == "clip-vit-b32"
    assert store.config.ai.use_vision_for_faces is True
    assert store.config.ai.combine_adult_with_clip is True
    assert store.config.ai.review_mode == "selective"
    assert store.config.ai.enable_incremental_grouping is False

    store.update_ai(selected_tagger="multi-model-vision")
    reopened = ConfigStore(data_dir)
    assert reopened.config.config_schema == 4
    assert reopened.config.ai.selected_tagger == "multi-model-vision"
    assert reopened.config.ai.use_vision_for_faces is True
