"""0.29.3 regression tests: Adult-movie auto-tagging (StashTag ONNX + Adult-content ViT)
and end-to-end self-audit fixes.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from framekeep.api import FramekeepRuntime, create_fastapi_app
from framekeep.media import find_ffmpeg_binary
from framekeep.models_registry import PACKS_BY_ID
from framekeep.vision_ai import (
    LlamaServerBackend,
    StandardOnnxClassifier,
    StashTagOnnxTagger,
    _parse_vlm_json,
)
from framekeep.vocabulary import (
    canonicalize_tag,
    is_allowed_visual_tag,
    visual_vocabulary_entries,
)


def _make_video(path: Path) -> None:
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


class _FakeInputMeta:
    name = "input"


class _FakeStashTagSession:
    def __init__(self, logits_vec: np.ndarray):
        self._logits = logits_vec.astype(np.float32)

    def get_inputs(self):
        return [_FakeInputMeta()]

    def run(self, _out, _feed):
        return [self._logits[None, :]]


class _FakeAdultVitSession:
    def __init__(self, logits_seq: list[list[float]]):
        self._seq = logits_seq
        self._idx = 0

    def get_inputs(self):
        return [_FakeInputMeta()]

    def run(self, _out, _feed):
        val = self._seq[min(self._idx, len(self._seq) - 1)]
        self._idx += 1
        return [np.array([val], dtype=np.float32)]


def test_no_duplicate_fastapi_routes(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "routes_data")
    try:
        app = create_fastapi_app(rt)
        seen: set[tuple[str, str]] = set()
        dups: list[tuple[str, str]] = []
        for route in app.routes:
            for method in (getattr(route, "methods", None) or set()):
                key = (method, getattr(route, "path", ""))
                if key in seen:
                    dups.append(key)
                seen.add(key)
        assert dups == [], f"Duplicate FastAPI routes found: {dups}"
    finally:
        rt.shutdown()


def test_stashtag_registry_and_strict_readiness(tmp_path: Path):
    spec = PACKS_BY_ID["stashtag-adult-onnx"]
    assert spec.tagger_category == "adult"
    assert spec.bundled_eligible is False
    assert {f.filename for f in spec.files} == {"stashtag_model.onnx", "model_vocab.json"}
    assert all(len(f.sha256) == 64 for f in spec.files)
    assert spec.files[0].sha256 == "816b51e331bb734aedc117b2e6e485843a6656e64469d7432552c5ba53fa1c08"
    assert spec.files[0].sha256 != "ac4dbc913d032e0d5647a0582c09101f44af602a6d28e2123197fbeb28d24ad8"
    assert PACKS_BY_ID["clip-vit-b32"].tagger_category == "general"
    assert PACKS_BY_ID["adult-content-vit"].tagger_category == "adult"
    assert PACKS_BY_ID["multi-model-vision"].tagger_category == "review"

    rt = FramekeepRuntime(data_dir=tmp_path / "st_ready")
    try:
        client = TestClient(rt.app)
        upd = client.put("/api/ai/settings", json={"selected_tagger": "stashtag-adult-onnx", "combine_adult_with_clip": False})
        assert upd.status_code == 200
        data = upd.json()
        assert data["settings"]["selected_tagger"] == "stashtag-adult-onnx"
        assert data["settings"]["combine_adult_with_clip"] is False
        assert data["active_readiness"]["ready"] is False
        # Re-open settings verifies persistence of combine_adult_with_clip
        r2 = FramekeepRuntime(data_dir=tmp_path / "st_ready")
        try:
            s2 = TestClient(r2.app).get("/api/ai/settings").json()
            assert s2["settings"]["selected_tagger"] == "stashtag-adult-onnx"
            assert s2["settings"]["combine_adult_with_clip"] is False
        finally:
            r2.shutdown()
        # No silent fallback to CLIP when stashtag is missing
        prev = client.post("/api/ai/analysis/preview", json={"scope": "all"}).json()
        assert prev["ready"] is False
        run = client.post("/api/ai/analysis/run", json={"scope": "all", "blocking": True})
        assert run.status_code == 409
    finally:
        rt.shutdown()


def test_stashtag_tagger_filters_forbidden_categories(tmp_path: Path):
    vocab_path = tmp_path / "model_vocab.json"
    # Include both real adult act tags and forbidden categories to ensure hard filtering
    vocab = {
        "classes": [
            "Blow_Job",
            "Doggy_Style",
            "Anal",
            "Asian",          # forbidden ethnicity
            "teen",           # forbidden age
            "lesbian",        # forbidden orientation
            "consensual",     # forbidden consent
            "Missionary",     # below threshold
        ]
    }
    vocab_path.write_text(json.dumps(vocab), encoding="utf-8")
    tagger = StashTagOnnxTagger("fake.onnx", str(vocab_path), threshold=0.42)
    tagger._classes = vocab["classes"]
    # High logits for indices 0..6, very low for index 7
    tagger._sess = _FakeStashTagSession(np.array([3.0, 2.2, 1.5, 5.0, 5.0, 5.0, 5.0, -4.0]))

    dummy_frames = [np.zeros((224, 224, 3), dtype=np.uint8)]
    tags = tagger.tag_frames(dummy_frames)
    names = [t["tag"] for t in tags]
    assert "Blow Job" in names
    assert "Doggy Style" in names
    assert "Anal" in names
    assert "Missionary" not in names
    for forbidden in ("Asian", "teen", "lesbian", "consensual"):
        assert forbidden not in names
        assert is_allowed_visual_tag(forbidden) is False
    assert all(t["model_used"] == "stashtag-adult-onnx" for t in tags)


def test_vocabulary_general_vs_adult_modes():
    general = {e.canonical for e in visual_vocabulary_entries(include_adult_acts=False)}
    adult = {e.canonical for e in visual_vocabulary_entries(include_adult_acts=True)}
    assert "Lingerie" in general and "POV" in general
    assert "Blow Job" not in general and "Explicit" not in general
    assert "Blow Job" in adult and "Doggy Style" in adult and "Explicit" in adult
    assert canonicalize_tag("doggy_style") == "Doggy Style"
    assert canonicalize_tag("blow_job") == "Blow Job"


def test_adult_content_vit_emits_explicit_suggestive_general():
    frames = [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(4)]

    clf_exp = StandardOnnxClassifier("adult-content-vit", "unused.onnx")
    # 1 strong explicit frame among 3 mild frames -> peak weighting must catch Explicit (never "Glamour"!)
    clf_exp._sess = _FakeAdultVitSession([[-2.0, 2.0], [2.0, -2.0], [2.0, -2.0], [2.0, -2.0]])
    res_exp = clf_exp.tag_frames(frames)
    assert len(res_exp) == 1
    assert res_exp[0]["tag"] == "Explicit"
    assert res_exp[0]["tag"] != "Glamour"

    clf_sug = StandardOnnxClassifier("adult-content-vit", "unused.onnx")
    clf_sug._sess = _FakeAdultVitSession([[0.0, 0.0], [0.5, -0.5]])
    res_sug = clf_sug.tag_frames(frames[:2])
    assert res_sug[0]["tag"] == "Suggestive"

    clf_gen = StandardOnnxClassifier("adult-content-vit", "unused.onnx")
    clf_gen._sess = _FakeAdultVitSession([[3.0, -3.0], [3.0, -3.0]])
    res_gen = clf_gen.tag_frames(frames[:2])
    assert res_gen[0]["tag"] == "General"
    assert res_gen[0]["tag"] != "Indoor"


def test_vlm_json_parser_and_llama_server_custom_model_dir(tmp_path: Path):
    assert _parse_vlm_json('{"tags": [], "uncertain": false}') == {"tags": [], "uncertain": False}
    assert _parse_vlm_json('```json\n{"verdict": "match", "confidence": 0.91}\n```') == {
        "verdict": "match",
        "confidence": 0.91,
    }
    assert _parse_vlm_json('Here is the JSON result:\n{"verdict": "uncertain"}\nHope this helps!') == {
        "verdict": "uncertain",
    }

    custom_dir = tmp_path / "custom_models"
    llama_dir = custom_dir / "llama"
    llama_dir.mkdir(parents=True)
    exe_name = "llama-server.exe" if __import__("os").name == "nt" else "llama-server"
    fake_bin = llama_dir / exe_name
    fake_bin.write_bytes(b"binary")

    backend = LlamaServerBackend()
    # Verify _ensure_loaded forwards custom model_dir into find_llama_server()
    seen_model_dirs: list[Path | None] = []
    orig_find = backend.find_llama_server

    def _spy_find(model_dir: Path | None = None):
        seen_model_dirs.append(model_dir)
        return None

    backend.find_llama_server = _spy_find  # type: ignore[method-assign]
    try:
        backend._ensure_loaded("m.gguf", "mm.gguf", model_dir=custom_dir)
    except RuntimeError:
        pass
    assert seen_model_dirs == [custom_dir]
    # Real lookup still finds either bundled/staged llama-server or custom dir
    backend.find_llama_server = orig_find  # type: ignore[method-assign]
    found = backend.find_llama_server(model_dir=custom_dir)
    assert found is not None and Path(found).is_file()


def test_analyzer_combines_stashtag_and_clip_transparently(tmp_path: Path, monkeypatch):
    data_dir = tmp_path / "combo_data"
    custom_models = tmp_path / "combo_models"
    st_dir = custom_models / "stashtag-adult-onnx"
    st_dir.mkdir(parents=True)
    # Create valid-sized dummy placeholder files & bypass exact SHA check only for this unit test
    vocab_path = st_dir / "model_vocab.json"
    vocab_path.write_text(json.dumps({"classes": ["Blow_Job", "Cowgirl"]}), encoding="utf-8")
    (st_dir / "stashtag_model.onnx").write_bytes(b"X" * 2048)

    import framekeep.models_registry as mr
    monkeypatch.setattr(
        mr.ModelRegistry,
        "inspect_pack",
        lambda self, pack_id, review_mode="selective", verify_hash=False: (
            {
                "id": "stashtag-adult-onnx",
                "name": "StashTag Adult Video Tagger (ONNX)",
                "version": "test",
                "family": "tagger",
                "tagger_category": "adult",
                "ready": True,
                "state": "Ready",
                "files": {
                    "stashtag_model.onnx": {"path": str(st_dir / "stashtag_model.onnx")},
                    "model_vocab.json": {"path": str(vocab_path)},
                },
                "reasons": [],
                "missing_files": [],
                "corrupt_files": [],
                "component_models": [],
            }
            if pack_id == "stashtag-adult-onnx"
            else {
                "id": "clip-vit-b32",
                "name": "CLIP ViT-B/32",
                "version": "test",
                "family": "tagger",
                "tagger_category": "general",
                "ready": True,
                "state": "Ready",
                "files": {
                    "clip-vit-b32-visual.onnx": {"path": "fake_clip.onnx"},
                    "clip-vit-b32-vocab-embeddings.npz": {"path": "fake_clip.npz"},
                },
                "reasons": [],
                "missing_files": [],
                "corrupt_files": [],
                "component_models": [],
            }
        ),
    )

    class _MockStashTag:
        def __init__(self, *_a, **_kw):
            pass

        def tag_frames(self, _frames):
            return [{"tag": "Blow Job", "confidence": 0.91, "source": "visual", "model_used": "stashtag-adult-onnx"}]

    class _MockClip:
        def __init__(self, *_a, **_kw):
            pass

        def tag_frames(self, _frames):
            return [{"tag": "Lingerie", "confidence": 0.77, "source": "visual", "model_used": "clip-vit-b32"}]

    import framekeep.vision_ai as vai
    monkeypatch.setattr(vai, "StashTagOnnxTagger", _MockStashTag)
    monkeypatch.setattr(vai, "ClipViTB32Tagger", _MockClip)

    rt = FramekeepRuntime(data_dir=data_dir)
    try:
        client = TestClient(rt.app)
        src = tmp_path / "media"
        src.mkdir()
        _make_video(src / "demo.mp4")
        client.post("/api/sources", json={"path": str(src)})
        client.post("/api/scan/incremental", json={"blocking": True})
        vid = client.get("/api/videos").json()["items"][0]["id"]

        client.put("/api/ai/settings", json={"selected_tagger": "stashtag-adult-onnx", "combine_adult_with_clip": True})
        res_on = client.post(f"/api/videos/{vid}/reanalyze-tags").json()
        assert res_on["models_used"] == ["StashTag Adult Video Tagger (ONNX)", "CLIP ViT-B/32"]
        assert "Blow Job" in res_on["applied_tags"]
        assert "Lingerie" in res_on["applied_tags"]

        client.put("/api/ai/settings", json={"selected_tagger": "stashtag-adult-onnx", "combine_adult_with_clip": False})
        res_off = client.post(f"/api/videos/{vid}/reanalyze-tags").json()
        assert res_off["models_used"] == ["StashTag Adult Video Tagger (ONNX)"]
        assert "Blow Job" in res_off["applied_tags"]
        assert "Lingerie" not in res_off["applied_tags"]
    finally:
        rt.shutdown()
