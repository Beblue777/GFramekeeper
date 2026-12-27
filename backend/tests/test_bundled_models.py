"""Offline checks for the source bundle and Windows release staging."""

import hashlib
import json
import sys
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import download_bundled_models as bundle
import package_release as release


@pytest.fixture
def tiny_models(monkeypatch):
    """Exercise the real pack selection with tiny, deterministic file contents."""
    sources = {}
    packs = []
    for pack in bundle.MODEL_PACKS:
        files = []
        for spec in pack.files:
            payload = spec.filename.encode()
            sources[spec.url] = payload
            files.append(replace(spec, size_bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest()))
        packs.append(replace(pack, files=tuple(files)))
    monkeypatch.setattr(bundle, "MODEL_PACKS", packs)

    @contextmanager
    def stream(method, url, **kwargs):
        assert method == "GET" and url
        yield httpx.Response(200, content=sources[url], request=httpx.Request(method, url))

    def generate(folder):
        name = "clip-vit-b32-vocab-embeddings.npz"
        (folder / name).write_bytes(name.encode())

    monkeypatch.setattr(bundle.httpx, "stream", stream)
    monkeypatch.setattr(bundle, "build_clip_vocab_embeddings", generate)
    return sources


def test_restores_all_packs_repairs_partial_manifest_and_reuses_cache(tmp_path, tiny_models, monkeypatch):
    root = tmp_path / "models"
    expected = bundle.prepare_models(root)
    assert set(expected) == {
        "yunet-sface", "scrfd-10g", "arcface-w600k",
        "face-occluder", "performer-role-face", "clip-vit-b32",
    }
    assert sum(map(len, expected.values())) == 8
    assert not (root / "adaface-ir101").exists()
    manifest = root / "bundled_manifest.json"
    partial = json.dumps({key: expected[key] for key in ("yunet-sface", "clip-vit-b32")})
    manifest.write_text(partial, encoding="utf-8")
    monkeypatch.setattr(bundle, "download", lambda *_: pytest.fail("unexpected download"))
    monkeypatch.setattr(bundle, "build_clip_vocab_embeddings", lambda *_: pytest.fail("unexpected rebuild"))
    with pytest.raises(ValueError, match="manifest"):
        bundle.prepare_models(root, verify_only=True)
    assert manifest.read_text(encoding="utf-8") == partial
    assert bundle.prepare_models(root) == expected
    assert json.loads(manifest.read_text(encoding="utf-8")) == expected
    assert bundle.prepare_models(root, verify_only=True) == expected


def test_bad_replacement_preserves_previous_file_and_manifest(tmp_path, tiny_models):
    spec = next(p for p in bundle.MODEL_PACKS if p.id == "arcface-w600k").files[0]
    path = tmp_path / "arcface-w600k" / spec.filename
    path.parent.mkdir()
    previous = b"x" * spec.size_bytes
    path.write_bytes(previous)
    manifest = tmp_path / "bundled_manifest.json"
    manifest.write_bytes(b'{"previous": {}}')
    tiny_models[spec.url] = b"y" * spec.size_bytes
    with pytest.raises(ValueError, match="SHA-256"):
        bundle.prepare_models(tmp_path)
    assert path.read_bytes() == previous
    assert manifest.read_bytes() == b'{"previous": {}}'
    assert list(path.parent.iterdir()) == [path]


def test_packaging_checks_before_replacing_stage_and_excludes_extras(tmp_path, tiny_models, monkeypatch):
    source = tmp_path / "models_bundled"
    target = tmp_path / "stage" / "models_bundled"
    monkeypatch.setattr(release, "ROOT", tmp_path)
    monkeypatch.setattr(release, "STAGE", target.parent)
    manifest = bundle.prepare_models(source)
    (source / "scrfd-10g" / "unfinished.part").write_bytes(b"unfinished")
    release.stage_models(source, target, manifest)
    assert not (target / "scrfd-10g" / "unfinished.part").exists()
    assert bundle.prepare_models(target, verify_only=True) == manifest

    (source / "scrfd-10g" / "det_10g.onnx").write_bytes(b"broken")
    with pytest.raises(ValueError, match="det_10g"):
        release.stage_clean_pc_bundle()
    assert bundle.prepare_models(target, verify_only=True) == manifest


def test_reusing_stage_rejects_a_mismatched_patch_manifest(tmp_path, tiny_models, monkeypatch):
    monkeypatch.setattr(release, "ROOT", tmp_path)
    monkeypatch.setattr(release, "STAGE", tmp_path / "stage")
    monkeypatch.setattr(release, "DIST", tmp_path / "dist")
    monkeypatch.setattr(sys, "argv", ["package_release.py", "--skip-stage"])
    bundle.prepare_models(release.STAGE / "models_bundled")
    source = tmp_path / "models_bundled"
    source.mkdir()
    (source / "bundled_manifest.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="manifests differ"):
        release.main()
    assert not release.DIST.exists()


def test_invalid_generated_vocabulary_is_never_installed(tmp_path, tiny_models, monkeypatch):
    name = "clip-vit-b32-vocab-embeddings.npz"
    monkeypatch.setattr(bundle, "build_clip_vocab_embeddings", lambda d: (d / name).write_bytes(b"bad"))
    with pytest.raises(ValueError, match="vocab-embeddings"):
        bundle.prepare_models(tmp_path)
    assert not (tmp_path / "clip-vit-b32" / name).exists()
    assert not (tmp_path / "bundled_manifest.json").exists()
