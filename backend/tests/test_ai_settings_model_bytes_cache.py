"""AI Settings should not rescan the model folder on every open."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from vhotpot.api import VHotpotRuntime
from vhotpot import models_registry


def test_ai_settings_reuses_cached_model_folder_size(tmp_path: Path, monkeypatch) -> None:
    models_registry.invalidate_installed_models_bytes_cache()
    calls = {"n": 0}
    real = models_registry.compute_installed_models_bytes

    def wrapped(model_dir: Path) -> int:
        calls["n"] += 1
        return real(model_dir)

    monkeypatch.setattr(models_registry, "compute_installed_models_bytes", wrapped)
    rt = VHotpotRuntime(data_dir=tmp_path / "cache-bytes")
    try:
        client = TestClient(rt.app)
        first = client.get("/api/ai/settings")
        second = client.get("/api/ai/settings")
        assert first.status_code == 200
        assert second.status_code == 200
        assert first.json()["installed_models_bytes"] == second.json()["installed_models_bytes"]
        assert calls["n"] == 1
        models_registry.invalidate_installed_models_bytes_cache()
        third = client.get("/api/ai/settings")
        assert third.status_code == 200
        assert calls["n"] == 2
    finally:
        rt.shutdown()
        models_registry.invalidate_installed_models_bytes_cache()
