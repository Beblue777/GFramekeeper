"""Search the same text the catalogue displays, in both profile databases."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from framekeep.api import FramekeepRuntime


@pytest.fixture(params=["default", "superuser"])
def catalogue(tmp_path: Path, request):
    runtime = FramekeepRuntime(data_dir=tmp_path / "catalogue")
    try:
        with TestClient(runtime.app) as client:
            profile = request.param
            if profile == "superuser":
                response = client.post(
                    "/api/profiles/superuser/setup",
                    json={"password": "test-search", "confirm_password": "test-search"},
                )
                assert response.status_code == 200
                client.headers.update({
                    "X-Framekeep-Profile": profile,
                    "X-Framekeep-Epoch": str(response.json()["epoch"]),
                })

            with runtime.db_for(profile).tx() as conn:
                conn.execute("INSERT INTO sources (id, path, name, created_at) VALUES (1, 'Media', 'Media', 1)")
                conn.executemany(
                    "INSERT INTO actresses (id, name, is_named, created_at, updated_at) VALUES (?, ?, ?, 1, 1)",
                    [(1, "Éva_Lee", 1), (2, "ÉvaXLee", 1), (3, None, 0)],
                )
                conn.executemany(
                    "INSERT INTO actress_aliases (actress_id, alias) VALUES (?, ?)",
                    [(1, "NÃO%"), (2, "NÃOX")],
                )
                conn.executemany(
                    """INSERT INTO videos (id, source_id, path, filename, title, ext, primary_actress_id, added_at, updated_at)
                       VALUES (?, 1, 'Media/' || ?2, ?2, ?3, 'mp4', ?4, 1, 1)""",
                    [(1, "part_1.mp4", "100% CAFÉ", 1), (2, "partX1.mp4", "100X preview", 2),
                     (3, "other.mp4", "Untitled", 3), (4, "last.mp4", "Uncredited", None)],
                )
                conn.execute(
                    """INSERT INTO video_tags (video_id, tag, created_at, updated_at)
                       VALUES (1, 'Été', 1, 1)"""
                )
            yield client
    finally:
        runtime.shutdown()


def _ids(client, path, **params):
    response = client.get(path, params=params)
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == len(data["items"])
    return {item["id"] for item in data["items"]}


def test_video_search_and_keyword_filter(catalogue):
    for query in ["part_1", "100%", "  cafe\u0301  "]:
        assert _ids(catalogue, "/api/videos", q=query) == {1}, query
    assert _ids(catalogue, "/api/videos", keyword="été") == {1}
    assert _ids(catalogue, "/api/videos", q="partX", keyword="été") == set()
    assert _ids(catalogue, "/api/videos", q="  ") == {1, 2, 3, 4}


def test_search_by_display_name_and_alias(catalogue):
    for path in ["/api/videos", "/api/actresses"]:
        for query in ["_", "%", "éva_lee", "na\u0303o%"]:
            assert _ids(catalogue, path, q=query) == {1}, (path, query)
        assert _ids(catalogue, path, q="éva") == {1, 2}
        assert _ids(catalogue, path, q="Unidentified #3") == {3}
