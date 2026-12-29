"""Persistent background Face Scan queue with pause / resume / cancel."""

from __future__ import annotations

import time
from typing import Any, Optional


def enqueue_scan(
    conn: Any,
    *,
    scope: str,
    source_id: Optional[int] = None,
    priority: int = 0,
) -> dict[str, Any]:
    # Deduplicate when an identical (scope, source_id) entry is already queued, running, or paused.
    if source_id is None:
        existing = conn.execute(
            """
            SELECT * FROM face_scan_queue
            WHERE scope = ? AND source_id IS NULL AND status IN ('queued', 'running', 'paused')
            ORDER BY id ASC LIMIT 1
            """,
            (scope,),
        ).fetchone()
    else:
        existing = conn.execute(
            """
            SELECT * FROM face_scan_queue
            WHERE scope = ? AND source_id = ? AND status IN ('queued', 'running', 'paused')
            ORDER BY id ASC LIMIT 1
            """,
            (scope, int(source_id)),
        ).fetchone()
    if existing is not None:
        if str(existing["status"]) in ("queued", "paused") and int(priority) > int(existing["priority"] or 0):
            conn.execute(
                "UPDATE face_scan_queue SET priority = ?, updated_at = ? WHERE id = ?",
                (int(priority), time.time(), int(existing["id"])),
            )
            existing = conn.execute("SELECT * FROM face_scan_queue WHERE id = ?", (int(existing["id"]),)).fetchone()
        return dict(existing)
    now = time.time()
    initial_status = "paused" if is_paused(conn) else "queued"
    cur = conn.execute(
        """
        INSERT INTO face_scan_queue (scope, source_id, priority, status, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (scope, source_id, int(priority), initial_status, now, now),
    )
    row = conn.execute("SELECT * FROM face_scan_queue WHERE id = ?", (int(cur.lastrowid),)).fetchone()
    return dict(row)


def list_queue(conn: Any) -> list[dict[str, Any]]:
    if not _table_exists(conn, "face_scan_queue"):
        return []
    rows = conn.execute(
        "SELECT * FROM face_scan_queue ORDER BY priority DESC, id ASC"
    ).fetchall()
    return [dict(r) for r in rows]


def _ensure_state(conn: Any) -> None:
    conn.execute("CREATE TABLE IF NOT EXISTS face_scan_queue_state (id INTEGER PRIMARY KEY, paused INTEGER NOT NULL DEFAULT 0)")
    conn.execute("INSERT OR IGNORE INTO face_scan_queue_state (id, paused) VALUES (1, 0)")


def is_paused(conn: Any) -> bool:
    """Purely read-only pause check safe on `PRAGMA query_only = ON` connections."""
    try:
        row = conn.execute("SELECT paused FROM face_scan_queue_state WHERE id = 1").fetchone()
        return bool(row and int(row["paused"] or 0))
    except Exception:
        return False


def is_cancelled_item(conn: Any, item_id: int) -> bool:
    row = conn.execute("SELECT status FROM face_scan_queue WHERE id = ?", (int(item_id),)).fetchone()
    return bool(row and str(row["status"]) == "cancelled")


def set_queue_control(conn: Any, action: str) -> dict[str, Any]:
    now = time.time()
    _ensure_state(conn)
    if action == "pause":
        conn.execute("UPDATE face_scan_queue_state SET paused = 1 WHERE id = 1")
        conn.execute(
            "UPDATE face_scan_queue SET status = 'paused', updated_at = ? WHERE status = 'queued'",
            (now,),
        )
    elif action == "resume":
        conn.execute("UPDATE face_scan_queue_state SET paused = 0 WHERE id = 1")
        conn.execute(
            "UPDATE face_scan_queue SET status = 'queued', updated_at = ? WHERE status = 'paused'",
            (now,),
        )
    elif action == "cancel":
        conn.execute("UPDATE face_scan_queue_state SET paused = 0 WHERE id = 1")
        conn.execute(
            "UPDATE face_scan_queue SET status = 'cancelled', updated_at = ? WHERE status IN ('queued', 'paused', 'running')",
            (now,),
        )
    else:
        raise ValueError("action must be pause, resume, or cancel")
    return queue_status(conn)


def queue_status(conn: Any) -> dict[str, Any]:
    items = list_queue(conn)
    paused = any(i["status"] == "paused" for i in items)
    try:
        row = conn.execute("SELECT paused FROM face_scan_queue_state WHERE id = 1").fetchone()
        if row is not None:
            paused = bool(row["paused"]) or paused
    except Exception:
        pass
    running = next((i for i in items if i["status"] == "running"), None)
    queued = [i for i in items if i["status"] == "queued"]
    return {
        "paused": paused,
        "running": running,
        "queued_count": len(queued),
        "items": items,
    }


def claim_next(conn: Any) -> Optional[dict[str, Any]]:
    try:
        state = conn.execute("SELECT paused FROM face_scan_queue_state WHERE id = 1").fetchone()
        if state is not None and int(state["paused"] or 0):
            return None
    except Exception:
        pass
    row = conn.execute(
        """
        SELECT * FROM face_scan_queue
        WHERE status = 'queued'
        ORDER BY priority DESC, id ASC
        LIMIT 1
        """
    ).fetchone()
    if not row:
        return None
    conn.execute(
        "UPDATE face_scan_queue SET status = 'running', updated_at = ? WHERE id = ?",
        (time.time(), int(row["id"])),
    )
    claimed = dict(row)
    claimed["status"] = "running"
    return claimed


def finish_item(conn: Any, item_id: int, status: str = "completed") -> None:
    # Never overwrite an explicit 'cancelled' status set by queue cancel.
    conn.execute(
        "UPDATE face_scan_queue SET status = ?, updated_at = ? WHERE id = ? AND status != 'cancelled'",
        (status, time.time(), item_id),
    )
    # Keep only the latest 50 terminal queue rows so face_scan_queue stays bounded.
    conn.execute(
        """
        DELETE FROM face_scan_queue
        WHERE status IN ('completed', 'failed', 'cancelled')
          AND id NOT IN (
              SELECT id FROM face_scan_queue
              WHERE status IN ('completed', 'failed', 'cancelled')
              ORDER BY id DESC
              LIMIT 50
          )
        """
    )


def restore_interrupted(conn: Any) -> int:
    """Worker restart: running items become queued (or paused if queue is paused)."""
    if not _table_exists(conn, "face_scan_queue"):
        return 0
    target_status = "paused" if is_paused(conn) else "queued"
    cur = conn.execute(
        "UPDATE face_scan_queue SET status = ?, updated_at = ? WHERE status = 'running'",
        (target_status, time.time()),
    )
    return int(cur.rowcount or 0)


def _table_exists(conn: Any, name: str) -> bool:
    row = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?", (name,)).fetchone()
    return row is not None
