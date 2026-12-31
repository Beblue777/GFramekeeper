"""Profile-scoped background job queue and SSE event publisher."""

from __future__ import annotations

import json
import queue
import secrets
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional

from .db import ProfileDatabase


@dataclass
class JobRecord:
    id: str
    profile: str
    job_type: str
    status: str = "queued"          # queued | running | completed | failed | cancelled
    stage: str = "Queued"
    progress: float = 0.0
    summary: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    started_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Subscriber:
    queue: queue.Queue
    profile: str
    source: str = "pc"
    session_id: Optional[str] = None
    device_id: Optional[str] = None
    epoch: Optional[int] = None
    closed: threading.Event = field(default_factory=threading.Event)


class JobManager:
    """Runs background media/AI/face jobs isolated by profile and publishes live SSE updates."""

    MAX_FINISHED_JOBS = 200

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: dict[str, JobRecord] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._job_groups: dict[str, str] = {}
        self._subscribers: list[Subscriber] = []

    def subscribe(
        self,
        profile: str,
        *,
        source: str = "pc",
        session_id: Optional[str] = None,
        device_id: Optional[str] = None,
        epoch: Optional[int] = None,
    ) -> Subscriber:
        sub = Subscriber(
            queue=queue.Queue(maxsize=256),
            profile=profile,
            source=source,
            session_id=session_id,
            device_id=device_id,
            epoch=epoch,
        )
        with self._lock:
            self._subscribers.append(sub)
        return sub

    def unsubscribe(self, sub_or_q: Any) -> None:
        with self._lock:
            self._subscribers = [
                sub for sub in self._subscribers
                if sub is not sub_or_q and sub.queue is not sub_or_q
            ]

    def close_subscribers(
        self,
        *,
        profile: Optional[str] = None,
        source: Optional[str] = None,
        session_id: Optional[str] = None,
        device_id: Optional[str] = None,
        all_subscribers: bool = False,
    ) -> int:
        closed_count = 0
        with self._lock:
            kept: list[Subscriber] = []
            for sub in self._subscribers:
                match = all_subscribers
                if not match:
                    if source is not None and sub.source != source:
                        match = False
                    elif profile is not None and sub.profile != profile:
                        match = False
                    elif session_id is not None and sub.session_id != session_id:
                        match = False
                    elif device_id is not None and sub.device_id != device_id:
                        match = False
                    else:
                        match = any(v is not None for v in (profile, source, session_id, device_id))
                if match:
                    sub.closed.set()
                    try:
                        sub.queue.put_nowait(None)
                    except queue.Full:
                        try:
                            sub.queue.get_nowait()
                            sub.queue.put_nowait(None)
                        except Exception:
                            pass
                    closed_count += 1
                else:
                    kept.append(sub)
            self._subscribers = kept
        return closed_count

    def _prune_finished_locked(self) -> None:
        finished = [
            rec for rec in self._jobs.values()
            if rec.status not in ("queued", "running")
        ]
        if len(finished) <= self.MAX_FINISHED_JOBS:
            return
        finished.sort(key=lambda r: r.finished_at or r.started_at)
        for rec in finished[: len(finished) - self.MAX_FINISHED_JOBS]:
            self._jobs.pop(rec.id, None)
            self._cancel_events.pop(rec.id, None)
            self._job_groups.pop(rec.id, None)

    def publish_event(self, profile: str, event_type: str, payload: dict[str, Any]) -> None:
        msg = {"event": event_type, "profile": profile, "data": payload, "ts": time.time()}
        with self._lock:
            targets = [sub.queue for sub in self._subscribers if not sub.closed.is_set() and (sub.profile == profile or sub.profile == "*")]
        for q in targets:
            try:
                q.put_nowait(msg)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(msg)
                except Exception:
                    pass

    def submit(
        self,
        *,
        profile: str,
        job_type: str,
        db: ProfileDatabase,
        fn: Callable[[Callable[[str, float, dict[str, Any]], None], Callable[[], bool]], dict[str, Any]],
        blocking: bool = False,
        exclusive_group: Optional[str] = None,
    ) -> dict[str, Any]:
        job_id = f"job_{secrets.token_hex(8)}"
        rec = JobRecord(id=job_id, profile=profile, job_type=job_type, status="running", stage="Starting...")
        cancel_ev = threading.Event()
        with self._lock:
            if exclusive_group:
                for active_id, active_rec in self._jobs.items():
                    if (
                        active_rec.profile == profile
                        and active_rec.status in ("queued", "running")
                        and (self._job_groups.get(active_id) == exclusive_group
                             or {active_rec.job_type, job_type} == {"scan_full", "catalogue_analysis"})
                    ):
                        label = (self._job_groups.get(active_id) or active_rec.job_type).replace("_", " ")
                        raise RuntimeError(
                            f"Another {label} job is already running for this profile ({active_id})."
                        )
            self._jobs[job_id] = rec
            self._cancel_events[job_id] = cancel_ev
            if exclusive_group:
                self._job_groups[job_id] = exclusive_group

        try:
            self._persist_job(db, rec)
        except BaseException:
            with self._lock:
                self._jobs.pop(job_id, None)
                self._cancel_events.pop(job_id, None)
                self._job_groups.pop(job_id, None)
                self._threads.pop(job_id, None)
            raise
        self.publish_event(profile, "job_update", rec.to_dict())

        def _progress(stage: str, progress: float, summary: dict[str, Any]) -> None:
            with self._lock:
                rec.stage = stage
                rec.progress = round(max(0.0, min(1.0, float(progress))), 4)
                if summary:
                    rec.summary = dict(summary)
                snap = rec.to_dict()
            self.publish_event(profile, "job_update", snap)

        def _is_cancelled() -> bool:
            return cancel_ev.is_set()

        def _runner() -> None:
            try:
                result = fn(_progress, _is_cancelled)
                with self._lock:
                    rec.summary = result if isinstance(result, dict) else {"result": result}
                    rec.progress = 1.0
                    rec.finished_at = time.time()
                    if cancel_ev.is_set() or rec.summary.get("cancelled") is True:
                        rec.status = "cancelled"
                        rec.stage = "Cancelled"
                    else:
                        rec.status = "completed"
                        rec.stage = "Completed"
                    snap = rec.to_dict()
            except Exception as exc:
                with self._lock:
                    rec.status = "failed"
                    rec.stage = "Failed"
                    rec.error = str(exc)
                    rec.finished_at = time.time()
                    snap = rec.to_dict()
            finally:
                with self._lock:
                    self._threads.pop(job_id, None)
                    self._prune_finished_locked()
            try:
                self._persist_job(db, rec)
            except Exception:
                pass
            self.publish_event(profile, "job_update", snap)
            self.publish_event(profile, "catalogue_refresh", {"job_id": job_id, "job_type": job_type, "status": rec.status})

        if blocking:
            _runner()
            return rec.to_dict()

        th = threading.Thread(target=_runner, name=f"fk-{job_type}-{job_id[:6]}", daemon=True)
        with self._lock:
            self._threads[job_id] = th
        try:
            th.start()
        except BaseException as exc:
            with self._lock:
                self._jobs.pop(job_id, None)
                self._cancel_events.pop(job_id, None)
                self._job_groups.pop(job_id, None)
                self._threads.pop(job_id, None)
                rec.status = "failed"
                rec.stage = "Failed"
                rec.error = str(exc)
                rec.finished_at = time.time()
                fail_snap = rec.to_dict()
            try:
                self._persist_job(db, rec)
            except Exception:
                pass
            self.publish_event(profile, "job_update", fail_snap)
            raise
        return rec.to_dict()

    def _persist_job(self, db: ProfileDatabase, rec: JobRecord) -> None:
        with db.tx() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO job_history (id, job_type, status, stage, progress, summary_json, error, started_at, finished_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.id, rec.job_type, rec.status, rec.stage, rec.progress,
                    json.dumps(rec.summary), rec.error, rec.started_at, rec.finished_at,
                ),
            )

    def _heal_orphaned_db_row(
        self,
        db: ProfileDatabase,
        row_dict: dict[str, Any],
        profile: str,
    ) -> dict[str, Any]:
        """Mark a persisted running/queued row as interrupted if no live worker exists in memory."""
        if row_dict.get("status") in ("running", "queued"):
            now = time.time()
            err_msg = row_dict.get("error") or "Background worker is no longer running."
            try:
                with db.tx() as conn:
                    conn.execute(
                        """
                        UPDATE job_history
                        SET status = 'failed',
                            stage = 'Interrupted (no active worker)',
                            error = COALESCE(NULLIF(error, ''), ?),
                            finished_at = COALESCE(finished_at, ?)
                        WHERE id = ? AND status IN ('running', 'queued')
                        """,
                        (err_msg, now, row_dict["id"]),
                    )
            except Exception:
                pass
            row_dict["status"] = "failed"
            row_dict["stage"] = "Interrupted (no active worker)"
            row_dict["error"] = err_msg
            row_dict["finished_at"] = row_dict.get("finished_at") or now
        row_dict["profile"] = profile
        row_dict["summary"] = json.loads(row_dict.pop("summary_json") or "{}")
        return row_dict

    def get(self, job_id: str, profile: str, db: Optional[ProfileDatabase] = None) -> Optional[dict[str, Any]]:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec and rec.profile == profile:
                return rec.to_dict()
        if db is not None:
            with db.read() as conn:
                row = conn.execute("SELECT * FROM job_history WHERE id = ?", (job_id,)).fetchone()
            if row:
                return self._heal_orphaned_db_row(db, dict(row), profile)
        return None

    def list_jobs(self, profile: str, db: Optional[ProfileDatabase] = None, limit: int = 30) -> list[dict[str, Any]]:
        seen: dict[str, dict[str, Any]] = {}
        with self._lock:
            for rec in self._jobs.values():
                if rec.profile == profile:
                    seen[rec.id] = rec.to_dict()
        if db is not None:
            with db.read() as conn:
                rows = conn.execute(
                    "SELECT * FROM job_history ORDER BY started_at DESC LIMIT ?", (limit,)
                ).fetchall()
            for row in rows:
                if row["id"] not in seen:
                    seen[row["id"]] = self._heal_orphaned_db_row(db, dict(row), profile)
        return sorted(seen.values(), key=lambda x: x["started_at"], reverse=True)[:limit]

    def cancel(self, job_id: str, profile: str, db: Optional[ProfileDatabase] = None) -> bool:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec and rec.profile == profile:
                ev = self._cancel_events.get(job_id)
                if ev:
                    ev.set()
                rec.stage = "Cancelling..."
                snap = rec.to_dict()
                self.publish_event(profile, "job_update", snap)
                return True
        if db is not None:
            now = time.time()
            with db.tx() as conn:
                cur = conn.execute(
                    """
                    UPDATE job_history
                    SET status = 'cancelled',
                        stage = 'Cancelled (interrupted task)',
                        finished_at = COALESCE(finished_at, ?)
                    WHERE id = ? AND status IN ('running', 'queued')
                    """,
                    (now, job_id),
                )
                row = conn.execute("SELECT * FROM job_history WHERE id = ?", (job_id,)).fetchone() if cur.rowcount else None
            if row is not None:
                snap = dict(row)
                snap["profile"] = profile
                snap["summary"] = json.loads(snap.pop("summary_json") or "{}")
                self.publish_event(profile, "job_update", snap)
                self.publish_event(profile, "jobs_cleared", {"cleared": 0, "remaining_active": 0})
                return True
        return False

    def clear_jobs(
        self,
        profile: str,
        db: Optional[ProfileDatabase] = None,
        *,
        job_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Clear finished or orphaned activity history for a profile without touching live active jobs.

        A job is treated as active ONLY when a live worker exists in memory (`self._jobs`)
        with status in ('queued', 'running'). Stale/orphaned DB rows left behind after a crash
        or restart are always safe to clear or dismiss.
        """
        active_statuses = {"queued", "running"}
        cleared = 0
        if job_id is not None:
            with self._lock:
                rec = self._jobs.get(job_id)
                if rec and rec.profile == profile:
                    if rec.status in active_statuses:
                        raise ValueError("Cannot clear an active job; cancel it first.")
                    self._jobs.pop(job_id, None)
                    self._cancel_events.pop(job_id, None)
                    self._job_groups.pop(job_id, None)
                    cleared += 1
            if db is not None:
                with db.tx() as conn:
                    cur = conn.execute("DELETE FROM job_history WHERE id = ?", (job_id,))
                    if cleared == 0:
                        cleared += int(cur.rowcount or 0)
            if cleared == 0:
                raise LookupError("Job not found")
        else:
            with self._lock:
                live_active_ids = [
                    jid
                    for jid, rec in self._jobs.items()
                    if rec.profile == profile and rec.status in active_statuses
                ]
                to_drop = [
                    jid
                    for jid, rec in self._jobs.items()
                    if rec.profile == profile and rec.status not in active_statuses
                ]
                for jid in to_drop:
                    self._jobs.pop(jid, None)
                    self._cancel_events.pop(jid, None)
                    self._job_groups.pop(jid, None)
                cleared += len(to_drop)
            if db is not None:
                with db.tx() as conn:
                    if live_active_ids:
                        ph = ",".join("?" for _ in live_active_ids)
                        cur = conn.execute(
                            f"DELETE FROM job_history WHERE id NOT IN ({ph})",
                            live_active_ids,
                        )
                    else:
                        cur = conn.execute("DELETE FROM job_history")
                    cleared = max(cleared, int(cur.rowcount or 0))

        with self._lock:
            remaining_active = sum(
                1 for rec in self._jobs.values() if rec.profile == profile and rec.status in active_statuses
            )
        self.publish_event(
            profile,
            "jobs_cleared",
            {"cleared": cleared, "remaining_active": remaining_active},
        )
        return {"cleared": cleared, "remaining_active": remaining_active}

    def has_active_jobs(self, profile: str) -> bool:
        with self._lock:
            return any(
                rec.profile == profile and rec.status in ("queued", "running")
                for rec in self._jobs.values()
            )

    def active_job_count(self, profile: str) -> int:
        with self._lock:
            return sum(
                1 for rec in self._jobs.values()
                if rec.profile == profile and rec.status in ("queued", "running")
            )

    def has_exclusive_group_job(self, profile: str, exclusive_group: str) -> bool:
        with self._lock:
            return any(
                rec.profile == profile
                and rec.status in ("queued", "running")
                and self._job_groups.get(jid) == exclusive_group
                for jid, rec in self._jobs.items()
            )

    def cancel_profile_jobs(
        self,
        profile: str,
        wait_timeout: float = 1.5,
        *,
        exclusive_group: Optional[str] = None,
    ) -> int:
        """Signal running/queued jobs for `profile` (optionally scoped to `exclusive_group`) to cancel."""
        threads_to_join: list[threading.Thread] = []
        cancelled = 0
        with self._lock:
            for jid, rec in self._jobs.items():
                if rec.profile != profile or rec.status not in ("queued", "running"):
                    continue
                if exclusive_group is not None and self._job_groups.get(jid) != exclusive_group:
                    continue
                ev = self._cancel_events.get(jid)
                if ev is not None:
                    ev.set()
                rec.stage = "Cancelling..." if exclusive_group else "Cancelling (profile locked)..."
                self.publish_event(profile, "job_update", rec.to_dict())
                th = self._threads.get(jid)
                if th is not None and th.is_alive():
                    threads_to_join.append(th)
                cancelled += 1
        deadline = time.monotonic() + max(0.0, float(wait_timeout))
        cur = threading.current_thread()
        for th in threads_to_join:
            if th is cur:
                continue
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            th.join(timeout=rem)
        return cancelled

    def shutdown_all(self, db_manager: Any) -> None:
        """Signal active workers to cancel and mark any still-running DB rows cleanly on exit."""
        now = time.time()
        with self._lock:
            for jid, ev in self._cancel_events.items():
                ev.set()
            for rec in self._jobs.values():
                if rec.status in ("running", "queued"):
                    rec.status = "cancelled"
                    rec.stage = "Cancelled on app exit"
                    rec.finished_at = now
        open_dbs = getattr(db_manager, "_dbs", {}) or {}
        for db in list(open_dbs.values()):
            try:
                with db.tx() as conn:
                    conn.execute(
                        """
                        UPDATE job_history
                        SET status = 'cancelled',
                            stage = 'Cancelled on app exit',
                            finished_at = COALESCE(finished_at, ?)
                        WHERE status IN ('running', 'queued')
                        """,
                        (now,),
                    )
            except Exception:
                pass
