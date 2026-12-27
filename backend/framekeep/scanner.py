"""Recursive folder scanner supporting incremental & full scans, offline drives, and sidecars.

Two distinct scan modes:
1. `scan_incremental`: "Scan for new or changed videos"
   - Uses file signature (size, mtime_ns, quick_hash) to skip unchanged videos.
   - Invalidates changed files (re-probes, refreshes thumbnails/fingerprints/metadata).
   - STILL scans for newly added/updated sidecar images on unchanged videos!
   - Checks offline drives vs temporary permission errors vs confirmed missing files.
2. `scan_full`: "Rescan and re-analyze all videos"
   - Revisits every file across the source(s), re-probing and regenerating un-locked assets.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Callable, Optional

from .config import ConfigStore
from .db import ProfileDatabase
from .media import (
    check_file_confirmed_missing,
    check_source_root_availability,
    compute_quick_signature,
    derive_readable_title,
    is_video_file,
    probe_video,
    resolution_bucket,
)
from .thumbnails import (
    FaceEngine,
    _safe_unlink_profile_asset,
    build_dir_sidecar_index,
    discover_sidecars_for_video,
    generate_thumbnails_for_video,
    sync_video_sidecars,
)
from .vocabulary import extract_metadata_tags


ProgressCallback = Callable[[str, float, dict[str, Any]], None]


def _walk_video_files(root: Path) -> tuple[list[Path], bool, list[str]]:
    """Recursively walk `root` for supported video files.

    Returns (found_files, walk_completed_cleanly, warnings).
    If a temporary permission error occurs on any subdirectory, `walk_completed_cleanly`
    is False so files inside unreadable subtrees are NEVER mistakenly marked deleted.
    """
    found: list[Path] = []
    warnings: list[str] = []
    clean = True

    def _on_error(err: OSError) -> None:
        nonlocal clean
        clean = False
        warnings.append(f"Directory access warning: {err}")

    for dirpath, _dirnames, filenames in os.walk(str(root), onerror=_on_error):
        for fname in filenames:
            p = Path(dirpath) / fname
            if is_video_file(p):
                found.append(p.resolve())
    found.sort(key=lambda x: str(x).lower())
    return found, clean, warnings


def _apply_metadata_tags(conn: Any, video_id: int, file_path: str, source_root: str) -> None:
    """Apply metadata-derived tags without touching manual tags or explicit user rejections."""
    now = time.time()
    meta_tags = extract_metadata_tags(file_path, source_root)
    for item in meta_tags:
        tag = str(item["tag"])
        existing = conn.execute(
            "SELECT source, status FROM video_tags WHERE video_id = ? AND tag = ?",
            (video_id, tag),
        ).fetchone()
        if existing:
            # Never overwrite manual tags or user rejections!
            if existing["source"] == "manual" or existing["status"] == "rejected":
                continue
        else:
            conn.execute(
                """
                INSERT INTO video_tags (video_id, tag, source, status, confidence, model_used, created_at, updated_at)
                VALUES (?, ?, 'metadata', 'applied', ?, 'metadata', ?, ?)
                """,
                (video_id, tag, float(item["confidence"]), now, now),
            )


def scan_sources(
    *,
    db: ProfileDatabase,
    config_store: ConfigStore,
    face_engine: Optional[FaceEngine],
    profile: str,
    preview_key: Optional[bytes],
    mode: str = "incremental",  # "incremental" | "full"
    source_id: Optional[int] = None,
    generate_thumbs: bool = True,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> dict[str, Any]:
    """Scan one or all source folders in incremental or full mode."""
    with db.read() as conn:
        if source_id is not None:
            sources = [dict(r) for r in conn.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchall()]
        else:
            sources = [dict(r) for r in conn.execute("SELECT * FROM sources ORDER BY id").fetchall()]

    summary: dict[str, Any] = {
        "mode": mode,
        "sources_checked": len(sources),
        "sources_offline": 0,
        "scanned_files": 0,
        "added": 0,
        "updated": 0,
        "skipped_unchanged": 0,
        "excluded_short": 0,
        "unreadable": 0,
        "sidecars_added": 0,
        "sidecars_updated": 0,
        "confirmed_missing": 0,
        "restored_present": 0,
        "warnings": [],
    }

    if not sources:
        return summary

    # Load existing DB video map once per scan instead of once per source
    with db.read() as conn:
        _all_db_rows = [dict(r) for r in conn.execute("SELECT * FROM videos").fetchall()]
    all_existing_by_path_base: dict[str, dict[str, Any]] = {
        str(Path(rd["path"]).resolve()).lower(): rd for rd in _all_db_rows
    }

    for s_idx, src in enumerate(sources):
        if cancel_check and cancel_check():
            summary["warnings"].append("Scan cancelled before completing all sources")
            break

        sid = int(src["id"])
        root_str = str(src["path"])
        online, offline_reason = check_source_root_availability(root_str)

        if not online:
            summary["sources_offline"] += 1
            summary["warnings"].append(f"Source offline: {root_str} ({offline_reason})")
            # Preserve ALL existing records and cached previews; simply mark source offline!
            with db.tx() as conn:
                conn.execute(
                    "UPDATE sources SET status = 'offline', last_error = ? WHERE id = ?",
                    (offline_reason, sid),
                )
            continue

        with db.tx() as conn:
            conn.execute(
                "UPDATE sources SET status = 'online', last_error = NULL WHERE id = ?",
                (sid,),
            )

        if progress_cb:
            progress_cb(f"Walking folder: {src['name']}", s_idx / float(max(1, len(sources))), summary)

        files, walk_clean, walk_warnings = _walk_video_files(Path(root_str))
        summary["warnings"].extend(walk_warnings)

        # Snapshot existing DB records for this source AND all sources (guards against overlapping/nested roots)
        all_existing_by_path: dict[str, dict[str, Any]] = dict(all_existing_by_path_base)
        existing_by_path: dict[str, dict[str, Any]] = {
            rk: rd for rk, rd in all_existing_by_path_base.items() if int(rd["source_id"]) == sid
        }
        seen_paths_lower: set[str] = set()
        dir_index_cache: dict[str, dict[str, Any]] = {}

        def _get_dir_index(parent_dir: Path) -> dict[str, Any]:
            dkey = os.path.normcase(os.path.normpath(str(parent_dir)))
            cached = dir_index_cache.get(dkey)
            if cached is None:
                cached = build_dir_sidecar_index(parent_dir)
                dir_index_cache[dkey] = cached
            return cached

        total_files = max(1, len(files))
        for f_idx, fpath in enumerate(files):
            if cancel_check and cancel_check():
                walk_clean = False  # Interrupted walk MUST NOT mark unvisited files missing!
                summary["warnings"].append("Scan interrupted; remaining files were not marked missing")
                break

            summary["scanned_files"] += 1
            norm_key = str(fpath).lower()
            seen_paths_lower.add(norm_key)

            if progress_cb and (f_idx % 5 == 0 or f_idx == len(files) - 1):
                frac = (s_idx + (f_idx + 1) / float(total_files)) / float(max(1, len(sources)))
                progress_cb(f"Scanning {fpath.name}", frac, summary)

            try:
                size_bytes, mtime_ns, quick_hash = compute_quick_signature(fpath)
            except OSError as exc:
                summary["warnings"].append(f"Could not read {fpath}: {exc}")
                continue

            existing = existing_by_path.get(norm_key)
            if existing is None and norm_key in all_existing_by_path:
                other = all_existing_by_path[norm_key]
                if int(other["source_id"]) != sid:
                    summary["warnings"].append(
                        f"Skipped overlapping file owned by another source (source_id={other['source_id']}): {fpath}"
                    )
                    continue
            same_sig = (
                existing is not None
                and int(existing["size_bytes"]) == size_bytes
                and int(existing["mtime_ns"]) == mtime_ns
                and str(existing["quick_hash"]) == quick_hash
            )

            # Incremental fast path for unchanged videos:
            # - If previously marked missing, restore it.
            # - ALWAYS check for newly added/changed sidecar images OUTSIDE db.tx()!
            if mode == "incremental" and same_sig and existing is not None:
                vid = int(existing["id"])
                found_sc = None
                if existing["probe_status"] == "ok":
                    found_sc = discover_sidecars_for_video(fpath, dir_index=_get_dir_index(fpath.parent))
                need_thumb = False
                with db.tx() as conn:
                    if int(existing["is_missing"]) == 1:
                        conn.execute("UPDATE videos SET is_missing = 0, updated_at = ? WHERE id = ?", (time.time(), vid))
                        summary["restored_present"] += 1
                    if existing["probe_status"] == "ok":
                        sc = sync_video_sidecars(conn, vid, fpath, prefound=found_sc)
                        summary["sidecars_added"] += sc["added"]
                        summary["sidecars_updated"] += sc["updated"]
                        need_thumb = bool(generate_thumbs and not existing.get("thumbnail_rel"))
                if need_thumb:
                    generate_thumbnails_for_video(
                        db=db,
                        conn=None,
                        config_store=config_store,
                        face_engine=face_engine,
                        profile=profile,
                        preview_key=preview_key,
                        video_row=existing,
                        find_more=False,
                    )
                if existing["probe_status"] == "excluded_short":
                    summary["excluded_short"] += 1
                elif existing["probe_status"] == "unreadable":
                    summary["unreadable"] += 1
                else:
                    summary["skipped_unchanged"] += 1
                continue

            # New file, changed file signature, or Full rescan -> probe & discover sidecars OUTSIDE db.tx()!
            probe = probe_video(fpath)
            found_sc_new = (
                discover_sidecars_for_video(fpath, dir_index=_get_dir_index(fpath.parent))
                if probe.status == "ok"
                else None
            )
            now = time.time()
            title = derive_readable_title(fpath.name)
            ext = fpath.suffix.lstrip(".").lower()
            res_b = resolution_bucket(probe.width, probe.height)

            if probe.status == "excluded_short":
                summary["excluded_short"] += 1
            elif probe.status == "unreadable":
                summary["unreadable"] += 1

            stale_sheet_assets: list[str] = []
            vrow_for_thumb: Optional[dict[str, Any]] = None
            with db.tx() as conn:
                if existing is None:
                    cur = conn.execute(
                        """
                        INSERT INTO videos (
                            source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash,
                            probe_status, probe_error, duration, width, height, fps, bitrate,
                            video_codec, audio_codec, res_bucket, is_missing, added_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                        """,
                        (
                            sid, str(fpath), fpath.name, title, ext, size_bytes, mtime_ns, quick_hash,
                            probe.status, probe.error, probe.duration, probe.width, probe.height,
                            probe.fps, probe.bitrate, probe.video_codec, probe.audio_codec,
                            res_b, now, now,
                        ),
                    )
                    vid = int(cur.lastrowid)
                    if probe.status == "ok":
                        summary["added"] += 1
                else:
                    vid = int(existing["id"])
                    # File signature changed -> invalidate stale hashes, perceptual sig, AI analysis/tags,
                    # generated sheet, and face scan signature!
                    sig_changed = not same_sig
                    old_sheet_rel = existing.get("sheet_path")
                    clear_gen_sheet = bool(sig_changed and old_sheet_rel and not Path(str(old_sheet_rel)).is_absolute())
                    if clear_gen_sheet:
                        stale_sheet_assets.append(str(old_sheet_rel))
                        if existing.get("sheet_preview_rel") and not Path(str(existing["sheet_preview_rel"])).is_absolute():
                            stale_sheet_assets.append(str(existing["sheet_preview_rel"]))
                    conn.execute(
                        """
                        UPDATE videos
                        SET filename = ?, ext = ?, size_bytes = ?, mtime_ns = ?, quick_hash = ?,
                            probe_status = ?, probe_error = ?, duration = ?, width = ?, height = ?,
                            fps = ?, bitrate = ?, video_codec = ?, audio_codec = ?, res_bucket = ?,
                            is_missing = 0,
                            full_sha256 = CASE WHEN ? THEN NULL ELSE full_sha256 END,
                            perceptual_sig_json = CASE WHEN ? THEN NULL ELSE perceptual_sig_json END,
                            fingerprint_sig = CASE WHEN ? THEN NULL ELSE fingerprint_sig END,
                            analyzed_model_id = CASE WHEN ? THEN NULL ELSE analyzed_model_id END,
                            analyzed_model_rev = CASE WHEN ? THEN NULL ELSE analyzed_model_rev END,
                            analyzed_models_used_json = CASE WHEN ? THEN '[]' ELSE analyzed_models_used_json END,
                            face_scanned_sig = CASE WHEN ? THEN NULL ELSE face_scanned_sig END,
                            sheet_path = CASE WHEN ? THEN NULL ELSE sheet_path END,
                            sheet_preview_rel = CASE WHEN ? THEN NULL ELSE sheet_preview_rel END,
                            sheet_meta_json = CASE WHEN ? THEN NULL ELSE sheet_meta_json END,
                            sheet_sig = CASE WHEN ? THEN NULL ELSE sheet_sig END,
                            explored_timestamps_json = CASE WHEN ? THEN '[]' ELSE explored_timestamps_json END,
                            thumbnail_search_exhausted = CASE WHEN ? THEN 0 ELSE thumbnail_search_exhausted END,
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            fpath.name, ext, size_bytes, mtime_ns, quick_hash,
                            probe.status, probe.error, probe.duration, probe.width, probe.height,
                            probe.fps, probe.bitrate, probe.video_codec, probe.audio_codec, res_b,
                            int(sig_changed), int(sig_changed), int(sig_changed), int(sig_changed),
                            int(sig_changed), int(sig_changed), int(sig_changed),
                            int(clear_gen_sheet), int(clear_gen_sheet), int(clear_gen_sheet), int(clear_gen_sheet),
                            int(sig_changed), int(sig_changed), now, vid,
                        ),
                    )
                    if sig_changed:
                        conn.execute("DELETE FROM video_tags WHERE video_id = ? AND source IN ('visual', 'ai') AND status != 'rejected'", (vid,))
                        if clear_gen_sheet:
                            conn.execute("DELETE FROM sheet_scan_cache WHERE video_id = ?", (vid,))
                    if probe.status == "ok":
                        summary["updated"] += 1

                if probe.status == "ok":
                    sc = sync_video_sidecars(conn, vid, fpath, prefound=found_sc_new)
                    summary["sidecars_added"] += sc["added"]
                    summary["sidecars_updated"] += sc["updated"]
                    _apply_metadata_tags(conn, vid, str(fpath), root_str)

                    vrow = dict(conn.execute("SELECT * FROM videos WHERE id = ?", (vid,)).fetchone())
                    all_existing_by_path_base[norm_key] = dict(vrow)
                    if generate_thumbs and (not vrow.get("thumbnail_rel") or (not same_sig and not vrow.get("thumbnail_locked")) or (mode == "full" and not vrow.get("thumbnail_locked"))):
                        vrow_for_thumb = vrow

            for old_asset in stale_sheet_assets:
                _safe_unlink_profile_asset(config_store, profile, old_asset)

            if vrow_for_thumb is not None:
                generate_thumbnails_for_video(
                    db=db,
                    conn=None,
                    config_store=config_store,
                    face_engine=face_engine,
                    profile=profile,
                    preview_key=preview_key,
                    video_row=vrow_for_thumb,
                    find_more=False,
                )

        # Confirmed missing check ONLY if directory walk completed cleanly without cancellation/errors!
        if walk_clean:
            for norm_key, existing in existing_by_path.items():
                if norm_key in seen_paths_lower:
                    continue
                if int(existing["is_missing"]) == 1:
                    continue
                state, reason = check_file_confirmed_missing(existing["path"], root_str)
                if state == "confirmed_missing":
                    with db.tx() as conn:
                        conn.execute(
                            "UPDATE videos SET is_missing = 1, updated_at = ? WHERE id = ?",
                            (time.time(), int(existing["id"])),
                        )
                    summary["confirmed_missing"] += 1
                elif state == "offline":
                    with db.tx() as conn:
                        conn.execute(
                            "UPDATE sources SET status = 'offline', last_error = ? WHERE id = ?",
                            (reason, sid),
                        )
                    summary["sources_offline"] += 1
                    break
                elif state == "inaccessible":
                    summary["warnings"].append(f"Skipped missing check (permission): {existing['path']} ({reason})")

        with db.tx() as conn:
            conn.execute("UPDATE sources SET last_scan_at = ? WHERE id = ?", (time.time(), sid))

    return summary


def retry_unreadable_videos(
    *,
    db: ProfileDatabase,
    config_store: ConfigStore,
    face_engine: Optional[FaceEngine],
    profile: str,
    preview_key: Optional[bytes],
    video_ids: Optional[list[int]] = None,
) -> dict[str, Any]:
    """Retry probing videos whose duration was previously unknown or unreadable."""
    with db.read() as conn:
        if video_ids:
            placeholders = ",".join("?" for _ in video_ids)
            rows = conn.execute(
                f"SELECT v.*, s.path AS source_root FROM videos v JOIN sources s ON s.id = v.source_id "
                f"WHERE v.probe_status = 'unreadable' AND v.id IN ({placeholders})",
                video_ids,
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT v.*, s.path AS source_root FROM videos v JOIN sources s ON s.id = v.source_id "
                "WHERE v.probe_status = 'unreadable'"
            ).fetchall()

    recovered = 0
    excluded_short = 0
    still_unreadable = 0

    for r in rows:
        fpath = Path(r["path"])
        if not fpath.is_file():
            still_unreadable += 1
            continue
        probe = probe_video(fpath)
        found_sc_retry = discover_sidecars_for_video(fpath) if probe.status == "ok" else None
        now = time.time()
        vrow_for_thumb: Optional[dict[str, Any]] = None
        with db.tx() as conn:
            conn.execute(
                """
                UPDATE videos
                SET probe_status = ?, probe_error = ?, duration = ?, width = ?, height = ?,
                    fps = ?, bitrate = ?, video_codec = ?, audio_codec = ?, res_bucket = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    probe.status, probe.error, probe.duration, probe.width, probe.height,
                    probe.fps, probe.bitrate, probe.video_codec, probe.audio_codec,
                    resolution_bucket(probe.width, probe.height), now, int(r["id"]),
                ),
            )
            if probe.status == "ok":
                recovered += 1
                sync_video_sidecars(conn, int(r["id"]), fpath, prefound=found_sc_retry)
                _apply_metadata_tags(conn, int(r["id"]), str(fpath), str(r["source_root"]))
                vrow_for_thumb = dict(conn.execute("SELECT * FROM videos WHERE id = ?", (int(r["id"]),)).fetchone())
            elif probe.status == "excluded_short":
                excluded_short += 1
            else:
                still_unreadable += 1
        if vrow_for_thumb is not None:
            generate_thumbnails_for_video(
                db=db,
                conn=None,
                config_store=config_store,
                face_engine=face_engine,
                profile=profile,
                preview_key=preview_key,
                video_row=vrow_for_thumb,
                find_more=False,
            )

    return {
        "retried": len(rows),
        "recovered": recovered,
        "excluded_short": excluded_short,
        "still_unreadable": still_unreadable,
    }
