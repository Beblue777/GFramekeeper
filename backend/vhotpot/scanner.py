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
from collections import defaultdict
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
    wanted: dict[str, dict[str, object]] = {}
    for item in meta_tags:
        tag = str(item["tag"])
        if tag:
            wanted[tag] = item

    existing_meta = conn.execute(
        "SELECT tag, status FROM video_tags WHERE video_id = ? AND source = 'metadata'",
        (video_id,),
    ).fetchall()
    applied_meta = {str(row["tag"]) for row in existing_meta if row["status"] != "rejected"}
    rejected_meta = {str(row["tag"]) for row in existing_meta if row["status"] == "rejected"}
    if applied_meta == (set(wanted) - rejected_meta):
        return

    for row in existing_meta:
        if row["status"] == "rejected":
            continue
        if row["tag"] not in wanted:
            conn.execute(
                "DELETE FROM video_tags WHERE video_id = ? AND tag = ? AND source = 'metadata' AND status != 'rejected'",
                (video_id, row["tag"]),
            )

    for tag, item in wanted.items():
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


def _choose_relink_row(
    candidates: list[dict[str, Any]],
    source_id: int,
    new_filename: str = "",
) -> Optional[dict[str, Any]]:
    if not candidates:
        return None
    new_stem = Path(new_filename).stem.lower()

    def _rank(rd: dict[str, Any]) -> tuple[int, int, int]:
        old_stem = Path(str(rd.get("filename") or "")).stem.lower()
        shared = 0
        for left, right in zip(old_stem, new_stem):
            if left != right:
                break
            shared += 1
        return (
            0 if int(rd["source_id"]) == source_id else 1,
            -shared,
            int(rd["id"]),
        )

    return sorted(candidates, key=_rank)[0]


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
        "relinked": 0,
        "warnings": [],
    }

    if not sources:
        return summary

    # Load existing DB video map once per scan instead of once per source
    with db.read() as conn:
        _all_db_rows = [dict(r) for r in conn.execute("SELECT * FROM videos").fetchall()]
        source_roots = {int(r["id"]): str(r["path"]) for r in conn.execute("SELECT id, path FROM sources").fetchall()}
    all_existing_by_path_base: dict[str, dict[str, Any]] = {
        str(Path(rd["path"]).resolve()).lower(): rd for rd in _all_db_rows
    }
    sidecars_by_video: dict[int, list[dict[str, Any]]] = defaultdict(list)
    tags_by_video: dict[int, list[dict[str, Any]]] = defaultdict(list)
    with db.read() as conn:
        for row in conn.execute(
            "SELECT video_id, path, size_bytes, mtime_ns, kind, width, height FROM video_sidecars"
        ).fetchall():
            sidecars_by_video[int(row["video_id"])].append(dict(row))
        for row in conn.execute(
            "SELECT video_id, tag, source, status FROM video_tags WHERE source = 'metadata' OR status = 'rejected'"
        ).fetchall():
            tags_by_video[int(row["video_id"])].append(dict(row))
    sidecar_probe_cache: dict[Any, Any] = {}
    missing_this_run: set[int] = set()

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
        disk_path_keys = {str(p).lower() for p in files}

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

        # Plan rename/move relinks only for new paths whose size matches a catalogue row that is not on this walk.
        planned_relink: dict[str, tuple[str, dict[str, Any]]] = {}
        precomputed_sigs: dict[str, tuple[int, int, str]] = {}
        new_files = [p for p in files if str(p).lower() not in all_existing_by_path]
        if walk_clean and new_files:
            rows_by_size: dict[int, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
            for old_key, rd in all_existing_by_path_base.items():
                if old_key not in disk_path_keys:
                    rows_by_size[int(rd["size_bytes"])].append((old_key, rd))
            unmatched_disk_by_sig: dict[tuple[int, str], list[Path]] = defaultdict(list)
            for fpath in new_files if rows_by_size else []:
                if cancel_check and cancel_check():
                    unmatched_disk_by_sig.clear()
                    break
                try:
                    if fpath.stat().st_size not in rows_by_size:
                        continue
                    sig = compute_quick_signature(fpath)
                except OSError:
                    continue
                precomputed_sigs[str(fpath).lower()] = sig
                unmatched_disk_by_sig[(int(sig[0]), str(sig[2]))].append(fpath)

            for (cand_size, cand_hash), unmatched_files in unmatched_disk_by_sig.items():
                if len(unmatched_files) != 1:
                    continue
                keys_by_id: dict[int, str] = {}
                candidates: list[dict[str, Any]] = []
                for old_key, rd in rows_by_size.get(cand_size, []):
                    if str(rd["quick_hash"]) != cand_hash:
                        continue
                    owner_root = source_roots.get(int(rd["source_id"]))
                    if not owner_root:
                        continue
                    # Offline drives and permission errors must never look like a moved file.
                    state, _reason = check_file_confirmed_missing(str(rd["path"]), owner_root)
                    if state != "confirmed_missing":
                        continue
                    keys_by_id[int(rd["id"])] = old_key
                    candidates.append(rd)
                chosen = _choose_relink_row(candidates, sid, unmatched_files[0].name)
                if chosen is not None:
                    planned_relink[str(unmatched_files[0]).lower()] = (keys_by_id[int(chosen["id"])], chosen)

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
                size_bytes, mtime_ns, quick_hash = precomputed_sigs.get(norm_key) or compute_quick_signature(fpath)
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
            was_relinked = False
            if existing is None and norm_key in planned_relink:
                was_relinked = True
                old_key, existing = planned_relink[norm_key]
                old_title = derive_readable_title(str(existing["filename"]))
                derived_title = derive_readable_title(fpath.name)
                new_title = derived_title if str(existing.get("title") or "") == old_title else str(existing.get("title") or derived_title)
                new_ext = fpath.suffix.lstrip(".").lower()
                with db.tx() as conn:
                    conn.execute(
                        """
                        UPDATE videos
                        SET source_id = ?, path = ?, filename = ?, ext = ?, title = ?, is_missing = 0, updated_at = ?
                        WHERE id = ?
                        """,
                        (sid, str(fpath), fpath.name, new_ext, new_title, time.time(), int(existing["id"])),
                    )
                if int(existing["id"]) in missing_this_run:
                    missing_this_run.discard(int(existing["id"]))
                    summary["confirmed_missing"] -= 1
                existing = dict(existing)
                existing["source_id"] = sid
                existing["ext"] = new_ext
                existing["path"] = str(fpath)
                existing["filename"] = fpath.name
                existing["title"] = new_title
                existing["is_missing"] = 0
                existing_by_path.pop(old_key, None)
                existing_by_path[norm_key] = existing
                all_existing_by_path.pop(old_key, None)
                all_existing_by_path[norm_key] = existing
                all_existing_by_path_base.pop(old_key, None)
                all_existing_by_path_base[norm_key] = existing
                summary["relinked"] += 1
            same_sig = (
                existing is not None
                and int(existing["size_bytes"]) == size_bytes
                and int(existing["mtime_ns"]) == mtime_ns
                and str(existing["quick_hash"]) == quick_hash
            )

            # Incremental fast path for unchanged videos:
            # - If previously marked missing, restore it.
            # - Check for newly added/changed sidecar images and missing metadata tags via read
            #   FIRST so unchanged videos avoid unnecessary write transactions (db.tx()).
            if mode == "incremental" and same_sig and existing is not None:
                vid = int(existing["id"])
                found_sc = None
                needs_write = was_relinked or int(existing["is_missing"]) == 1
                need_thumb = False
                if existing["probe_status"] == "ok":
                    found_sc = discover_sidecars_for_video(
                        fpath,
                        dir_index=_get_dir_index(fpath.parent),
                        known_sidecars=sidecars_by_video.get(vid),
                        probe_cache=sidecar_probe_cache,
                    )
                    need_thumb = bool(generate_thumbs and not existing.get("thumbnail_rel"))
                    if not needs_write:
                        inferred_meta = extract_metadata_tags(str(fpath), root_str)
                        wanted_meta = {str(m["tag"]) for m in inferred_meta if m.get("tag")}
                        new_sc_tuples = {
                            (str(sc_info["path"]), int(sc_info.get("size_bytes") or 0), int(sc_info.get("mtime_ns") or 0), str(sc_info.get("kind") or ""))
                            for sc_info in found_sc
                        }
                        cur_sc_rows = sidecars_by_video.get(vid, [])
                        cur_sc_tuples = {
                            (str(r["path"]), int(r["size_bytes"] or 0), int(r["mtime_ns"] or 0), str(r["kind"] or ""))
                            for r in cur_sc_rows
                        }
                        if cur_sc_tuples != new_sc_tuples:
                            needs_write = True
                        else:
                            meta_rows = tags_by_video.get(vid, [])
                            applied_meta = {str(r["tag"]) for r in meta_rows if r["source"] == "metadata" and r["status"] == "applied"}
                            rejected_tags = {str(r["tag"]) for r in meta_rows if r["status"] == "rejected"}
                            if applied_meta != (wanted_meta - rejected_tags):
                                needs_write = True
                if needs_write:
                    with db.tx() as conn:
                        if int(existing["is_missing"]) == 1:
                            conn.execute("UPDATE videos SET is_missing = 0, updated_at = ? WHERE id = ?", (time.time(), vid))
                            summary["restored_present"] += 1
                        if existing["probe_status"] == "ok":
                            sc = sync_video_sidecars(conn, vid, fpath, prefound=found_sc)
                            summary["sidecars_added"] += sc["added"]
                            summary["sidecars_updated"] += sc["updated"]
                            _apply_metadata_tags(conn, vid, str(fpath), root_str)
                            sidecars_by_video[vid] = [
                                {
                                    "path": item["path"],
                                    "size_bytes": item.get("size_bytes") or 0,
                                    "mtime_ns": item.get("mtime_ns") or 0,
                                    "kind": item.get("kind") or "",
                                    "width": item.get("width") or 0,
                                    "height": item.get("height") or 0,
                                }
                                for item in (found_sc or [])
                            ]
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
                discover_sidecars_for_video(
                    fpath,
                    dir_index=_get_dir_index(fpath.parent),
                    probe_cache=sidecar_probe_cache,
                )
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
                    sidecars_by_video[vid] = [
                        {
                            "path": item["path"],
                            "size_bytes": item.get("size_bytes") or 0,
                            "mtime_ns": item.get("mtime_ns") or 0,
                            "kind": item.get("kind") or "",
                            "width": item.get("width") or 0,
                            "height": item.get("height") or 0,
                        }
                        for item in (found_sc_new or [])
                    ]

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
            confirmed_missing_ids: list[int] = []
            source_went_offline = False
            offline_reason = ""
            for norm_key, existing in existing_by_path.items():
                if norm_key in seen_paths_lower:
                    continue
                if int(existing["is_missing"]) == 1:
                    continue
                state, reason = check_file_confirmed_missing(existing["path"], root_str)
                if state == "confirmed_missing":
                    confirmed_missing_ids.append(int(existing["id"]))
                    summary["confirmed_missing"] += 1
                    missing_this_run.add(int(existing["id"]))
                elif state == "offline":
                    source_went_offline = True
                    offline_reason = reason
                    break
                elif state == "inaccessible":
                    summary["warnings"].append(f"Skipped missing check (permission): {existing['path']} ({reason})")
            if confirmed_missing_ids:
                now_missing = time.time()
                with db.tx() as conn:
                    conn.executemany(
                        "UPDATE videos SET is_missing = 1, updated_at = ? WHERE id = ?",
                        [(now_missing, vid) for vid in confirmed_missing_ids],
                    )
            if source_went_offline:
                with db.tx() as conn:
                    conn.execute(
                        "UPDATE sources SET status = 'offline', last_error = ? WHERE id = ?",
                        (offline_reason, sid),
                    )
                summary["sources_offline"] += 1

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
