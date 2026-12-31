"""Profile-isolated SQLite / SQLCipher database layer with versioned migrations.

- Default profile: standard SQLite database (`profiles/default/catalogue.db`).
- Super User profile: SQLCipher 4 AES-256 encrypted database (`profiles/superuser/catalogue.db`)
  keyed from Argon2id + HKDF-SHA256 derived 256-bit key.
- Versioned, restartable, transactional migrations (`v1`..`v6`) that preserve manual edits.
- Explicit legacy single-library detection and destination-profile migration (Default vs Super User).
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import sqlite3
import threading
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Any, Iterator, Optional

try:
    from sqlcipher3 import dbapi2 as sqlcipher
except ImportError:  # pragma: no cover
    sqlcipher = None  # type: ignore[assignment]

from . import SCHEMA_VERSION
from .config import ConfigStore
from .crypto import ProfileKeys, write_profile_asset


MIGRATIONS: list[tuple[int, str, list[str]]] = [
    (
        1,
        "Core catalogue schema: sources, videos, sidecars, thumbnail candidates, tags, saved collections",
        [
            """
            CREATE TABLE IF NOT EXISTS sources (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                path TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'online',
                last_error TEXT,
                last_scan_at REAL,
                created_at REAL NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS actresses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT,
                is_named INTEGER NOT NULL DEFAULT 0,
                is_favorite INTEGER NOT NULL DEFAULT 0,
                cover_asset_rel TEXT,
                cover_source TEXT,
                cover_locked INTEGER NOT NULL DEFAULT 0,
                reference_asset_rel TEXT,
                reference_embedding BLOB,
                notes TEXT,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS videos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
                path TEXT UNIQUE NOT NULL,
                filename TEXT NOT NULL,
                title TEXT NOT NULL,
                ext TEXT NOT NULL,
                size_bytes INTEGER NOT NULL DEFAULT 0,
                mtime_ns INTEGER NOT NULL DEFAULT 0,
                quick_hash TEXT NOT NULL DEFAULT '',
                full_sha256 TEXT,
                probe_status TEXT NOT NULL DEFAULT 'ok',
                probe_error TEXT,
                duration REAL,
                width INTEGER,
                height INTEGER,
                fps REAL,
                bitrate INTEGER,
                video_codec TEXT,
                audio_codec TEXT,
                res_bucket TEXT NOT NULL DEFAULT 'unknown',
                is_missing INTEGER NOT NULL DEFAULT 0,
                watched INTEGER NOT NULL DEFAULT 0,
                rating TEXT,
                primary_actress_id INTEGER REFERENCES actresses(id) ON DELETE SET NULL,
                primary_actress_locked INTEGER NOT NULL DEFAULT 0,
                thumbnail_rel TEXT,
                thumbnail_locked INTEGER NOT NULL DEFAULT 0,
                thumbnail_timestamp REAL,
                explored_timestamps_json TEXT NOT NULL DEFAULT '[]',
                thumbnail_search_exhausted INTEGER NOT NULL DEFAULT 0,
                still_path TEXT,
                still_kind TEXT,
                sheet_path TEXT,
                sheet_preview_rel TEXT,
                sheet_meta_json TEXT,
                sheet_sig TEXT,
                analyzed_model_id TEXT,
                analyzed_model_rev TEXT,
                analyzed_models_used_json TEXT NOT NULL DEFAULT '[]',
                face_scanned_sig TEXT,
                face_scanned_review_mode TEXT,
                perceptual_sig_json TEXT,
                fingerprint_sig TEXT,
                added_at REAL NOT NULL,
                updated_at REAL NOT NULL
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_videos_visible ON videos(probe_status, is_missing, source_id)",
            "CREATE INDEX IF NOT EXISTS idx_videos_primary_actress ON videos(primary_actress_id)",
            "CREATE INDEX IF NOT EXISTS idx_videos_size ON videos(size_bytes)",
            "CREATE INDEX IF NOT EXISTS idx_videos_sha256 ON videos(full_sha256)",
            """
            CREATE TABLE IF NOT EXISTS thumbnail_candidates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
                timestamp_sec REAL NOT NULL,
                asset_rel TEXT NOT NULL,
                score REAL NOT NULL,
                face_score REAL NOT NULL DEFAULT 0,
                sharpness REAL NOT NULL DEFAULT 0,
                exposure REAL NOT NULL DEFAULT 0,
                face_bbox_json TEXT,
                is_selected INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_thumb_cand_video ON thumbnail_candidates(video_id, score DESC)",
            """
            CREATE TABLE IF NOT EXISTS video_sidecars (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
                path TEXT UNIQUE NOT NULL,
                kind TEXT NOT NULL,
                size_bytes INTEGER NOT NULL DEFAULT 0,
                mtime_ns INTEGER NOT NULL DEFAULT 0,
                width INTEGER,
                height INTEGER,
                discovered_at REAL NOT NULL
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_sidecars_video ON video_sidecars(video_id)",
            """
            CREATE TABLE IF NOT EXISTS video_tags (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
                tag TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'visual',
                status TEXT NOT NULL DEFAULT 'applied',
                confidence REAL NOT NULL DEFAULT 1.0,
                model_used TEXT,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                UNIQUE(video_id, tag)
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_video_tags_tag ON video_tags(tag, status)",
            """
            CREATE TABLE IF NOT EXISTS saved_collections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                filters_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            )
            """,
        ],
    ),
    (
        2,
        "Actress aliases, face observations, secondary appearances, and hard exclusion constraints",
        [
            """
            CREATE TABLE IF NOT EXISTS actress_aliases (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                actress_id INTEGER NOT NULL REFERENCES actresses(id) ON DELETE CASCADE,
                alias TEXT NOT NULL,
                UNIQUE(actress_id, alias)
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_aliases_alias ON actress_aliases(alias COLLATE NOCASE)",
            """
            CREATE TABLE IF NOT EXISTS face_observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
                actress_id INTEGER REFERENCES actresses(id) ON DELETE SET NULL,
                source_kind TEXT NOT NULL,
                source_ref TEXT,
                sheet_sig TEXT,
                frame_key TEXT,
                crop_asset_rel TEXT,
                bbox_json TEXT,
                det_score REAL NOT NULL DEFAULT 0,
                sharpness REAL NOT NULL DEFAULT 0,
                pose_yaw REAL NOT NULL DEFAULT 0,
                pose_pitch REAL NOT NULL DEFAULT 0,
                embedding BLOB NOT NULL,
                within_video_margin REAL NOT NULL DEFAULT 1.0,
                eligible_cross_video INTEGER NOT NULL DEFAULT 1,
                created_at REAL NOT NULL
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_face_obs_video ON face_observations(video_id)",
            "CREATE INDEX IF NOT EXISTS idx_face_obs_actress ON face_observations(actress_id)",
            "CREATE INDEX IF NOT EXISTS idx_face_obs_source ON face_observations(video_id, source_kind)",
            """
            CREATE TABLE IF NOT EXISTS video_actress_appearances (
                video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
                actress_id INTEGER NOT NULL REFERENCES actresses(id) ON DELETE CASCADE,
                is_primary INTEGER NOT NULL DEFAULT 0,
                confidence REAL NOT NULL DEFAULT 0,
                observation_count INTEGER NOT NULL DEFAULT 1,
                PRIMARY KEY(video_id, actress_id)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS actress_exclusions (
                actress_a INTEGER NOT NULL REFERENCES actresses(id) ON DELETE CASCADE,
                actress_b INTEGER NOT NULL REFERENCES actresses(id) ON DELETE CASCADE,
                reason TEXT NOT NULL,
                video_id INTEGER,
                created_at REAL NOT NULL,
                PRIMARY KEY(actress_a, actress_b, reason)
            )
            """,
        ],
    ),
    (
        3,
        "0.15.3 sheet scan observation cache with per-profile signature invalidation",
        [
            """
            CREATE TABLE IF NOT EXISTS sheet_scan_cache (
                video_id INTEGER PRIMARY KEY REFERENCES videos(id) ON DELETE CASCADE,
                sheet_path TEXT NOT NULL,
                sheet_sig TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'ok',
                face_count INTEGER NOT NULL DEFAULT 0,
                error TEXT,
                scanned_at REAL NOT NULL
            )
            """,
        ],
    ),
    (
        4,
        "Job history & audit trail per profile",
        [
            """
            CREATE TABLE IF NOT EXISTS job_history (
                id TEXT PRIMARY KEY,
                job_type TEXT NOT NULL,
                status TEXT NOT NULL,
                stage TEXT,
                progress REAL NOT NULL DEFAULT 0,
                summary_json TEXT NOT NULL DEFAULT '{}',
                error TEXT,
                started_at REAL NOT NULL,
                finished_at REAL
            )
            """,
        ],
    ),
    (
        5,
        "Online performer lookup audit & profile preferences",
        [
            """
            CREATE TABLE IF NOT EXISTS profile_prefs (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_at REAL NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS performer_lookup_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                actress_id INTEGER NOT NULL REFERENCES actresses(id) ON DELETE CASCADE,
                crop_asset_rel TEXT,
                candidates_json TEXT NOT NULL,
                chosen_name TEXT,
                auto_applied INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL
            )
            """,
        ],
    ),
    (
        6,
        "Performance indexes for 15,000+ actress grouping and catalogue search/sort",
        [
            "CREATE INDEX IF NOT EXISTS idx_actresses_named_fav ON actresses(is_favorite DESC, is_named DESC, name COLLATE NOCASE)",
            "CREATE INDEX IF NOT EXISTS idx_videos_title_nocase ON videos(title COLLATE NOCASE)",
            "CREATE INDEX IF NOT EXISTS idx_videos_filename_nocase ON videos(filename COLLATE NOCASE)",
            "CREATE INDEX IF NOT EXISTS idx_videos_rating_watched ON videos(rating, watched)",
            "CREATE INDEX IF NOT EXISTS idx_videos_duration ON videos(duration)",
            "CREATE INDEX IF NOT EXISTS idx_face_obs_cross ON face_observations(actress_id, eligible_cross_video, sharpness DESC)",
        ],
    ),
    (
        7,
        "Dual-model secondary face embeddings (ArcFace / CLIP) for actress scanning and auto-grouping",
        [
            "ALTER TABLE face_observations ADD COLUMN aux_embedding BLOB",
            "ALTER TABLE face_observations ADD COLUMN aux_model_id TEXT",
            "ALTER TABLE actresses ADD COLUMN aux_reference_embedding BLOB",
            "ALTER TABLE actresses ADD COLUMN aux_reference_model_id TEXT",
        ],
    ),
    (
        8,
        "0.28.0 Performance covering indexes & delta-sync changelog triggers",
        [
            "CREATE INDEX IF NOT EXISTS idx_videos_vis_actress ON videos(probe_status, is_missing, primary_actress_id)",
            "CREATE INDEX IF NOT EXISTS idx_videos_vis_added ON videos(probe_status, is_missing, added_at DESC, id DESC)",
            "CREATE INDEX IF NOT EXISTS idx_videos_vis_title ON videos(probe_status, is_missing, title COLLATE NOCASE)",
            "CREATE INDEX IF NOT EXISTS idx_videos_vis_ext ON videos(probe_status, is_missing, ext)",
            "CREATE INDEX IF NOT EXISTS idx_videos_vis_res ON videos(probe_status, is_missing, res_bucket)",
            "CREATE INDEX IF NOT EXISTS idx_video_tags_vid_status ON video_tags(video_id, status)",
            "CREATE INDEX IF NOT EXISTS idx_aliases_actress ON actress_aliases(actress_id, alias COLLATE NOCASE)",
            "CREATE INDEX IF NOT EXISTS idx_actresses_flags ON actresses(is_favorite DESC, is_named DESC)",
            """
            CREATE TABLE IF NOT EXISTS sync_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS sync_changelog (
                rev INTEGER PRIMARY KEY AUTOINCREMENT,
                entity_type TEXT NOT NULL,
                entity_id INTEGER NOT NULL,
                action TEXT NOT NULL,
                changed_at REAL NOT NULL
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_sync_changelog_entity ON sync_changelog(entity_type, entity_id, rev DESC)",
            """
            CREATE TRIGGER IF NOT EXISTS trg_sync_videos_ins AFTER INSERT ON videos
            BEGIN
                INSERT INTO sync_changelog (entity_type, entity_id, action, changed_at)
                VALUES ('video', NEW.id, 'upsert', CAST(strftime('%s','now') AS REAL));
                INSERT INTO sync_changelog (entity_type, entity_id, action, changed_at)
                SELECT 'actress', NEW.primary_actress_id, 'upsert', CAST(strftime('%s','now') AS REAL)
                WHERE NEW.primary_actress_id IS NOT NULL;
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS trg_sync_videos_upd AFTER UPDATE ON videos
            BEGIN
                INSERT INTO sync_changelog (entity_type, entity_id, action, changed_at)
                VALUES ('video', NEW.id, 'upsert', CAST(strftime('%s','now') AS REAL));
                INSERT INTO sync_changelog (entity_type, entity_id, action, changed_at)
                SELECT 'actress', OLD.primary_actress_id, 'upsert', CAST(strftime('%s','now') AS REAL)
                WHERE OLD.primary_actress_id IS NOT NULL
                  AND (OLD.primary_actress_id IS NOT NEW.primary_actress_id
                       OR OLD.is_missing != NEW.is_missing
                       OR OLD.probe_status != NEW.probe_status);
                INSERT INTO sync_changelog (entity_type, entity_id, action, changed_at)
                SELECT 'actress', NEW.primary_actress_id, 'upsert', CAST(strftime('%s','now') AS REAL)
                WHERE NEW.primary_actress_id IS NOT NULL
                  AND (OLD.primary_actress_id IS NOT NEW.primary_actress_id
                       OR OLD.is_missing != NEW.is_missing
                       OR OLD.probe_status != NEW.probe_status);
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS trg_sync_videos_del AFTER DELETE ON videos
            BEGIN
                INSERT INTO sync_changelog (entity_type, entity_id, action, changed_at)
                VALUES ('video', OLD.id, 'delete', CAST(strftime('%s','now') AS REAL));
                INSERT INTO sync_changelog (entity_type, entity_id, action, changed_at)
                SELECT 'actress', OLD.primary_actress_id, 'upsert', CAST(strftime('%s','now') AS REAL)
                WHERE OLD.primary_actress_id IS NOT NULL;
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS trg_sync_video_tags_ins AFTER INSERT ON video_tags
            BEGIN
                INSERT INTO sync_changelog (entity_type, entity_id, action, changed_at)
                VALUES ('video', NEW.video_id, 'upsert', CAST(strftime('%s','now') AS REAL));
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS trg_sync_video_tags_upd AFTER UPDATE ON video_tags
            BEGIN
                INSERT INTO sync_changelog (entity_type, entity_id, action, changed_at)
                VALUES ('video', NEW.video_id, 'upsert', CAST(strftime('%s','now') AS REAL));
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS trg_sync_video_tags_del AFTER DELETE ON video_tags
            BEGIN
                INSERT INTO sync_changelog (entity_type, entity_id, action, changed_at)
                VALUES ('video', OLD.video_id, 'upsert', CAST(strftime('%s','now') AS REAL));
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS trg_sync_actresses_ins AFTER INSERT ON actresses
            BEGIN
                INSERT INTO sync_changelog (entity_type, entity_id, action, changed_at)
                VALUES ('actress', NEW.id, 'upsert', CAST(strftime('%s','now') AS REAL));
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS trg_sync_actresses_upd AFTER UPDATE ON actresses
            BEGIN
                INSERT INTO sync_changelog (entity_type, entity_id, action, changed_at)
                VALUES ('actress', NEW.id, 'upsert', CAST(strftime('%s','now') AS REAL));
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS trg_sync_actresses_del AFTER DELETE ON actresses
            BEGIN
                INSERT INTO sync_changelog (entity_type, entity_id, action, changed_at)
                VALUES ('actress', OLD.id, 'delete', CAST(strftime('%s','now') AS REAL));
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS trg_sync_aliases_ins AFTER INSERT ON actress_aliases
            BEGIN
                INSERT INTO sync_changelog (entity_type, entity_id, action, changed_at)
                VALUES ('actress', NEW.actress_id, 'upsert', CAST(strftime('%s','now') AS REAL));
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS trg_sync_aliases_upd AFTER UPDATE ON actress_aliases
            BEGIN
                INSERT INTO sync_changelog (entity_type, entity_id, action, changed_at)
                VALUES ('actress', NEW.actress_id, 'upsert', CAST(strftime('%s','now') AS REAL));
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS trg_sync_aliases_del AFTER DELETE ON actress_aliases
            BEGIN
                INSERT INTO sync_changelog (entity_type, entity_id, action, changed_at)
                VALUES ('actress', OLD.actress_id, 'upsert', CAST(strftime('%s','now') AS REAL));
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS trg_sync_sources_ins AFTER INSERT ON sources
            BEGIN
                INSERT INTO sync_changelog (entity_type, entity_id, action, changed_at)
                VALUES ('source', NEW.id, 'upsert', CAST(strftime('%s','now') AS REAL));
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS trg_sync_sources_upd AFTER UPDATE ON sources
            BEGIN
                INSERT INTO sync_changelog (entity_type, entity_id, action, changed_at)
                VALUES ('source', NEW.id, 'upsert', CAST(strftime('%s','now') AS REAL));
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS trg_sync_sources_del AFTER DELETE ON sources
            BEGIN
                INSERT INTO sync_changelog (entity_type, entity_id, action, changed_at)
                VALUES ('source', OLD.id, 'delete', CAST(strftime('%s','now') AS REAL));
            END
            """,
        ],
    ),
    (
        9,
        "0.29.0 Full visual face ensemble embeddings (W600K/AdaFace), FIQA occlusion, age-free role filter, and tracklets",
        [
            "ALTER TABLE face_observations ADD COLUMN emb_w600k BLOB",
            "ALTER TABLE face_observations ADD COLUMN emb_adaface BLOB",
            "ALTER TABLE face_observations ADD COLUMN fiqa_quality REAL",
            "ALTER TABLE face_observations ADD COLUMN occlusion_score REAL",
            "ALTER TABLE face_observations ADD COLUMN female_prob REAL",
            "ALTER TABLE face_observations ADD COLUMN detector_kind TEXT",
            "ALTER TABLE face_observations ADD COLUMN tracklet_id TEXT",
            "ALTER TABLE actresses ADD COLUMN ref_emb_w600k BLOB",
            "ALTER TABLE actresses ADD COLUMN ref_emb_adaface BLOB",
            "ALTER TABLE actresses ADD COLUMN female_prob REAL",
        ],
    ),
    (
        10,
        "1.0.2 Asset-pruning indexes and actress rename changelog propagation to videos",
        [
            "CREATE INDEX IF NOT EXISTS idx_videos_thumbnail_rel ON videos(thumbnail_rel)",
            "CREATE INDEX IF NOT EXISTS idx_videos_still_path ON videos(still_path)",
            "CREATE INDEX IF NOT EXISTS idx_thumb_cand_asset_rel ON thumbnail_candidates(asset_rel)",
            "CREATE INDEX IF NOT EXISTS idx_face_obs_crop_asset_rel ON face_observations(crop_asset_rel)",
            "CREATE INDEX IF NOT EXISTS idx_actresses_cover_asset_rel ON actresses(cover_asset_rel)",
            "CREATE INDEX IF NOT EXISTS idx_actresses_ref_asset_rel ON actresses(reference_asset_rel)",
            "DROP TRIGGER IF EXISTS trg_sync_actresses_upd",
            """
            CREATE TRIGGER trg_sync_actresses_upd AFTER UPDATE ON actresses
            BEGIN
                INSERT INTO sync_changelog (entity_type, entity_id, action, changed_at)
                VALUES ('actress', NEW.id, 'upsert', CAST(strftime('%s','now') AS REAL));
                INSERT INTO sync_changelog (entity_type, entity_id, action, changed_at)
                SELECT 'video', id, 'upsert', CAST(strftime('%s','now') AS REAL)
                FROM videos
                WHERE primary_actress_id = NEW.id AND OLD.name IS NOT NEW.name;
            END
            """,
        ],
    ),
    (
        11,
        "1.0.4 Multi-video actress_exclusions PK and secondary indexes for face scan/grouping scale",
        [
            """
            CREATE TABLE IF NOT EXISTS actress_exclusions_v11 (
                actress_a INTEGER NOT NULL REFERENCES actresses(id) ON DELETE CASCADE,
                actress_b INTEGER NOT NULL REFERENCES actresses(id) ON DELETE CASCADE,
                reason TEXT NOT NULL,
                video_id INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                PRIMARY KEY(actress_a, actress_b, reason, video_id)
            )
            """,
            """
            INSERT OR IGNORE INTO actress_exclusions_v11 (actress_a, actress_b, reason, video_id, created_at)
            SELECT actress_a, actress_b, reason, COALESCE(video_id, 0), created_at
            FROM actress_exclusions
            """,
            "DROP TABLE actress_exclusions",
            "ALTER TABLE actress_exclusions_v11 RENAME TO actress_exclusions",
            "DROP INDEX IF EXISTS idx_face_obs_video",
            "CREATE INDEX IF NOT EXISTS idx_appearances_actress ON video_actress_appearances(actress_id)",
            "CREATE INDEX IF NOT EXISTS idx_exclusions_b ON actress_exclusions(actress_b)",
            "CREATE INDEX IF NOT EXISTS idx_exclusions_reason_video ON actress_exclusions(reason, video_id)",
        ],
    ),
    (
        12,
        "1.0.7 Persistent per-video playback position for PC and iOS resume",
        [
            "ALTER TABLE videos ADD COLUMN playback_position_sec REAL NOT NULL DEFAULT 0",
            "ALTER TABLE videos ADD COLUMN playback_updated_at REAL",
        ],
    ),
    (
        13,
        "Borderline merge review queue and pinned multi-pose actress anchors",
        [
            """
            CREATE TABLE IF NOT EXISTS borderline_suggestions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                actress_a INTEGER NOT NULL,
                actress_b INTEGER NOT NULL,
                score REAL NOT NULL,
                reason TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                crop_a TEXT,
                crop_b TEXT,
                created_at REAL NOT NULL,
                resolved_at REAL,
                UNIQUE(actress_a, actress_b)
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_borderline_status ON borderline_suggestions(status, score DESC)",
            """
            CREATE TABLE IF NOT EXISTS actress_anchor_faces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                actress_id INTEGER NOT NULL REFERENCES actresses(id) ON DELETE CASCADE,
                observation_id INTEGER REFERENCES face_observations(id) ON DELETE CASCADE,
                crop_asset_rel TEXT,
                pose_hint TEXT,
                created_at REAL NOT NULL,
                UNIQUE(actress_id, observation_id)
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_anchor_faces_actress ON actress_anchor_faces(actress_id)",
        ],
    ),
    (
        14,
        "Merge provenance for Auto Grouping diagnostics",
        [
            """
            CREATE TABLE IF NOT EXISTS grouping_merge_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                winner_id INTEGER NOT NULL,
                absorbed_id INTEGER NOT NULL,
                rule TEXT NOT NULL,
                score REAL NOT NULL DEFAULT 0,
                max_sim REAL NOT NULL DEFAULT 0,
                anchor_sim REAL NOT NULL DEFAULT 0,
                consensus_sim REAL NOT NULL DEFAULT 0,
                details_json TEXT,
                created_at REAL NOT NULL
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_merge_events_winner ON grouping_merge_events(winner_id, created_at DESC)",
            "CREATE INDEX IF NOT EXISTS idx_merge_events_absorbed ON grouping_merge_events(absorbed_id)",
        ],
    ),
    (
        15,
        "Grouping calibration labels for in-app threshold tuning",
        [
            """
            CREATE TABLE IF NOT EXISTS grouping_calibration_labels (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_a INTEGER NOT NULL,
                video_b INTEGER NOT NULL,
                actress_a INTEGER,
                actress_b INTEGER,
                label TEXT NOT NULL,
                score REAL,
                crop_a TEXT,
                crop_b TEXT,
                created_at REAL NOT NULL,
                UNIQUE(video_a, video_b)
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_calibration_label ON grouping_calibration_labels(label, created_at DESC)",
        ],
    ),
    (
        16,
        "Appearance cues, prototypes, adapter, and Face Scan queue",
        [
            "ALTER TABLE face_observations ADD COLUMN appearance_blob BLOB",
            """
            CREATE TABLE IF NOT EXISTS actress_prototypes (
                actress_id INTEGER NOT NULL,
                proto_index INTEGER NOT NULL,
                embedding BLOB NOT NULL,
                crop_asset_rel TEXT,
                created_at REAL NOT NULL,
                PRIMARY KEY (actress_id, proto_index)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS grouping_adapter (
                id INTEGER PRIMARY KEY,
                version INTEGER NOT NULL,
                active INTEGER NOT NULL DEFAULT 0,
                weights BLOB,
                status_json TEXT,
                updated_at REAL NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS face_scan_queue (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scope TEXT NOT NULL,
                source_id INTEGER,
                priority INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_face_scan_queue_status ON face_scan_queue(status, priority DESC, id)",
            """
            CREATE TABLE IF NOT EXISTS face_scan_queue_state (
                id INTEGER PRIMARY KEY,
                paused INTEGER NOT NULL DEFAULT 0
            )
            """,
            "INSERT OR IGNORE INTO face_scan_queue_state (id, paused) VALUES (1, 0)",
        ],
    ),
    (
        17,
        "Per-dimension grouping adapter weights",
        [
            "ALTER TABLE grouping_adapter ADD COLUMN dim INTEGER NOT NULL DEFAULT 0",
        ],
    ),
    (
        18,
        "Close-match review history, undo snapshots, and Different-pair evidence",
        [
            "ALTER TABLE borderline_suggestions ADD COLUMN decision_score REAL",
            "ALTER TABLE borderline_suggestions ADD COLUMN decision_evidence REAL",
            """
            CREATE TABLE IF NOT EXISTS grouping_review_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL,
                suggestion_id INTEGER,
                actress_a INTEGER,
                actress_b INTEGER,
                video_ids_json TEXT,
                observation_ids_json TEXT,
                snapshot_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                reversed_at REAL
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_review_history_created ON grouping_review_history(created_at DESC, id DESC)",
        ],
    ),
]


def search_text(value: str | None) -> str | None:
    """Normalize queries and stored text equally, including non-ASCII case and combining marks."""
    if value is None:
        return None
    return unicodedata.normalize("NFC", value.casefold())


def _connect_sqlite(db_path: Path, *, encrypted: bool, db_key_hex: Optional[str]) -> Any:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if encrypted:
        if sqlcipher is None:
            raise RuntimeError("SQLCipher driver (sqlcipher3) is not available")
        if not db_key_hex or len(db_key_hex) != 64:
            raise PermissionError("Valid 256-bit SQLCipher key required for Super User database")
        conn = sqlcipher.connect(str(db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlcipher.Row
        # Raw 256-bit key derived via Argon2id + HKDF
        conn.execute(f"PRAGMA key = \"x'{db_key_hex}'\"")
        conn.execute("PRAGMA cipher_compatibility = 4")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 15000")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA temp_store = MEMORY")
        conn.execute("PRAGMA cache_size = -32768")
        # Force header/page verification immediately
        conn.execute("SELECT count(*) FROM sqlite_master").fetchone()
    else:
        conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 15000")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA temp_store = MEMORY")
        conn.execute("PRAGMA cache_size = -32768")
        conn.execute("PRAGMA mmap_size = 134217728")
    conn.create_function("fk_search_text", 1, search_text, deterministic=True)
    return conn


def run_migrations(conn: Any) -> int:
    """Apply pending schema migrations inside atomic transactions."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            description TEXT NOT NULL,
            applied_at REAL NOT NULL
        )
        """
    )
    conn.commit()
    rows = conn.execute("SELECT version FROM schema_migrations").fetchall()
    applied = {int(r["version"]) for r in rows}

    for version, desc, statements in MIGRATIONS:
        if version in applied:
            continue
        conn.execute("BEGIN IMMEDIATE")
        try:
            for sql in statements:
                try:
                    conn.execute(sql)
                except Exception as exc:
                    if "duplicate column name" not in str(exc).lower():
                        raise
            conn.execute(
                "INSERT INTO schema_migrations (version, description, applied_at) VALUES (?, ?, ?)",
                (version, desc, time.time()),
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
    final_row = conn.execute("SELECT MAX(version) AS v FROM schema_migrations").fetchone()
    return int(final_row["v"] or 0)


class ProfileDatabase:
    """Profile-scoped database wrapper providing short transactional contexts."""

    def __init__(self, profile: str, db_path: Path, *, encrypted: bool, db_key_hex: Optional[str] = None):
        self.profile = profile
        self.db_path = db_path
        self.encrypted = encrypted
        self._db_key_hex = db_key_hex
        self._lock = threading.RLock()
        self._reader_lock = threading.Lock()
        self._reader_close_cv = threading.Condition(self._reader_lock)
        self._reader_pool: list[Any] = []
        self._reader_pool_max = 8
        self._active_readers = 0
        self._closed = False
        self._conn = _connect_sqlite(db_path, encrypted=encrypted, db_key_hex=db_key_hex)
        self.schema_version = run_migrations(self._conn)
        try:
            self._conn.execute("INSERT OR IGNORE INTO face_scan_queue_state (id, paused) VALUES (1, 0)")
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_videos_continue_watching ON videos(playback_updated_at DESC, id DESC) "
                "WHERE probe_status = 'ok' AND is_missing = 0 AND playback_position_sec >= 5"
            )
            self._conn.commit()
        except Exception:
            pass
        self._ensure_sync_epoch()
        self.reconcile_interrupted_jobs()
        self.compact_sync_changelog()

    def _ensure_sync_epoch(self) -> None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM sync_meta WHERE key = 'sync_epoch'").fetchone()
            if row is None or not str(row["value"]).strip():
                epoch_val = uuid.uuid4().hex
                self._conn.execute(
                    "INSERT OR REPLACE INTO sync_meta (key, value) VALUES ('sync_epoch', ?)",
                    (epoch_val,),
                )
                self._conn.commit()
                self._sync_epoch = epoch_val
            else:
                self._sync_epoch = str(row["value"])

    def get_sync_cursor(self, conn: Any = None) -> tuple[str, int]:
        """Return (sync_epoch, latest_rev) in O(1) via right-edge B-tree lookup."""
        if conn is not None:
            row = conn.execute("SELECT COALESCE(MAX(rev), 0) AS r FROM sync_changelog").fetchone()
            return self._sync_epoch, int(row["r"] or 0)
        with self._lock:
            row = self._conn.execute("SELECT COALESCE(MAX(rev), 0) AS r FROM sync_changelog").fetchone()
            latest_rev = int(row["r"] or 0)
            return self._sync_epoch, latest_rev

    def reconcile_interrupted_jobs(self) -> int:
        """Mark any stale running/queued job_history rows from a previous process run as interrupted."""
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE job_history
                SET status = 'failed',
                    stage = 'Interrupted (app closed or restarted)',
                    error = COALESCE(NULLIF(error, ''), 'Task was interrupted when vHotpot exited or restarted.'),
                    finished_at = COALESCE(finished_at, ?)
                WHERE status IN ('running', 'queued')
                """,
                (now,),
            )
            self._conn.commit()
            return int(cur.rowcount or 0)

    def compact_sync_changelog(self, conn: Any = None, max_rows: int = 50000) -> int:
        """Delete superseded changelog entries while retaining the latest row per (entity_type, entity_id)."""
        with self._lock:
            c = conn if conn is not None else self._conn
            total = int(c.execute("SELECT COUNT(*) FROM sync_changelog").fetchone()[0])
            if total <= max_rows:
                return 0
            cur = c.execute(
                """
                DELETE FROM sync_changelog
                WHERE rev NOT IN (
                    SELECT MAX(rev) FROM sync_changelog GROUP BY entity_type, entity_id
                )
                """
            )
            if conn is None:
                c.commit()
            return int(cur.rowcount or 0)

    @contextlib.contextmanager
    def read(self) -> Iterator[Any]:
        """Bounded concurrent read-only WAL connection pool (never blocks writer `tx()` or leaks per-thread handles)."""
        rconn = None
        with self._reader_lock:
            if self._closed:
                raise RuntimeError(f"Database for profile '{self.profile}' is closed")
            if self._reader_pool:
                rconn = self._reader_pool.pop()
            self._active_readers += 1

        if rconn is None:
            try:
                rconn = _connect_sqlite(self.db_path, encrypted=self.encrypted, db_key_hex=self._db_key_hex)
                rconn.execute("PRAGMA query_only = ON")
            except BaseException:
                with self._reader_lock:
                    self._active_readers -= 1
                    self._reader_close_cv.notify_all()
                raise

        should_close = False
        try:
            yield rconn
        finally:
            with self._reader_lock:
                self._active_readers -= 1
                if not self._closed and len(self._reader_pool) < self._reader_pool_max:
                    self._reader_pool.append(rconn)
                else:
                    should_close = True
                self._reader_close_cv.notify_all()
            if should_close:
                try:
                    rconn.close()
                except Exception:
                    pass

    @contextlib.contextmanager
    def tx(self) -> Iterator[Any]:
        """Short atomic transaction for writes."""
        with self._lock:
            if self._closed:
                raise RuntimeError(f"Database for profile '{self.profile}' is closed")
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    def close(self) -> None:
        with self._reader_lock:
            self._closed = True
            deadline = time.monotonic() + 2.5
            while self._active_readers > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._reader_close_cv.wait(timeout=remaining)
            readers = list(self._reader_pool)
            self._reader_pool.clear()
        for rconn in readers:
            try:
                rconn.close()
            except Exception:
                pass
        with self._lock:
            self._closed = True
            try:
                self._conn.close()
            except Exception:
                pass


class DatabaseManager:
    """Manages completely isolated databases for Default and Super User profiles."""

    def __init__(self, config_store: ConfigStore):
        self.config_store = config_store
        self._lock = threading.RLock()
        self._dbs: dict[str, ProfileDatabase] = {}

    def db_path(self, profile: str) -> Path:
        return self.config_store.profile_dir(profile) / "catalogue.db"

    def get(self, profile: str, *, superuser_keys: Optional[ProfileKeys] = None) -> ProfileDatabase:
        if profile not in ("default", "superuser"):
            raise ValueError(f"Invalid profile: {profile}")
        with self._lock:
            # ALWAYS verify Super User keys BEFORE returning a cached handle!
            if profile == "superuser" and superuser_keys is None:
                raise PermissionError("Super User profile is locked")
            existing = self._dbs.get(profile)
            if existing is not None:
                return existing
            if profile == "superuser":
                assert superuser_keys is not None
                db = ProfileDatabase(
                    profile="superuser",
                    db_path=self.db_path("superuser"),
                    encrypted=True,
                    db_key_hex=superuser_keys.db_key_hex,
                )
            else:
                db = ProfileDatabase(
                    profile="default",
                    db_path=self.db_path("default"),
                    encrypted=False,
                )
            self._dbs[profile] = db
            return db

    def close_profile(self, profile: str) -> None:
        with self._lock:
            db = self._dbs.pop(profile, None)
            if db is not None:
                db.close()

    def close_all(self) -> None:
        with self._lock:
            for db in self._dbs.values():
                db.close()
            self._dbs.clear()

    # ---- Legacy single-library upgrade detection & explicit migration ----

    def detect_legacy_library(self) -> Optional[dict[str, Any]]:
        """Detect an older pre-profile single-library SQLite DB at data_dir root."""
        candidates = [
            self.config_store.data_dir / "catalogue.db",
            self.config_store.data_dir / "framekeep.db",
            self.config_store.data_dir / "vhotpot.db",
            self.config_store.data_dir / "library.db",
        ]
        for legacy_path in candidates:
            if not legacy_path.is_file():
                continue
            # Ensure we haven't already migrated it
            marker = self.config_store.data_dir / ".legacy_migrated.json"
            if marker.exists():
                continue
            video_count = 0
            actress_count = 0
            try:
                c = sqlite3.connect(str(legacy_path))
                tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "videos" in tables:
                    video_count = int(c.execute("SELECT COUNT(*) FROM videos").fetchone()[0])
                if "actresses" in tables:
                    actress_count = int(c.execute("SELECT COUNT(*) FROM actresses").fetchone()[0])
                c.close()
            except Exception:
                continue
            return {
                "detected": True,
                "legacy_path": str(legacy_path.resolve()),
                "video_count": video_count,
                "actress_count": actress_count,
                "message": (
                    "An older single-library vHotpot database was found. "
                    "Choose whether to move its contents into Default or Super User before migrating."
                ),
            }
        return None

    def migrate_legacy_library(
        self,
        *,
        destination_profile: str,
        superuser_keys: Optional[ProfileKeys] = None,
    ) -> dict[str, Any]:
        """Explicitly migrate a legacy single-library database into the chosen profile."""
        if destination_profile not in ("default", "superuser"):
            raise ValueError("destination_profile must be 'default' or 'superuser'")
        info = self.detect_legacy_library()
        if not info:
            return {"migrated": False, "reason": "No legacy library detected"}

        legacy_path = Path(info["legacy_path"])
        dest_db = self.get(destination_profile, superuser_keys=superuser_keys)
        preview_key = superuser_keys.preview_key if (destination_profile == "superuser" and superuser_keys) else None

        src = sqlite3.connect(str(legacy_path))
        src.row_factory = sqlite3.Row
        migrated_counts = {"sources": 0, "videos": 0, "actresses": 0, "tags": 0, "collections": 0}
        try:
            tables = {r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            with dest_db.tx() as dst:
                source_id_map: dict[int, int] = {}
                if "sources" in tables:
                    for row in src.execute("SELECT * FROM sources").fetchall():
                        d = dict(row)
                        cur = dst.execute(
                            """
                            INSERT OR IGNORE INTO sources (path, name, status, last_error, last_scan_at, created_at)
                            VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (
                                d["path"],
                                d.get("name") or Path(d["path"]).name,
                                d.get("status") or "online",
                                d.get("last_error"),
                                d.get("last_scan_at"),
                                d.get("created_at") or time.time(),
                            ),
                        )
                        existing = dst.execute("SELECT id FROM sources WHERE path = ?", (d["path"],)).fetchone()
                        source_id_map[int(d["id"])] = int(existing["id"])
                        if cur.rowcount:
                            migrated_counts["sources"] += 1

                actress_id_map: dict[int, int] = {}
                if "actresses" in tables:
                    for row in src.execute("SELECT * FROM actresses").fetchall():
                        d = dict(row)
                        now = time.time()
                        cur = dst.execute(
                            """
                            INSERT INTO actresses (name, is_named, is_favorite, cover_locked, notes, created_at, updated_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                d.get("name"),
                                int(bool(d.get("name"))),
                                int(d.get("is_favorite", 0)),
                                int(d.get("cover_locked", 0)),
                                d.get("notes"),
                                d.get("created_at") or now,
                                d.get("updated_at") or now,
                            ),
                        )
                        actress_id_map[int(d["id"])] = int(cur.lastrowid)
                        migrated_counts["actresses"] += 1

                video_id_map: dict[int, int] = {}
                if "videos" in tables:
                    for row in src.execute("SELECT * FROM videos").fetchall():
                        d = dict(row)
                        sid = source_id_map.get(int(d.get("source_id", 0)))
                        if sid is None:
                            parent_dir = str(Path(d["path"]).parent)
                            dst.execute(
                                "INSERT OR IGNORE INTO sources (path, name, status, created_at) VALUES (?, ?, 'online', ?)",
                                (parent_dir, Path(parent_dir).name or parent_dir, time.time()),
                            )
                            sid = int(dst.execute("SELECT id FROM sources WHERE path = ?", (parent_dir,)).fetchone()["id"])
                        aid = actress_id_map.get(int(d["primary_actress_id"])) if d.get("primary_actress_id") else None
                        now = time.time()
                        # Encrypt legacy thumbnail into destination profile cache if present
                        thumb_rel = None
                        legacy_thumb = d.get("thumbnail_path") or d.get("thumbnail_rel")
                        if legacy_thumb and Path(legacy_thumb).is_file():
                            raw = Path(legacy_thumb).read_bytes()
                            out_path = self.config_store.profile_media_dir(destination_profile, "thumbnails") / Path(legacy_thumb).name
                            written = write_profile_asset(
                                out_path, raw, profile=destination_profile, preview_key=preview_key, aad_label=f"legacy:{out_path.name}"
                            )
                            thumb_rel = written.relative_to(self.config_store.profile_dir(destination_profile)).as_posix()

                        cur = dst.execute(
                            """
                            INSERT OR IGNORE INTO videos (
                                source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash,
                                probe_status, duration, width, height, fps, bitrate, video_codec, audio_codec,
                                watched, rating, primary_actress_id, primary_actress_locked,
                                thumbnail_rel, thumbnail_locked, still_path, sheet_path, added_at, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                sid,
                                d["path"],
                                d.get("filename") or Path(d["path"]).name,
                                d.get("title") or Path(d["path"]).stem,
                                d.get("ext") or Path(d["path"]).suffix.lstrip(".").lower(),
                                int(d.get("size_bytes", 0)),
                                int(d.get("mtime_ns", 0)),
                                d.get("quick_hash", ""),
                                d.get("probe_status", "ok"),
                                d.get("duration"),
                                d.get("width"),
                                d.get("height"),
                                d.get("fps"),
                                d.get("bitrate"),
                                d.get("video_codec"),
                                d.get("audio_codec"),
                                int(d.get("watched", 0)),
                                d.get("rating"),
                                aid,
                                int(d.get("primary_actress_locked", 0)),
                                thumb_rel,
                                int(d.get("thumbnail_locked", 0)),
                                d.get("still_path"),
                                d.get("sheet_path"),
                                d.get("added_at") or now,
                                d.get("updated_at") or now,
                            ),
                        )
                        existing_v = dst.execute("SELECT id FROM videos WHERE path = ?", (d["path"],)).fetchone()
                        video_id_map[int(d["id"])] = int(existing_v["id"])
                        if cur.rowcount:
                            migrated_counts["videos"] += 1

                if "video_tags" in tables:
                    for row in src.execute("SELECT * FROM video_tags").fetchall():
                        d = dict(row)
                        vid = video_id_map.get(int(d.get("video_id", 0)))
                        if vid:
                            now = time.time()
                            cur = dst.execute(
                                """
                                INSERT OR IGNORE INTO video_tags (video_id, tag, source, status, confidence, created_at, updated_at)
                                VALUES (?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    vid,
                                    d["tag"],
                                    d.get("source", "manual"),
                                    d.get("status", "applied"),
                                    float(d.get("confidence", 1.0)),
                                    d.get("created_at") or now,
                                    d.get("updated_at") or now,
                                ),
                            )
                            if cur.rowcount:
                                migrated_counts["tags"] += 1

                if "saved_collections" in tables:
                    for row in src.execute("SELECT * FROM saved_collections").fetchall():
                        d = dict(row)
                        now = time.time()
                        cur = dst.execute(
                            """
                            INSERT OR IGNORE INTO saved_collections (name, filters_json, created_at, updated_at)
                            VALUES (?, ?, ?, ?)
                            """,
                            (d["name"], d.get("filters_json", "{}"), d.get("created_at") or now, d.get("updated_at") or now),
                        )
                        if cur.rowcount:
                            migrated_counts["collections"] += 1
        finally:
            src.close()

        # Archive legacy database safely rather than deleting it outright
        archive_dir = self.config_store.data_dir / "legacy_archive"
        archive_dir.mkdir(parents=True, exist_ok=True)
        archived_to = archive_dir / f"{legacy_path.stem}.{int(time.time())}{legacy_path.suffix}"
        shutil.move(str(legacy_path), str(archived_to))
        marker = self.config_store.data_dir / ".legacy_migrated.json"
        marker.write_text(
            json.dumps(
                {
                    "destination_profile": destination_profile,
                    "archived_path": str(archived_to),
                    "migrated_at": time.time(),
                    "counts": migrated_counts,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return {
            "migrated": True,
            "destination_profile": destination_profile,
            "archived_path": str(archived_to),
            "counts": migrated_counts,
        }
