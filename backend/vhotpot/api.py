"""Complete Framekeep FastAPI command contract shared across Windows Tauri shell and iOS/iPadOS Companion."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import io
import ipaddress
import json
import mimetypes
import os
import queue
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import qrcode
from fastapi import FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from starlette.middleware.gzip import DEFAULT_EXCLUDED_CONTENT_TYPES
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from . import APP_NAME, APP_VERSION, VALID_PAGE_SIZES, VALID_RATINGS
from .config import ConfigStore
from .crypto import (
    ProfileSecretStore,
    derive_superuser_keys,
    generate_salt,
    hash_login_password,
    is_encrypted_asset_name,
    read_profile_asset,
    resolve_encrypted_asset_path,
    strip_encrypted_suffix,
    verify_login_password,
    verify_superuser_verifier,
    write_profile_asset,
)
from .db import DatabaseManager, ProfileDatabase, search_text
from .downloads import ModelDownloadManager
from .face_scan_queue import (
    claim_next,
    enqueue_scan,
    finish_item,
    is_cancelled_item,
    is_paused,
    queue_status,
    restore_interrupted,
    set_queue_control,
)
from .grouping_adapter import load_adapter, reset_adapter, retrain_adapter
from .incremental_grouping import incremental_group_saved_faces, sync_index_after_identity_change
from .prototypes import load_actress_prototypes
from .grouping_calibration import (
    active_thresholds,
    apply_recommended_thresholds,
    revert_thresholds,
    run_threshold_sweep,
    sample_calibration_pairs,
    save_calibration_label,
)
from .actress_cleanup import (
    actress_centroid_and_video_scores,
    apply_actress_split,
    latest_merge_provenance,
    preview_actress_split,
    separate_video_from_actress,
    separate_videos_from_actress,
)
from .duplicates import find_duplicate_groups, index_duplicates
from .file_actions import delete_folder, delete_video, open_folder_in_windows_explorer, show_in_windows_explorer
from .grouping import (
    _canon_pair,
    _emb_to_bytes,
    _recompute_primary_actresses,
    _transfer_frame_exclusions,
    auto_group_saved_faces,
    library_pipeline_status,
    list_anchor_faces,
    REVIEW_PAGE_SIZE,
    count_borderline_suggestions,
    list_borderline_suggestions,
    list_portrait_candidates_for_actress,
    merge_actress_records,
    pin_anchor_face,
    resolve_borderline_suggestion,
    run_face_scan_job,
    unpin_anchor_face,
)
from .review_ops import (
    apply_split_with_history,
    bulk_resolve_reviews,
    flag_actress_videos,
    flag_face_observation,
    grouping_reason_for_video,
    list_review_history,
    rank_move_targets,
    resolve_review_with_history,
    review_learning_stats,
    undo_review_history,
    video_face_crops,
    record_review_history,
    record_separation_history,
    snapshot_identity_state,
    snapshot_video_moves,
)
from .jobs import JobManager
from .lan_server import CompanionLANServer, check_windows_firewall_rule, request_windows_firewall_allow
from .media import check_source_root_availability
from .models_registry import (
    ModelRegistry,
    compute_installed_models_bytes_cached,
    detect_hardware,
    invalidate_installed_models_bytes_cache,
)
from .online_lookup import (
    API_KEY_SECRET_NAME,
    get_lookup_status,
    prepare_lookup_confirmation,
    run_online_performer_lookup,
    set_online_lookup_enabled,
)
from .scanner import retry_unreadable_videos, scan_sources
from .sessions import RequestContext, SessionManager
from .sheets import generate_screenshot_sheet, load_sheet_bytes_safe, resolve_sheet_path
from .streaming import (
    HLSStreamCache,
    available_qualities_for_video,
    build_external_player_handoff,
    build_master_playlist,
    build_variant_playlist,
)
from .thumbnails import (
    FaceEngine,
    candidate_asset_hash,
    dedupe_thumbnail_candidates,
    discover_sidecars_for_video,
    generate_ai_cover_for_video,
    generate_still_from_frame,
    generate_thumbnails_for_video,
    refresh_thumbnails_batch,
    sync_video_sidecars,
)
from .vision_ai import LocalAIAnalyzer, MultiModelVisionReviewer
from .vocabulary import canonicalize_tag, serialize_vocabulary


# Both lists search the displayed name and aliases. INSTR keeps % and _ literal.
_ACTRESS_SEARCH_SQL = """
    (
        INSTR(fk_search_text(COALESCE(NULLIF(a.name, ''), 'Unidentified #' || a.id)), ?) > 0
        OR EXISTS (
            SELECT 1 FROM actress_aliases al
            WHERE al.actress_id = a.id AND INSTR(fk_search_text(al.alias), ?) > 0
        )
    )
"""


# ---- Pydantic Request Models ----

class SuperUserSetupReq(BaseModel):
    password: str
    confirm_password: str


class ProfileSwitchReq(BaseModel):
    profile: str
    password: Optional[str] = None


class LegacyMigrateReq(BaseModel):
    destination_profile: str
    password: Optional[str] = None


class SourceCreateReq(BaseModel):
    path: str
    name: Optional[str] = None


class SourceReconnectReq(BaseModel):
    new_path: Optional[str] = None


class ScanReq(BaseModel):
    source_id: Optional[int] = None
    blocking: bool = False


class RetryUnreadableReq(BaseModel):
    video_ids: Optional[list[int]] = None


class VideoPatchReq(BaseModel):
    watched: Optional[bool] = None
    rating: Optional[str] = "__UNCHANGED__"
    title: Optional[str] = None
    primary_actress_id: Optional[int] = -1  # -1 = unchanged, None = uncredit


class TagAddReq(BaseModel):
    tag: str


class BulkApplyTagsReq(BaseModel):
    video_ids: Optional[list[int]] = None
    min_confidence: float = 0.5


class ThumbSelectReq(BaseModel):
    candidate_id: Optional[int] = None
    unlock: bool = False


class PlaybackProgressReq(BaseModel):
    position_sec: float
    duration_sec: Optional[float] = None


class StillGenReq(BaseModel):
    timestamp_sec: Optional[float] = None


class BulkMediaReq(BaseModel):
    video_ids: Optional[list[int]] = None
    blocking: bool = False


class CollectionCreateReq(BaseModel):
    name: str
    filters: dict[str, Any] = Field(default_factory=dict)


class ActressPatchReq(BaseModel):
    name: Optional[str] = "__UNCHANGED__"
    is_favorite: Optional[bool] = None
    cover_asset_rel: Optional[str] = "__UNCHANGED__"
    cover_source: Optional[str] = None
    reset_cover: bool = False
    add_alias: Optional[str] = None
    remove_alias: Optional[str] = None
    notes: Optional[str] = None


class ActressMergeReq(BaseModel):
    winner_id: int
    absorbed_id: int


class MoveVideoActressReq(BaseModel):
    target_actress_id: Optional[int] = None
    separate_from_current: bool = True


class FaceScanReq(BaseModel):
    source_id: Optional[int] = None
    blocking: bool = False


class OnlineLookupSettingsReq(BaseModel):
    enabled: Optional[bool] = None
    api_key: Optional[str] = None
    clear_api_key: bool = False


class OnlineLookupConfirmReq(BaseModel):
    actress_ids: list[int]


class OnlineLookupRunReq(BaseModel):
    actress_id: int
    confirmed: bool = False
    auto_name_if_corroborated: bool = False


class ActressSplitApplyReq(BaseModel):
    clusters: list[dict[str, Any]] = []
    write_exclusions: bool = True


class CalibrationLabelReq(BaseModel):
    video_a: int
    video_b: int
    label: str
    actress_a: Optional[int] = None
    actress_b: Optional[int] = None
    score: Optional[float] = None
    crop_a: Optional[str] = None
    crop_b: Optional[str] = None


class CalibrationApplyReq(BaseModel):
    thresholds: dict[str, float] = {}


class AISettingsUpdateReq(BaseModel):
    model_folder: Optional[str] = None
    reset_model_folder: bool = False
    selected_tagger: Optional[str] = None
    combine_adult_with_clip: Optional[bool] = None
    review_mode: Optional[str] = None
    use_vision_for_faces: Optional[bool] = None
    prefer_gpu: Optional[bool] = None
    auto_check_model_updates: Optional[bool] = None
    model_update_check_interval_hours: Optional[int] = None
    face_ensemble_enabled: Optional[bool] = None
    filter_male_costars: Optional[bool] = None
    hide_male_costar_groups: Optional[bool] = None
    enable_exemplar_quality_gate: Optional[bool] = None
    enable_scene_aware_sampling: Optional[bool] = None
    enable_costar_dense_sampling: Optional[bool] = None
    prefer_512d_backbone: Optional[bool] = None
    clustering_mode: Optional[str] = None
    grouping_thresholds_json: Optional[str] = None
    enable_body_cues: Optional[bool] = None
    enable_grouping_adapter: Optional[bool] = None
    enable_multi_prototypes: Optional[bool] = None
    enable_incremental_grouping: Optional[bool] = None
    enable_face_scan_queue: Optional[bool] = None
    enable_hwaccel_frames: Optional[bool] = None
    enable_gpu_batching: Optional[bool] = None
    enable_rotated_face_detection: Optional[bool] = None
    enable_temporal_tracklets: Optional[bool] = None
    enable_asnorm_graph_clustering: Optional[bool] = None
    enable_folder_assisted_grouping: Optional[bool] = None


class ModelUpdateCheckReq(BaseModel):
    pack_ids: Optional[list[str]] = None
    scope: str = "all"  # all | included | downloadable | installed
    blocking: bool = False
    force: bool = False


class AnalysisPreviewReq(BaseModel):
    scope: str = "all"
    source_id: Optional[int] = None
    video_ids: Optional[list[int]] = None
    include_previously_analyzed: bool = False


class AnalysisRunReq(AnalysisPreviewReq):
    blocking: bool = False


class ExplorerRevealReq(BaseModel):
    path: str


class DeleteVideoReq(BaseModel):
    video_id: int
    delete_original_file: bool = False
    permanent: bool = False
    confirmed: bool = False


class DeleteFolderReq(BaseModel):
    source_id: Optional[int] = None
    folder_path: Optional[str] = None
    delete_original_files: bool = False
    permanent: bool = False
    confirmed: bool = False


class CompanionSettingsReq(BaseModel):
    enabled: Optional[bool] = None
    bind_host: Optional[str] = None
    adapter_name: Optional[str] = None
    port: Optional[int] = None
    allow_insecure_http_stream: Optional[bool] = None
    minimize_to_tray: Optional[bool] = None
    bonjour_name: Optional[str] = None


class CompanionCredsReq(BaseModel):
    username: str
    password: str


class CompanionPairCompleteReq(BaseModel):
    token: str
    device_name: str
    device_model: str = "iPhone"
    platform: str = "iOS"


class CompanionLoginReq(BaseModel):
    device_id: str
    device_secret: str
    username: str
    password: str


class StreamUrlReq(BaseModel):
    quality: str = "auto"  # auto | 720p | 1080p | native
    use_insecure_http: bool = False
    codec: str = "auto"  # auto | av1 | hevc | h264
    supported_codecs: Optional[list[str]] = None
    container: str = "auto"  # auto | fmp4 | ts
    for_share: bool = False
    force_hls: bool = False  # PC WebView2: H.264 HLS, no Direct Play


class ThumbnailRefreshReq(BaseModel):
    source_id: Optional[int] = None
    actress_id: Optional[int] = None
    video_ids: Optional[list[int]] = None
    blocking: bool = False


class SuggestedMergeResolveReq(BaseModel):
    action: str
    expected_pair: Optional[tuple[int, int]] = None
    expected_revision: Optional[str] = None
    winner_id: Optional[int] = None
    from_skipped: bool = False


class SuggestedMergeBulkReq(BaseModel):
    items: list[dict[str, Any]]
    confirm: bool = False


class ReviewUndoReq(BaseModel):
    history_id: Optional[int] = None


class ActressVideoFlagReq(BaseModel):
    video_ids: list[int]
    action: str
    target_actress_id: Optional[int] = None
    new_name: Optional[str] = None


class ActressFaceFlagReq(BaseModel):
    action: str
    target_actress_id: Optional[int] = None
    new_name: Optional[str] = None


class SeparateVideosBatchReq(BaseModel):
    video_ids: list[int]


class AnchorPinReq(BaseModel):
    observation_id: Optional[int] = None
    crop_asset_rel: Optional[str] = None


class BulkVideoActionReq(BaseModel):
    video_ids: list[int]
    action: str
    tags: Optional[list[str]] = None
    actress_id: Optional[int] = None
    rating: Optional[str] = None
    blocking: bool = False


# ---- Core Runtime Container ----

class VHotpotRuntime:
    """Holds all initialized Framekeep services for a single PC process."""

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        *,
        vision_backend: Optional[Any] = None,
        download_transport: Optional[Any] = None,
    ):
        self.config_store = ConfigStore(data_dir)
        self.db_manager = DatabaseManager(self.config_store)
        self.sessions = SessionManager(self.config_store)
        self.registry = ModelRegistry(self.config_store)
        self.downloads = ModelDownloadManager(
            self.config_store,
            self.registry,
            http_transport=download_transport,
        )
        self.face_engine = FaceEngine(self.registry)
        self.vision_reviewer = MultiModelVisionReviewer(self.registry, backend=vision_backend)
        self.analyzer = LocalAIAnalyzer(self.config_store, self.registry, vision_reviewer=self.vision_reviewer)
        self.jobs = JobManager()
        self.stream_cache = HLSStreamCache(self.config_store.data_dir / "hls_cache")
        self._facets_lock = threading.Lock()
        self._facets_cache: dict[str, tuple[str, int, dict[str, Any]]] = {}
        self._superuser_lifecycle_lock = threading.RLock()

        # Open passwordless Default DB immediately on launch (zero auto-scanning or downloads!)
        default_db = self.db_manager.get("default")
        try:
            with default_db.tx() as conn:
                restore_interrupted(conn)
        except Exception:
            pass
        self._queue_lock = threading.Lock()
        self._queue_job_id: Optional[str] = None
        self._queue_waiters: set[str] = set()
        self.app = create_fastapi_app(self)
        self.lan_server = CompanionLANServer(self.config_store, self.app)
        self._idle_stop = threading.Event()
        self._idle_thread = threading.Thread(target=self._idle_reaper_loop, name="fk-idle-reaper", daemon=True)
        self._idle_thread.start()

    def _idle_reaper_loop(self) -> None:
        while not self._idle_stop.wait(60.0):
            try:
                backend = getattr(self.vision_reviewer, "backend", None)
                if backend is not None and hasattr(backend, "unload_if_idle"):
                    backend.unload_if_idle(180.0)
            except Exception:
                pass

    def drain_face_scan_queue(self, profile: str, progress_cb: Any, cancel_check: Any) -> dict[str, Any]:
        db = self.db_for(profile)
        pkey = self.preview_key_for(profile)
        processed = 0
        last_summary: dict[str, Any] = {}
        while True:
            if cancel_check and cancel_check():
                break
            with db.read() as conn:
                paused = is_paused(conn)
            if paused:
                # Exit cleanly instead of busy-waiting while holding exclusive_group="face_scan".
                # POST /api/faces/scan-queue/resume starts a fresh drain job.
                break
            with db.tx() as conn:
                item = claim_next(conn)
            if item is None:
                break
            item_id = int(item["id"])

            def _cancel() -> bool:
                if cancel_check and cancel_check():
                    return True
                with db.read() as conn:
                    return is_cancelled_item(conn, item_id)

            def _pause() -> bool:
                with db.read() as conn:
                    return is_paused(conn)

            try:
                last_summary = run_face_scan_job(
                    db=db,
                    config_store=self.config_store,
                    face_engine=self.face_engine,
                    profile=profile,
                    preview_key=pkey,
                    scope=str(item.get("scope") or "new"),
                    source_id=item.get("source_id"),
                    vision_reviewer=self.vision_reviewer,
                    progress_cb=progress_cb,
                    cancel_check=_cancel,
                    pause_check=_pause,
                )
            except BaseException:
                # Super User may have been locked mid-scan; never mask the original error with closed-DB failure.
                try:
                    with db.tx() as conn:
                        finish_item(conn, item_id, "failed")
                except Exception:
                    pass
                raise
            status = "cancelled" if last_summary.get("cancelled") else "completed"
            try:
                with db.tx() as conn:
                    finish_item(conn, item_id, status)
            except Exception:
                pass
            processed += 1
            if status == "cancelled":
                break
        last_summary["queue_processed"] = processed
        if not last_summary.get("cancelled"):
            try:
                with db.read() as conn:
                    if is_paused(conn):
                        last_summary["paused"] = True
            except Exception:
                pass
        return last_summary

    def start_queue_drain(self, profile: str, job_type: str = "face_scan_new") -> Optional[dict[str, Any]]:
        """Start draining the scan queue, or arrange it for when the current scan job has ended.

        Call while holding ``_queue_lock``.
        """
        try:
            return self.jobs.submit(
                profile=profile, job_type=job_type, db=self.db_for(profile), blocking=False,
                exclusive_group="face_scan",
                fn=lambda cb, cancel: self.drain_face_scan_queue(profile, cb, cancel),
            )
        except RuntimeError:
            pass
        # The active job may be stopping, or already past its last queue check.
        if profile not in self._queue_waiters:
            self._queue_waiters.add(profile)
            threading.Thread(
                target=self._drain_after_current, args=(profile, job_type), name="fk-queue-wait", daemon=True,
            ).start()
        return None

    def _drain_after_current(self, profile: str, job_type: str) -> None:
        while self.jobs.has_exclusive_group_job(profile, "face_scan"):
            if self._idle_stop.wait(0.2):
                return
        with self._queue_lock:
            self._queue_waiters.discard(profile)
            if self._idle_stop.is_set():
                return
            try:
                with self.db_for(profile).read() as conn:
                    status = queue_status(conn)
                if not status["paused"] and status["queued_count"]:
                    self.start_queue_drain(profile, job_type)
            except Exception:
                pass  # Super User was locked meanwhile; its queue waits for Resume.

    def db_for(self, profile: str) -> ProfileDatabase:
        keys = self.sessions.get_superuser_keys() if profile == "superuser" else None
        return self.db_manager.get(profile, superuser_keys=keys)

    def preview_key_for(self, profile: str) -> Optional[bytes]:
        if profile == "superuser":
            keys = self.sessions.get_superuser_keys()
            if keys is None:
                raise PermissionError("Super User profile is locked")
            return keys.preview_key
        return None

    def secret_store_for(self, profile: str) -> ProfileSecretStore:
        vault_key = None
        if profile == "superuser":
            keys = self.sessions.get_superuser_keys()
            if keys is None:
                raise PermissionError("Super User profile is locked")
            vault_key = keys.vault_key
        return ProfileSecretStore(self.config_store.profile_dir(profile), profile, vault_key=vault_key)

    def shutdown(self) -> None:
        """Close SSE streams, unload VLMs fast, stop LAN listener, purge SU cache, and close DBs."""
        if hasattr(self, "_idle_stop"):
            self._idle_stop.set()
        try:
            self.jobs.close_subscribers(all_subscribers=True)
        except Exception:
            pass
        try:
            if hasattr(self.vision_reviewer.backend, "unload"):
                self.vision_reviewer.backend.unload()
        except Exception:
            pass
        try:
            self.jobs.shutdown_all(self.db_manager)
        except Exception:
            pass
        self.lan_server.stop(preserve_preference=True)
        try:
            self.stream_cache.cleanup_all()
        except Exception:
            pass
        self.db_manager.close_all()


def _is_loopback_request(request: Request) -> bool:
    # FastAPI TestClient uses host "testclient"; local Tauri shell uses 127.0.0.1 / ::1
    host = request.client.host if request.client else ""
    if request.headers.get("x-vhotpot-client") == "companion" or request.headers.get("x-framekeep-client") == "companion":
        return False
    if host not in ("127.0.0.1", "::1", "localhost", "testclient", ""):
        return False
    ipc_secret = (os.environ.get("VHOTPOT_IPC_SECRET") or os.environ.get("FRAMEKEEP_IPC_SECRET") or "").strip()
    if ipc_secret:
        provided = (
            request.headers.get("x-vhotpot-ipc-token")
            or request.headers.get("x-framekeep-ipc-token")
            or request.query_params.get("ipc_token")
            or ""
        ).strip()
        if not provided or not hmac.compare_digest(provided.encode("utf-8"), ipc_secret.encode("utf-8")):
            return False
    return True


def _stream_db_or_401(rt: VHotpotRuntime, profile: str) -> ProfileDatabase:
    try:
        return rt.db_for(profile)
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc))


def create_fastapi_app(rt: VHotpotRuntime) -> FastAPI:
    app = FastAPI(title=APP_NAME, version=APP_VERSION)
    app.state.runtime = rt

    # HLS playlists must stay uncompressed. Catalogue videos are >=120s, so every
    # variant .m3u8 is larger than minimum_size. URLSession on iOS auto-decompresses
    # gzip but can leave Content-Length at the compressed size; the pinned loopback
    # proxy then truncates the playlist and AVPlayer fails to open the stream.
    app.add_middleware(
        GZipMiddleware,
        minimum_size=1024,
        exclude_content_types=DEFAULT_EXCLUDED_CONTENT_TYPES
        + (
            "application/vnd.apple.mpegurl",
            "application/x-mpegurl",
            "audio/mpegurl",
            "audio/x-mpegurl",
        ),
    )
    @app.middleware("http")
    async def _legacy_header_aliases(request: Request, call_next):
        aliases = (
            (b"x-framekeep-profile", b"x-vhotpot-profile"),
            (b"x-framekeep-epoch", b"x-vhotpot-epoch"),
            (b"x-framekeep-client", b"x-vhotpot-client"),
            (b"x-framekeep-ipc-token", b"x-vhotpot-ipc-token"),
        )
        headers = list(request.scope.get("headers") or [])
        present = {key for key, _ in headers}
        extra = []
        for old, new in aliases:
            if new not in present:
                for key, value in headers:
                    if key == old:
                        extra.append((new, value))
                        break
        if extra:
            request.scope["headers"] = headers + extra
        return await call_next(request)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://tauri.localhost",
            "https://tauri.localhost",
            "tauri://localhost",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
        allow_headers=["*"],
        expose_headers=["ETag", "Content-Disposition"],
    )

    def _resolve_ctx(
        request: Request,
        authorization: Optional[str] = None,
        x_profile: Optional[str] = None,
        x_epoch: Optional[str] = None,
        require_pc: bool = False,
    ) -> RequestContext:
        epoch_int = int(x_epoch) if (x_epoch and x_epoch.isdigit()) else None

        if authorization and authorization.lower().startswith("bearer "):
            if require_pc:
                raise HTTPException(status_code=403, detail="This administrative action is only available on the PC.")
            token = authorization[7:].strip()
            try:
                _sess, ctx = rt.sessions.get_companion_session(
                    token, requested_profile=x_profile, requested_epoch=epoch_int
                )
                return ctx
            except PermissionError as exc:
                msg = str(exc)
                code = 409 if ("MISMATCH" in msg) else 401
                raise HTTPException(status_code=code, detail=msg)

        if not _is_loopback_request(request):
            raise HTTPException(status_code=401, detail="Companion authentication required.")

        try:
            return rt.sessions.validate_pc_request(x_profile, epoch_int)
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    def _norm_rel(path: Optional[str]) -> Optional[str]:
        if not path:
            return None
        return str(path).replace("\\", "/")

    def _etag_matches(request: Request, etag: str) -> bool:
        inm = request.headers.get("if-none-match")
        if not inm:
            return False
        candidates = [part.strip() for part in inm.split(",")]
        return etag in candidates or "*" in candidates

    def _stat_etag(profile: str, full_path: Path, salt: str = "") -> Optional[str]:
        try:
            st = full_path.stat()
            sig = hashlib.blake2b(
                f"{profile}:{st.st_size}:{st.st_mtime_ns}:{salt}".encode("utf-8"),
                digest_size=8,
            ).hexdigest()
            return f'"{sig}"'
        except OSError:
            return None

    def _get_cached_facets(conn: Any, profile: str, sync_epoch: str, latest_rev: int) -> dict[str, Any]:
        with rt._facets_lock:
            cached = rt._facets_cache.get(profile)
            if cached is not None and cached[0] == sync_epoch and cached[1] == latest_rev:
                return cached[2]

        formats = [
            r["ext"] for r in conn.execute(
                "SELECT DISTINCT ext FROM videos WHERE probe_status = 'ok' AND is_missing = 0 ORDER BY ext"
            ).fetchall()
        ]
        top_keywords = [
            {"tag": r["tag"], "count": int(r["cnt"])}
            for r in conn.execute(
                """
                SELECT vt.tag, COUNT(*) AS cnt
                FROM video_tags vt
                JOIN videos v ON v.id = vt.video_id
                WHERE vt.status = 'applied' AND v.probe_status = 'ok' AND v.is_missing = 0
                GROUP BY vt.tag
                ORDER BY cnt DESC, vt.tag COLLATE NOCASE ASC
                LIMIT 60
                """
            ).fetchall()
        ]
        pending_tag_count = int(
            conn.execute(
                "SELECT COUNT(*) FROM video_tags vt JOIN videos v ON v.id = vt.video_id WHERE vt.status = 'pending' AND v.probe_status = 'ok' AND v.is_missing = 0"
            ).fetchone()[0]
        )
        actress_facets = [
            {
                "id": int(ar["id"]),
                "display_name": ar["name"] or f"Unidentified #{ar['id']}",
                "video_count": int(ar["cnt"]),
            }
            for ar in conn.execute(
                """
                SELECT a.id, a.name, COUNT(v.id) AS cnt
                FROM actresses a
                JOIN videos v ON v.primary_actress_id = a.id
                WHERE v.probe_status = 'ok' AND v.is_missing = 0
                GROUP BY a.id
                ORDER BY a.is_favorite DESC, cnt DESC, COALESCE(a.name, '') COLLATE NOCASE ASC, a.id ASC
                LIMIT 200
                """
            ).fetchall()
        ]
        facets = {
            "formats": formats,
            "keywords": top_keywords,
            "actresses": actress_facets,
            "ratings": list(VALID_RATINGS),
            "pending_tag_count": pending_tag_count,
        }
        with rt._facets_lock:
            rt._facets_cache[profile] = (sync_epoch, latest_rev, facets)
        return facets

    def _serialize_video_rows_batch(conn: Any, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not rows:
            return []
        vids = [int(r["id"]) for r in rows]
        tags_by_vid: dict[int, list[dict[str, Any]]] = {vid: [] for vid in vids}
        for i in range(0, len(vids), 500):
            chunk = vids[i:i + 500]
            ph = ",".join("?" for _ in chunk)
            for t in conn.execute(
                f"""
                SELECT video_id, tag, source, status, confidence, model_used
                FROM video_tags
                WHERE video_id IN ({ph}) AND status != 'rejected'
                ORDER BY video_id ASC,
                         CASE source WHEN 'manual' THEN 0 WHEN 'metadata' THEN 1 ELSE 2 END,
                         confidence DESC
                """,
                chunk,
            ).fetchall():
                tags_by_vid[int(t["video_id"])].append({
                    "tag": t["tag"],
                    "source": t["source"],
                    "status": t["status"],
                    "confidence": t["confidence"],
                    "model_used": t["model_used"],
                })

        missing_actress_ids = list({
            int(r["primary_actress_id"])
            for r in rows
            if r.get("primary_actress_id") and "_actress_name_joined" not in r
        })
        actress_names_map: dict[int, str] = {}
        for i in range(0, len(missing_actress_ids), 500):
            chunk = missing_actress_ids[i:i + 500]
            ph = ",".join("?" for _ in chunk)
            for ar in conn.execute(f"SELECT id, name FROM actresses WHERE id IN ({ph})", chunk).fetchall():
                actress_names_map[int(ar["id"])] = ar["name"] or f"Unidentified #{ar['id']}"

        out: list[dict[str, Any]] = []
        for row in rows:
            vid = int(row["id"])
            aid = row.get("primary_actress_id")
            if aid:
                if "_actress_name_joined" in row:
                    jname = row.get("_actress_name_joined")
                    actress_name = jname or f"Unidentified #{int(aid)}"
                else:
                    actress_name = actress_names_map.get(int(aid)) or f"Unidentified #{int(aid)}"
            else:
                actress_name = None
            try:
                models_used = json.loads(row.get("analyzed_models_used_json") or "[]")
            except Exception:
                models_used = []
            try:
                sheet_meta = json.loads(row["sheet_meta_json"]) if row.get("sheet_meta_json") else None
            except Exception:
                sheet_meta = None

            out.append({
                "id": vid,
                "source_id": int(row["source_id"]),
                "path": row["path"],
                "filename": row["filename"],
                "title": row["title"],
                "ext": row["ext"],
                "size_bytes": int(row["size_bytes"]),
                "duration": row["duration"],
                "width": row["width"],
                "height": row["height"],
                "fps": row["fps"],
                "bitrate": row["bitrate"],
                "video_codec": row["video_codec"],
                "audio_codec": row["audio_codec"],
                "res_bucket": row["res_bucket"],
                "watched": bool(row["watched"]),
                "rating": row["rating"],
                "primary_actress_id": aid,
                "primary_actress_name": actress_name,
                "primary_actress_locked": bool(row["primary_actress_locked"]),
                "thumbnail_rel": _norm_rel(row["thumbnail_rel"]),
                "thumbnail_locked": bool(row["thumbnail_locked"]),
                "thumbnail_search_exhausted": bool(row["thumbnail_search_exhausted"]),
                "playback_position_sec": float(row.get("playback_position_sec") or 0),
                "playback_updated_at": row.get("playback_updated_at"),
                "has_still": bool(row.get("still_path")),
                "still_kind": row.get("still_kind"),
                "still_path": row.get("still_path"),
                "has_sheet": bool(row.get("sheet_path")),
                "sheet_path": row.get("sheet_path"),
                "sheet_preview_rel": _norm_rel(row.get("sheet_preview_rel")),
                "sheet_meta": sheet_meta,
                "analyzed_model_id": row.get("analyzed_model_id"),
                "analyzed_models_used": models_used,
                "tags": tags_by_vid.get(vid, []),
                "added_at": row["added_at"],
                "updated_at": row["updated_at"],
            })
        return out

    def _serialize_actress_rows_batch(conn: Any, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not rows:
            return []
        aids = [int(r["id"]) for r in rows]
        aliases_by_aid: dict[int, list[str]] = {aid: [] for aid in aids}
        for i in range(0, len(aids), 500):
            chunk = aids[i:i + 500]
            ph = ",".join("?" for _ in chunk)
            for al in conn.execute(
                f"SELECT actress_id, alias FROM actress_aliases WHERE actress_id IN ({ph}) ORDER BY actress_id ASC, alias COLLATE NOCASE",
                chunk,
            ).fetchall():
                aliases_by_aid[int(al["actress_id"])].append(al["alias"])
        out: list[dict[str, Any]] = []
        for d in rows:
            aid = int(d["id"])
            out.append({
                "id": aid,
                "name": d["name"],
                "display_name": d["name"] or f"Unidentified #{aid}",
                "is_named": bool(d["is_named"]),
                "is_favorite": bool(d["is_favorite"]),
                "cover_asset_rel": _norm_rel(d["cover_asset_rel"]),
                "cover_source": d["cover_source"],
                "cover_locked": bool(d["cover_locked"]),
                "video_count": int(d.get("video_count") or 0),
                "reference_asset_rel": _norm_rel(d.get("reference_asset_rel")),
                "aliases": aliases_by_aid.get(aid, []),
                "female_prob": (round(float(d["female_prob"]), 4) if d.get("female_prob") is not None else None),
                "updated_at": (float(d["updated_at"]) if d.get("updated_at") is not None else None),
            })
        return out

    def _serialize_video_row(conn: Any, row: dict[str, Any]) -> dict[str, Any]:
        return _serialize_video_rows_batch(conn, [row])[0]

    # ---- Health, Profiles, & Legacy Upgrade ----

    @app.get("/api/health")
    def health(request: Request) -> dict[str, Any]:
        is_local = _is_loopback_request(request)
        resp: dict[str, Any] = {
            "app": APP_NAME,
            "version": APP_VERSION,
            "status": "ok",
        }
        if is_local:
            resp["pc_session"] = rt.sessions.get_pc_state()
            resp["remote"] = rt.lan_server.status()
            resp["legacy"] = rt.db_manager.detect_legacy_library()
        return resp

    @app.post("/api/system/shutdown")
    def system_shutdown(request: Request) -> dict[str, Any]:
        """Gracefully stop LAN listener and flush databases when Tauri closes."""
        if not _is_loopback_request(request):
            raise HTTPException(status_code=403, detail="Loopback PC access required")

        def _deferred_exit() -> None:
            time.sleep(0.15)
            try:
                rt.shutdown()
            finally:
                os._exit(0)

        threading.Thread(target=_deferred_exit, name="fk-shutdown", daemon=True).start()
        return {"shutting_down": True}

    def _cleanup_locked_superuser() -> int:
        """Cancel active Super User jobs, clear HLS cache & facets, unload VLM, and close SQLCipher DB."""
        with rt._superuser_lifecycle_lock:
            if rt.sessions.get_superuser_keys() is not None:
                return 0
            rt.jobs.close_subscribers(profile="superuser")
            cancelled_jobs = rt.jobs.cancel_profile_jobs("superuser", wait_timeout=1.5)
            # Re-check in case another session unlocked Super User while waiting for jobs to unwind
            if rt.sessions.get_superuser_keys() is not None:
                return cancelled_jobs
            with rt._facets_lock:
                rt._facets_cache.pop("superuser", None)
            try:
                if hasattr(rt.vision_reviewer.backend, "unload"):
                    rt.vision_reviewer.backend.unload()
            except Exception:
                pass
            rt.stream_cache.clear_profile("superuser")
            rt.db_manager.close_profile("superuser")
            return cancelled_jobs

    @app.get("/api/profiles/status")
    def profiles_status(
        request: Request,
        authorization: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        if authorization and authorization.lower().startswith("bearer "):
            try:
                sess, _ = rt.sessions.get_companion_session(authorization[7:].strip())
            except PermissionError as exc:
                raise HTTPException(status_code=401, detail=str(exc))
            return {
                "source": "companion",
                "profile": sess.profile,
                "epoch": sess.epoch,
                "superuser_initialized": rt.config_store.config.superuser.initialized,
                "superuser_unlocked": sess.superuser_unlocked,
                "active_job_count": rt.jobs.active_job_count(sess.profile),
            }
        if not _is_loopback_request(request):
            raise HTTPException(status_code=401, detail="Authentication required")
        pc_state = rt.sessions.get_pc_state()
        return {
            "source": "pc",
            **pc_state,
            "active_job_count": rt.jobs.active_job_count(pc_state["profile"]),
        }

    @app.post("/api/profiles/superuser/setup")
    def setup_superuser(req: SuperUserSetupReq, request: Request) -> dict[str, Any]:
        if not _is_loopback_request(request):
            raise HTTPException(status_code=403, detail="Super User initial password setup must be completed on the PC.")
        su = rt.config_store.config.superuser
        if su.initialized:
            raise HTTPException(status_code=400, detail="Super User password is already configured.")
        if len(req.password) < 8:
            raise HTTPException(status_code=400, detail="Password must be at least 8 characters.")
        if req.password != req.confirm_password:
            raise HTTPException(status_code=400, detail="Passwords do not match.")

        salt = generate_salt(16)
        params = dict(su.kdf_params)
        keys = derive_superuser_keys(req.password, salt, **params)

        # Create & migrate the SQLCipher encrypted Super User database immediately
        su_db = rt.db_manager.get("superuser", superuser_keys=keys)
        try:
            with su_db.tx() as conn:
                restore_interrupted(conn)
        except Exception:
            pass

        su.initialized = True
        su.salt_b64 = base64.b64encode(salt).decode("ascii")
        su.verifier_b64 = keys.verifier_b64
        rt.config_store.save()
        return rt.sessions.switch_pc_profile("superuser", superuser_keys=keys)

    @app.post("/api/profiles/switch")
    def switch_profile(
        req: ProfileSwitchReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        if req.profile not in ("default", "superuser"):
            raise HTTPException(status_code=400, detail="Profile must be 'default' or 'superuser'")

        # Authenticate the caller BEFORE any Argon2id derivation, verifier check, or DB access!
        is_companion = bool(authorization and authorization.lower().startswith("bearer "))
        comp_tok: Optional[str] = None
        comp_sess = None
        if is_companion:
            comp_tok = authorization[7:].strip() if authorization else ""
            try:
                comp_sess, _ = rt.sessions.get_companion_session(comp_tok)
            except PermissionError as exc:
                raise HTTPException(status_code=401, detail=str(exc))
            rate_key = f"su_switch:companion:{comp_sess.device_id}"
        else:
            if not _is_loopback_request(request):
                raise HTTPException(status_code=401, detail="Authentication required")
            rate_key = "su_switch:pc"

        keys = None
        if req.profile == "superuser":
            su = rt.config_store.config.superuser
            if not su.initialized:
                raise HTTPException(status_code=400, detail="SUPERUSER_NOT_INITIALIZED")
            if not req.password:
                raise HTTPException(status_code=401, detail="Super User password is required.")
            retry_after = rt.sessions.check_auth_rate_limit(rate_key)
            if retry_after > 0:
                raise HTTPException(
                    status_code=429,
                    detail=f"Too many incorrect attempts. Try again in {retry_after} seconds.",
                    headers={"Retry-After": str(retry_after)},
                )
            salt = base64.b64decode(su.salt_b64)
            keys = derive_superuser_keys(req.password, salt, **su.kdf_params)
            if not verify_superuser_verifier(keys, su.verifier_b64):
                cooldown = rt.sessions.record_auth_failure(rate_key)
                if cooldown > 0:
                    raise HTTPException(
                        status_code=429,
                        detail=f"Incorrect Super User password. Too many attempts — try again in {cooldown} seconds.",
                        headers={"Retry-After": str(cooldown)},
                    )
                raise HTTPException(status_code=401, detail="Incorrect Super User password.")
            rt.sessions.reset_auth_failures(rate_key)
            # Verify SQLCipher database unlocks cleanly
            su_db = rt.db_manager.get("superuser", superuser_keys=keys)
            if not rt.jobs.has_exclusive_group_job("superuser", "face_scan"):
                try:
                    with su_db.tx() as conn:
                        restore_interrupted(conn)
                except Exception:
                    pass

        if is_companion and comp_tok is not None:
            try:
                with rt._superuser_lifecycle_lock:
                    sess = rt.sessions.switch_companion_profile(comp_tok, req.profile, superuser_keys=keys)
                    rt.jobs.close_subscribers(session_id=sess.session_id)
                cancelled_jobs = _cleanup_locked_superuser() if req.profile == "default" else 0
                return {
                    "source": "companion",
                    "profile": sess.profile,
                    "epoch": sess.epoch,
                    "superuser_initialized": rt.config_store.config.superuser.initialized,
                    "superuser_unlocked": sess.superuser_unlocked,
                    "cancelled_jobs": cancelled_jobs,
                }
            except PermissionError as exc:
                raise HTTPException(status_code=401, detail=str(exc))

        with rt._superuser_lifecycle_lock:
            state = rt.sessions.switch_pc_profile(req.profile, superuser_keys=keys)
            rt.jobs.close_subscribers(source="pc")
        cancelled_jobs = _cleanup_locked_superuser() if req.profile == "default" else 0
        return {"source": "pc", **state, "cancelled_jobs": cancelled_jobs}

    @app.post("/api/profiles/superuser/lock")
    def lock_superuser(request: Request) -> dict[str, Any]:
        if not _is_loopback_request(request):
            raise HTTPException(status_code=403, detail="PC only")
        with rt._superuser_lifecycle_lock:
            state = rt.sessions.lock_pc_superuser()
            rt.jobs.close_subscribers(source="pc")
        cancelled_jobs = _cleanup_locked_superuser()
        return {"source": "pc", **state, "cancelled_jobs": cancelled_jobs}

    @app.get("/api/legacy/status")
    def legacy_status(request: Request) -> dict[str, Any]:
        if not _is_loopback_request(request):
            raise HTTPException(status_code=403, detail="PC only")
        return rt.db_manager.detect_legacy_library() or {"detected": False}

    @app.post("/api/legacy/migrate")
    def legacy_migrate(req: LegacyMigrateReq, request: Request) -> dict[str, Any]:
        if not _is_loopback_request(request):
            raise HTTPException(status_code=403, detail="PC only")
        keys = None
        if req.destination_profile == "superuser":
            keys = rt.sessions.get_superuser_keys()
            if keys is None:
                su = rt.config_store.config.superuser
                if not su.initialized or not req.password:
                    raise HTTPException(status_code=400, detail="Unlock or set up Super User password before migrating into Super User.")
                keys = derive_superuser_keys(req.password, base64.b64decode(su.salt_b64), **su.kdf_params)
                if not verify_superuser_verifier(keys, su.verifier_b64):
                    raise HTTPException(status_code=401, detail="Incorrect Super User password.")
        res = rt.db_manager.migrate_legacy_library(
            destination_profile=req.destination_profile,
            superuser_keys=keys,
        )
        if req.destination_profile == "superuser" and rt.sessions.get_superuser_keys() is None:
            rt.db_manager.close_profile("superuser")
        return res

    # ---- Sources & Scanning ----

    @app.get("/api/library/pipeline")
    def get_library_pipeline(
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        with db.read() as conn:
            status = library_pipeline_status(conn)
        status["profile"] = ctx.profile
        status["epoch"] = ctx.epoch
        return status

    @app.get("/api/sources")
    def list_sources(
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        with db.read() as conn:
            rows = conn.execute(
                """
                SELECT s.*,
                       (SELECT COUNT(*) FROM videos v WHERE v.source_id = s.id AND v.probe_status = 'ok' AND v.is_missing = 0) AS video_count,
                       (SELECT COUNT(*) FROM videos v WHERE v.source_id = s.id AND v.probe_status = 'unreadable' AND v.is_missing = 0) AS unreadable_count
                FROM sources s
                ORDER BY s.name COLLATE NOCASE
                """
            ).fetchall()
        return {"profile": ctx.profile, "epoch": ctx.epoch, "sources": [dict(r) for r in rows]}

    @app.post("/api/sources")
    def add_source(
        req: SourceCreateReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        p = Path(req.path).expanduser().resolve()
        online, reason = check_source_root_availability(str(p))
        if not online:
            raise HTTPException(status_code=400, detail=reason or f"Invalid source folder: {p}")
        db = rt.db_for(ctx.profile)
        norm_new = os.path.normcase(os.path.normpath(str(p)))
        with db.read() as conn:
            existing_sources = conn.execute("SELECT id, name, path FROM sources").fetchall()
        for es in existing_sources:
            norm_ex = os.path.normcase(os.path.normpath(str(es["path"])))
            if norm_new == norm_ex:
                continue
            try:
                common = os.path.commonpath([norm_new, norm_ex])
                if common == norm_new or common == norm_ex:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Folder overlaps existing source '{es['name']}' ({es['path']}). Remove the overlapping source first.",
                    )
            except ValueError:
                pass
        name = (req.name or p.name or str(p)).strip()
        now = time.time()
        with db.tx() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO sources (path, name, status, created_at) VALUES (?, ?, 'online', ?)",
                (str(p), name, now),
            )
            row = conn.execute("SELECT * FROM sources WHERE path = ?", (str(p),)).fetchone()
        return {"source": dict(row)}

    @app.post("/api/sources/{source_id}/reconnect")
    def reconnect_source(
        source_id: int,
        req: SourceReconnectReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        with db.read() as conn:
            src = conn.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchone()
        if not src:
            raise HTTPException(status_code=404, detail="Source not found")
        old_root = Path(src["path"]).resolve()
        new_root = Path(req.new_path).expanduser().resolve() if req.new_path else old_root
        online, reason = check_source_root_availability(str(new_root))
        if not online:
            raise HTTPException(status_code=400, detail=f"Still offline: {reason}")
        try:
            with db.tx() as conn:
                if new_root != old_root:
                    new_norm = str(new_root).lower().rstrip("\\/")
                    other_srcs = conn.execute("SELECT id, path FROM sources WHERE id != ?", (source_id,)).fetchall()
                    for osr in other_srcs:
                        other_norm = str(Path(osr["path"]).resolve()).lower().rstrip("\\/")
                        if (
                            new_norm == other_norm
                            or new_norm.startswith(other_norm + os.sep)
                            or other_norm.startswith(new_norm + os.sep)
                        ):
                            raise HTTPException(
                                status_code=409,
                                detail=f"New path conflicts with existing source folder: {osr['path']}",
                            )

                    # Re-point stored video paths while preserving all edits, ratings, thumbnails & faces!
                    old_prefix_norm = str(old_root).rstrip("\\/")
                    old_prefix_lower = old_prefix_norm.lower()

                    def _rewrite_prefix(val: Optional[str]) -> Optional[str]:
                        if not val:
                            return val
                        s = str(val)
                        sl = s.lower()
                        if sl == old_prefix_lower:
                            return str(new_root)
                        if sl.startswith(old_prefix_lower + "\\") or sl.startswith(old_prefix_lower + "/"):
                            tail = s[len(old_prefix_norm):].lstrip("\\/")
                            return str(new_root / tail)
                        return s

                    rows = conn.execute("SELECT id, path, still_path, sheet_path FROM videos WHERE source_id = ?", (source_id,)).fetchall()
                    now_ts = time.time()
                    for r in rows:
                        vid_id = r["id"]
                        updated_p = _rewrite_prefix(r["path"])
                        updated_still = _rewrite_prefix(r["still_path"])
                        updated_sheet = _rewrite_prefix(r["sheet_path"])
                        conn.execute(
                            "UPDATE videos SET path = ?, still_path = ?, sheet_path = ?, updated_at = ? WHERE id = ?",
                            (updated_p, updated_still, updated_sheet, now_ts, vid_id),
                        )
                        sc_rows = conn.execute("SELECT id, path FROM video_sidecars WHERE video_id = ?", (vid_id,)).fetchall()
                        for scr in sc_rows:
                            new_sc = _rewrite_prefix(scr["path"])
                            if new_sc != scr["path"]:
                                conn.execute("UPDATE video_sidecars SET path = ? WHERE id = ?", (new_sc, scr["id"]))
                    conn.execute("UPDATE sources SET path = ?, status = 'online', last_error = NULL WHERE id = ?", (str(new_root), source_id))
                else:
                    conn.execute("UPDATE sources SET status = 'online', last_error = NULL WHERE id = ?", (source_id,))
                updated = conn.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchone()
        except sqlite3.IntegrityError as exc:
            raise HTTPException(status_code=409, detail=f"Cannot reconnect source due to conflicting file path: {exc}")
        return {"source": dict(updated), "reconnected": True}

    @app.post("/api/scan/incremental")
    def scan_incremental(
        req: ScanReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        pkey = rt.preview_key_for(ctx.profile)

        def _run_inc(cb: Any, cancel: Any) -> dict[str, Any]:
            summary = scan_sources(
                db=db, config_store=rt.config_store, face_engine=rt.face_engine,
                profile=ctx.profile, preview_key=pkey, mode="incremental",
                source_id=req.source_id,
                progress_cb=lambda st, pr, d: cb(st, 0.80 * pr, d),
                cancel_check=cancel,
            )
            if not cancel() and (int(summary.get("added", 0)) > 0 or int(summary.get("updated", 0)) > 0):
                dup = index_duplicates(
                    db,
                    progress_cb=lambda st, pr, d: cb(st, 0.80 + 0.20 * pr, {**summary, **d}),
                    cancel_check=cancel,
                )
                summary.update({
                    "hashed_exact": dup["hashed_exact"],
                    "perceptual_computed": dup["perceptual_computed"],
                    "exact_groups": dup["exact_groups"],
                    "reencode_groups": dup["reencode_groups"],
                })
            return summary

        try:
            job = rt.jobs.submit(
                profile=ctx.profile,
                job_type="scan_incremental",
                db=db,
                blocking=req.blocking,
                exclusive_group="folder_scan",
                fn=_run_inc,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        return {"job": job}

    @app.post("/api/scan/full")
    def scan_full(
        req: ScanReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        pkey = rt.preview_key_for(ctx.profile)

        def _run_full(cb: Any, cancel: Any) -> dict[str, Any]:
            summary = scan_sources(
                db=db, config_store=rt.config_store, face_engine=rt.face_engine,
                profile=ctx.profile, preview_key=pkey, mode="full",
                source_id=req.source_id,
                progress_cb=lambda st, pr, d: cb(st, 0.50 * pr, d),
                cancel_check=cancel,
            )
            if not cancel():
                dup = index_duplicates(
                    db,
                    progress_cb=lambda st, pr, d: cb(st, 0.50 + 0.20 * pr, {**summary, **d}),
                    cancel_check=cancel,
                )
                summary.update({
                    "hashed_exact": dup["hashed_exact"],
                    "perceptual_computed": dup["perceptual_computed"],
                    "exact_groups": dup["exact_groups"],
                    "reencode_groups": dup["reencode_groups"],
                })
            if not cancel():
                scope = "source" if req.source_id is not None else "all"
                preview = rt.analyzer.preview_analysis(
                    db, scope=scope, source_id=req.source_id, include_previously_analyzed=True,
                )
                if preview.get("ready"):
                    ares = rt.analyzer.analyze_catalogue(
                        db,
                        scope=scope,
                        source_id=req.source_id,
                        include_previously_analyzed=True,
                        progress_cb=lambda st, pr, d: cb(st, 0.70 + 0.30 * pr, {**summary, "ai_analyzed": d.get("analyzed", 0)}),
                        cancel_check=cancel,
                    )
                    summary["ai_analyzed"] = int(ares.get("analyzed", 0))
                    summary["ai_failed"] = int(ares.get("failed", 0))
                    summary["failed"] = int(ares.get("failed", 0))
                    summary["errors"] = list(ares.get("errors") or [])[:20]
                    summary["models_used"] = ares.get("models_used", [])
                    summary["vision_calls"] = int(ares.get("vision_calls", 0))
                else:
                    summary["analysis_warning"] = f"Skipped AI re-analysis: {preview.get('model_name')} not ready ({'; '.join(preview.get('reasons') or [])})"
            return summary

        try:
            job = rt.jobs.submit(
                profile=ctx.profile,
                job_type="scan_full",
                db=db,
                blocking=req.blocking,
                exclusive_group="folder_scan",
                fn=_run_full,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        return {"job": job}

    @app.get("/api/videos/unreadable")
    def list_unreadable_videos(
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        with db.read() as conn:
            rows = conn.execute(
                "SELECT id, source_id, path, filename, probe_error, size_bytes, updated_at FROM videos WHERE probe_status = 'unreadable' AND is_missing = 0 ORDER BY updated_at DESC"
            ).fetchall()
        return {"items": [dict(r) for r in rows]}

    @app.post("/api/videos/unreadable/retry")
    def retry_unreadable(
        req: RetryUnreadableReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        pkey = rt.preview_key_for(ctx.profile)
        return retry_unreadable_videos(
            db=db, config_store=rt.config_store, face_engine=rt.face_engine,
            profile=ctx.profile, preview_key=pkey, video_ids=req.video_ids,
        )

    # ---- Videos Catalogue Browsing, Search, Filters, Sorting, Details ----

    @app.get("/api/videos")
    def list_videos(
        request: Request,
        q: str = "",
        source_id: Optional[int] = None,
        keyword: Optional[str] = None,
        ext: Optional[str] = None,
        duration_min: Optional[float] = None,
        duration_max: Optional[float] = None,
        resolution: Optional[str] = None,
        actress_id: Optional[int] = None,
        uncredited: bool = False,
        watched: Optional[str] = None,     # "watched" | "unwatched"
        rating: Optional[str] = None,      # Best | Pretty Good | Decent | Kinda Bad | unrated
        continue_watching: bool = False,   # in-progress videos, newest playback first
        sort_by: str = "recent",           # recent | name | duration | actress | rating | watched_first | unwatched_first | continue_watching
        sort_dir: str = "desc",            # asc | desc
        group_by_actress: bool = False,
        include_facets: bool = True,
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=48),
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> Response:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        if page_size not in VALID_PAGE_SIZES:
            page_size = min(VALID_PAGE_SIZES, key=lambda ps: abs(ps - page_size))

        db = rt.db_for(ctx.profile)
        with db.read() as conn:
            sync_epoch, latest_rev = db.get_sync_cursor(conn)
            q_sig = hashlib.blake2b(
                f"{q}|{source_id}|{keyword}|{ext}|{duration_min}|{duration_max}|{resolution}|{actress_id}|{uncredited}|{watched}|{rating}|{continue_watching}|{sort_by}|{sort_dir}|{group_by_actress}|{include_facets}|{page}|{page_size}".encode("utf-8"),
                digest_size=8,
            ).hexdigest()
            etag = f'W/"{ctx.profile}:{sync_epoch}:{latest_rev}:{q_sig}"'
            if _etag_matches(request, etag):
                return Response(
                    status_code=304,
                    headers={"ETag": etag, "Cache-Control": "private, no-cache"},
                )

            where = ["v.probe_status = 'ok'", "v.is_missing = 0"]
            params: list[Any] = []

            if q and q.strip():
                term = search_text(q.strip())
                where.append(
                    f"""(
                        INSTR(fk_search_text(v.filename), ?) > 0
                        OR INSTR(fk_search_text(v.title), ?) > 0
                        OR {_ACTRESS_SEARCH_SQL}
                    )"""
                )
                params.extend([term] * 4)

            if source_id is not None:
                where.append("v.source_id = ?")
                params.append(source_id)
            if keyword and keyword.strip():
                kw_norm = search_text(keyword.strip())
                if kw_norm.isascii():
                    where.append(
                        "EXISTS (SELECT 1 FROM video_tags vt WHERE vt.video_id = v.id AND vt.status = 'applied' AND vt.tag COLLATE NOCASE = ?)"
                    )
                    params.append(kw_norm)
                else:
                    where.append(
                        "EXISTS (SELECT 1 FROM video_tags vt WHERE vt.video_id = v.id AND vt.status = 'applied' AND fk_search_text(vt.tag) = ?)"
                    )
                    params.append(kw_norm)
            if ext and ext.strip():
                where.append("v.ext = ?")
                params.append(ext.strip().lstrip(".").lower())
            if duration_min is not None:
                where.append("v.duration >= ?")
                params.append(float(duration_min))
            if duration_max is not None:
                where.append("v.duration <= ?")
                params.append(float(duration_max))
            if resolution and resolution.strip():
                where.append("v.res_bucket = ?")
                params.append(resolution.strip().lower())
            if uncredited:
                where.append("v.primary_actress_id IS NULL")
            elif actress_id is not None:
                where.append("v.primary_actress_id = ?")
                params.append(actress_id)
            if watched == "watched":
                where.append("v.watched = 1")
            elif watched == "unwatched":
                where.append("v.watched = 0")
            if rating:
                if rating.lower() == "unrated":
                    where.append("v.rating IS NULL")
                elif rating in VALID_RATINGS:
                    where.append("v.rating = ?")
                    params.append(rating)
            # Positions under 5s and near-end plays are stored as 0 by PUT /playback.
            in_progress_view = bool(continue_watching) or sort_by == "continue_watching"
            if in_progress_view:
                where.append("v.playback_position_sec >= 5")

            direction = "ASC" if sort_dir.lower() == "asc" else "DESC"
            rating_rank_sql = (
                "CASE v.rating WHEN 'Best' THEN 4 WHEN 'Pretty Good' THEN 3 WHEN 'Decent' THEN 2 WHEN 'Kinda Bad' THEN 1 ELSE 0 END"
            )
            actress_label_sql = "COALESCE(NULLIF(a.name, ''), 'Unidentified #' || a.id, 'zzzzzz')"

            sort_map = {
                "recent": f"v.added_at {direction}, v.id {direction}",
                "name": f"v.title COLLATE NOCASE {direction}, v.id ASC",
                "duration": f"COALESCE(v.duration, 0) {direction}, v.id ASC",
                "actress": f"{actress_label_sql} COLLATE NOCASE {direction}, v.title COLLATE NOCASE ASC",
                "rating": f"{rating_rank_sql} {direction}, v.added_at DESC",
                "watched_first": "v.watched DESC, v.added_at DESC",
                "unwatched_first": "v.watched ASC, v.added_at DESC",
                "continue_watching": f"COALESCE(v.playback_updated_at, 0) {direction}, v.id {direction}",
            }
            if in_progress_view:
                order_sql = f"COALESCE(v.playback_updated_at, 0) {direction}, v.id {direction}"
            else:
                order_sql = sort_map.get(sort_by, sort_map["recent"])
            if group_by_actress:
                order_sql = f"CASE WHEN v.primary_actress_id IS NULL THEN 1 ELSE 0 END ASC, {actress_label_sql} COLLATE NOCASE ASC, {order_sql}"

            where_sql = " AND ".join(where)
            offset = (page - 1) * page_size

            if q and q.strip():
                total = int(
                    conn.execute(
                        f"SELECT COUNT(*) FROM videos v LEFT JOIN actresses a ON a.id = v.primary_actress_id WHERE {where_sql}",
                        params,
                    ).fetchone()[0]
                )
            else:
                total = int(
                    conn.execute(
                        f"SELECT COUNT(*) FROM videos v WHERE {where_sql}",
                        params,
                    ).fetchone()[0]
                )

            rows = conn.execute(
                f"""
                SELECT v.*, a.name AS _actress_name_joined
                FROM videos v
                LEFT JOIN actresses a ON a.id = v.primary_actress_id
                WHERE {where_sql}
                ORDER BY {order_sql}
                LIMIT ? OFFSET ?
                """,
                [*params, page_size, offset],
            ).fetchall()
            items = _serialize_video_rows_batch(conn, [dict(r) for r in rows])
            facets = _get_cached_facets(conn, ctx.profile, sync_epoch, latest_rev) if include_facets else None

        total_pages = max(1, (total + page_size - 1) // page_size)
        payload: dict[str, Any] = {
            "profile": ctx.profile,
            "epoch": ctx.epoch,
            "sync_epoch": sync_epoch,
            "catalogue_rev": latest_rev,
            "page": page,
            "page_size": page_size,
            "total": total,
            "total_pages": total_pages,
            "group_by_actress": group_by_actress,
            "items": items,
        }
        if facets is not None:
            payload["facets"] = facets
        return JSONResponse(
            content=payload,
            headers={"ETag": etag, "Cache-Control": "private, no-cache"},
        )

    @app.post("/api/videos/bulk")
    def bulk_video_action(
        req: BulkVideoActionReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        """Apply one catalogue action to a selected set of videos."""
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        ids = list(dict.fromkeys(int(v) for v in req.video_ids))
        if not ids:
            raise HTTPException(status_code=400, detail="Select at least one video")
        if len(ids) > 500:
            raise HTTPException(status_code=400, detail="Select at most 500 videos at once")
        action = (req.action or "").strip()
        db = rt.db_for(ctx.profile)
        now = time.time()

        if action == "refresh_thumbnails":
            return refresh_thumbnails(
                ThumbnailRefreshReq(video_ids=ids, blocking=req.blocking),
                request,
                authorization,
                x_vhotpot_profile,
                x_vhotpot_epoch,
            )

        updated = 0
        with db.tx() as conn:
            existing = {
                int(r["id"])
                for r in conn.execute(
                    f"SELECT id FROM videos WHERE id IN ({','.join('?' for _ in ids)})",
                    ids,
                ).fetchall()
            }
            missing = [vid for vid in ids if vid not in existing]
            if missing:
                raise HTTPException(status_code=404, detail=f"Video not found: {missing[0]}")

            if action in ("mark_watched", "mark_unwatched"):
                flag = 1 if action == "mark_watched" else 0
                ph = ",".join("?" for _ in ids)
                cur = conn.execute(f"UPDATE videos SET watched = ?, updated_at = ? WHERE id IN ({ph})", [flag, now, *ids])
                updated = int(cur.rowcount if cur.rowcount is not None and cur.rowcount >= 0 else len(ids))
            elif action == "set_rating":
                rating = req.rating
                if rating is not None and rating not in VALID_RATINGS:
                    raise HTTPException(status_code=400, detail="Unknown rating")
                ph = ",".join("?" for _ in ids)
                cur = conn.execute(f"UPDATE videos SET rating = ?, updated_at = ? WHERE id IN ({ph})", [rating, now, *ids])
                updated = int(cur.rowcount if cur.rowcount is not None and cur.rowcount >= 0 else len(ids))
            elif action in ("add_tags", "remove_tags"):
                tags = [canonicalize_tag(t) for t in (req.tags or [])]
                tags = [t for t in tags if t]
                if not tags:
                    raise HTTPException(status_code=400, detail="Provide at least one tag")
                for vid in ids:
                    for tag in tags:
                        if action == "add_tags":
                            conn.execute(
                                """
                                INSERT INTO video_tags (video_id, tag, source, status, confidence, model_used, created_at, updated_at)
                                VALUES (?, ?, 'manual', 'applied', 1.0, 'user', ?, ?)
                                ON CONFLICT(video_id, tag) DO UPDATE SET source='manual', status='applied', confidence=1.0, model_used='user', updated_at=excluded.updated_at
                                """,
                                (vid, tag, now, now),
                            )
                        else:
                            row = conn.execute(
                                "SELECT id, source FROM video_tags WHERE video_id = ? AND tag = ?",
                                (vid, tag),
                            ).fetchone()
                            if not row:
                                continue
                            if row["source"] == "manual":
                                conn.execute("DELETE FROM video_tags WHERE id = ?", (row["id"],))
                            else:
                                conn.execute(
                                    "UPDATE video_tags SET status = 'rejected', updated_at = ? WHERE id = ?",
                                    (now, row["id"]),
                                )
                    updated += 1
            elif action == "assign_actress":
                if req.actress_id is None:
                    raise HTTPException(status_code=400, detail="Choose an actress to assign")
                if not conn.execute("SELECT id FROM actresses WHERE id = ?", (req.actress_id,)).fetchone():
                    raise HTTPException(status_code=404, detail="Actress not found")
                before = snapshot_video_moves(conn, ids, int(req.actress_id))
                changed = [int(v["id"]) for v in before["videos"] if int(v["id"]) in set(ids) and v["primary_actress_id"] != int(req.actress_id)]
                for vid in ids:
                    old = conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (vid,)).fetchone()
                    _apply_manual_video_actress_move(
                        conn,
                        video_id=vid,
                        old_aid=old["primary_actress_id"] if old else None,
                        new_aid=int(req.actress_id),
                        separate_from_current=True,
                        filter_male_costars=bool(getattr(rt.config_store.config.ai, "filter_male_costars", True)),
                        now=now,
                    )
                    updated += 1
                if changed:
                    record_review_history(
                        conn, kind="move", snapshot=before, actress_b=int(req.actress_id), video_ids=changed,
                    )
            else:
                raise HTTPException(status_code=400, detail="Unknown bulk action")
        rt.jobs.publish_event(ctx.profile, "catalogue_refresh", {"action": f"bulk_{action}", "count": updated})
        if action == "assign_actress":
            try:
                sync_index_after_identity_change(db, rt.config_store, ctx.profile, preview_key=rt.preview_key_for(ctx.profile))
            except Exception:
                pass
        return {"action": action, "updated": updated, "video_ids": ids}

    @app.get("/api/videos/{video_id}/scrub-frames")
    def get_video_scrub_frames(
        video_id: int,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        """Return already-generated preview frames for hover scrubbing."""
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        frames: list[dict[str, Any]] = []
        seen: set[str] = set()

        def _add(rel: Optional[str], kind: str) -> None:
            norm = _norm_rel(rel)
            if not norm or norm in seen:
                return
            seen.add(norm)
            frames.append({"asset_rel": norm, "kind": kind})

        with db.read() as conn:
            row = conn.execute(
                "SELECT id, thumbnail_rel, sheet_preview_rel, still_path FROM videos WHERE id = ?",
                (video_id,),
            ).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Video not found")
            _add(row["thumbnail_rel"], "thumbnail")
            for cand in conn.execute(
                """
                SELECT asset_rel FROM thumbnail_candidates
                WHERE video_id = ?
                ORDER BY timestamp_sec ASC, id ASC
                """,
                (video_id,),
            ).fetchall():
                _add(cand["asset_rel"], "face")
            for crop in conn.execute(
                """
                SELECT crop_asset_rel FROM face_observations
                WHERE video_id = ? AND crop_asset_rel IS NOT NULL
                ORDER BY sharpness DESC, id ASC
                LIMIT 8
                """,
                (video_id,),
            ).fetchall():
                _add(crop["crop_asset_rel"], "face")
            _add(row["sheet_preview_rel"], "sheet")
        return {"video_id": video_id, "frames": frames[:16]}

    @app.get("/api/videos/{video_id}")
    def get_video_detail(
        video_id: int,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        with db.read() as conn:
            row = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
            if not row or int(row["is_missing"] or 0) == 1:
                raise HTTPException(status_code=404, detail="Video not found")
            row_dict = dict(row)
            existing_sidecars = [
                dict(s)
                for s in conn.execute(
                    "SELECT path, size_bytes, mtime_ns, kind FROM video_sidecars WHERE video_id = ?",
                    (video_id,),
                ).fetchall()
            ]

        # Auto-sync existing covers & screenshot sheets from the video's folder when online
        # — run directory scanning OUTSIDE db.tx(), and only acquire a write lock when something changed.
        vp = Path(row_dict["path"])
        profile_dir = rt.config_store.profile_dir(ctx.profile)
        try:
            if vp.is_file():
                prefound = discover_sidecars_for_video(vp)
                existing_sig = {(s["path"], s["size_bytes"], s["mtime_ns"], s["kind"]) for s in existing_sidecars}
                found_sig = {(s["path"], s["size_bytes"], s["mtime_ns"], s["kind"]) for s in prefound}

                def _rel_or_abs_exists(p_str: Optional[str]) -> bool:
                    if not p_str:
                        return False
                    pp = Path(p_str)
                    if pp.is_absolute():
                        return pp.is_file()
                    return resolve_encrypted_asset_path(profile_dir / pp).is_file()

                needs_wire = (
                    (not _rel_or_abs_exists(row_dict.get("sheet_path")) and any(s["kind"] == "sheet" for s in prefound))
                    or (bool(row_dict.get("sheet_path")) and Path(row_dict["sheet_path"]).is_absolute() and not Path(row_dict["sheet_path"]).is_file())
                    or (not _rel_or_abs_exists(row_dict.get("still_path")) and any(s["kind"] in ("cover", "still") for s in prefound))
                    or (row_dict.get("still_kind") in ("cover", "sidecar") and bool(row_dict.get("still_path")) and not _rel_or_abs_exists(row_dict.get("still_path")))
                )
                if found_sig != existing_sig or needs_wire:
                    with db.tx() as conn:
                        sync_video_sidecars(conn, video_id, vp, prefound=prefound, profile_dir=profile_dir)
        except OSError:
            pass

        with db.read() as conn:
            row = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
            if not row or int(row["is_missing"] or 0) == 1:
                raise HTTPException(status_code=404, detail="Video not found")
            item = _serialize_video_row(conn, dict(row))
            candidates = []
            for c in conn.execute(
                """
                SELECT id, timestamp_sec, asset_rel, score, face_score, sharpness, exposure, is_selected
                FROM thumbnail_candidates
                WHERE video_id = ?
                ORDER BY CASE WHEN face_score > 0 THEN 1 ELSE 0 END DESC, score DESC
                """,
                (video_id,),
            ).fetchall():
                dc = dict(c)
                dc["asset_rel"] = _norm_rel(dc.get("asset_rel"))
                candidates.append(dc)
            pkey = rt.preview_key_for(ctx.profile)
            sidecars = [
                dict(s)
                for s in conn.execute(
                    "SELECT id, path, kind, size_bytes, width, height FROM video_sidecars WHERE video_id = ? ORDER BY kind, path",
                    (video_id,),
                ).fetchall()
            ]
            cast = [
                {
                    "actress_id": int(a["actress_id"]),
                    "name": a["name"] or f"Unidentified #{a['actress_id']}",
                    "is_named": bool(a["is_named"]),
                    "is_primary": bool(a["is_primary"]),
                    "confidence": float(a["confidence"]),
                    "observation_count": int(a["observation_count"]),
                    "cover_asset_rel": _norm_rel(a["cover_asset_rel"]),
                }
                for a in conn.execute(
                    """
                    SELECT va.actress_id, va.is_primary, va.confidence, va.observation_count,
                           ac.name, ac.is_named, ac.cover_asset_rel
                    FROM video_actress_appearances va
                    JOIN actresses ac ON ac.id = va.actress_id
                    WHERE va.video_id = ?
                    ORDER BY va.is_primary DESC, va.confidence DESC
                    """,
                    (video_id,),
                ).fetchall()
            ]
            rejected_tags = [
                r["tag"]
                for r in conn.execute(
                    "SELECT tag FROM video_tags WHERE video_id = ? AND status = 'rejected' ORDER BY tag",
                    (video_id,),
                ).fetchall()
            ]

        cand_hashes = {
            int(dc["id"]): candidate_asset_hash(
                config_store=rt.config_store,
                profile=ctx.profile,
                preview_key=pkey,
                asset_rel=dc.get("asset_rel"),
            )
            for dc in candidates
        }
        candidates = dedupe_thumbnail_candidates(candidates, hashes=cand_hashes)
        item["thumbnail_candidates"] = candidates
        item["sidecars"] = sidecars
        item["cast_matches"] = cast
        item["rejected_tags"] = rejected_tags
        return {"profile": ctx.profile, "epoch": ctx.epoch, "video": item}

    @app.patch("/api/videos/{video_id}")
    def patch_video(
        video_id: int,
        req: VideoPatchReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        sets: list[str] = []
        vals: list[Any] = []

        if req.watched is not None:
            sets.append("watched = ?")
            vals.append(int(req.watched))
        if req.rating != "__UNCHANGED__":
            if req.rating is not None and req.rating not in VALID_RATINGS:
                raise HTTPException(status_code=400, detail=f"Invalid rating. Use one of {VALID_RATINGS} or null.")
            sets.append("rating = ?")
            vals.append(req.rating)
        if req.title is not None and req.title.strip():
            sets.append("title = ?")
            vals.append(req.title.strip())
        if req.primary_actress_id != -1:
            sets.append("primary_actress_id = ?")
            vals.append(req.primary_actress_id)
            sets.append("primary_actress_locked = 1")

        if not sets:
            raise HTTPException(status_code=400, detail="No fields to update")

        sets.append("updated_at = ?")
        vals.append(time.time())
        vals.append(video_id)

        with db.tx() as conn:
            vprev = conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (video_id,)).fetchone()
            if not vprev:
                raise HTTPException(status_code=404, detail="Video not found")
            old_aid_patch = vprev["primary_actress_id"]
            if req.primary_actress_id != -1 and req.primary_actress_id is not None:
                exists = conn.execute("SELECT id FROM actresses WHERE id = ?", (req.primary_actress_id,)).fetchone()
                if not exists:
                    raise HTTPException(status_code=404, detail="Target actress not found")
            before = snapshot_video_moves(conn, [video_id], req.primary_actress_id) if req.primary_actress_id != -1 else None
            cur = conn.execute(f"UPDATE videos SET {', '.join(sets)} WHERE id = ?", vals)
            if cur.rowcount == 0:
                raise HTTPException(status_code=404, detail="Video not found")
            if req.primary_actress_id != -1:
                _apply_manual_video_actress_move(
                    conn,
                    video_id=video_id,
                    old_aid=old_aid_patch,
                    new_aid=req.primary_actress_id,
                    separate_from_current=False,
                    filter_male_costars=bool(getattr(rt.config_store.config.ai, "filter_male_costars", True)),
                    now=time.time(),
                )
                if before is not None and old_aid_patch != req.primary_actress_id:
                    record_review_history(
                        conn, kind="move", snapshot=before, actress_a=old_aid_patch,
                        actress_b=req.primary_actress_id, video_ids=[video_id],
                    )
            row = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
            item = _serialize_video_row(conn, dict(row))
        if req.primary_actress_id != -1:
            try:
                sync_index_after_identity_change(db, rt.config_store, ctx.profile, preview_key=rt.preview_key_for(ctx.profile))
            except Exception:
                pass
        return {"video": item}

    # ---- Video Tags (Contextual per-video + bulk apply; standalone Tagging tab retired) ----

    @app.post("/api/videos/{video_id}/tags")
    def add_manual_tag(
        video_id: int,
        req: TagAddReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        tag = canonicalize_tag(req.tag)
        if not tag:
            raise HTTPException(status_code=400, detail="Tag cannot be empty")
        db = rt.db_for(ctx.profile)
        now = time.time()
        with db.tx() as conn:
            conn.execute(
                """
                INSERT INTO video_tags (video_id, tag, source, status, confidence, model_used, created_at, updated_at)
                VALUES (?, ?, 'manual', 'applied', 1.0, 'user', ?, ?)
                ON CONFLICT(video_id, tag) DO UPDATE SET source='manual', status='applied', confidence=1.0, model_used='user', updated_at=excluded.updated_at
                """,
                (video_id, tag, now, now),
            )
            tags = [dict(r) for r in conn.execute("SELECT tag, source, status, confidence, model_used FROM video_tags WHERE video_id = ? AND status != 'rejected'", (video_id,)).fetchall()]
        return {"video_id": video_id, "tags": tags}

    def _restore_tag_impl(ctx: RequestContext, video_id: int, tag: str) -> dict[str, Any]:
        """Restore a previously rejected tag on a video without losing its provenance."""
        db = rt.db_for(ctx.profile)
        now = time.time()
        with db.tx() as conn:
            row = conn.execute(
                "SELECT id FROM video_tags WHERE video_id = ? AND tag = ? AND status = 'rejected'",
                (video_id, tag),
            ).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Rejected tag not found on video")
            conn.execute(
                "UPDATE video_tags SET status = 'applied', updated_at = ? WHERE id = ?",
                (now, row["id"]),
            )
            tags = [
                dict(r)
                for r in conn.execute(
                    "SELECT tag, source, status, confidence, model_used FROM video_tags WHERE video_id = ? AND status != 'rejected'",
                    (video_id,),
                ).fetchall()
            ]
            rejected_tags = [
                r["tag"]
                for r in conn.execute(
                    "SELECT tag FROM video_tags WHERE video_id = ? AND status = 'rejected' ORDER BY tag",
                    (video_id,),
                ).fetchall()
            ]
        return {"video_id": video_id, "tags": tags, "rejected_tags": rejected_tags}

    def _remove_or_reject_tag_impl(ctx: RequestContext, video_id: int, tag: str) -> dict[str, Any]:
        """Remove a manual tag or mark an AI/metadata tag as explicitly rejected so future analyses preserve it."""
        db = rt.db_for(ctx.profile)
        now = time.time()
        with db.tx() as conn:
            row = conn.execute("SELECT id, source FROM video_tags WHERE video_id = ? AND tag = ?", (video_id, tag)).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Tag not found on video")
            if row["source"] == "manual":
                conn.execute("DELETE FROM video_tags WHERE id = ?", (row["id"],))
            else:
                conn.execute("UPDATE video_tags SET status = 'rejected', updated_at = ? WHERE id = ?", (now, row["id"]))
            tags = [dict(r) for r in conn.execute("SELECT tag, source, status, confidence, model_used FROM video_tags WHERE video_id = ? AND status != 'rejected'", (video_id,)).fetchall()]
        return {"video_id": video_id, "tags": tags}

    # Query-parameter routes first (safe for tags containing '/', '?', '#', etc.)
    @app.post("/api/videos/{video_id}/tags/restore")
    def restore_rejected_tag_query(
        video_id: int,
        request: Request,
        tag: str = Query(..., min_length=1),
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        return _restore_tag_impl(ctx, video_id, tag)

    @app.delete("/api/videos/{video_id}/tags")
    def remove_or_reject_tag_query(
        video_id: int,
        request: Request,
        tag: str = Query(..., min_length=1),
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        return _remove_or_reject_tag_impl(ctx, video_id, tag)

    # Path-parameter routes with {tag:path} supporting both 'solo' and 'fetish/BDSM'
    @app.post("/api/videos/{video_id}/tags/{tag:path}/restore")
    def restore_rejected_tag(
        video_id: int,
        tag: str,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        return _restore_tag_impl(ctx, video_id, tag)

    @app.delete("/api/videos/{video_id}/tags/{tag:path}")
    def remove_or_reject_tag(
        video_id: int,
        tag: str,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        return _remove_or_reject_tag_impl(ctx, video_id, tag)

    @app.post("/api/videos/{video_id}/reanalyze-tags")
    def reanalyze_video_tags(
        video_id: int,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        try:
            return rt.analyzer.analyze_video(db, video_id, is_reanalyze=True)
        except KeyError:
            raise HTTPException(status_code=404, detail="Video not found")
        except (FileNotFoundError, RuntimeError) as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.post("/api/tags/bulk-apply")
    def bulk_apply_tags(
        req: BulkApplyTagsReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        return rt.analyzer.bulk_apply_pending_tags(db, video_ids=req.video_ids, min_confidence=req.min_confidence)

    # ---- Thumbnails, Stills, & Screenshot Sheets ----

    @app.post("/api/videos/{video_id}/thumbnails/find-better")
    def find_better_thumbnails(
        video_id: int,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        pkey = rt.preview_key_for(ctx.profile)
        with db.read() as conn:
            row = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
            if not row or int(row["is_missing"] or 0) == 1:
                raise HTTPException(status_code=404, detail="Video not found")
            vdict = dict(row)
        try:
            return generate_thumbnails_for_video(
                db=db, conn=None, config_store=rt.config_store, face_engine=rt.face_engine,
                profile=ctx.profile, preview_key=pkey, video_row=vdict, find_more=True,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

    @app.post("/api/videos/{video_id}/thumbnails/select")
    def select_thumbnail(
        video_id: int,
        req: ThumbSelectReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        with db.tx() as conn:
            if req.unlock:
                conn.execute("UPDATE videos SET thumbnail_locked = 0, updated_at = ? WHERE id = ?", (time.time(), video_id))
                return {"video_id": video_id, "thumbnail_locked": False}
            if req.candidate_id is None:
                raise HTTPException(status_code=400, detail="candidate_id required")
            cand = conn.execute(
                "SELECT * FROM thumbnail_candidates WHERE id = ? AND video_id = ?",
                (req.candidate_id, video_id),
            ).fetchone()
            if not cand:
                raise HTTPException(status_code=404, detail="Thumbnail candidate not found")
            conn.execute("UPDATE thumbnail_candidates SET is_selected = 0 WHERE video_id = ?", (video_id,))
            conn.execute("UPDATE thumbnail_candidates SET is_selected = 1 WHERE id = ?", (cand["id"],))
            conn.execute(
                "UPDATE videos SET thumbnail_rel = ?, thumbnail_timestamp = ?, thumbnail_locked = 1, updated_at = ? WHERE id = ?",
                (cand["asset_rel"], cand["timestamp_sec"], time.time(), video_id),
            )
        return {"video_id": video_id, "thumbnail_rel": cand["asset_rel"], "thumbnail_locked": True}

    @app.put("/api/videos/{video_id}/playback")
    def save_playback_progress(
        video_id: int,
        req: PlaybackProgressReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        position = float(req.position_sec)
        if not (position >= 0) or position != position:
            raise HTTPException(status_code=400, detail="position_sec must be a non-negative number")
        with db.tx() as conn:
            row = conn.execute(
                "SELECT id, duration, playback_position_sec FROM videos WHERE id = ? AND is_missing = 0",
                (video_id,),
            ).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Video not found")
            duration = float(req.duration_sec) if req.duration_sec and req.duration_sec > 0 else float(row["duration"] or 0)
            # Near the end, clear resume so the next play starts from the beginning.
            if duration > 0 and (position >= max(0.0, duration - 12.0) or position / duration >= 0.96):
                position = 0.0
            elif position < 5.0:
                position = 0.0
            conn.execute(
                "UPDATE videos SET playback_position_sec = ?, playback_updated_at = ?, updated_at = ? WHERE id = ?",
                (position, time.time(), time.time(), video_id),
            )
        return {"video_id": video_id, "playback_position_sec": position}

    @app.post("/api/videos/{video_id}/still/generate")
    def generate_video_still(
        video_id: int,
        req: StillGenReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        pkey = rt.preview_key_for(ctx.profile)
        with db.read() as conn:
            row = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
            if not row or int(row["is_missing"] or 0) == 1:
                raise HTTPException(status_code=404, detail="Video not found")
            vdict = dict(row)
        try:
            return generate_still_from_frame(
                db=db, conn=None, config_store=rt.config_store, profile=ctx.profile,
                preview_key=pkey, video_row=vdict, timestamp_sec=req.timestamp_sec,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

    @app.post("/api/videos/{video_id}/cover/generate-ai")
    def generate_video_ai_cover(
        video_id: int,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        pkey = rt.preview_key_for(ctx.profile)
        with db.read() as conn:
            row = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
            if not row or int(row["is_missing"] or 0) == 1:
                raise HTTPException(status_code=404, detail="Video not found")
            vdict = dict(row)
        try:
            res = generate_ai_cover_for_video(
                db=db,
                conn=None,
                config_store=rt.config_store,
                profile=ctx.profile,
                preview_key=pkey,
                video_row=vdict,
                face_engine=rt.face_engine,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        rt.jobs.publish_event(ctx.profile, "catalogue_refresh", {"video_id": video_id, "action": "ai_cover"})
        return res

    @app.post("/api/videos/{video_id}/sidecars/resync")
    def resync_video_sidecars(
        video_id: int,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        with db.read() as conn:
            row = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
            if not row or int(row["is_missing"] or 0) == 1:
                raise HTTPException(status_code=404, detail="Video not found")
            vp = Path(row["path"])
        if not vp.is_file():
            raise HTTPException(status_code=409, detail="Original video drive is offline or file unavailable.")
        prefound = discover_sidecars_for_video(vp)
        profile_dir = rt.config_store.profile_dir(ctx.profile)
        with db.tx() as conn:
            result = sync_video_sidecars(
                conn,
                video_id,
                vp,
                prefound=prefound,
                profile_dir=profile_dir,
                prefer_folder_media=True,
            )
            updated = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
            serialized = _serialize_video_row(conn, dict(updated)) if updated else None
        rt.jobs.publish_event(ctx.profile, "catalogue_refresh", {"video_id": video_id, "action": "sidecar_resync"})
        return {
            "video_id": video_id,
            "added": result["added"],
            "updated": result["updated"],
            "total": result["total"],
            "video": serialized,
        }

    @app.post("/api/stills/bulk-generate")
    def bulk_generate_stills(
        req: BulkMediaReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        pkey = rt.preview_key_for(ctx.profile)

        def _work(cb: Any, cancel: Any) -> dict[str, Any]:
            with db.read() as conn:
                if req.video_ids:
                    ph = ",".join("?" for _ in req.video_ids)
                    rows = [dict(r) for r in conn.execute(f"SELECT * FROM videos WHERE id IN ({ph}) AND probe_status='ok' AND is_missing=0", req.video_ids).fetchall()]
                else:
                    rows = [dict(r) for r in conn.execute("SELECT * FROM videos WHERE (still_path IS NULL OR still_path = '') AND probe_status='ok' AND is_missing=0").fetchall()]
            generated = 0
            failed = 0
            for idx, v in enumerate(rows):
                if cancel():
                    break
                try:
                    generate_still_from_frame(db=db, conn=None, config_store=rt.config_store, profile=ctx.profile, preview_key=pkey, video_row=v)
                    generated += 1
                except Exception:
                    failed += 1
                cb(f"Generating stills {idx + 1}/{len(rows)}", (idx + 1) / float(max(1, len(rows))), {"generated": generated, "failed": failed})
            return {"total": len(rows), "generated": generated, "failed": failed}

        return {"job": rt.jobs.submit(profile=ctx.profile, job_type="bulk_stills", db=db, blocking=req.blocking, fn=_work)}

    @app.post("/api/videos/{video_id}/sheet/generate")
    def generate_video_sheet(
        video_id: int,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        pkey = rt.preview_key_for(ctx.profile)
        with db.read() as conn:
            row = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
            if not row or int(row["is_missing"] or 0) == 1:
                raise HTTPException(status_code=404, detail="Video not found")
            vdict = dict(row)
        try:
            return generate_screenshot_sheet(
                db=db, conn=None, config_store=rt.config_store, profile=ctx.profile,
                preview_key=pkey, video_row=vdict,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

    @app.post("/api/sheets/bulk-generate")
    def bulk_generate_sheets(
        req: BulkMediaReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        pkey = rt.preview_key_for(ctx.profile)

        def _work(cb: Any, cancel: Any) -> dict[str, Any]:
            with db.read() as conn:
                if req.video_ids:
                    ph = ",".join("?" for _ in req.video_ids)
                    rows = [dict(r) for r in conn.execute(f"SELECT * FROM videos WHERE id IN ({ph}) AND probe_status='ok' AND is_missing=0", req.video_ids).fetchall()]
                else:
                    rows = [dict(r) for r in conn.execute("SELECT * FROM videos WHERE (sheet_path IS NULL OR sheet_path = '') AND probe_status='ok' AND is_missing=0").fetchall()]
            generated = 0
            failed = 0
            for idx, v in enumerate(rows):
                if cancel():
                    break
                try:
                    generate_screenshot_sheet(db=db, conn=None, config_store=rt.config_store, profile=ctx.profile, preview_key=pkey, video_row=v)
                    generated += 1
                except Exception:
                    failed += 1
                cb(f"Generating sheets {idx + 1}/{len(rows)}", (idx + 1) / float(max(1, len(rows))), {"generated": generated, "failed": failed})
            return {"total": len(rows), "generated": generated, "failed": failed}

        return {"job": rt.jobs.submit(profile=ctx.profile, job_type="bulk_sheets", db=db, blocking=req.blocking, fn=_work)}

    @app.post("/api/thumbnails/refresh")
    def refresh_thumbnails(
        req: ThumbnailRefreshReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        """Regenerate face thumbnails for one folder or one actress group.

        Locked main thumbnails are never unlocked or replaced. The job summary reports
        refreshed, skipped_locked, and failed counts.
        """
        if req.source_id is None and req.actress_id is None and not req.video_ids:
            raise HTTPException(status_code=400, detail="Choose a folder, an actress, or selected videos to refresh thumbnails.")
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        pkey = rt.preview_key_for(ctx.profile)
        with db.read() as conn:
            if req.source_id is not None:
                src = conn.execute("SELECT id, name FROM sources WHERE id = ?", (req.source_id,)).fetchone()
                if not src:
                    raise HTTPException(status_code=404, detail="Folder not found")
            if req.actress_id is not None:
                act = conn.execute("SELECT id, name FROM actresses WHERE id = ?", (req.actress_id,)).fetchone()
                if not act:
                    raise HTTPException(status_code=404, detail="Actress not found")
            clauses = ["probe_status = 'ok'", "is_missing = 0"]
            params: list[Any] = []
            if req.source_id is not None:
                clauses.append("source_id = ?")
                params.append(int(req.source_id))
            if req.actress_id is not None:
                clauses.append("primary_actress_id = ?")
                params.append(int(req.actress_id))
            if req.video_ids:
                ids = list(dict.fromkeys(int(v) for v in req.video_ids))
                placeholders = ",".join("?" for _ in ids)
                clauses.append(f"id IN ({placeholders})")
                params.extend(ids)
            rows = [
                dict(r)
                for r in conn.execute(
                    f"SELECT * FROM videos WHERE {' AND '.join(clauses)} ORDER BY id",
                    params,
                ).fetchall()
            ]

        def _work(cb: Any, cancel: Any) -> dict[str, Any]:
            summary = refresh_thumbnails_batch(
                db=db,
                config_store=rt.config_store,
                face_engine=rt.face_engine,
                profile=ctx.profile,
                preview_key=pkey,
                video_rows=rows,
                progress_cb=cb,
                cancel_check=cancel,
            )
            summary["source_id"] = req.source_id
            summary["actress_id"] = req.actress_id
            return summary

        try:
            job = rt.jobs.submit(
                profile=ctx.profile,
                job_type="thumbnail_refresh",
                db=db,
                blocking=req.blocking,
                exclusive_group="thumbnail_refresh",
                fn=_work,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        return {"job": job}

    # ---- Profile-Isolated Image & Asset Serving (Encrypted in-memory decrypt for Super User) ----

    @app.get("/api/assets/{asset_profile}/{asset_rel:path}")
    def serve_profile_asset(
        asset_profile: str,
        asset_rel: str,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
        profile: Optional[str] = Query(default=None),
        epoch: Optional[str] = Query(default=None),
    ) -> Response:
        auth_hdr = authorization or (f"Bearer {token}" if token else None)
        ctx = _resolve_ctx(request, auth_hdr, x_vhotpot_profile or profile, x_vhotpot_epoch or epoch)
        if asset_profile != ctx.profile:
            raise HTTPException(status_code=403, detail="Cross-profile asset access denied.")
        base = (rt.config_store.profile_dir(ctx.profile) / "cache").resolve()
        rel_norm = asset_rel.replace("\\", "/").lstrip("/")
        if rel_norm.startswith("cache/"):
            rel_norm = rel_norm[len("cache/"):]
        target = resolve_encrypted_asset_path((base / rel_norm).resolve())
        if not target.is_relative_to(base) or not target.is_file():
            raise HTTPException(status_code=404, detail="Asset not found")
        if target.name.lower().endswith((".db", ".db-wal", ".db-shm", ".vault")):
            raise HTTPException(status_code=404, detail="Asset not found")

        if ctx.profile == "superuser" or is_encrypted_asset_name(target.name):
            cache_ctrl = "no-store, private"
            etag = _stat_etag(ctx.profile, target)
            if etag and _etag_matches(request, etag):
                return Response(status_code=304, headers={"ETag": etag, "Cache-Control": cache_ctrl})
            pkey = rt.preview_key_for("superuser")
            orig_name = strip_encrypted_suffix(target.name)
            try:
                raw_bytes = read_profile_asset(target, profile="superuser", preview_key=pkey, aad_label=orig_name)
            except Exception:
                raise HTTPException(status_code=500, detail="Failed to decrypt Super User asset")
            hdrs = {"Cache-Control": cache_ctrl}
            if etag:
                hdrs["ETag"] = etag
            return Response(content=raw_bytes, media_type="image/jpeg", headers=hdrs)

        cache_ctrl = "private, max-age=86400"
        etag = _stat_etag(ctx.profile, target)
        if etag and _etag_matches(request, etag):
            return Response(status_code=304, headers={"ETag": etag, "Cache-Control": cache_ctrl})
        media_type = mimetypes.guess_type(target.name)[0] or "image/jpeg"
        hdrs = {"Cache-Control": cache_ctrl}
        if etag:
            hdrs["ETag"] = etag
        return Response(content=target.read_bytes(), media_type=media_type, headers=hdrs)

    @app.get("/api/videos/{video_id}/still-image")
    def serve_video_still(
        video_id: int,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
        profile: Optional[str] = Query(default=None),
        epoch: Optional[str] = Query(default=None),
    ) -> Response:
        auth_hdr = authorization or (f"Bearer {token}" if token else None)
        ctx = _resolve_ctx(request, auth_hdr, x_vhotpot_profile or profile, x_vhotpot_epoch or epoch)
        db = rt.db_for(ctx.profile)
        with db.read() as conn:
            row = conn.execute("SELECT still_path FROM videos WHERE id = ?", (video_id,)).fetchone()
        if not row or not row["still_path"]:
            raise HTTPException(status_code=404, detail="No accompanying screenshot found")
        sp = Path(row["still_path"])
        full = resolve_encrypted_asset_path(sp if sp.is_absolute() else (rt.config_store.profile_dir(ctx.profile) / sp))
        if not full.is_file():
            raise HTTPException(status_code=404, detail="Accompanying screenshot file not found")
        is_enc = (ctx.profile == "superuser" or is_encrypted_asset_name(full.name))
        cache_ctrl = "no-store, private" if is_enc else "private, max-age=86400"
        etag = _stat_etag(ctx.profile, full, salt=f"still:{video_id}")
        if etag and _etag_matches(request, etag):
            return Response(status_code=304, headers={"ETag": etag, "Cache-Control": cache_ctrl})
        hdrs = {"Cache-Control": cache_ctrl}
        if etag:
            hdrs["ETag"] = etag
        if is_encrypted_asset_name(full.name):
            pkey = rt.preview_key_for("superuser")
            orig_name = strip_encrypted_suffix(full.name)
            raw = read_profile_asset(full, profile="superuser", preview_key=pkey, aad_label=f"still:{video_id}:{orig_name}")
            return Response(content=raw, media_type="image/jpeg", headers=hdrs)
        media_type = mimetypes.guess_type(full.name)[0] or "image/jpeg"
        return Response(content=full.read_bytes(), media_type=media_type, headers=hdrs)

    @app.get("/api/videos/{video_id}/sheet-image")
    def serve_video_sheet(
        video_id: int,
        request: Request,
        preview: bool = False,
        download: bool = False,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
        profile: Optional[str] = Query(default=None),
        epoch: Optional[str] = Query(default=None),
    ) -> Response:
        auth_hdr = authorization or (f"Bearer {token}" if token else None)
        ctx = _resolve_ctx(request, auth_hdr, x_vhotpot_profile or profile, x_vhotpot_epoch or epoch)
        db = rt.db_for(ctx.profile)
        with db.read() as conn:
            row = conn.execute("SELECT title, sheet_path, sheet_preview_rel FROM videos WHERE id = ?", (video_id,)).fetchone()
        if not row or not row["sheet_path"]:
            raise HTTPException(status_code=404, detail="No screenshot sheet found")
        pkey = rt.preview_key_for(ctx.profile)
        if preview and row["sheet_preview_rel"]:
            p_full = resolve_encrypted_asset_path(rt.config_store.profile_dir(ctx.profile) / row["sheet_preview_rel"])
            if p_full.is_file():
                is_enc = (ctx.profile == "superuser" or is_encrypted_asset_name(p_full.name))
                cache_ctrl = "no-store, private" if is_enc else "private, max-age=86400"
                etag = _stat_etag(ctx.profile, p_full, salt=f"sheet_prev:{video_id}")
                if etag and _etag_matches(request, etag):
                    return Response(status_code=304, headers={"ETag": etag, "Cache-Control": cache_ctrl})
                hdrs = {"Cache-Control": cache_ctrl}
                if etag:
                    hdrs["ETag"] = etag
                if is_encrypted_asset_name(p_full.name):
                    orig = strip_encrypted_suffix(p_full.name)
                    raw = read_profile_asset(p_full, profile="superuser", preview_key=pkey, aad_label=f"sheet_preview:{video_id}:{orig}")
                else:
                    raw = p_full.read_bytes()
                return Response(content=raw, media_type="image/jpeg", headers=hdrs)
        full_etag: Optional[str] = None
        if not preview:
            try:
                full_path = resolve_sheet_path(rt.config_store, ctx.profile, row["sheet_path"])
                full_etag = _stat_etag(ctx.profile, full_path, salt=f"sheet:{video_id}")
                if full_etag and _etag_matches(request, full_etag):
                    return Response(status_code=304, headers={"ETag": full_etag, "Cache-Control": "no-store, private"})
            except FileNotFoundError:
                raise HTTPException(status_code=404, detail="Screenshot sheet file missing on disk")
        try:
            raw = load_sheet_bytes_safe(rt.config_store, ctx.profile, pkey, video_id, row["sheet_path"])
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Screenshot sheet file missing on disk")
        if preview:
            try:
                from PIL import Image as PILImage
                with PILImage.open(io.BytesIO(raw)) as im:
                    w, h = im.size
                    scale = min(1.0, 960.0 / float(max(1, w)), 3200.0 / float(max(1, h)))
                    if scale < 0.99 or w > 960 or h > 3200:
                        pw = max(160, int(round(w * scale)))
                        ph = max(120, int(round(h * scale)))
                        prev_img = im.convert("RGB").resize((pw, ph), PILImage.Resampling.LANCZOS)
                        prev_buf = io.BytesIO()
                        prev_img.save(prev_buf, format="JPEG", quality=78)
                        prev_bytes = prev_buf.getvalue()
                    else:
                        prev_bytes = raw
                previews_dir = rt.config_store.profile_media_dir(ctx.profile, "sheet_previews")
                prev_fname = f"video_{video_id}_sheet_preview.jpg"
                prev_written = write_profile_asset(
                    previews_dir / prev_fname,
                    prev_bytes,
                    profile=ctx.profile,
                    preview_key=pkey,
                    aad_label=f"sheet_preview:{video_id}:{prev_fname}",
                )
                prev_rel = prev_written.relative_to(rt.config_store.profile_dir(ctx.profile)).as_posix()
                try:
                    with db.tx() as conn:
                        conn.execute("UPDATE videos SET sheet_preview_rel = ? WHERE id = ?", (prev_rel, video_id))
                except Exception:
                    pass
                return Response(content=prev_bytes, media_type="image/jpeg", headers={"Cache-Control": "no-store, private"})
            except Exception:
                return Response(content=raw, media_type="image/jpeg", headers={"Cache-Control": "no-store, private"})
        headers = {"Cache-Control": "no-store, private"}
        if full_etag:
            headers["ETag"] = full_etag
        if download:
            safe_name = "".join(c if c.isalnum() or c in " -_." else "_" for c in (row["title"] or f"video_{video_id}"))[:80]
            headers["Content-Disposition"] = f'attachment; filename="{safe_name}_sheet.jpg"'
        return Response(content=raw, media_type="image/jpeg", headers=headers)

    # ---- Saved Collections ----

    @app.get("/api/collections")
    def list_collections(
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        with db.read() as conn:
            rows = conn.execute("SELECT * FROM saved_collections ORDER BY name COLLATE NOCASE").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["filters"] = json.loads(d.pop("filters_json") or "{}")
            out.append(d)
        return {"collections": out}

    @app.post("/api/collections")
    def create_collection(
        req: CollectionCreateReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        name = req.name.strip()
        if not name:
            raise HTTPException(status_code=400, detail="Collection name required")
        db = rt.db_for(ctx.profile)
        now = time.time()
        with db.tx() as conn:
            conn.execute(
                """
                INSERT INTO saved_collections (name, filters_json, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET filters_json = excluded.filters_json, updated_at = excluded.updated_at
                """,
                (name, json.dumps(req.filters), now, now),
            )
            row = conn.execute("SELECT * FROM saved_collections WHERE name = ?", (name,)).fetchone()
        d = dict(row)
        d["filters"] = json.loads(d.pop("filters_json") or "{}")
        return {"collection": d}

    @app.delete("/api/collections/{col_id}")
    def delete_collection(
        col_id: int,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        with db.tx() as conn:
            conn.execute("DELETE FROM saved_collections WHERE id = ?", (col_id,))
        return {"deleted": True, "id": col_id}

    # ---- Actresses & 0.15.3 Face Grouping ----

    @app.get("/api/actresses")
    def list_actresses(
        request: Request,
        q: str = "",
        favorites_only: bool = False,
        named_filter: str = "all",
        sort_by: str = "videos",
        include_secondary: bool = False,
        include_costars: bool = False,
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=48),
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> Response:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        if page_size not in VALID_PAGE_SIZES:
            page_size = min(VALID_PAGE_SIZES, key=lambda ps: abs(ps - page_size))

        norm_named = named_filter if named_filter in {"all", "named", "unnamed"} else "all"
        norm_sort = sort_by if sort_by in {"videos", "name", "recent"} else "videos"
        hide_costars = bool(getattr(rt.config_store.config.ai, "hide_male_costar_groups", False)) and not include_costars
        db = rt.db_for(ctx.profile)
        with db.read() as conn:
            sync_epoch, latest_rev = db.get_sync_cursor(conn)
            q_sig = hashlib.blake2b(
                f"{q}|{favorites_only}|{norm_named}|{norm_sort}|{include_secondary}|{hide_costars}|{page}|{page_size}".encode("utf-8"),
                digest_size=8,
            ).hexdigest()
            etag = f'W/"{ctx.profile}:{sync_epoch}:{latest_rev}:{q_sig}"'
            if _etag_matches(request, etag):
                return Response(
                    status_code=304,
                    headers={"ETag": etag, "Cache-Control": "private, no-cache"},
                )

            if include_secondary:
                where = [
                    """(
                        COALESCE(pc.cnt, 0) > 0
                        OR a.is_named = 1
                        OR a.is_favorite = 1
                        OR a.reference_asset_rel IS NOT NULL
                        OR EXISTS (SELECT 1 FROM face_observations fo JOIN videos v ON v.id = fo.video_id WHERE fo.actress_id = a.id AND v.probe_status = 'ok' AND v.is_missing = 0)
                    )"""
                ]
            else:
                where = [
                    """(
                        COALESCE(pc.cnt, 0) > 0
                        OR a.is_named = 1
                        OR a.is_favorite = 1
                        OR a.reference_asset_rel IS NOT NULL
                    )"""
                ]
            params: list[Any] = []
            if favorites_only:
                where.append("a.is_favorite = 1")
            if norm_named == "named":
                where.append("a.is_named = 1")
            elif norm_named == "unnamed":
                where.append("a.is_named = 0")
            if hide_costars:
                where.append(
                    "(a.is_named = 1 OR a.is_favorite = 1 OR a.reference_asset_rel IS NOT NULL OR COALESCE(pc.cnt, 0) > 0 OR a.female_prob IS NULL OR a.female_prob > 0.25)"
                )
            if q and q.strip():
                term = search_text(q.strip())
                where.append(_ACTRESS_SEARCH_SQL)
                params.extend([term, term])

            if norm_sort == "name":
                order_sql = "a.is_favorite DESC, a.is_named DESC, COALESCE(a.name, '') COLLATE NOCASE ASC, video_count DESC, a.id ASC"
            elif norm_sort == "recent":
                order_sql = "a.is_favorite DESC, a.updated_at DESC, video_count DESC, a.id ASC"
            else:
                order_sql = "a.is_favorite DESC, video_count DESC, a.is_named DESC, COALESCE(a.name, '') COLLATE NOCASE ASC, a.id ASC"

            where_sql = " AND ".join(where)
            offset = (page - 1) * page_size
            cte_sql = """
                WITH primary_counts AS (
                    SELECT primary_actress_id AS aid, COUNT(*) AS cnt
                    FROM videos
                    WHERE probe_status = 'ok' AND is_missing = 0 AND primary_actress_id IS NOT NULL
                    GROUP BY primary_actress_id
                )
            """
            total = int(
                conn.execute(
                    f"{cte_sql} SELECT COUNT(*) FROM actresses a LEFT JOIN primary_counts pc ON pc.aid = a.id WHERE {where_sql}",
                    params,
                ).fetchone()[0]
            )
            rows = conn.execute(
                f"""
                {cte_sql}
                SELECT a.*, COALESCE(pc.cnt, 0) AS video_count
                FROM actresses a
                LEFT JOIN primary_counts pc ON pc.aid = a.id
                WHERE {where_sql}
                ORDER BY {order_sql}
                LIMIT ? OFFSET ?
                """,
                [*params, page_size, offset],
            ).fetchall()
            items = _serialize_actress_rows_batch(conn, [dict(r) for r in rows])

        total_pages = max(1, (total + page_size - 1) // page_size)
        return JSONResponse(
            content={
                "profile": ctx.profile,
                "epoch": ctx.epoch,
                "sync_epoch": sync_epoch,
                "catalogue_rev": latest_rev,
                "page": page,
                "page_size": page_size,
                "total": total,
                "total_pages": total_pages,
                "items": items,
            },
            headers={"ETag": etag, "Cache-Control": "private, no-cache"},
        )

    @app.get("/api/sync/delta")
    def sync_delta(
        request: Request,
        since_rev: int = Query(default=0, ge=0),
        sync_epoch: str = Query(default=""),
        cursor_type: str = Query(default="videos"),
        cursor_id: int = Query(default=0, ge=0),
        snapshot_start_rev: int = Query(default=0, ge=0),
        limit: int = Query(default=500, ge=50, le=1000),
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)

        def _load_sources(conn: Any) -> list[dict[str, Any]]:
            rows = conn.execute(
                """
                SELECT s.*,
                       (SELECT COUNT(*) FROM videos v WHERE v.source_id = s.id AND v.probe_status = 'ok' AND v.is_missing = 0) AS video_count,
                       (SELECT COUNT(*) FROM videos v WHERE v.source_id = s.id AND v.probe_status = 'unreadable' AND v.is_missing = 0) AS unreadable_count
                FROM sources s
                ORDER BY s.name COLLATE NOCASE, s.id ASC
                """
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["video_count"] = int(d["video_count"] or 0)
                d["unreadable_count"] = int(d["unreadable_count"] or 0)
                out.append(d)
            return out

        with db.read() as conn:
            cur_epoch, latest_rev = db.get_sync_cursor(conn)

            # Case 1: Client already has the exact latest revision for this DB epoch
            if since_rev > 0 and sync_epoch == cur_epoch and since_rev == latest_rev:
                return {
                    "profile": ctx.profile,
                    "epoch": ctx.epoch,
                    "sync_epoch": cur_epoch,
                    "latest_rev": latest_rev,
                    "next_rev": latest_rev,
                    "reset_required": False,
                    "up_to_date": True,
                    "has_more": False,
                    "next_cursor_type": "done",
                    "next_cursor_id": 0,
                    "videos_upserted": [],
                    "videos_deleted": [],
                    "actresses_upserted": [],
                    "actresses_deleted": [],
                    "sources": None,
                    "facets": None,
                }

            # Case 2: Incremental delta from changelog (only changed entities!)
            if since_rev > 0 and sync_epoch == cur_epoch and since_rev < latest_rev:
                changed_rows = conn.execute(
                    "SELECT rev, entity_type, entity_id, action FROM sync_changelog WHERE rev > ? ORDER BY rev ASC LIMIT ?",
                    (since_rev, limit * 4),
                ).fetchall()

                vid_ids: set[int] = set()
                act_ids: set[int] = set()
                source_changed = False
                last_rev = since_rev
                truncated = False

                for cr in changed_rows:
                    et = cr["entity_type"]
                    eid = int(cr["entity_id"])
                    if et == "video":
                        if eid not in vid_ids and len(vid_ids) >= limit:
                            truncated = True
                            break
                        vid_ids.add(eid)
                    elif et == "actress":
                        if eid not in act_ids and len(act_ids) >= limit:
                            truncated = True
                            break
                        act_ids.add(eid)
                    elif et == "source":
                        source_changed = True
                    last_rev = int(cr["rev"])

                has_more = truncated or (len(changed_rows) == limit * 4 and last_rev < latest_rev)

                videos_upserted: list[dict[str, Any]] = []
                videos_deleted: list[int] = []
                if vid_ids:
                    sorted_vids = sorted(vid_ids)
                    found_visible_vids: set[int] = set()
                    raw_vrows: list[dict[str, Any]] = []
                    for i in range(0, len(sorted_vids), 500):
                        chunk = sorted_vids[i:i + 500]
                        ph = ",".join("?" for _ in chunk)
                        for r in conn.execute(
                            f"""
                            SELECT v.*, a.name AS _actress_name_joined
                            FROM videos v
                            LEFT JOIN actresses a ON a.id = v.primary_actress_id
                            WHERE v.id IN ({ph}) AND v.probe_status = 'ok' AND v.is_missing = 0
                            """,
                            chunk,
                        ).fetchall():
                            rd = dict(r)
                            found_visible_vids.add(int(rd["id"]))
                            raw_vrows.append(rd)
                    videos_upserted = _serialize_video_rows_batch(conn, raw_vrows)
                    videos_deleted = [vid for vid in sorted_vids if vid not in found_visible_vids]

                actresses_upserted: list[dict[str, Any]] = []
                actresses_deleted: list[int] = []
                if act_ids:
                    sorted_aids = sorted(act_ids)
                    found_visible_aids: set[int] = set()
                    raw_arows: list[dict[str, Any]] = []
                    for i in range(0, len(sorted_aids), 500):
                        chunk = sorted_aids[i:i + 500]
                        ph = ",".join("?" for _ in chunk)
                        for r in conn.execute(
                            f"""
                            WITH primary_counts AS (
                                SELECT primary_actress_id AS aid, COUNT(*) AS cnt
                                FROM videos
                                WHERE probe_status = 'ok' AND is_missing = 0 AND primary_actress_id IN ({ph})
                                GROUP BY primary_actress_id
                            )
                            SELECT a.*, COALESCE(pc.cnt, 0) AS video_count
                            FROM actresses a
                            LEFT JOIN primary_counts pc ON pc.aid = a.id
                            WHERE a.id IN ({ph})
                              AND (COALESCE(pc.cnt, 0) > 0 OR a.is_named = 1 OR a.is_favorite = 1 OR a.reference_asset_rel IS NOT NULL)
                            """,
                            [*chunk, *chunk],
                        ).fetchall():
                            rd = dict(r)
                            found_visible_aids.add(int(rd["id"]))
                            raw_arows.append(rd)
                    actresses_upserted = _serialize_actress_rows_batch(conn, raw_arows)
                    actresses_deleted = [aid for aid in sorted_aids if aid not in found_visible_aids]

                return {
                    "profile": ctx.profile,
                    "epoch": ctx.epoch,
                    "sync_epoch": cur_epoch,
                    "latest_rev": latest_rev,
                    "next_rev": latest_rev if not has_more else last_rev,
                    "reset_required": False,
                    "up_to_date": False,
                    "has_more": has_more,
                    "next_cursor_type": "delta" if has_more else "done",
                    "next_cursor_id": 0,
                    "videos_upserted": videos_upserted,
                    "videos_deleted": videos_deleted,
                    "actresses_upserted": actresses_upserted,
                    "actresses_deleted": actresses_deleted,
                    "sources": _load_sources(conn) if (not has_more or source_changed) else None,
                    "facets": _get_cached_facets(conn, ctx.profile, cur_epoch, latest_rev) if not has_more else None,
                }

            # Case 3: Initial or epoch-mismatch chunked full snapshot
            reset_required = (cursor_type == "videos" and cursor_id == 0)
            start_rev = latest_rev if reset_required else (snapshot_start_rev if snapshot_start_rev > 0 else latest_rev)
            if cursor_type == "videos":
                vrows = conn.execute(
                    """
                    SELECT v.*, a.name AS _actress_name_joined
                    FROM videos v
                    LEFT JOIN actresses a ON a.id = v.primary_actress_id
                    WHERE v.probe_status = 'ok' AND v.is_missing = 0 AND v.id > ?
                    ORDER BY v.id ASC
                    LIMIT ?
                    """,
                    (cursor_id, limit),
                ).fetchall()
                videos_upserted = _serialize_video_rows_batch(conn, [dict(r) for r in vrows])
                if len(vrows) == limit:
                    next_cid = int(vrows[-1]["id"])
                    return {
                        "profile": ctx.profile,
                        "epoch": ctx.epoch,
                        "sync_epoch": cur_epoch,
                        "latest_rev": latest_rev,
                        "snapshot_start_rev": start_rev,
                        "next_rev": 0,
                        "reset_required": reset_required,
                        "up_to_date": False,
                        "has_more": True,
                        "next_cursor_type": "videos",
                        "next_cursor_id": next_cid,
                        "videos_upserted": videos_upserted,
                        "videos_deleted": [],
                        "actresses_upserted": [],
                        "actresses_deleted": [],
                        "sources": None,
                        "facets": None,
                    }
                return {
                    "profile": ctx.profile,
                    "epoch": ctx.epoch,
                    "sync_epoch": cur_epoch,
                    "latest_rev": latest_rev,
                    "snapshot_start_rev": start_rev,
                    "next_rev": 0,
                    "reset_required": reset_required,
                    "up_to_date": False,
                    "has_more": True,
                    "next_cursor_type": "actresses",
                    "next_cursor_id": 0,
                    "videos_upserted": videos_upserted,
                    "videos_deleted": [],
                    "actresses_upserted": [],
                    "actresses_deleted": [],
                    "sources": None,
                    "facets": None,
                }

            # Snapshot phase 2: actresses
            arows = conn.execute(
                """
                WITH primary_counts AS (
                    SELECT primary_actress_id AS aid, COUNT(*) AS cnt
                    FROM videos
                    WHERE probe_status = 'ok' AND is_missing = 0 AND primary_actress_id IS NOT NULL
                    GROUP BY primary_actress_id
                )
                SELECT a.*, COALESCE(pc.cnt, 0) AS video_count
                FROM actresses a
                LEFT JOIN primary_counts pc ON pc.aid = a.id
                WHERE a.id > ?
                  AND (COALESCE(pc.cnt, 0) > 0 OR a.is_named = 1 OR a.is_favorite = 1 OR a.reference_asset_rel IS NOT NULL)
                ORDER BY a.id ASC
                LIMIT ?
                """,
                (cursor_id, limit),
            ).fetchall()
            actresses_upserted = _serialize_actress_rows_batch(conn, [dict(r) for r in arows])
            if len(arows) == limit:
                next_cid = int(arows[-1]["id"])
                return {
                    "profile": ctx.profile,
                    "epoch": ctx.epoch,
                    "sync_epoch": cur_epoch,
                    "latest_rev": latest_rev,
                    "snapshot_start_rev": start_rev,
                    "next_rev": 0,
                    "reset_required": False,
                    "up_to_date": False,
                    "has_more": True,
                    "next_cursor_type": "actresses",
                    "next_cursor_id": next_cid,
                    "videos_upserted": [],
                    "videos_deleted": [],
                    "actresses_upserted": actresses_upserted,
                    "actresses_deleted": [],
                    "sources": None,
                    "facets": None,
                }
            return {
                "profile": ctx.profile,
                "epoch": ctx.epoch,
                "sync_epoch": cur_epoch,
                "latest_rev": latest_rev,
                "snapshot_start_rev": start_rev,
                "next_rev": start_rev,
                "reset_required": False,
                "up_to_date": False,
                "has_more": False,
                "next_cursor_type": "done",
                "next_cursor_id": 0,
                "videos_upserted": [],
                "videos_deleted": [],
                "actresses_upserted": actresses_upserted,
                "actresses_deleted": [],
                "sources": _load_sources(conn),
                "facets": _get_cached_facets(conn, ctx.profile, cur_epoch, latest_rev),
            }

    @app.get("/api/actresses/suggested-merges")
    def list_suggested_merges(
        request: Request,
        skipped: bool = False,
        counts_only: bool = False,
        page: int = Query(1, ge=1, le=1000000),
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        with db.read() as conn:
            # Keep counts, card metadata and sampled portraits on one WAL snapshot.
            conn.execute("BEGIN")
            try:
                pending_total = count_borderline_suggestions(conn)
                skipped_total = count_borderline_suggestions(conn, skipped=True)
                total = skipped_total if skipped else pending_total
                pages = max(1, (total + REVIEW_PAGE_SIZE - 1) // REVIEW_PAGE_SIZE)
                page = min(page, pages)
                items = list_borderline_suggestions(conn, skipped=skipped, page=page) if total and not counts_only else []
            finally:
                conn.rollback()
        for item in items:
            for side in ("a", "b"):
                key = f"crop_videos_{side}"
                item[key] = {_norm_rel(path): clip for path, clip in item[key].items()}
            item["crop_a"] = _norm_rel(item.get("crop_a"))
            item["crop_b"] = _norm_rel(item.get("crop_b"))
            item["crops_a"] = [_norm_rel(c) for c in (item.get("crops_a") or []) if _norm_rel(c)]
            item["crops_b"] = [_norm_rel(c) for c in (item.get("crops_b") or []) if _norm_rel(c)]
            for pair in item.get("compare_pairs") or []:
                if pair.get("crop_a"):
                    pair["crop_a"] = _norm_rel(pair["crop_a"])
                if pair.get("crop_b"):
                    pair["crop_b"] = _norm_rel(pair["crop_b"])
            for side in ("a", "b"):
                for pose in item.get(f"crop_poses_{side}") or []:
                    if pose.get("crop"):
                        pose["crop"] = _norm_rel(pose["crop"])
        return {
            "items": items, "count": len(items), "total": total, "page": page, "pages": pages,
            "pending_total": pending_total, "skipped_total": skipped_total,
        }

    @app.post("/api/actresses/suggested-merges/{suggestion_id}/resolve")
    def resolve_suggested_merge(
        suggestion_id: int,
        req: SuggestedMergeResolveReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        try:
            with db.tx() as conn:
                result = resolve_review_with_history(
                    conn,
                    suggestion_id,
                    (req.action or "").strip(),
                    expected_pair=req.expected_pair,
                    expected_revision=req.expected_revision,
                    winner_id=req.winner_id,
                    from_skipped=req.from_skipped,
                    filter_male_costars=bool(getattr(rt.config_store.config.ai, "filter_male_costars", True)),
                )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        rt.jobs.publish_event(ctx.profile, "catalogue_refresh", {"action": "resolve_suggested_merge"})
        if (req.action or "").strip() == "same_person" and bool((result.get("merge") or {}).get("merged")):
            try:
                sync_index_after_identity_change(db, rt.config_store, ctx.profile, preview_key=rt.preview_key_for(ctx.profile))
            except Exception:
                pass
        with db.read() as conn:
            result.update(review_learning_stats(conn))
        return result

    @app.post("/api/actresses/suggested-merges/bulk-resolve")
    def bulk_resolve_suggested_merges(
        req: SuggestedMergeBulkReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        try:
            with db.tx() as conn:
                result = bulk_resolve_reviews(
                    conn,
                    req.items,
                    confirm=bool(req.confirm),
                    filter_male_costars=bool(getattr(rt.config_store.config.ai, "filter_male_costars", True)),
                )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        rt.jobs.publish_event(ctx.profile, "catalogue_refresh", {"action": "bulk_resolve_suggested_merges"})
        try:
            sync_index_after_identity_change(db, rt.config_store, ctx.profile, preview_key=rt.preview_key_for(ctx.profile))
        except Exception:
            pass
        with db.read() as conn:
            result.update(review_learning_stats(conn))
        return result

    @app.get("/api/grouping/review/history")
    def get_review_history(
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        with db.read() as conn:
            items = list_review_history(conn)
            stats = review_learning_stats(conn)
        return {"profile": ctx.profile, "epoch": ctx.epoch, "items": items, **stats}

    @app.post("/api/grouping/review/undo")
    def post_review_undo(
        req: ReviewUndoReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        try:
            with db.tx() as conn:
                result = undo_review_history(conn, req.history_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except sqlite3.IntegrityError as exc:
            raise HTTPException(status_code=409, detail="Undo could not restore this decision after the faces changed. Reload and try again.") from exc
        rt.jobs.publish_event(ctx.profile, "catalogue_refresh", {"action": "undo_review"})
        try:
            sync_index_after_identity_change(db, rt.config_store, ctx.profile, preview_key=rt.preview_key_for(ctx.profile))
        except Exception:
            pass
        with db.read() as conn:
            result.update(review_learning_stats(conn))
        result["profile"] = ctx.profile
        result["epoch"] = ctx.epoch
        return result

    @app.get("/api/grouping/review/stats")
    def get_review_stats(
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        with db.read() as conn:
            stats = review_learning_stats(conn)
        return {"profile": ctx.profile, "epoch": ctx.epoch, **stats}

    @app.post("/api/actresses/{actress_id}/anchors")
    def pin_actress_anchor(
        actress_id: int,
        req: AnchorPinReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        pkey = rt.preview_key_for(ctx.profile)
        try:
            with db.tx() as conn:
                pinned = pin_anchor_face(
                    conn,
                    actress_id,
                    observation_id=req.observation_id,
                    crop_asset_rel=req.crop_asset_rel,
                )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        try:
            sync_index_after_identity_change(db, rt.config_store, ctx.profile, preview_key=pkey)
        except Exception:
            pass
        return pinned

    @app.delete("/api/actresses/{actress_id}/anchors/{anchor_id}")
    def unpin_actress_anchor(
        actress_id: int,
        anchor_id: int,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        pkey = rt.preview_key_for(ctx.profile)
        try:
            with db.tx() as conn:
                res = unpin_anchor_face(conn, actress_id, anchor_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        try:
            sync_index_after_identity_change(db, rt.config_store, ctx.profile, preview_key=pkey)
        except Exception:
            pass
        return res

    @app.get("/api/actresses/{actress_id}")
    def get_actress_detail(
        actress_id: int,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        with db.read() as conn:
            row = conn.execute("SELECT * FROM actresses WHERE id = ?", (actress_id,)).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Actress not found")
            aliases = [r["alias"] for r in conn.execute("SELECT alias FROM actress_aliases WHERE actress_id = ? ORDER BY alias COLLATE NOCASE", (actress_id,)).fetchall()]
            vrows = conn.execute(
                "SELECT * FROM videos WHERE primary_actress_id = ? AND probe_status = 'ok' AND is_missing = 0 ORDER BY added_at DESC",
                (actress_id,),
            ).fetchall()
            videos = _serialize_video_rows_batch(conn, [dict(v) for v in vrows])
        portraits = list_portrait_candidates_for_actress(db=db, actress_id=actress_id)
        with db.read() as conn:
            anchors = list_anchor_faces(conn, actress_id)
            scored = actress_centroid_and_video_scores(conn, actress_id)
            provenance = latest_merge_provenance(conn, actress_id)
            prototypes = [
                {"proto_index": p["proto_index"], "crop_asset_rel": p.get("crop_asset_rel")}
                for p in load_actress_prototypes(conn, actress_id)
            ]
        video_scores = scored.get("videos") or {}
        for video in videos:
            info = video_scores.get(int(video["id"])) or {}
            video["centroid_sim"] = info.get("centroid_sim")
            video["is_outlier"] = bool(info.get("is_outlier"))
            video["centroid_crop_rel"] = info.get("crop_asset_rel")
        with db.read() as conn:
            faces = video_face_crops(conn, [int(v["id"]) for v in videos])
            for video in videos:
                video["faces"] = faces.get(int(video["id"]), [])
                video.update(grouping_reason_for_video(conn, actress_id, video))
                if video.get("matched_crop"):
                    video["matched_crop"] = _norm_rel(video.get("matched_crop"))
                for face in video["faces"]:
                    face["crop_asset_rel"] = _norm_rel(face.get("crop_asset_rel"))
                if video.get("centroid_crop_rel"):
                    video["centroid_crop_rel"] = _norm_rel(video.get("centroid_crop_rel"))
        pinned_obs = {a["observation_id"] for a in anchors if a.get("observation_id") is not None}
        pinned_crops = {a.get("crop_asset_rel") for a in anchors if a.get("crop_asset_rel")}
        for portrait in portraits:
            portrait["pinned"] = bool(
                (portrait.get("observation_id") in pinned_obs)
                or (portrait.get("asset_rel") in pinned_crops)
            )
            portrait["anchor_id"] = next(
                (a["id"] for a in anchors if a.get("observation_id") == portrait.get("observation_id") or a.get("crop_asset_rel") == portrait.get("asset_rel")),
                None,
            )
        return {
            "profile": ctx.profile,
            "epoch": ctx.epoch,
            "actress": {
                "id": int(row["id"]),
                "name": row["name"],
                "display_name": row["name"] or f"Unidentified #{row['id']}",
                "is_named": bool(row["is_named"]),
                "is_favorite": bool(row["is_favorite"]),
                "cover_asset_rel": _norm_rel(row["cover_asset_rel"]),
                "cover_source": row["cover_source"],
                "cover_locked": bool(row["cover_locked"]),
                "reference_asset_rel": _norm_rel(row["reference_asset_rel"]),
                "notes": row["notes"],
                "aliases": aliases,
                "video_count": len(videos),
            },
            "videos": videos,
            "portrait_candidates": portraits,
            "anchor_faces": anchors,
            "merge_provenance": provenance,
            "outlier_threshold": scored.get("outlier_threshold"),
            "prototypes": prototypes,
        }

    @app.patch("/api/actresses/{actress_id}")
    def patch_actress(
        actress_id: int,
        req: ActressPatchReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        now = time.time()
        with db.tx() as conn:
            row = conn.execute("SELECT * FROM actresses WHERE id = ?", (actress_id,)).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Actress not found")
            if req.name != "__UNCHANGED__":
                cleaned = (req.name or "").strip() or None
                conn.execute(
                    "UPDATE actresses SET name = ?, is_named = ?, updated_at = ? WHERE id = ?",
                    (cleaned, int(bool(cleaned)), now, actress_id),
                )
            if req.is_favorite is not None:
                conn.execute("UPDATE actresses SET is_favorite = ?, updated_at = ? WHERE id = ?", (int(req.is_favorite), now, actress_id))
            if req.reset_cover:
                obs = conn.execute(
                    "SELECT crop_asset_rel FROM face_observations WHERE actress_id = ? AND crop_asset_rel IS NOT NULL ORDER BY (det_score * sharpness) DESC LIMIT 1",
                    (actress_id,),
                ).fetchone()
                conn.execute(
                    "UPDATE actresses SET cover_asset_rel = ?, cover_source = 'scan', cover_locked = 0, updated_at = ? WHERE id = ?",
                    (obs["crop_asset_rel"] if obs else None, now, actress_id),
                )
            elif req.cover_asset_rel != "__UNCHANGED__":
                cover_rel = None
                if req.cover_asset_rel is not None and str(req.cover_asset_rel).strip() != "":
                    norm_rel = str(req.cover_asset_rel).replace("\\", "/").strip()
                    if (
                        norm_rel.startswith("/")
                        or ":" in norm_rel
                        or ".." in norm_rel.split("/")
                        or norm_rel.lower().endswith((".db", ".db-wal", ".db-shm", ".vault"))
                    ):
                        raise HTTPException(status_code=400, detail="Invalid cover asset path")
                    pdir = rt.config_store.profile_dir(ctx.profile).resolve()
                    cache_root = (pdir / "cache").resolve()
                    candidate = (pdir / norm_rel).resolve()
                    try:
                        candidate.relative_to(cache_root)
                    except ValueError:
                        raise HTTPException(status_code=400, detail="Cover asset must reside inside profile cache")
                    cover_rel = candidate.relative_to(pdir).as_posix()
                conn.execute(
                    "UPDATE actresses SET cover_asset_rel = ?, cover_source = ?, cover_locked = 1, updated_at = ? WHERE id = ?",
                    (cover_rel, req.cover_source or "manual", now, actress_id),
                )
            if req.add_alias and req.add_alias.strip():
                conn.execute(
                    "INSERT OR IGNORE INTO actress_aliases (actress_id, alias) VALUES (?, ?)",
                    (actress_id, req.add_alias.strip()),
                )
            if req.remove_alias and req.remove_alias.strip():
                conn.execute(
                    "DELETE FROM actress_aliases WHERE actress_id = ? AND alias = ?",
                    (actress_id, req.remove_alias.strip()),
                )
            if req.notes is not None:
                conn.execute("UPDATE actresses SET notes = ?, updated_at = ? WHERE id = ?", (req.notes, now, actress_id))
        return get_actress_detail(actress_id, request, authorization, x_vhotpot_profile, x_vhotpot_epoch)

    @app.get("/api/grouping/calibration/pairs")
    def get_calibration_pairs(
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
        include_named: bool = Query(default=False),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        with db.read() as conn:
            pairs = sample_calibration_pairs(conn, include_named=bool(include_named))
        for pair in pairs:
            pair["crop_a"] = _norm_rel(pair.get("crop_a"))
            pair["crop_b"] = _norm_rel(pair.get("crop_b"))
        return {"profile": ctx.profile, "epoch": ctx.epoch, "pairs": pairs, "thresholds": active_thresholds(rt.config_store, db=db)}

    @app.post("/api/grouping/calibration/label")
    def post_calibration_label(
        req: CalibrationLabelReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        if int(req.video_a) == int(req.video_b):
            raise HTTPException(status_code=400, detail="Cannot label a video against itself")
        db = rt.db_for(ctx.profile)
        with db.read() as conn:
            cnt = int(
                conn.execute(
                    "SELECT COUNT(*) FROM videos WHERE id IN (?, ?)",
                    (int(req.video_a), int(req.video_b)),
                ).fetchone()[0]
            )
        if cnt < 2:
            raise HTTPException(status_code=404, detail="One or both videos not found")
        try:
            with db.tx() as conn:
                saved = save_calibration_label(
                    conn,
                    video_a=req.video_a,
                    video_b=req.video_b,
                    label=req.label,
                    actress_a=req.actress_a,
                    actress_b=req.actress_b,
                    score=req.score,
                    crop_a=req.crop_a,
                    crop_b=req.crop_b,
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"profile": ctx.profile, "epoch": ctx.epoch, "label": saved}

    @app.post("/api/grouping/calibration/sweep")
    def post_calibration_sweep(
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        try:
            job = rt.jobs.submit(
                profile=ctx.profile,
                job_type="calibration_sweep",
                db=db,
                blocking=True,
                exclusive_group="face_scan",
                fn=lambda _cb, cancel: run_threshold_sweep(db=db, config_store=rt.config_store, profile=ctx.profile, cancel_check=cancel),
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        if job.get("status") == "cancelled":
            raise HTTPException(status_code=409, detail="Calibration sweep cancelled")
        if job.get("status") == "failed":
            err = str(job.get("error") or "Calibration sweep failed")
            if "Need at least" in err:
                raise HTTPException(status_code=400, detail=err)
            if "cancelled" in err.lower():
                raise HTTPException(status_code=409, detail=err)
            raise HTTPException(status_code=500, detail=err)
        result = dict(job.get("summary") or {})
        result["profile"] = ctx.profile
        result["epoch"] = ctx.epoch
        return result

    @app.post("/api/grouping/calibration/apply")
    def post_calibration_apply(
        req: CalibrationApplyReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        import math as _math
        for key, raw_val in (req.thresholds or {}).items():
            try:
                fval = float(raw_val)
            except (TypeError, ValueError):
                raise HTTPException(status_code=400, detail=f"Invalid threshold value for {key}")
            if not _math.isfinite(fval) or not (0.20 <= fval <= 0.99):
                raise HTTPException(status_code=400, detail=f"Threshold {key} must be between 0.20 and 0.99")
        applied = apply_recommended_thresholds(rt.config_store, req.thresholds, db=db)
        return {"profile": ctx.profile, "epoch": ctx.epoch, "thresholds": applied}

    @app.post("/api/grouping/calibration/revert")
    def post_calibration_revert(
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        defaults = revert_thresholds(rt.config_store, db=db)
        return {"profile": ctx.profile, "epoch": ctx.epoch, "thresholds": defaults}

    @app.get("/api/actresses/{actress_id}/split-preview")
    def get_actress_split_preview(
        actress_id: int,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        with db.read() as conn:
            try:
                preview = preview_actress_split(conn, actress_id)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc))
        preview["profile"] = ctx.profile
        preview["epoch"] = ctx.epoch
        return preview

    @app.post("/api/actresses/{actress_id}/split")
    def apply_actress_split_endpoint(
        actress_id: int,
        req: ActressSplitApplyReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        try:
            with db.tx() as conn:
                result = apply_split_with_history(
                    conn,
                    actress_id,
                    req.clusters,
                    write_exclusions=bool(req.write_exclusions),
                    filter_male_costars=bool(getattr(rt.config_store.config.ai, "filter_male_costars", True)),
                )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        rt.jobs.publish_event(ctx.profile, "catalogue_refresh", {"action": "split_actress"})
        try:
            sync_index_after_identity_change(db, rt.config_store, ctx.profile, preview_key=rt.preview_key_for(ctx.profile))
        except Exception:
            pass
        result["profile"] = ctx.profile
        result["epoch"] = ctx.epoch
        return result

    @app.post("/api/actresses/{actress_id}/videos/{video_id}/separate")
    def separate_actress_video(
        actress_id: int,
        video_id: int,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        try:
            with db.tx() as conn:
                before = snapshot_identity_state(conn, {actress_id})
                result = separate_video_from_actress(
                    conn,
                    actress_id,
                    video_id,
                    filter_male_costars=bool(getattr(rt.config_store.config.ai, "filter_male_costars", True)),
                )
                record_separation_history(conn, actress_id, before, result, [video_id])
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        rt.jobs.publish_event(ctx.profile, "catalogue_refresh", {"action": "separate_actress_video"})
        try:
            sync_index_after_identity_change(db, rt.config_store, ctx.profile, preview_key=rt.preview_key_for(ctx.profile))
        except Exception:
            pass
        result["profile"] = ctx.profile
        result["epoch"] = ctx.epoch
        return result

    @app.post("/api/actresses/{actress_id}/videos/separate-batch")
    def separate_actress_videos_batch(
        actress_id: int,
        req: SeparateVideosBatchReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        try:
            with db.tx() as conn:
                before = snapshot_identity_state(conn, {actress_id})
                result = separate_videos_from_actress(
                    conn,
                    actress_id,
                    req.video_ids,
                    filter_male_costars=bool(getattr(rt.config_store.config.ai, "filter_male_costars", True)),
                )
                record_separation_history(conn, actress_id, before, result, list(req.video_ids))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        rt.jobs.publish_event(ctx.profile, "catalogue_refresh", {"action": "separate_actress_videos_batch"})
        if int(result.get("removed_count") or 0) > 0:
            try:
                sync_index_after_identity_change(db, rt.config_store, ctx.profile, preview_key=rt.preview_key_for(ctx.profile))
            except Exception:
                pass
        result["profile"] = ctx.profile
        result["epoch"] = ctx.epoch
        return result

    @app.get("/api/actresses/{actress_id}/videos/{video_id}/move-targets")
    def get_actress_move_targets(
        actress_id: int,
        video_id: int,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        with db.read() as conn:
            items = rank_move_targets(conn, actress_id, video_id)
        return {"profile": ctx.profile, "epoch": ctx.epoch, "items": items}

    @app.post("/api/actresses/{actress_id}/videos/flag")
    def flag_actress_videos_endpoint(
        actress_id: int,
        req: ActressVideoFlagReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        try:
            with db.tx() as conn:
                result = flag_actress_videos(
                    conn,
                    actress_id,
                    req.video_ids,
                    (req.action or "").strip(),
                    target_actress_id=req.target_actress_id,
                    new_name=req.new_name,
                    filter_male_costars=bool(getattr(rt.config_store.config.ai, "filter_male_costars", True)),
                )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        rt.jobs.publish_event(ctx.profile, "catalogue_refresh", {"action": "flag_actress_videos"})
        try:
            sync_index_after_identity_change(db, rt.config_store, ctx.profile, preview_key=rt.preview_key_for(ctx.profile))
        except Exception:
            pass
        with db.read() as conn:
            result.update(review_learning_stats(conn))
        result["profile"] = ctx.profile
        result["epoch"] = ctx.epoch
        return result

    @app.post("/api/actresses/{actress_id}/faces/{observation_id}/flag")
    def flag_actress_face_endpoint(
        actress_id: int,
        observation_id: int,
        req: ActressFaceFlagReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        try:
            with db.tx() as conn:
                result = flag_face_observation(
                    conn,
                    actress_id,
                    observation_id,
                    (req.action or "").strip() or "not_this_person",
                    target_actress_id=req.target_actress_id,
                    new_name=req.new_name,
                    filter_male_costars=bool(getattr(rt.config_store.config.ai, "filter_male_costars", True)),
                )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        rt.jobs.publish_event(ctx.profile, "catalogue_refresh", {"action": "flag_actress_face"})
        try:
            sync_index_after_identity_change(db, rt.config_store, ctx.profile, preview_key=rt.preview_key_for(ctx.profile))
        except Exception:
            pass
        with db.read() as conn:
            result.update(review_learning_stats(conn))
        result["profile"] = ctx.profile
        result["epoch"] = ctx.epoch
        return result

    @app.post("/api/actresses/{actress_id}/reference-face")
    async def upload_reference_face(
        actress_id: int,
        request: Request,
        file: UploadFile = File(...),
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        pkey = rt.preview_key_for(ctx.profile)
        with db.read() as conn:
            exists_row = conn.execute("SELECT id, reference_asset_rel FROM actresses WHERE id = ?", (actress_id,)).fetchone()
        if not exists_row:
            raise HTTPException(status_code=404, detail="Actress not found")
        old_ref_rel = exists_row["reference_asset_rel"]
        max_ref_bytes = 20 * 1024 * 1024
        raw = await file.read(max_ref_bytes + 1)
        if len(raw) > max_ref_bytes:
            raise HTTPException(status_code=413, detail="Reference image exceeds 20 MB limit")
        def _process_ref() -> dict[str, Any]:
            bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise HTTPException(status_code=400, detail="Unreadable image file")
            faces = rt.face_engine.detect_faces(bgr, score_threshold=0.55)
            if not faces:
                raise HTTPException(status_code=400, detail="No clear face detected in reference image")
            w600k_emb = None
            ada_emb = None
            fprob = None
            if hasattr(rt.face_engine, "align_and_embed_ensemble"):
                ens = rt.face_engine.align_and_embed_ensemble(bgr, faces[0])
                aligned = ens["aligned_bgr"]
                emb = ens["sface"]
                aux_emb = ens.get("aux_embedding")
                aux_mid = ens.get("aux_model_id")
                w600k_emb = ens.get("w600k")
                ada_emb = ens.get("adaface")
                fprob = ens.get("female_prob")
            elif hasattr(rt.face_engine, "align_and_embed_dual"):
                aligned, emb, aux_emb, aux_mid = rt.face_engine.align_and_embed_dual(bgr, faces[0])
            else:
                aligned, emb = rt.face_engine.align_and_embed(bgr, faces[0])
                aux_emb, aux_mid = None, None
            ok, jpg_buf = cv2.imencode(".jpg", aligned, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if not ok:
                raise HTTPException(status_code=500, detail="Failed to encode reference face")
            crop_dir = rt.config_store.profile_media_dir(ctx.profile, "face_crops")
            fname = f"ref_a{actress_id}_{int(time.time() * 1000)}.jpg"
            written = write_profile_asset(crop_dir / fname, jpg_buf.tobytes(), profile=ctx.profile, preview_key=pkey, aad_label=f"crop:{fname}")
            rel = written.relative_to(rt.config_store.profile_dir(ctx.profile)).as_posix()
            now = time.time()
            with db.tx() as conn:
                if not conn.execute("SELECT 1 FROM actresses WHERE id = ?", (actress_id,)).fetchone():
                    raise HTTPException(status_code=404, detail="Actress no longer exists")
                conn.execute(
                    """
                    UPDATE actresses
                    SET reference_asset_rel = ?, reference_embedding = ?,
                        aux_reference_embedding = ?, aux_reference_model_id = ?,
                        ref_emb_w600k = ?, ref_emb_adaface = ?,
                        female_prob = COALESCE(?, female_prob),
                        cover_asset_rel = CASE WHEN cover_locked = 1 THEN cover_asset_rel ELSE ? END,
                        cover_source = CASE WHEN cover_locked = 1 THEN cover_source ELSE 'reference' END,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        rel,
                        _emb_to_bytes(emb),
                        _emb_to_bytes(aux_emb) if aux_emb is not None else None,
                        aux_mid,
                        _emb_to_bytes(w600k_emb) if w600k_emb is not None else None,
                        _emb_to_bytes(ada_emb) if ada_emb is not None else None,
                        fprob,
                        rel,
                        now,
                        actress_id,
                    ),
                )
            if old_ref_rel and old_ref_rel != rel:
                try:
                    _safe_unlink_profile_asset(rt.config_store, ctx.profile, str(old_ref_rel))
                except Exception:
                    pass
            try:
                sync_index_after_identity_change(db, rt.config_store, ctx.profile, preview_key=pkey)
            except Exception:
                pass
            rt.jobs.publish_event(ctx.profile, "catalogue_refresh", {"action": "reference_face", "actress_id": actress_id})
            return {"actress_id": actress_id, "reference_asset_rel": rel, "secondary_face_model": aux_mid}

        return await asyncio.to_thread(_process_ref)

    @app.post("/api/actresses/merge")
    def manual_merge_actresses(
        req: ActressMergeReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        with db.tx() as conn:
            affected_vids: set[int] = set()
            for r in conn.execute(
                """
                SELECT DISTINCT video_id FROM face_observations WHERE actress_id IN (?, ?)
                UNION
                SELECT id FROM videos WHERE primary_actress_id IN (?, ?)
                """,
                (req.winner_id, req.absorbed_id, req.winner_id, req.absorbed_id),
            ).fetchall():
                if r[0] is not None:
                    affected_vids.add(int(r[0]))
            before = snapshot_identity_state(conn, {int(req.winner_id), int(req.absorbed_id)})
            try:
                res = merge_actress_records(conn, req.winner_id, req.absorbed_id, is_manual=True)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc))
            _recompute_primary_actresses(
                conn,
                filter_male_costars=bool(getattr(rt.config_store.config.ai, "filter_male_costars", True)),
                video_ids=affected_vids if affected_vids else {0},
                actress_ids={int(req.winner_id)},
            )
            if res.get("merged"):
                record_review_history(
                    conn, kind="same", snapshot=before,
                    actress_a=int(req.winner_id), actress_b=int(req.absorbed_id),
                )
        rt.jobs.publish_event(ctx.profile, "catalogue_refresh", {"action": "actress_merge"})
        try:
            sync_index_after_identity_change(db, rt.config_store, ctx.profile, preview_key=rt.preview_key_for(ctx.profile))
        except Exception:
            pass
        return res

    def _apply_manual_video_actress_move(
        conn: Any,
        *,
        video_id: int,
        old_aid: Optional[int],
        new_aid: Optional[int],
        separate_from_current: bool,
        filter_male_costars: bool,
        now: float,
    ) -> None:
        moved_from = old_aid
        conn.execute(
            "UPDATE videos SET primary_actress_id = ?, primary_actress_locked = 1, updated_at = ? WHERE id = ?",
            (new_aid, now, video_id),
        )
        # Selecting a co-star already present changes which person is primary.
        # Relabeling the former primary's faces would train the target on two people.
        target_present = new_aid is not None and conn.execute(
            "SELECT 1 FROM face_observations WHERE video_id = ? AND actress_id = ? "
            "AND eligible_cross_video = 1 AND source_kind != 'reference' LIMIT 1",
            (video_id, new_aid),
        ).fetchone() is not None
        if not target_present and old_aid is not None:
            conn.execute(
                "UPDATE face_observations SET actress_id = ? WHERE video_id = ? AND actress_id = ? AND source_kind != 'reference'",
                (new_aid, video_id, old_aid),
            )
        elif not target_present and new_aid is not None:
            dom = conn.execute(
                """
                SELECT actress_id, COUNT(*) AS cnt
                FROM face_observations
                WHERE video_id = ? AND actress_id IS NOT NULL AND eligible_cross_video = 1 AND source_kind != 'reference'
                GROUP BY actress_id
                ORDER BY cnt DESC, actress_id ASC
                LIMIT 1
                """,
                (video_id,),
            ).fetchone()
            if dom and dom["actress_id"] is not None:
                moved_from = int(dom["actress_id"])
                conn.execute(
                    "UPDATE face_observations SET actress_id = ? WHERE video_id = ? AND actress_id = ? AND source_kind != 'reference'",
                    (new_aid, video_id, moved_from),
                )
            else:
                conn.execute(
                    "UPDATE face_observations SET actress_id = ? WHERE video_id = ? AND actress_id IS NULL AND source_kind != 'reference'",
                    (new_aid, video_id),
                )
        if separate_from_current and moved_from and new_aid and moved_from != new_aid:
            conn.execute(
                "INSERT OR IGNORE INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at) VALUES (?, ?, 'manual_separation', ?, ?)",
                (*_canon_pair(moved_from, new_aid), video_id, now),
            )
        _transfer_frame_exclusions(conn, video_id, None if target_present else moved_from, new_aid, now)
        _recompute_primary_actresses(
            conn,
            filter_male_costars=filter_male_costars,
            video_ids={int(video_id)},
            actress_ids={int(x) for x in (moved_from, new_aid) if x is not None} or None,
        )

    @app.post("/api/videos/{video_id}/move-actress")
    def move_video_to_actress(
        video_id: int,
        req: MoveVideoActressReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        now = time.time()
        with db.tx() as conn:
            vrow = conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (video_id,)).fetchone()
            if not vrow:
                raise HTTPException(status_code=404, detail="Video not found")
            old_aid = vrow["primary_actress_id"]
            new_aid = req.target_actress_id
            if new_aid is not None:
                exists = conn.execute("SELECT id FROM actresses WHERE id = ?", (new_aid,)).fetchone()
                if not exists:
                    raise HTTPException(status_code=404, detail="Target actress not found")
            before = snapshot_video_moves(conn, [video_id], new_aid)
            _apply_manual_video_actress_move(
                conn,
                video_id=video_id,
                old_aid=old_aid,
                new_aid=new_aid,
                separate_from_current=bool(req.separate_from_current),
                filter_male_costars=bool(getattr(rt.config_store.config.ai, "filter_male_costars", True)),
                now=now,
            )
            if old_aid != new_aid:
                record_review_history(
                    conn, kind="move", snapshot=before, actress_a=old_aid, actress_b=new_aid, video_ids=[video_id],
                )
        rt.jobs.publish_event(ctx.profile, "catalogue_refresh", {"action": "move_video_actress"})
        try:
            sync_index_after_identity_change(db, rt.config_store, ctx.profile, preview_key=rt.preview_key_for(ctx.profile))
        except Exception:
            pass
        return {"video_id": video_id, "old_actress_id": old_aid, "primary_actress_id": new_aid, "locked": True}

    @app.post("/api/faces/scan-new")
    def scan_new_faces(
        req: FaceScanReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        pkey = rt.preview_key_for(ctx.profile)
        use_queue = bool(getattr(rt.config_store.config.ai, "enable_face_scan_queue", True))
        try:
            if use_queue:
                with rt._queue_lock:
                    if rt.jobs.has_exclusive_group_job(ctx.profile, "face_scan"):
                        raise HTTPException(status_code=409, detail="Another face scan job is already running for this profile.")
                    with db.tx() as conn:
                        paused_now = is_paused(conn)
                        if paused_now and req.blocking:
                            raise HTTPException(status_code=409, detail="Face Scan queue is paused. Resume it first.")
                        enqueue_scan(conn, scope="new", priority=0)
                    if paused_now:
                        return {"job": None, "paused": True}
                    if not req.blocking:
                        job = rt.jobs.submit(
                            profile=ctx.profile, job_type="face_scan_new", db=db, blocking=False,
                            exclusive_group="face_scan",
                            fn=lambda cb, cancel: rt.drain_face_scan_queue(ctx.profile, cb, cancel),
                        )
                if req.blocking:
                    job = rt.jobs.submit(
                        profile=ctx.profile, job_type="face_scan_new", db=db, blocking=True,
                        exclusive_group="face_scan",
                        fn=lambda cb, cancel: rt.drain_face_scan_queue(ctx.profile, cb, cancel),
                    )
            else:
                job = rt.jobs.submit(
                    profile=ctx.profile, job_type="face_scan_new", db=db, blocking=req.blocking,
                    exclusive_group="face_scan",
                    fn=lambda cb, cancel: run_face_scan_job(
                        db=db, config_store=rt.config_store, face_engine=rt.face_engine,
                        profile=ctx.profile, preview_key=pkey, scope="new",
                        vision_reviewer=rt.vision_reviewer, progress_cb=cb, cancel_check=cancel,
                    ),
                )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        return {"job": job}

    @app.post("/api/faces/scan-folder")
    def scan_folder_faces(
        req: FaceScanReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        if req.source_id is not None:
            with db.read() as conn:
                src_row = conn.execute("SELECT id FROM sources WHERE id = ?", (req.source_id,)).fetchone()
            if not src_row:
                raise HTTPException(status_code=404, detail=f"Source folder {req.source_id} not found")
        pkey = rt.preview_key_for(ctx.profile)
        use_queue = bool(getattr(rt.config_store.config.ai, "enable_face_scan_queue", True))
        try:
            if use_queue:
                with rt._queue_lock:
                    if rt.jobs.has_exclusive_group_job(ctx.profile, "face_scan"):
                        raise HTTPException(status_code=409, detail="Another face scan job is already running for this profile.")
                    with db.tx() as conn:
                        paused_now = is_paused(conn)
                        if paused_now and req.blocking:
                            raise HTTPException(status_code=409, detail="Face Scan queue is paused. Resume it first.")
                        enqueue_scan(conn, scope="folder", source_id=req.source_id, priority=10)
                    if paused_now:
                        return {"job": None, "paused": True}
                    if not req.blocking:
                        job = rt.jobs.submit(
                            profile=ctx.profile, job_type="face_scan_folder", db=db, blocking=False,
                            exclusive_group="face_scan",
                            fn=lambda cb, cancel: rt.drain_face_scan_queue(ctx.profile, cb, cancel),
                        )
                if req.blocking:
                    job = rt.jobs.submit(
                        profile=ctx.profile, job_type="face_scan_folder", db=db, blocking=True,
                        exclusive_group="face_scan",
                        fn=lambda cb, cancel: rt.drain_face_scan_queue(ctx.profile, cb, cancel),
                    )
            else:
                job = rt.jobs.submit(
                    profile=ctx.profile, job_type="face_scan_folder", db=db, blocking=req.blocking,
                    exclusive_group="face_scan",
                    fn=lambda cb, cancel: run_face_scan_job(
                        db=db, config_store=rt.config_store, face_engine=rt.face_engine,
                        profile=ctx.profile, preview_key=pkey, scope="folder", source_id=req.source_id,
                        vision_reviewer=rt.vision_reviewer, progress_cb=cb, cancel_check=cancel,
                    ),
                )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        return {"job": job}

    @app.post("/api/faces/auto-group")
    def run_auto_group_faces(
        req: FaceScanReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        pkey = rt.preview_key_for(ctx.profile)
        try:
            job = rt.jobs.submit(
                profile=ctx.profile, job_type="face_auto_group", db=db, blocking=req.blocking,
                exclusive_group="face_scan",
                fn=lambda cb, cancel: auto_group_saved_faces(
                    db=db, config_store=rt.config_store, profile=ctx.profile,
                    preview_key=pkey, face_engine=rt.face_engine, vision_reviewer=rt.vision_reviewer,
                    progress_cb=cb, cancel_check=cancel,
                ),
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        return {"job": job}

    @app.post("/api/faces/auto-group-incremental")
    def run_auto_group_incremental(
        req: FaceScanReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        pkey = rt.preview_key_for(ctx.profile)
        try:
            job = rt.jobs.submit(
                profile=ctx.profile, job_type="face_auto_group", db=db, blocking=req.blocking,
                exclusive_group="face_scan",
                fn=lambda cb, cancel: incremental_group_saved_faces(
                    db=db, config_store=rt.config_store, profile=ctx.profile,
                    preview_key=pkey, face_engine=rt.face_engine, vision_reviewer=rt.vision_reviewer,
                    progress_cb=cb, cancel_check=cancel, full_regroup=False,
                ),
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        return {"job": job}

    @app.get("/api/grouping/adapter")
    def get_grouping_adapter(
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        with db.read() as conn:
            loaded = load_adapter(conn)
        return {"profile": ctx.profile, "epoch": ctx.epoch, "adapter": loaded.get("status") or {"active": False}}

    @app.post("/api/grouping/adapter/retrain")
    def retrain_grouping_adapter(
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        pkey = rt.preview_key_for(ctx.profile)
        trained = retrain_adapter(db, force=True)
        if not trained["retrained"]:
            raise HTTPException(status_code=409, detail="Feedback changed during training. Retry with the latest decisions.")
        status = trained["status"]
        sync_index_after_identity_change(db, rt.config_store, ctx.profile, preview_key=pkey)
        return {"profile": ctx.profile, "epoch": ctx.epoch, "adapter": status}

    @app.post("/api/grouping/adapter/reset")
    def reset_grouping_adapter(
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        pkey = rt.preview_key_for(ctx.profile)
        with db.tx() as conn:
            status = reset_adapter(conn)
        sync_index_after_identity_change(db, rt.config_store, ctx.profile, preview_key=pkey)
        return {"profile": ctx.profile, "epoch": ctx.epoch, "adapter": status}

    @app.get("/api/faces/scan-queue")
    def get_face_scan_queue(
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        with db.read() as conn:
            status = queue_status(conn)
        status["profile"] = ctx.profile
        status["epoch"] = ctx.epoch
        return status

    @app.post("/api/faces/scan-queue")
    def post_face_scan_queue(
        req: FaceScanReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        if req.source_id is not None:
            with db.read() as conn:
                src_row = conn.execute("SELECT id FROM sources WHERE id = ?", (req.source_id,)).fetchone()
            if not src_row:
                raise HTTPException(status_code=404, detail=f"Source folder {req.source_id} not found")
        scope = "folder" if req.source_id is not None else "new"
        priority = 10 if req.source_id is not None else 0
        job = None
        with rt._queue_lock:
            with db.tx() as conn:
                paused_now = is_paused(conn)
                if paused_now and req.blocking:
                    raise HTTPException(status_code=409, detail="Face Scan queue is paused. Resume it first.")
                item = enqueue_scan(conn, scope=scope, source_id=req.source_id, priority=priority)
            if not paused_now and not req.blocking:
                job = rt.start_queue_drain(ctx.profile, "face_scan_folder" if scope == "folder" else "face_scan_new")
        if not paused_now and req.blocking:
            try:
                job = rt.jobs.submit(
                    profile=ctx.profile, job_type="face_scan_folder" if scope == "folder" else "face_scan_new",
                    db=db, blocking=True, exclusive_group="face_scan",
                    fn=lambda cb, cancel: rt.drain_face_scan_queue(ctx.profile, cb, cancel),
                )
            except RuntimeError:
                job = None
        return {"profile": ctx.profile, "epoch": ctx.epoch, "item": item, "job": job, "paused": paused_now}

    @app.post("/api/faces/scan-queue/{action}")
    def control_face_scan_queue(
        action: str,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        if action not in ("pause", "resume", "cancel"):
            raise HTTPException(status_code=400, detail="action must be pause, resume, or cancel")
        # Stop the active face_scan worker BEFORE marking rows cancelled to avoid finish_item overwriting status.
        if action == "cancel":
            try:
                rt.jobs.cancel_profile_jobs(ctx.profile, wait_timeout=1.0, exclusive_group="face_scan")
            except Exception:
                pass
        try:
            with rt._queue_lock:
                with db.tx() as conn:
                    status = set_queue_control(conn, action)
                if action == "resume" and int(status.get("queued_count") or 0) > 0:
                    rt.start_queue_drain(ctx.profile)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        status["profile"] = ctx.profile
        status["epoch"] = ctx.epoch
        return status

    # ---- Optional Online Performer Lookup ----

    @app.get("/api/actresses/online-lookup/status")
    def online_lookup_status(
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        status = get_lookup_status(rt.db_for(ctx.profile), rt.secret_store_for(ctx.profile))
        status["enable_incremental_grouping"] = bool(getattr(rt.config_store.config.ai, "enable_incremental_grouping", False))
        return status

    @app.post("/api/actresses/online-lookup/settings")
    def online_lookup_settings(
        req: OnlineLookupSettingsReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        vault = rt.secret_store_for(ctx.profile)
        if req.enabled is not None:
            set_online_lookup_enabled(db, req.enabled)
        if req.clear_api_key:
            vault.delete(API_KEY_SECRET_NAME)
        elif req.api_key is not None and req.api_key.strip():
            vault.set(API_KEY_SECRET_NAME, req.api_key.strip())
        return get_lookup_status(db, vault)

    @app.post("/api/actresses/online-lookup/confirm")
    def online_lookup_confirm(
        req: OnlineLookupConfirmReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        try:
            return prepare_lookup_confirmation(db=rt.db_for(ctx.profile), actress_ids=req.actress_ids)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/actresses/online-lookup/run")
    def online_lookup_run(
        req: OnlineLookupRunReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        try:
            return run_online_performer_lookup(
                db=rt.db_for(ctx.profile),
                config_store=rt.config_store,
                secret_store=rt.secret_store_for(ctx.profile),
                profile=ctx.profile,
                preview_key=rt.preview_key_for(ctx.profile),
                actress_id=req.actress_id,
                confirmed=req.confirmed,
                auto_name_if_corroborated=req.auto_name_if_corroborated,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # ---- AI Settings, Model Downloads, Preview & Catalogue Analysis ----

    @app.get("/api/ai/settings")
    def get_ai_settings(
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        ai = rt.config_store.config.ai
        model_dir = rt.config_store.model_dir()
        vision_rt_ok = rt.vision_reviewer.is_runtime_available()
        readiness = rt.registry.check_active_readiness(
            model_id=ai.selected_tagger,
            review_mode=ai.review_mode,
            vision_runtime_available=vision_rt_ok,
        )
        aux_id, _ = rt.face_engine.active_secondary_model_info()
        sec_name_map = {
            "adaface-ir101": "AdaFace IR-101 WebFace12M (512-D)",
            "arcface-w600k": "ArcFace WebFace600K R50 (512-D)",
            "arcface-r100": "ArcFace ResNet-100 (512-D)",
            "clip-vit-b32": "CLIP ViT-B/32 (Bundled)",
        }
        sec_face_info = {
            "id": aux_id or "none",
            "name": sec_name_map.get(aux_id or "", "None"),
            "ready": bool(aux_id),
            "is_upgraded": aux_id in ("adaface-ir101", "arcface-w600k", "arcface-r100"),
        }
        face_stack = (
            rt.face_engine.active_face_stack_info()
            if hasattr(rt.face_engine, "active_face_stack_info")
            else None
        )
        packs = rt.registry.list_packs(review_mode=ai.review_mode)
        hardware = detect_hardware(model_dir)
        mm_pack = next((p for p in packs if p.get("id") == "multi-model-vision"), None)
        profile_thresholds_json = "" if ctx.profile == "superuser" else str(getattr(ai, "grouping_thresholds_json", "") or "")
        try:
            with rt.db_for(ctx.profile).read() as _tconn:
                _trow = _tconn.execute("SELECT value FROM sync_meta WHERE key = 'grouping_thresholds_json'").fetchone()
                if _trow and _trow["value"]:
                    profile_thresholds_json = str(_trow["value"])
        except Exception:
            pass
        hardware["recommended_use_vision_for_faces"] = bool(
            mm_pack
            and mm_pack.get("ready")
            and vision_rt_ok
            and int(hardware.get("max_vram_mb") or 0) >= 10000
        )
        updates_available_count = sum(1 for p in packs if p.get("update_available"))
        interval_sec = max(1, int(getattr(ai, "model_update_check_interval_hours", 24) or 24)) * 3600
        last_check = getattr(ai, "last_model_update_check_at", None)
        auto_check_enabled = bool(getattr(ai, "auto_check_model_updates", True))
        auto_check_due = bool(
            auto_check_enabled and (last_check is None or (time.time() - float(last_check)) >= interval_sec)
        )
        return {
            "profile": ctx.profile,
            "settings": {
                "model_folder": str(model_dir),
                "default_model_folder": str(rt.config_store.default_model_dir),
                "selected_tagger": ai.selected_tagger,
                "combine_adult_with_clip": bool(getattr(ai, "combine_adult_with_clip", True)),
                "review_mode": ai.review_mode,
                "use_vision_for_faces": ai.use_vision_for_faces,
                "prefer_gpu": ai.prefer_gpu,
                "auto_check_model_updates": auto_check_enabled,
                "model_update_check_interval_hours": int(getattr(ai, "model_update_check_interval_hours", 24) or 24),
                "last_model_update_check_at": last_check,
                "face_ensemble_enabled": bool(getattr(ai, "face_ensemble_enabled", True)),
                "filter_male_costars": bool(getattr(ai, "filter_male_costars", True)),
                "hide_male_costar_groups": bool(getattr(ai, "hide_male_costar_groups", False)),
                "enable_rotated_face_detection": bool(getattr(ai, "enable_rotated_face_detection", True)),
                "enable_temporal_tracklets": bool(getattr(ai, "enable_temporal_tracklets", True)),
                "enable_asnorm_graph_clustering": bool(getattr(ai, "enable_asnorm_graph_clustering", True)),
                "enable_folder_assisted_grouping": bool(getattr(ai, "enable_folder_assisted_grouping", True)),
                "enable_exemplar_quality_gate": bool(getattr(ai, "enable_exemplar_quality_gate", True)),
                "enable_scene_aware_sampling": bool(getattr(ai, "enable_scene_aware_sampling", True)),
                "enable_costar_dense_sampling": bool(getattr(ai, "enable_costar_dense_sampling", True)),
                "prefer_512d_backbone": bool(getattr(ai, "prefer_512d_backbone", True)),
                "clustering_mode": str(getattr(ai, "clustering_mode", "legacy_pairwise") or "legacy_pairwise"),
                "grouping_thresholds_json": profile_thresholds_json,
                "enable_body_cues": bool(getattr(ai, "enable_body_cues", True)),
                "enable_grouping_adapter": bool(getattr(ai, "enable_grouping_adapter", True)),
                "enable_multi_prototypes": bool(getattr(ai, "enable_multi_prototypes", True)),
                "enable_incremental_grouping": bool(getattr(ai, "enable_incremental_grouping", False)),
                "enable_face_scan_queue": bool(getattr(ai, "enable_face_scan_queue", True)),
                "enable_hwaccel_frames": bool(getattr(ai, "enable_hwaccel_frames", True)),
                "enable_gpu_batching": bool(getattr(ai, "enable_gpu_batching", True)),
            },
            "secondary_face_model": sec_face_info,
            "face_ensemble_stack": face_stack,
            "vision_runtime_available": vision_rt_ok,
            "installed_models_bytes": compute_installed_models_bytes_cached(model_dir),
            "default_model_folder": str(rt.config_store.default_model_dir),
            "hardware": hardware,
            "packs": packs,
            "downloads": rt.downloads.list_statuses(),
            "active_readiness": readiness,
            "updates_available_count": updates_available_count,
            "auto_check_due": auto_check_due,
            "vocabulary": serialize_vocabulary(),
        }

    @app.put("/api/ai/settings")
    def update_ai_settings(
        req: AISettingsUpdateReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        parsed_th: Optional[dict[str, Any]] = None
        if req.grouping_thresholds_json is not None:
            raw_th = str(req.grouping_thresholds_json).strip()
            if raw_th:
                try:
                    tmp_th = json.loads(raw_th)
                    if not isinstance(tmp_th, dict):
                        raise ValueError("grouping_thresholds_json must be a JSON object")
                    from .grouping_calibration import validate_thresholds_dict
                    parsed_th = validate_thresholds_dict(tmp_th)
                except (ValueError, TypeError) as exc:
                    raise HTTPException(status_code=400, detail=str(exc))
        try:
            rt.config_store.update_ai(
                model_folder=req.model_folder,
                reset_model_folder=req.reset_model_folder,
                selected_tagger=req.selected_tagger,
                combine_adult_with_clip=req.combine_adult_with_clip,
                review_mode=req.review_mode,
                use_vision_for_faces=req.use_vision_for_faces,
                prefer_gpu=req.prefer_gpu,
                auto_check_model_updates=req.auto_check_model_updates,
                model_update_check_interval_hours=req.model_update_check_interval_hours,
                face_ensemble_enabled=req.face_ensemble_enabled,
                filter_male_costars=req.filter_male_costars,
                hide_male_costar_groups=req.hide_male_costar_groups,
                enable_rotated_face_detection=req.enable_rotated_face_detection,
                enable_temporal_tracklets=req.enable_temporal_tracklets,
                enable_asnorm_graph_clustering=req.enable_asnorm_graph_clustering,
                enable_folder_assisted_grouping=req.enable_folder_assisted_grouping,
                enable_exemplar_quality_gate=req.enable_exemplar_quality_gate,
                enable_scene_aware_sampling=req.enable_scene_aware_sampling,
                enable_costar_dense_sampling=req.enable_costar_dense_sampling,
                prefer_512d_backbone=req.prefer_512d_backbone,
                clustering_mode=req.clustering_mode,
                enable_body_cues=req.enable_body_cues,
                enable_grouping_adapter=req.enable_grouping_adapter,
                enable_multi_prototypes=req.enable_multi_prototypes,
                enable_incremental_grouping=req.enable_incremental_grouping,
                enable_face_scan_queue=req.enable_face_scan_queue,
                enable_hwaccel_frames=req.enable_hwaccel_frames,
                enable_gpu_batching=req.enable_gpu_batching,
            )
            if req.grouping_thresholds_json is not None:
                prof_db = rt.db_for(ctx.profile)
                if parsed_th is None:
                    revert_thresholds(rt.config_store, db=prof_db)
                else:
                    apply_recommended_thresholds(rt.config_store, parsed_th, db=prof_db)
        except (ValueError, TypeError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if (
            req.model_folder is not None
            or req.reset_model_folder
            or req.prefer_gpu is not None
            or req.face_ensemble_enabled is not None
        ):
            if hasattr(rt.face_engine, "invalidate_cache"):
                rt.face_engine.invalidate_cache()
            if hasattr(rt.analyzer, "invalidate_cache"):
                rt.analyzer.invalidate_cache()
            invalidate_installed_models_bytes_cache()
            unload_fn = getattr(getattr(rt.vision_reviewer, "backend", None), "unload", None)
            if callable(unload_fn):
                try:
                    unload_fn()
                except Exception:
                    pass
        if req.filter_male_costars is not None:
            fmc = bool(getattr(rt.config_store.config.ai, "filter_male_costars", True))
            with rt.db_for("default").tx() as conn:
                _recompute_primary_actresses(conn, filter_male_costars=fmc)
            rt.jobs.publish_event("default", "catalogue_refresh", {"action": "filter_male_costars"})
            if rt.sessions.get_superuser_keys() is not None:
                try:
                    with rt.db_for("superuser").tx() as conn:
                        _recompute_primary_actresses(conn, filter_male_costars=fmc)
                    rt.jobs.publish_event("superuser", "catalogue_refresh", {"action": "filter_male_costars"})
                except PermissionError:
                    pass
        if req.enable_grouping_adapter is not None or req.prefer_512d_backbone is not None:
            try:
                sync_index_after_identity_change(rt.db_for("default"), rt.config_store, "default")
            except Exception:
                pass
            if rt.sessions.get_superuser_keys() is not None:
                try:
                    sync_index_after_identity_change(
                        rt.db_for("superuser"),
                        rt.config_store,
                        "superuser",
                        preview_key=rt.preview_key_for("superuser"),
                    )
                except (PermissionError, Exception):
                    pass
        if req.hide_male_costar_groups is not None:
            rt.jobs.publish_event("default", "catalogue_refresh", {"action": "hide_male_costar_groups"})
            if rt.sessions.get_superuser_keys() is not None:
                rt.jobs.publish_event("superuser", "catalogue_refresh", {"action": "hide_male_costar_groups"})
        return get_ai_settings(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)

    @app.post("/api/ai/models/check-updates")
    def check_model_updates(
        request: Request,
        req: Optional[ModelUpdateCheckReq] = None,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        return rt.registry.check_for_updates(
            pack_ids=req.pack_ids if req else None,
            scope=req.scope if req else "all",
            http_transport=getattr(rt.downloads, "http_transport", None),
        )

    @app.post("/api/ai/models/apply-updates")
    def apply_model_updates(
        request: Request,
        req: Optional[ModelUpdateCheckReq] = None,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        ai = rt.config_store.config.ai
        packs = rt.registry.list_packs(review_mode=ai.review_mode)
        filter_ids = set(req.pack_ids) if (req and req.pack_ids) else None
        force_dl = bool(req.force) if req else False
        started: list[str] = []
        skipped: list[str] = []
        def _make_dl_cb(prof: str) -> Callable[[dict[str, Any]], None]:
            def _on_dl_update(s: dict[str, Any]) -> None:
                if s.get("state") == "Ready":
                    if hasattr(rt.face_engine, "invalidate_cache"):
                        rt.face_engine.invalidate_cache()
                    if hasattr(rt.analyzer, "invalidate_cache"):
                        rt.analyzer.invalidate_cache()
                    invalidate_installed_models_bytes_cache()
                rt.jobs.publish_event(prof, "download_update", s)
            return _on_dl_update

        dl_cb = _make_dl_cb(ctx.profile)
        for p in packs:
            pid = p["id"]
            if filter_ids is not None and pid not in filter_ids:
                continue
            if p.get("update_available") or force_dl:
                rt.downloads.start_download(
                    pid,
                    blocking=bool(req.blocking) if req else False,
                    force=force_dl,
                    on_update=dl_cb,
                )
                started.append(pid)
            else:
                skipped.append(pid)
        return {"started": started, "skipped": skipped, "count": len(started)}

    @app.post("/api/ai/models/{pack_id}/download")
    def download_model_pack(
        pack_id: str,
        request: Request,
        blocking: bool = False,
        force: bool = False,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        def _on_dl_update(s: dict[str, Any]) -> None:
            if s.get("state") == "Ready":
                if hasattr(rt.face_engine, "invalidate_cache"):
                    rt.face_engine.invalidate_cache()
                if hasattr(rt.analyzer, "invalidate_cache"):
                    rt.analyzer.invalidate_cache()
                invalidate_installed_models_bytes_cache()
            rt.jobs.publish_event(ctx.profile, "download_update", s)
        try:
            st = rt.downloads.start_download(
                pack_id,
                blocking=blocking,
                force=force,
                on_update=_on_dl_update,
            )
            return {"download": st}
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/ai/models/{pack_id}/pause")
    def pause_model_download(
        pack_id: str,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        return {
            "download": rt.downloads.pause(
                pack_id,
                on_update=lambda s: rt.jobs.publish_event(ctx.profile, "download_update", s),
            )
        }

    @app.post("/api/ai/models/{pack_id}/cancel")
    def cancel_model_download(
        pack_id: str,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        return {
            "download": rt.downloads.cancel(
                pack_id,
                on_update=lambda s: rt.jobs.publish_event(ctx.profile, "download_update", s),
            )
        }

    @app.delete("/api/ai/models/{pack_id}")
    def uninstall_model_pack(
        pack_id: str,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        rt.downloads.cancel(pack_id, clean_partials=True)
        try:
            result = rt.registry.uninstall_pack(pack_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        if hasattr(rt.face_engine, "invalidate_cache"):
            rt.face_engine.invalidate_cache()
        if hasattr(rt.analyzer, "invalidate_cache"):
            rt.analyzer.invalidate_cache()
        invalidate_installed_models_bytes_cache()
        if pack_id == "multi-model-vision":
            unload_fn = getattr(getattr(rt.vision_reviewer, "backend", None), "unload", None)
            if callable(unload_fn):
                try:
                    unload_fn()
                except Exception:
                    pass
        rt.jobs.publish_event(ctx.profile, "download_update", rt.downloads.get_status(pack_id))
        return result

    @app.post("/api/ai/model-folder/open")
    def open_model_folder_native(
        request: Request,
        authorization: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        _resolve_ctx(request, authorization, require_pc=True)
        try:
            return open_folder_in_windows_explorer(str(rt.config_store.model_dir()))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get("/api/ai/models/downloads")
    def list_model_downloads(
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        return {"downloads": rt.downloads.list_statuses()}

    @app.post("/api/ai/analysis/preview")
    def preview_catalogue_analysis(
        req: AnalysisPreviewReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        try:
            return rt.analyzer.preview_analysis(
                rt.db_for(ctx.profile),
                scope=req.scope,
                source_id=req.source_id,
                video_ids=req.video_ids,
                include_previously_analyzed=req.include_previously_analyzed,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/ai/analysis/run")
    def run_catalogue_analysis(
        req: AnalysisRunReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        # Validate unified readiness synchronously before queuing!
        try:
            preview = rt.analyzer.preview_analysis(
                db, scope=req.scope, source_id=req.source_id, video_ids=req.video_ids,
                include_previously_analyzed=req.include_previously_analyzed,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if not preview["ready"]:
            raise HTTPException(
                status_code=409,
                detail=f"{preview['model_name']} is not ready: {'; '.join(preview['reasons'])}",
            )
        try:
            job = rt.jobs.submit(
                profile=ctx.profile, job_type="catalogue_analysis", db=db, blocking=req.blocking,
                exclusive_group="catalogue_analysis",
                fn=lambda cb, cancel: rt.analyzer.analyze_catalogue(
                    db, scope=req.scope, source_id=req.source_id, video_ids=req.video_ids,
                    include_previously_analyzed=req.include_previously_analyzed,
                    progress_cb=cb, cancel_check=cancel,
                ),
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        return {"job": job}

    # ---- Duplicates & File Actions ----

    @app.get("/api/duplicates")
    def get_duplicates(
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        return find_duplicate_groups(rt.db_for(ctx.profile))

    @app.post("/api/duplicates/index")
    def run_duplicate_index(
        req: ScanReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        try:
            job = rt.jobs.submit(
                profile=ctx.profile, job_type="duplicate_index", db=db, blocking=req.blocking,
                exclusive_group="duplicate_index",
                fn=lambda cb, cancel: index_duplicates(db, progress_cb=cb, cancel_check=cancel),
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        return {"job": job}

    @app.post("/api/files/show-in-explorer")
    def api_show_in_explorer(
        req: ExplorerRevealReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        _resolve_ctx(request, authorization, require_pc=True)
        try:
            return show_in_windows_explorer(req.path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/files/delete-video")
    def api_delete_video(
        req: DeleteVideoReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        try:
            res = delete_video(
                db=db,
                config_store=rt.config_store,
                video_id=req.video_id,
                delete_original_file=req.delete_original_file,
                permanent=req.permanent,
                confirmed=req.confirmed,
            )
            rt.jobs.publish_event(ctx.profile, "catalogue_refresh", {"action": "delete_video", "video_id": req.video_id})
            return res
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except (FileNotFoundError, OSError, RuntimeError) as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.post("/api/files/delete-folder")
    def api_delete_folder(
        req: DeleteFolderReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        db = rt.db_for(ctx.profile)
        try:
            res = delete_folder(
                db=db,
                config_store=rt.config_store,
                source_id=req.source_id,
                folder_path=req.folder_path,
                delete_original_files=req.delete_original_files,
                permanent=req.permanent,
                confirmed=req.confirmed,
            )
            rt.jobs.publish_event(ctx.profile, "catalogue_refresh", {"action": "delete_folder"})
            return res
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except (FileNotFoundError, OSError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    # ---- Companion Admin (PC-only) & Companion Pairing / Login / Session ----

    @app.get("/api/companion/settings")
    def get_companion_settings(request: Request, authorization: Optional[str] = Header(default=None)) -> dict[str, Any]:
        _resolve_ctx(request, authorization, require_pc=True)
        return {"remote": rt.lan_server.status(), "devices": rt.sessions.list_devices()}

    @app.put("/api/companion/settings")
    def update_companion_settings(
        req: CompanionSettingsReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        _resolve_ctx(request, authorization, require_pc=True)
        if req.port is not None and not (1 <= int(req.port) <= 65534):
            raise HTTPException(status_code=400, detail="HTTPS port must be between 1 and 65534.")
        need_restart = any(
            v is not None for v in (req.bind_host, req.port, req.allow_insecure_http_stream, req.bonjour_name)
        )
        rt.config_store.update_remote(
            enabled=req.enabled,
            bind_host=req.bind_host,
            adapter_name=req.adapter_name,
            port=req.port,
            allow_insecure_http_stream=req.allow_insecure_http_stream,
            minimize_to_tray=req.minimize_to_tray,
            bonjour_name=req.bonjour_name,
        )
        cur_enabled = rt.config_store.config.remote.enabled
        if not cur_enabled:
            rt.jobs.close_subscribers(source="companion")
            rt.lan_server.stop(preserve_preference=True)
            rt.sessions.clear_all_companion_sessions()
            _cleanup_locked_superuser()
        elif need_restart or not rt.lan_server.status()["running"]:
            rt.jobs.close_subscribers(source="companion")
            rt.lan_server.stop(preserve_preference=True)
            rt.lan_server.start()
        return {"remote": rt.lan_server.status(), "devices": rt.sessions.list_devices()}

    @app.get("/api/companion/firewall")
    def get_companion_firewall(request: Request, authorization: Optional[str] = Header(default=None)) -> dict[str, Any]:
        _resolve_ctx(request, authorization, require_pc=True)
        st = rt.lan_server.status()
        return check_windows_firewall_rule(int(st["active_port"]), st.get("http_compat_port"))

    @app.post("/api/companion/firewall/allow")
    def allow_companion_firewall(request: Request, authorization: Optional[str] = Header(default=None)) -> dict[str, Any]:
        _resolve_ctx(request, authorization, require_pc=True)
        st = rt.lan_server.status()
        return request_windows_firewall_allow(int(st["active_port"]), st.get("http_compat_port"))

    @app.post("/api/companion/credentials")
    def set_companion_credentials(
        req: CompanionCredsReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        _resolve_ctx(request, authorization, require_pc=True)
        username = req.username.strip()
        if not username or len(req.password) < 6:
            raise HTTPException(status_code=400, detail="Username required and password must be at least 6 characters.")
        rt.config_store.update_remote(username=username, password_hash=hash_login_password(req.password))
        return {"remote": rt.lan_server.status()}

    @app.post("/api/companion/pair/start")
    def start_companion_pairing(request: Request, authorization: Optional[str] = Header(default=None)) -> dict[str, Any]:
        _resolve_ctx(request, authorization, require_pc=True)
        st = rt.lan_server.status()
        if not st["running"]:
            rt.config_store.update_remote(enabled=True)
            st = rt.lan_server.start()
            if not st["running"]:
                raise HTTPException(
                    status_code=409,
                    detail=st.get("last_error") or "Enable remote access on a valid LAN adapter/port before pairing.",
                )
        offer = rt.sessions.create_pairing_offer(
            host=st["active_host"],
            port=st["active_port"],
            bonjour_name=st["bonjour_name"],
            cert_sha256=st["cert_sha256"],
            spki_sha256=st["spki_sha256"],
        )
        # Render QR PNG locally as data URL
        qr = qrcode.QRCode(border=2, box_size=6)
        qr.add_data(offer["pairing_link"])
        qr.make(fit=True)
        img = qr.make_image(fill_color="#0B132B", back_color="#F8FAFF")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        offer["qr_data_url"] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        return {"pairing": offer}

    @app.get("/api/companion/devices")
    def get_companion_devices(request: Request, authorization: Optional[str] = Header(default=None)) -> dict[str, Any]:
        _resolve_ctx(request, authorization, require_pc=True)
        return {"devices": rt.sessions.list_devices()}

    @app.post("/api/companion/devices/{device_id}/revoke")
    def revoke_companion_device(
        device_id: str,
        request: Request,
        authorization: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        _resolve_ctx(request, authorization, require_pc=True)
        try:
            rt.jobs.close_subscribers(device_id=device_id)
            dev = rt.sessions.revoke_device(device_id)
            _cleanup_locked_superuser()
            return {"device": dev, "devices": rt.sessions.list_devices()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/companion/devices/{device_id}/forget")
    def forget_companion_device(
        device_id: str,
        request: Request,
        authorization: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        _resolve_ctx(request, authorization, require_pc=True)
        try:
            dev = rt.sessions.forget_device(device_id)
            return {"device": dev, "devices": rt.sessions.list_devices()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.post("/api/companion/devices/forget-revoked")
    def forget_revoked_companion_devices(
        request: Request,
        authorization: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        _resolve_ctx(request, authorization, require_pc=True)
        forgotten = rt.sessions.forget_revoked_devices()
        return {"forgotten": forgotten, "devices": rt.sessions.list_devices()}

    @app.post("/api/companion/pair/complete")
    def complete_companion_pairing(req: CompanionPairCompleteReq) -> dict[str, Any]:
        try:
            res = rt.sessions.complete_pairing(
                pairing_token=req.token,
                device_name=req.device_name,
                device_model=req.device_model,
                platform=req.platform,
            )
            st = rt.lan_server.status()
            cfg = rt.config_store.config.remote
            res["cert_sha256"] = st["cert_sha256"]
            res["spki_sha256"] = st["spki_sha256"]
            res["bonjour_name"] = st["bonjour_name"]
            res["configured_username"] = cfg.username or None
            res["credentials_configured"] = bool(cfg.username and cfg.password_hash)
            return res
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc))

    @app.post("/api/companion/login")
    def companion_login(req: CompanionLoginReq) -> dict[str, Any]:
        cfg = rt.config_store.config.remote
        if not cfg.username or not cfg.password_hash:
            raise HTTPException(status_code=400, detail="Companion username and password are not set on the PC.")
        try:
            rt.sessions.verify_device_receipt(req.device_id, req.device_secret)
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc))
        rate_key = f"login:{req.device_id}"
        retry_after = rt.sessions.check_auth_rate_limit(rate_key)
        if retry_after > 0:
            raise HTTPException(
                status_code=429,
                detail=f"Too many failed sign-in attempts. Try again in {retry_after} seconds.",
                headers={"Retry-After": str(retry_after)},
            )
        if req.username.strip() != cfg.username or not verify_login_password(req.password, cfg.password_hash):
            cooldown = rt.sessions.record_auth_failure(rate_key)
            if cooldown > 0:
                raise HTTPException(
                    status_code=429,
                    detail=f"Invalid companion username or password. Too many attempts — try again in {cooldown} seconds.",
                    headers={"Retry-After": str(cooldown)},
                )
            raise HTTPException(status_code=401, detail="Invalid companion username or password.")
        rt.sessions.reset_auth_failures(rate_key)
        sess = rt.sessions.create_companion_session(req.device_id, req.username.strip())
        _cleanup_locked_superuser()
        return {
            "token": sess.token,
            "session_id": sess.session_id,
            "profile": sess.profile,
            "epoch": sess.epoch,
            "superuser_initialized": rt.config_store.config.superuser.initialized,
            "superuser_unlocked": sess.superuser_unlocked,
        }

    @app.post("/api/companion/logout")
    def companion_logout(authorization: Optional[str] = Header(default=None)) -> dict[str, Any]:
        if authorization and authorization.lower().startswith("bearer "):
            tok = authorization[7:].strip()
            try:
                sess, _ = rt.sessions.get_companion_session(tok)
                rt.jobs.close_subscribers(session_id=sess.session_id)
            except PermissionError:
                pass
            rt.sessions.sign_out_companion(tok)
            _cleanup_locked_superuser()
        return {"signed_out": True}

    @app.get("/api/companion/session")
    def companion_session_status(authorization: Optional[str] = Header(default=None)) -> dict[str, Any]:
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(status_code=401, detail="Missing session token")
        try:
            sess, _ = rt.sessions.get_companion_session(authorization[7:].strip())
            return {
                "valid": True,
                "session_id": sess.session_id,
                "device_id": sess.device_id,
                "profile": sess.profile,
                "epoch": sess.epoch,
                "superuser_unlocked": sess.superuser_unlocked,
                "superuser_initialized": rt.config_store.config.superuser.initialized,
            }
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc))

    # ---- HLS Streaming, External Player Handoff, & Original Video Share ----

    @app.post("/api/videos/{video_id}/stream-url")
    def create_video_stream_url(
        video_id: int,
        req: StreamUrlReq,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        quality = req.quality if req.quality in ("auto", "720p", "1080p", "native") else "auto"
        db = rt.db_for(ctx.profile)
        with db.read() as conn:
            row = conn.execute(
                "SELECT id, title, path, ext, width, height, duration, size_bytes, mtime_ns, quick_hash, bitrate, video_codec, audio_codec FROM videos WHERE id = ? AND probe_status = 'ok' AND is_missing = 0",
                (video_id,),
            ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Video not found")
        if not Path(row["path"]).is_file():
            raise HTTPException(status_code=409, detail="Original video drive is offline or file unavailable.")

        cfg = rt.config_store.config.remote
        if req.use_insecure_http and not cfg.allow_insecure_http_stream:
            raise HTTPException(
                status_code=403,
                detail="Unencrypted HTTP streaming is disabled. Enable it explicitly in PC Companion settings first.",
            )

        neg = rt.stream_cache.negotiate_stream_profile(
            requested_codec=req.codec,
            supported_codecs=req.supported_codecs,
            requested_container=req.container,
            src_video_codec=str(row["video_codec"] or ""),
            src_audio_codec=str(row["audio_codec"] or ""),
            src_ext=str(row["ext"] or ""),
            quality=quality,
            force_hls=bool(req.force_hls),
        )
        eff_codec = neg["codec"]
        eff_container = neg["container"]
        direct_play = bool(neg["direct_play"]) and not req.for_share

        dur_val = float(row["duration"] or 120.0)
        ttl_sec = max(3600, min(21600, int(dur_val * 2.5)))
        st = rt.sessions.issue_stream_token(
            ctx,
            video_id=video_id,
            quality=quality,
            codec=eff_codec,
            container=eff_container,
            direct_play=direct_play,
            ttl_seconds=ttl_sec,
            max_ttl_seconds=max(ttl_sec, 21600),
        )
        lan = rt.lan_server.status()
        stream_host = lan["active_host"]
        raw_host_hdr = (request.headers.get("host") or "").strip()
        if raw_host_hdr:
            # Handle IPv4/hostname with optional :port or bracketed [IPv6]:port
            if raw_host_hdr.startswith("["):
                cand = raw_host_hdr[1:].split("]", 1)[0]
            else:
                cand = raw_host_hdr.rsplit(":", 1)[0]
            try:
                ip_obj = ipaddress.ip_address(cand)
                if not ip_obj.is_loopback and not ip_obj.is_unspecified:
                    stream_host = f"[{cand}]" if ip_obj.version == 6 else cand
            except ValueError:
                if cand and cand.lower() not in ("localhost", "0.0.0.0") and not any(ch.isspace() or ch == "/" for ch in cand):
                    stream_host = cand
        if req.use_insecure_http and lan.get("http_compat_port"):
            base_url = f"http://{stream_host}:{lan['http_compat_port']}"
        elif lan["running"]:
            base_url = f"https://{stream_host}:{lan['active_port']}"
        else:
            base_url = str(request.base_url).rstrip("/")

        master_url = f"{base_url}/api/stream/{st.token}/master.m3u8"
        share_url = f"{base_url}/api/stream/{st.token}/original"
        direct_url = f"{base_url}/api/stream/{st.token}/direct" if direct_play else None
        handoff = build_external_player_handoff(master_url, row["title"])
        src_br = int(row["bitrate"]) if row["bitrate"] else None
        avail_quals = available_qualities_for_video(
            int(row["width"] or 1280),
            int(row["height"] or 720),
            codec=eff_codec,
            src_bitrate_bps=src_br,
        )
        # On LAN Wi-Fi, Auto typically selects the highest rendition; skip prewarm for Share or Direct Play!
        if not req.for_share and not direct_play:
            warm_q = quality if quality in ("720p", "1080p", "native") else (avail_quals[-1]["id"] if avail_quals else "native")
            sig = f"{row['size_bytes']}:{row['mtime_ns']}:{row['quick_hash']}"
            rt.stream_cache.prewarm_segment_async(
                video_id=int(row["id"]),
                video_path=Path(row["path"]),
                video_sig=sig,
                duration=dur_val,
                src_w=int(row["width"] or 1280),
                src_h=int(row["height"] or 720),
                quality=warm_q,
                segment_index=0,
                codec=eff_codec,
                container=eff_container,
                profile=ctx.profile,
                src_bitrate_bps=src_br,
            )

        return {
            "stream_token": st.token,
            "expires_at": st.expires_at,
            "quality": quality,
            "codec": eff_codec,
            "container": eff_container,
            "direct_play": direct_play,
            "force_hls": bool(req.force_hls),
            "direct_play_url": direct_url,
            "hw_encoders": neg["hw_encoders"],
            "available_qualities": avail_quals,
            "encrypted": base_url.startswith("https://"),
            "master_m3u8_url": master_url,
            "share_original_url": share_url,
            "handoff": handoff,
            "size_bytes": int(row["size_bytes"]),
        }

    @app.post("/api/stream/{stream_token}/revoke")
    def revoke_stream_url(
        stream_token: str,
        request: Request,
        authorization: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        _resolve_ctx(request, authorization)
        return {"revoked": rt.sessions.revoke_stream_token(stream_token)}

    @app.api_route("/api/stream/{stream_token}/master.m3u8", methods=["GET", "HEAD"])
    def hls_master_playlist(stream_token: str) -> Response:
        try:
            st = rt.sessions.validate_stream_token(stream_token)
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc))
        db = _stream_db_or_401(rt, st.profile)
        with db.read() as conn:
            row = conn.execute("SELECT width, height, audio_codec, bitrate FROM videos WHERE id = ?", (st.video_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Video not found")
        body = build_master_playlist(
            stream_token,
            int(row["width"] or 1280),
            int(row["height"] or 720),
            st.quality,
            has_audio=bool(row["audio_codec"]),
            codec=st.codec,
            container=st.container,
            src_bitrate_bps=int(row["bitrate"]) if row["bitrate"] else None,
        )
        return PlainTextResponse(body, media_type="application/vnd.apple.mpegurl", headers={"Cache-Control": "no-store"})

    @app.api_route("/api/stream/{stream_token}/variant/{quality}.m3u8", methods=["GET", "HEAD"])
    def hls_variant_playlist(stream_token: str, quality: str) -> Response:
        if quality not in ("720p", "1080p", "native"):
            raise HTTPException(status_code=400, detail="Unsupported quality")
        try:
            st = rt.sessions.validate_stream_token(stream_token)
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc))
        db = _stream_db_or_401(rt, st.profile)
        with db.read() as conn:
            row = conn.execute("SELECT duration FROM videos WHERE id = ?", (st.video_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Video not found")
        body = build_variant_playlist(
            float(row["duration"] or 120.0),
            quality,
            token=stream_token,
            container=st.container,
        )
        return PlainTextResponse(body, media_type="application/vnd.apple.mpegurl", headers={"Cache-Control": "no-store"})

    @app.api_route("/api/stream/{stream_token}/init/{quality}/init.mp4", methods=["GET", "HEAD"])
    def hls_fmp4_init(stream_token: str, quality: str) -> Response:
        if quality not in ("720p", "1080p", "native"):
            raise HTTPException(status_code=400, detail="Unsupported quality")
        try:
            st = rt.sessions.validate_stream_token(stream_token)
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc))
        db = _stream_db_or_401(rt, st.profile)
        with db.read() as conn:
            row = conn.execute(
                "SELECT id, path, size_bytes, mtime_ns, quick_hash, duration, width, height, bitrate FROM videos WHERE id = ?",
                (st.video_id,),
            ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Video not found")
        sig = f"{row['size_bytes']}:{row['mtime_ns']}:{row['quick_hash']}"
        try:
            init_path = rt.stream_cache.get_or_build_init(
                video_id=int(row["id"]),
                video_path=Path(row["path"]),
                video_sig=sig,
                duration=float(row["duration"] or 120.0),
                src_w=int(row["width"] or 1280),
                src_h=int(row["height"] or 720),
                quality=quality,
                codec=st.codec,
                profile=st.profile,
                src_bitrate_bps=int(row["bitrate"]) if row["bitrate"] else None,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))
        return FileResponse(init_path, media_type="video/mp4", headers={"Cache-Control": "no-store"})

    @app.api_route("/api/stream/{stream_token}/segment/{quality}/{seg_index}.m4s", methods=["GET", "HEAD"])
    def hls_fmp4_segment(stream_token: str, quality: str, seg_index: int) -> Response:
        if quality not in ("720p", "1080p", "native"):
            raise HTTPException(status_code=400, detail="Unsupported quality")
        try:
            st = rt.sessions.validate_stream_token(stream_token)
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc))
        db = _stream_db_or_401(rt, st.profile)
        with db.read() as conn:
            row = conn.execute(
                "SELECT id, path, size_bytes, mtime_ns, quick_hash, duration, width, height, bitrate FROM videos WHERE id = ?",
                (st.video_id,),
            ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Video not found")
        sig = f"{row['size_bytes']}:{row['mtime_ns']}:{row['quick_hash']}"
        dur_val = float(row["duration"] or 120.0)
        src_br = int(row["bitrate"]) if row["bitrate"] else None
        try:
            seg_path = rt.stream_cache.get_or_build_segment(
                video_id=int(row["id"]),
                video_path=Path(row["path"]),
                video_sig=sig,
                duration=dur_val,
                src_w=int(row["width"] or 1280),
                src_h=int(row["height"] or 720),
                quality=quality,
                segment_index=seg_index,
                codec=st.codec,
                container="fmp4",
                profile=st.profile,
                src_bitrate_bps=src_br,
            )
        except IndexError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))
        # Lookahead prewarm so continuous playback stays ahead of AVPlayer
        prewarm_step = rt.stream_cache.fmp4_batch_step(st.codec)
        rt.stream_cache.prewarm_segment_async(
            video_id=int(row["id"]),
            video_path=Path(row["path"]),
            video_sig=sig,
            duration=dur_val,
            src_w=int(row["width"] or 1280),
            src_h=int(row["height"] or 720),
            quality=quality,
            segment_index=seg_index + prewarm_step,
            codec=st.codec,
            container="fmp4",
            profile=st.profile,
            src_bitrate_bps=src_br,
        )
        return FileResponse(seg_path, media_type="video/iso.segment", headers={"Cache-Control": "no-store"})

    @app.api_route("/api/stream/{stream_token}/segment/{quality}/{seg_index}.ts", methods=["GET", "HEAD"])
    def hls_segment(stream_token: str, quality: str, seg_index: int) -> Response:
        if quality not in ("720p", "1080p", "native"):
            raise HTTPException(status_code=400, detail="Unsupported quality")
        try:
            st = rt.sessions.validate_stream_token(stream_token)
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc))
        db = _stream_db_or_401(rt, st.profile)
        with db.read() as conn:
            row = conn.execute(
                "SELECT id, path, size_bytes, mtime_ns, quick_hash, duration, width, height, bitrate FROM videos WHERE id = ?",
                (st.video_id,),
            ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Video not found")
        sig = f"{row['size_bytes']}:{row['mtime_ns']}:{row['quick_hash']}"
        dur_val = float(row["duration"] or 120.0)
        src_br = int(row["bitrate"]) if row["bitrate"] else None
        try:
            seg_path = rt.stream_cache.get_or_build_segment(
                video_id=int(row["id"]),
                video_path=Path(row["path"]),
                video_sig=sig,
                duration=dur_val,
                src_w=int(row["width"] or 1280),
                src_h=int(row["height"] or 720),
                quality=quality,
                segment_index=seg_index,
                codec="h264",
                container="ts",
                profile=st.profile,
                src_bitrate_bps=src_br,
            )
        except IndexError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))
        rt.stream_cache.prewarm_segment_async(
            video_id=int(row["id"]),
            video_path=Path(row["path"]),
            video_sig=sig,
            duration=dur_val,
            src_w=int(row["width"] or 1280),
            src_h=int(row["height"] or 720),
            quality=quality,
            segment_index=seg_index + 1,
            codec="h264",
            container="ts",
            profile=st.profile,
            src_bitrate_bps=src_br,
        )
        return FileResponse(seg_path, media_type="video/mp2t", headers={"Cache-Control": "no-store"})

    @app.api_route("/api/stream/{stream_token}/direct", methods=["GET", "HEAD"])
    def stream_direct_play(stream_token: str) -> Response:
        """Serve an iOS-native MP4/M4V/MOV directly with HTTP Range seeking and zero transcode."""
        try:
            st = rt.sessions.validate_stream_token(stream_token)
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc))
        db = _stream_db_or_401(rt, st.profile)
        with db.read() as conn:
            row = conn.execute("SELECT path, filename FROM videos WHERE id = ?", (st.video_id,)).fetchone()
        if not row or not Path(row["path"]).is_file():
            raise HTTPException(status_code=404, detail="Original file not found")
        fpath = Path(row["path"])
        media_type = mimetypes.guess_type(fpath.name)[0] or "video/mp4"
        return FileResponse(
            fpath,
            media_type=media_type,
            headers={"Cache-Control": "no-store", "Accept-Ranges": "bytes"},
        )

    @app.api_route("/api/stream/{stream_token}/original", methods=["GET", "HEAD"])
    def stream_original_for_share(stream_token: str) -> Response:
        """Download the original video file for iOS Share sheet (distinct from HLS stream handoff)."""
        try:
            st = rt.sessions.validate_stream_token(stream_token)
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc))
        db = _stream_db_or_401(rt, st.profile)
        with db.read() as conn:
            row = conn.execute("SELECT path, filename FROM videos WHERE id = ?", (st.video_id,)).fetchone()
        if not row or not Path(row["path"]).is_file():
            raise HTTPException(status_code=404, detail="Original file not found")
        fpath = Path(row["path"])
        media_type = mimetypes.guess_type(fpath.name)[0] or "application/octet-stream"
        return FileResponse(
            fpath,
            filename=row["filename"],
            media_type=media_type,
            headers={"Cache-Control": "no-store"},
        )

    # ---- Jobs & SSE Live Event Stream ----

    @app.get("/api/jobs")
    def get_jobs(
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        return {"profile": ctx.profile, "epoch": ctx.epoch, "jobs": rt.jobs.list_jobs(ctx.profile, rt.db_for(ctx.profile))}

    @app.get("/api/jobs/{job_id}")
    def get_job(
        job_id: str,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        rec = rt.jobs.get(job_id, ctx.profile, rt.db_for(ctx.profile))
        if not rec:
            raise HTTPException(status_code=404, detail="Job not found")
        return {"job": rec}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(
        job_id: str,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        return {"cancelled": rt.jobs.cancel(job_id, ctx.profile, db=rt.db_for(ctx.profile))}

    @app.post("/api/jobs/clear")
    @app.delete("/api/jobs")
    def clear_jobs(
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        return rt.jobs.clear_jobs(ctx.profile, rt.db_for(ctx.profile))

    @app.delete("/api/jobs/{job_id}")
    def dismiss_job(
        job_id: str,
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        ctx = _resolve_ctx(request, authorization, x_vhotpot_profile, x_vhotpot_epoch)
        try:
            return rt.jobs.clear_jobs(ctx.profile, rt.db_for(ctx.profile), job_id=job_id)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.get("/api/events")
    async def sse_events(
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_vhotpot_profile: Optional[str] = Header(default=None),
        x_vhotpot_epoch: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
        profile: Optional[str] = Query(default=None),
        epoch: Optional[str] = Query(default=None),
    ) -> StreamingResponse:
        auth_hdr = authorization or (f"Bearer {token}" if token else None)
        ctx = _resolve_ctx(request, auth_hdr, x_vhotpot_profile or profile, x_vhotpot_epoch or epoch)
        sub = rt.jobs.subscribe(
            ctx.profile,
            source=ctx.source,
            session_id=ctx.session_id,
            device_id=ctx.device_id,
            epoch=ctx.epoch,
        )

        async def _gen():
            last_ping = time.monotonic()
            last_check = time.monotonic()
            try:
                yield f"event: connected\ndata: {json.dumps({'profile': ctx.profile, 'epoch': ctx.epoch})}\n\n"
                while not sub.closed.is_set():
                    if await request.is_disconnected():
                        break
                    now_m = time.monotonic()
                    if (now_m - last_check) >= 1.5:
                        last_check = now_m
                        try:
                            _resolve_ctx(request, auth_hdr, ctx.profile, str(ctx.epoch))
                        except HTTPException:
                            break
                    try:
                        msg = sub.queue.get_nowait()
                        if msg is None:
                            break
                        yield f"event: {msg['event']}\ndata: {json.dumps(msg)}\n\n"
                        last_ping = now_m
                    except queue.Empty:
                        if (now_m - last_ping) >= 15.0:
                            last_ping = now_m
                            yield ": keepalive\n\n"
                        await asyncio.sleep(0.25)
            finally:
                rt.jobs.unsubscribe(sub)

        return StreamingResponse(_gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    return app
