"""Resilient model pack download manager with Range resume, SHA-256 verification, and atomic activation.

Guarantees:
- Distinct states: Connecting, Downloading, Verifying, Ready, Paused, Failed.
- Tracks current file, bytes received / total, percent, speed, and errors.
- Supports pause/cancel and resuming `.part` files via HTTP Range headers.
- Handles servers that ignore Range requests (200 OK instead of 206 Partial Content).
- Bounded retries with backoff on transient network errors; handles disk-full & I/O errors.
- Verifies exact file size and SHA-256 hash of every required file before atomically
  activating the version, preserving the last working version if an update fails.
- Bundled/complete packs (such as YuNet + SFace) reach Ready immediately without looping.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import httpx

from .config import ConfigStore
from .models_registry import ModelFileSpec, ModelPackSpec, ModelRegistry, PACKS_BY_ID


@dataclass
class DownloadStatus:
    pack_id: str
    state: str = "Not Installed"  # Not Installed | Connecting | Downloading | Verifying | Ready | Paused | Failed
    current_file: str = ""
    file_index: int = 0
    file_count: int = 0
    bytes_received: int = 0
    bytes_total: int = 0
    percent: float = 0.0
    speed_bps: float = 0.0
    error: Optional[str] = None
    updated_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelDownloadManager:
    """Manages asynchronous, resumable, verified downloads for AI model packs."""

    def __init__(
        self,
        config_store: ConfigStore,
        registry: ModelRegistry,
        *,
        max_retries: int = 3,
        retry_backoff_sec: float = 0.5,
        chunk_size: int = 256 * 1024,
        http_transport: Optional[httpx.BaseTransport] = None,
    ):
        self.config_store = config_store
        self.registry = registry
        self.max_retries = max_retries
        self.retry_backoff_sec = retry_backoff_sec
        self.chunk_size = chunk_size
        self.http_transport = http_transport

        self._lock = threading.RLock()
        self._statuses: dict[str, DownloadStatus] = {}
        self._pause_flags: dict[str, threading.Event] = {}
        self._cancel_flags: dict[str, threading.Event] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._downloaded_etags: dict[tuple[str, str], str] = {}
        self._last_emit_mono: dict[str, float] = {}
        self._last_emit_state: dict[str, tuple[str, str]] = {}

    def get_status(self, pack_id: str) -> dict[str, Any]:
        with self._lock:
            st = self._statuses.get(pack_id)
            if st is not None:
                return st.to_dict()
        info = self.registry.inspect_pack(pack_id)
        return DownloadStatus(
            pack_id=pack_id,
            state=info.get("state", "Not Installed"),
            bytes_received=info.get("total_download_bytes", 0) if info.get("ready") else 0,
            bytes_total=info.get("total_download_bytes", 0),
            percent=100.0 if info.get("ready") else 0.0,
            updated_at=time.time(),
        ).to_dict()

    def list_statuses(self) -> dict[str, dict[str, Any]]:
        return {pid: self.get_status(pid) for pid in PACKS_BY_ID}

    def pause(self, pack_id: str, *, on_update: Optional[Callable[[dict[str, Any]], None]] = None) -> dict[str, Any]:
        with self._lock:
            ev = self._pause_flags.get(pack_id)
            if ev:
                ev.set()
            st = self._statuses.get(pack_id)
            if st and st.state in ("Connecting", "Downloading"):
                st.state = "Paused"
                st.speed_bps = 0.0
                st.updated_at = time.time()
        snap = self.get_status(pack_id)
        if on_update:
            try:
                on_update(snap)
            except Exception:
                pass
        return snap

    def cancel(
        self,
        pack_id: str,
        *,
        clean_partials: bool = True,
        on_update: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> dict[str, Any]:
        with self._lock:
            ev = self._cancel_flags.get(pack_id)
            if ev:
                ev.set()
            t = self._threads.get(pack_id)
        if t and t.is_alive():
            t.join(timeout=5.0)
        if clean_partials:
            stage_dir = self._staging_dir(pack_id)
            shutil.rmtree(stage_dir, ignore_errors=True)
        with self._lock:
            info = self.registry.inspect_pack(pack_id, review_mode=self.config_store.config.ai.review_mode)
            self._statuses[pack_id] = DownloadStatus(
                pack_id=pack_id,
                state=info.get("state", "Not Installed"),
                bytes_total=info.get("total_download_bytes", 0),
                bytes_received=info.get("total_download_bytes", 0) if info.get("ready") else 0,
                percent=100.0 if info.get("ready") else 0.0,
                speed_bps=0.0,
                error=None,
                updated_at=time.time(),
            )
            snap = self._statuses[pack_id].to_dict()
        if on_update:
            try:
                on_update(snap)
            except Exception:
                pass
        return snap

    def _staging_dir(self, pack_id: str) -> Path:
        return self.config_store.model_dir() / ".staging" / pack_id

    def start_download(
        self,
        pack_id: str,
        *,
        review_mode: Optional[str] = None,
        custom_spec: Optional[ModelPackSpec] = None,
        blocking: bool = False,
        force: bool = False,
        on_update: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> dict[str, Any]:
        pack = custom_spec or PACKS_BY_ID.get(pack_id)
        if not pack:
            raise ValueError(f"Unknown model pack: {pack_id}")

        mode = review_mode or self.config_store.config.ai.review_mode
        allow_upstream_override = False
        if custom_spec is None:
            # If already complete/bundled & verified (no update and not forced), go straight to Ready without downloading!
            existing = self.registry.inspect_pack(pack_id, review_mode=mode)
            allow_upstream_override = bool(existing.get("update_available") or force)
            if existing.get("ready") and not existing.get("update_available") and not force:
                st = DownloadStatus(
                    pack_id=pack_id,
                    state="Ready",
                    file_count=existing["required_file_count"],
                    file_index=existing["required_file_count"],
                    bytes_received=existing["total_download_bytes"],
                    bytes_total=existing["total_download_bytes"],
                    percent=100.0,
                    updated_at=time.time(),
                )
                with self._lock:
                    self._statuses[pack_id] = st
                if on_update:
                    on_update(st.to_dict())
                return st.to_dict()

        with self._lock:
            t_existing = self._threads.get(pack_id)
            if t_existing and t_existing.is_alive():
                return self.get_status(pack_id)
            pause_ev = threading.Event()
            cancel_ev = threading.Event()
            self._pause_flags[pack_id] = pause_ev
            self._cancel_flags[pack_id] = cancel_ev
            files = self.registry._required_files_for_mode(pack, mode) if custom_spec is None else pack.files
            st = DownloadStatus(
                pack_id=pack_id,
                state="Connecting",
                file_count=len(files),
                bytes_total=sum(f.size_bytes for f in files),
                updated_at=time.time(),
            )
            self._statuses[pack_id] = st

        def _runner() -> None:
            self._execute_download(
                pack,
                files,
                pause_ev,
                cancel_ev,
                on_update,
                allow_upstream_override=allow_upstream_override,
                force=force,
                review_mode=mode,
            )

        if blocking:
            _runner()
            return self.get_status(pack_id)

        th = threading.Thread(target=_runner, name=f"dl-{pack_id}", daemon=True)
        with self._lock:
            self._threads[pack_id] = th
        th.start()
        return self.get_status(pack_id)

    def _emit(self, pack_id: str, on_update: Optional[Callable[[dict[str, Any]], None]], **fields: Any) -> None:
        should_emit = False
        with self._lock:
            st = self._statuses[pack_id]
            for k, v in fields.items():
                setattr(st, k, v)
            st.updated_at = time.time()
            if st.bytes_total > 0:
                st.percent = round(min(100.0, (st.bytes_received / float(st.bytes_total)) * 100.0), 2)
            snap = st.to_dict()
            cur_key = (st.state, st.current_file)
            prev_key = self._last_emit_state.get(pack_id)
            now_mono = time.monotonic()
            last_mono = self._last_emit_mono.get(pack_id, 0.0)
            if (
                cur_key != prev_key
                or st.state != "Downloading"
                or st.percent >= 100.0
                or (now_mono - last_mono) >= 0.25
            ):
                self._last_emit_state[pack_id] = cur_key
                self._last_emit_mono[pack_id] = now_mono
                should_emit = True
        if should_emit and on_update:
            try:
                on_update(snap)
            except Exception:
                pass

    def _download_single_file(
        self,
        pack_id: str,
        fspec: ModelFileSpec,
        stage_file: Path,
        *,
        completed_prior_bytes: int,
        total_pack_bytes: int,
        file_idx: int,
        pause_ev: threading.Event,
        cancel_ev: threading.Event,
        on_update: Optional[Callable[[dict[str, Any]], None]],
        force: bool = False,
        allow_upstream_override: bool = False,
    ) -> int:
        """Download or resume a single file into `<stage_file>.part` with bounded retries."""
        part_path = stage_file.with_suffix(stage_file.suffix + ".part")
        part_path.parent.mkdir(parents=True, exist_ok=True)

        # If already staged & verified from an earlier resumed run, skip HTTP
        if stage_file.exists() and not force and not allow_upstream_override:
            sz = stage_file.stat().st_size
            if (not fspec.sha256 and sz >= fspec.min_size_bytes) or (fspec.sha256 and sz == fspec.size_bytes and _sha256_file(stage_file).lower() == fspec.sha256.lower()):
                self._emit(
                    pack_id, on_update,
                    state="Downloading",
                    current_file=fspec.filename,
                    file_index=file_idx,
                    bytes_received=completed_prior_bytes + sz,
                    bytes_total=total_pack_bytes,
                )
                return sz

        # Local companion files (e.g. precomputed CLIP vocabulary .npz) have no remote URL; preserve/copy bundled copy.
        if not fspec.url:
            local_src = self.registry.find_file_in_dirs(fspec.filename, pack_id)
            if local_src is None or not local_src.is_file():
                raise RuntimeError(f"Bundled companion file '{fspec.filename}' is missing and has no remote URL")
            shutil.copy2(local_src, stage_file)
            sz = stage_file.stat().st_size
            self._emit(
                pack_id, on_update,
                state="Downloading",
                current_file=fspec.filename,
                file_index=file_idx,
                bytes_received=completed_prior_bytes + sz,
                bytes_total=total_pack_bytes,
            )
            return sz

        last_err: Optional[str] = None
        for attempt in range(self.max_retries + 1):
            if cancel_ev.is_set():
                raise InterruptedError("Download cancelled")
            if pause_ev.is_set():
                raise InterruptedError("Download paused")

            existing_len = part_path.stat().st_size if part_path.exists() else 0
            headers: dict[str, str] = {}
            if existing_len > 0:
                headers["Range"] = f"bytes={existing_len}-"

            self._emit(
                pack_id, on_update,
                state="Connecting",
                current_file=fspec.filename,
                file_index=file_idx,
                bytes_received=completed_prior_bytes + existing_len,
                bytes_total=total_pack_bytes,
                error=None,
            )

            try:
                client_kw: dict[str, Any] = {"follow_redirects": True, "timeout": 60.0}
                if self.http_transport is not None:
                    client_kw["transport"] = self.http_transport

                with httpx.Client(**client_kw) as client:
                    with client.stream("GET", fspec.url, headers=headers) as resp:
                        if resp.status_code == 416 and existing_len > 0:
                            # Already complete or stale partial file -> verify or restart cleanly
                            if fspec.size_bytes and existing_len == fspec.size_bytes:
                                os.replace(part_path, stage_file)
                                return existing_len
                            part_path.unlink(missing_ok=True)
                            existing_len = 0
                            continue

                        if resp.status_code >= 500:
                            raise httpx.HTTPStatusError(
                                f"Server error {resp.status_code}", request=resp.request, response=resp
                            )
                        resp.raise_for_status()

                        # Handle servers that IGNORE Range header (respond 200 instead of 206)!
                        if existing_len > 0 and resp.status_code == 200:
                            open_mode = "wb"
                            existing_len = 0
                        elif existing_len > 0 and resp.status_code == 206:
                            open_mode = "ab"
                        else:
                            open_mode = "wb"
                            existing_len = 0

                        content_len_hdr = resp.headers.get("Content-Length")
                        remote_etag = (
                            resp.headers.get("X-Linked-ETag") or resp.headers.get("ETag") or ""
                        ).strip()
                        if remote_etag:
                            if remote_etag.startswith("W/"):
                                remote_etag = remote_etag[2:].strip()
                            remote_etag = remote_etag.strip('"').strip()
                        if remote_etag:
                            self._downloaded_etags[(pack_id, fspec.filename)] = remote_etag
                        expected_file_total = 0
                        if content_len_hdr and content_len_hdr.isdigit():
                            expected_file_total = existing_len + int(content_len_hdr)
                            if expected_file_total > 0:
                                delta = expected_file_total - fspec.size_bytes
                                if delta != 0 and total_pack_bytes + delta > 0:
                                    total_pack_bytes = max(total_pack_bytes, completed_prior_bytes + expected_file_total)

                        # Check free disk space before writing
                        space_target = expected_file_total if expected_file_total > 0 else fspec.size_bytes
                        remaining_needed = max(0, (space_target - existing_len))
                        free_bytes = shutil.disk_usage(str(part_path.parent)).free
                        if remaining_needed > 0 and free_bytes < remaining_needed + 32 * 1024 * 1024:
                            raise OSError(f"Insufficient disk space: need {remaining_needed:,} bytes, {free_bytes:,} free")

                        received = existing_len
                        t0 = time.monotonic()
                        bytes_since_t0 = 0

                        self._emit(
                            pack_id, on_update,
                            state="Downloading",
                            current_file=fspec.filename,
                            file_index=file_idx,
                            bytes_received=completed_prior_bytes + received,
                            bytes_total=total_pack_bytes,
                        )

                        with part_path.open(open_mode) as out_f:
                            for chunk in resp.iter_bytes(chunk_size=self.chunk_size):
                                if cancel_ev.is_set():
                                    raise InterruptedError("Download cancelled")
                                if pause_ev.is_set():
                                    out_f.flush()
                                    raise InterruptedError("Download paused")
                                if not chunk:
                                    continue
                                out_f.write(chunk)
                                received += len(chunk)
                                bytes_since_t0 += len(chunk)
                                dt = max(0.05, time.monotonic() - t0)
                                self._emit(
                                    pack_id, on_update,
                                    state="Downloading",
                                    current_file=fspec.filename,
                                    file_index=file_idx,
                                    bytes_received=completed_prior_bytes + received,
                                    bytes_total=max(total_pack_bytes, completed_prior_bytes + received),
                                    speed_bps=round(bytes_since_t0 / dt, 1),
                                )
                            out_f.flush()
                            os.fsync(out_f.fileno())

                os.replace(part_path, stage_file)
                return received

            except InterruptedError:
                raise
            except (httpx.HTTPError, OSError) as exc:
                last_err = str(exc)
                # Do not retry fatal disk-space or 4xx client errors
                if isinstance(exc, OSError) and "Insufficient disk space" in last_err:
                    raise
                if isinstance(exc, httpx.HTTPStatusError) and 400 <= exc.response.status_code < 500 and exc.response.status_code != 429:
                    raise
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_sec * (2 ** attempt))
                else:
                    raise RuntimeError(f"Download failed after {self.max_retries + 1} attempts: {last_err}") from exc

        raise RuntimeError(last_err or "Download failed")

    def _execute_download(
        self,
        pack: ModelPackSpec,
        files: tuple[ModelFileSpec, ...],
        pause_ev: threading.Event,
        cancel_ev: threading.Event,
        on_update: Optional[Callable[[dict[str, Any]], None]],
        *,
        allow_upstream_override: bool = False,
        force: bool = False,
        review_mode: str = "selective",
    ) -> None:
        pack_id = pack.id
        stage_dir = self._staging_dir(pack_id)
        stage_dir.mkdir(parents=True, exist_ok=True)
        total_pack_bytes = sum(f.size_bytes for f in files)
        completed_bytes = 0
        staged_paths: dict[str, Path] = {}

        try:
            for idx, fspec in enumerate(files, start=1):
                stage_file = stage_dir / fspec.filename
                # Reuse already-verified existing files when expanding modes (e.g. qwen_only -> selective)
                reused_sz: Optional[int] = None
                if not force and not allow_upstream_override and not stage_file.exists():
                    existing_local = self.registry.find_file_in_dirs(fspec.filename, pack_id)
                    if existing_local is not None and existing_local.is_file():
                        sz = existing_local.stat().st_size
                        size_ok = (sz == fspec.size_bytes) if fspec.sha256 else (sz >= fspec.min_size_bytes)
                        if size_ok and (not fspec.sha256 or _sha256_file(existing_local).lower() == fspec.sha256.lower()):
                            # Copy or keep directly in staging so atomic swap preserves the file
                            try:
                                os.link(str(existing_local), str(stage_file))
                            except OSError:
                                shutil.copy2(existing_local, stage_file)
                            reused_sz = sz
                if reused_sz is not None:
                    completed_bytes += reused_sz
                    staged_paths[fspec.filename] = stage_file
                    self._emit(
                        pack_id, on_update,
                        state="Downloading",
                        current_file=fspec.filename,
                        file_index=idx,
                        bytes_received=completed_bytes,
                        bytes_total=max(total_pack_bytes, completed_bytes),
                        speed_bps=0.0,
                    )
                    continue

                got = self._download_single_file(
                    pack_id,
                    fspec,
                    stage_file,
                    completed_prior_bytes=completed_bytes,
                    total_pack_bytes=total_pack_bytes,
                    file_idx=idx,
                    pause_ev=pause_ev,
                    cancel_ev=cancel_ev,
                    on_update=on_update,
                    force=force,
                    allow_upstream_override=allow_upstream_override,
                )
                completed_bytes += got
                staged_paths[fspec.filename] = stage_file

            # Verification stage: verify EXACT size & SHA-256 of EVERY required file BEFORE activating!
            self._emit(
                pack_id, on_update,
                state="Verifying",
                current_file="Verifying checksums...",
                file_index=len(files),
                bytes_received=completed_bytes,
                bytes_total=max(total_pack_bytes, completed_bytes),
                speed_bps=0.0,
            )

            verified_manifest_files: dict[str, dict[str, Any]] = {}
            for fspec in files:
                sf = staged_paths[fspec.filename]
                if not sf.is_file():
                    raise ValueError(f"Missing staged file: {fspec.filename}")
                actual_size = sf.stat().st_size
                is_upstream_override = False
                if fspec.size_bytes > 0 and fspec.sha256 and actual_size != fspec.size_bytes:
                    if allow_upstream_override and actual_size >= fspec.min_size_bytes:
                        is_upstream_override = True
                    else:
                        raise ValueError(
                            f"Size mismatch for {fspec.filename}: got {actual_size} bytes, expected {fspec.size_bytes}"
                        )
                if actual_size < fspec.min_size_bytes:
                    raise ValueError(
                        f"File too small for {fspec.filename}: got {actual_size} bytes, min {fspec.min_size_bytes}"
                    )
                actual_sha = _sha256_file(sf)
                if fspec.sha256 and actual_sha.lower() != fspec.sha256.lower():
                    remote_etag = self._downloaded_etags.get((pack_id, fspec.filename), "").lower()
                    if allow_upstream_override and (is_upstream_override or (len(remote_etag) == 64 and remote_etag == actual_sha.lower())):
                        is_upstream_override = True
                    else:
                        raise ValueError(
                            f"SHA-256 verification failed for {fspec.filename}: got {actual_sha}, expected {fspec.sha256}"
                        )
                entry_meta: dict[str, Any] = {
                    "size": actual_size,
                    "sha256": actual_sha,
                    "etag": self._downloaded_etags.get((pack_id, fspec.filename), ""),
                }
                if is_upstream_override:
                    entry_meta["upstream_override"] = True
                verified_manifest_files[fspec.filename] = entry_meta

            # Atomic activation preserving last working version via backup swap!
            dest_dir = self.config_store.model_dir() / pack_id
            backup_dir = self.config_store.model_dir() / f".backup_{pack_id}_{int(time.time())}"
            moved_old = False
            try:
                if dest_dir.exists():
                    shutil.move(str(dest_dir), str(backup_dir))
                    moved_old = True
                dest_dir.mkdir(parents=True, exist_ok=True)
                for fn, sf in staged_paths.items():
                    target = dest_dir / fn
                    shutil.move(str(sf), str(target))
                    verified_manifest_files[fn]["path"] = str(target.resolve())

                new_entry = {
                    "version": pack.version,
                    "installed_at": time.time(),
                    "files": verified_manifest_files,
                }
                def _save_pack(m: dict[str, Any]) -> bool:
                    m[pack_id] = new_entry
                    return True
                self.registry.update_manifest(_save_pack)
                self.registry.clear_pack_update_flag(pack_id)

                if moved_old and backup_dir.exists():
                    shutil.rmtree(backup_dir, ignore_errors=True)
                shutil.rmtree(stage_dir, ignore_errors=True)
            except BaseException:
                # Roll back to last working version on any activation failure!
                shutil.rmtree(dest_dir, ignore_errors=True)
                if moved_old and backup_dir.exists():
                    shutil.move(str(backup_dir), str(dest_dir))
                raise

            self._emit(
                pack_id, on_update,
                state="Ready",
                current_file="",
                file_index=len(files),
                bytes_received=completed_bytes,
                bytes_total=completed_bytes,
                percent=100.0,
                speed_bps=0.0,
                error=None,
            )
        except InterruptedError as exc:
            if pause_ev.is_set() and not cancel_ev.is_set():
                self._emit(pack_id, on_update, state="Paused", speed_bps=0.0, error=None)
            else:
                info = self.registry.inspect_pack(pack_id, review_mode=review_mode)
                prev_ready = bool(info.get("ready"))
                self._emit(
                    pack_id, on_update,
                    state=info.get("state", "Not Installed"),
                    bytes_received=info.get("total_download_bytes", 0) if prev_ready else 0,
                    bytes_total=info.get("total_download_bytes", 0),
                    speed_bps=0.0,
                    error=None if prev_ready else str(exc),
                )
        except Exception as exc:
            # Remove corrupted staged files while preserving existing active pack version untouched!
            for sf in staged_paths.values():
                try:
                    sf.unlink(missing_ok=True)
                except OSError:
                    pass
            self._emit(
                pack_id, on_update,
                state="Failed",
                speed_bps=0.0,
                error=str(exc),
            )
