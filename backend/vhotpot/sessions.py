"""Session, profile isolation, companion device pairing, and stream token management.

Enforces the four separate security boundaries:
1. Trusted device pairing (persistent device receipt per device; individually revocable).
2. Live companion login sessions (in-memory only; invalidated on PC restart, sign-out, or remote disable).
3. Separate PC vs Companion profile & Super User unlock state (switching PC profile never leaks into
   companion sessions and vice versa; stale profile epochs are rejected).
4. Scoped, expiring, immediately revocable external stream URL tokens containing zero credentials.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import tempfile
import threading
import time
import urllib.parse
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from .config import ConfigStore
from .crypto import ProfileKeys


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, indent=2, sort_keys=True).encode("utf-8")
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _hash_secret(secret: str, salt_hex: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", secret.encode("utf-8"), bytes.fromhex(salt_hex), 100_000).hex()


@dataclass
class PairedDevice:
    device_id: str
    name: str
    model: str
    platform: str
    secret_salt: str
    secret_hash: str
    paired_at: float
    last_seen_at: float
    revoked: bool = False
    revoked_at: Optional[float] = None

    def public_dict(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "name": self.name,
            "model": self.model,
            "platform": self.platform,
            "paired_at": self.paired_at,
            "last_seen_at": self.last_seen_at,
            "revoked": self.revoked,
            "revoked_at": self.revoked_at,
        }


@dataclass
class PendingPairing:
    token: str
    created_at: float
    expires_at: float
    used: bool = False


@dataclass
class CompanionSession:
    session_id: str
    token: str
    device_id: str
    username: str
    profile: str = "default"
    epoch: int = 1
    superuser_unlocked: bool = False
    created_at: float = field(default_factory=time.time)
    last_active_at: float = field(default_factory=time.time)


@dataclass
class StreamToken:
    token: str
    video_id: int
    device_id: str
    session_id: str
    profile: str
    profile_epoch: int
    quality: str
    created_at: float
    expires_at: float
    revoked: bool = False
    codec: str = "h264"
    container: str = "ts"
    direct_play: bool = False
    max_expires_at: float = 0.0


@dataclass(frozen=True)
class RequestContext:
    """Resolved authenticated context for every API call."""
    source: str                 # "pc" | "companion"
    profile: str                # "default" | "superuser"
    epoch: int
    device_id: Optional[str] = None
    session_id: Optional[str] = None


class SessionManager:
    """Manages PC session epoch, paired devices, companion sessions, and stream tokens."""

    def __init__(self, config_store: ConfigStore):
        self.config_store = config_store
        self.devices_path = config_store.data_dir / "companion_devices.json"
        self._lock = threading.RLock()

        # PC session always starts on passwordless Default profile.
        self._pc_profile: str = "default"
        self._pc_epoch: int = 1
        self._pc_superuser_unlocked: bool = False

        # In-memory Super User derived keys (kept while either PC or a companion session holds Super User open)
        self._superuser_keys: Optional[ProfileKeys] = None

        # Persistent paired devices
        self._devices: dict[str, PairedDevice] = {}
        self._load_devices()

        # Volatile in-memory state (cleared on PC restart!)
        self._pending_pairings: dict[str, PendingPairing] = {}
        self._companion_sessions: dict[str, CompanionSession] = {}  # token -> session
        self._stream_tokens: dict[str, StreamToken] = {}            # token -> StreamToken
        # Sliding-window auth failure tracking: key -> (failure_timestamps, cooldown_until)
        self._auth_failures: dict[str, tuple[list[float], float]] = {}

    def _load_devices(self) -> None:
        if not self.devices_path.exists():
            return
        try:
            raw = json.loads(self.devices_path.read_text(encoding="utf-8"))
            for item in raw.get("devices", []):
                dev = PairedDevice(**item)
                self._devices[dev.device_id] = dev
        except Exception:
            self._devices = {}

    def _save_devices(self) -> None:
        payload = {"devices": [asdict(d) for d in self._devices.values()]}
        _atomic_write_json(self.devices_path, payload)

    # ---- PC Profile & Epoch ----

    def get_pc_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "profile": self._pc_profile,
                "epoch": self._pc_epoch,
                "superuser_initialized": self.config_store.config.superuser.initialized,
                "superuser_unlocked": self._pc_superuser_unlocked,
            }

    def set_superuser_keys(self, keys: ProfileKeys) -> None:
        with self._lock:
            self._superuser_keys = keys

    def get_superuser_keys(self) -> Optional[ProfileKeys]:
        with self._lock:
            return self._superuser_keys

    def switch_pc_profile(self, profile: str, *, superuser_keys: Optional[ProfileKeys] = None) -> dict[str, Any]:
        if profile not in ("default", "superuser"):
            raise ValueError(f"Unknown profile: {profile}")
        with self._lock:
            if profile == "superuser":
                if superuser_keys is not None:
                    self._superuser_keys = superuser_keys
                if self._superuser_keys is None:
                    raise PermissionError("Super User profile is locked")
                self._pc_superuser_unlocked = True
            else:
                self._pc_superuser_unlocked = False
                self._maybe_clear_superuser_keys_locked()
            self._pc_profile = profile
            self._pc_epoch += 1
            return self.get_pc_state()

    def lock_pc_superuser(self) -> dict[str, Any]:
        with self._lock:
            self._pc_superuser_unlocked = False
            if self._pc_profile == "superuser":
                self._pc_profile = "default"
                self._pc_epoch += 1
            self._maybe_clear_superuser_keys_locked()
            return self.get_pc_state()

    def _maybe_clear_superuser_keys_locked(self) -> None:
        any_companion_su = any(s.superuser_unlocked for s in self._companion_sessions.values())
        if not self._pc_superuser_unlocked and not any_companion_su:
            self._superuser_keys = None

    def validate_pc_request(
        self,
        requested_profile: Optional[str],
        requested_epoch: Optional[int],
    ) -> RequestContext:
        with self._lock:
            if requested_profile is not None and requested_profile != self._pc_profile:
                raise PermissionError(
                    f"PROFILE_MISMATCH: request targeted '{requested_profile}' but active PC profile is '{self._pc_profile}'"
                )
            if requested_epoch is not None and requested_epoch != self._pc_epoch:
                raise PermissionError(
                    f"EPOCH_MISMATCH: request epoch {requested_epoch} is stale (current {self._pc_epoch})"
                )
            return RequestContext(source="pc", profile=self._pc_profile, epoch=self._pc_epoch)

    # ---- Companion Pairing (PC-administered) ----

    def create_pairing_offer(
        self,
        *,
        host: str,
        port: int,
        bonjour_name: str,
        cert_sha256: str,
        spki_sha256: str,
        ttl_seconds: int = 600,
    ) -> dict[str, Any]:
        with self._lock:
            now = time.time()
            # Prune expired tokens
            self._pending_pairings = {
                k: v for k, v in self._pending_pairings.items() if v.expires_at > now and not v.used
            }
            token = secrets.token_urlsafe(32)
            self._pending_pairings[token] = PendingPairing(
                token=token,
                created_at=now,
                expires_at=now + ttl_seconds,
            )
            params = urllib.parse.urlencode({
                "host": host,
                "port": str(port),
                "bonjour": bonjour_name,
                "token": token,
                "cert_sha256": cert_sha256,
                "spki_sha256": spki_sha256,
                "v": "1",
            })
            pairing_link = f"vhotpot://pair?{params}"
            return {
                "token": token,
                "pairing_link": pairing_link,
                "host": host,
                "port": port,
                "bonjour_name": bonjour_name,
                "cert_sha256": cert_sha256,
                "spki_sha256": spki_sha256,
                "expires_at": now + ttl_seconds,
            }

    def complete_pairing(
        self,
        *,
        pairing_token: str,
        device_name: str,
        device_model: str = "iPhone",
        platform: str = "iOS",
    ) -> dict[str, Any]:
        with self._lock:
            now = time.time()
            offer = self._pending_pairings.get(pairing_token)
            if not offer or offer.used or offer.expires_at < now:
                raise PermissionError("Invalid or expired pairing token")
            offer.used = True
            device_id = f"dev_{secrets.token_hex(12)}"
            device_secret = secrets.token_urlsafe(40)
            salt = secrets.token_hex(16)
            dev = PairedDevice(
                device_id=device_id,
                name=device_name.strip() or "Companion Device",
                model=device_model.strip() or "iOS Device",
                platform=platform.strip() or "iOS",
                secret_salt=salt,
                secret_hash=_hash_secret(device_secret, salt),
                paired_at=now,
                last_seen_at=now,
                revoked=False,
            )
            self._devices[device_id] = dev
            self._save_devices()
            return {
                "device_id": device_id,
                "device_secret": device_secret,
                "device": dev.public_dict(),
            }

    def list_devices(self) -> list[dict[str, Any]]:
        with self._lock:
            active_device_ids = {s.device_id for s in self._companion_sessions.values()}
            out = []
            for d in sorted(self._devices.values(), key=lambda x: x.paired_at, reverse=True):
                item = d.public_dict()
                item["connected"] = d.device_id in active_device_ids and not d.revoked
                out.append(item)
            return out

    def verify_device_receipt(self, device_id: str, device_secret: str) -> PairedDevice:
        with self._lock:
            dev = self._devices.get(device_id)
            if not dev:
                raise PermissionError("DEVICE_UNKNOWN")
            if dev.revoked:
                raise PermissionError("DEVICE_REVOKED")
            candidate = _hash_secret(device_secret, dev.secret_salt)
            if not hmac.compare_digest(candidate, dev.secret_hash):
                raise PermissionError("DEVICE_SECRET_INVALID")
            dev.last_seen_at = time.time()
            return dev

    def revoke_device(self, device_id: str) -> dict[str, Any]:
        with self._lock:
            dev = self._devices.get(device_id)
            if not dev:
                raise KeyError(f"Unknown device_id: {device_id}")
            dev.revoked = True
            dev.revoked_at = time.time()
            self._save_devices()

            # Immediately drop all live sessions & stream tokens belonging ONLY to this device
            to_drop = [tok for tok, sess in self._companion_sessions.items() if sess.device_id == device_id]
            for tok in to_drop:
                del self._companion_sessions[tok]
            for st in self._stream_tokens.values():
                if st.device_id == device_id:
                    st.revoked = True
            self._maybe_clear_superuser_keys_locked()
            return dev.public_dict()

    def forget_device(self, device_id: str) -> dict[str, Any]:
        """Remove a revoked device record from the PC list.

        Active devices must be revoked first so access is cut before the row disappears.
        After forget, the old receipt is unknown and a new pairing token is required.
        """
        with self._lock:
            dev = self._devices.get(device_id)
            if not dev:
                raise KeyError(f"Unknown device_id: {device_id}")
            if not dev.revoked:
                raise PermissionError("DEVICE_STILL_ACTIVE")
            public = dev.public_dict()
            del self._devices[device_id]
            self._save_devices()
            return public

    def forget_revoked_devices(self) -> list[dict[str, Any]]:
        with self._lock:
            forgotten = [d.public_dict() for d in self._devices.values() if d.revoked]
            if not forgotten:
                return []
            self._devices = {did: d for did, d in self._devices.items() if not d.revoked}
            self._save_devices()
            return forgotten

    # ---- Sliding-Window Auth Rate Limiting ----

    def check_auth_rate_limit(self, key: str) -> int:
        """Return remaining cooldown seconds (0 if allowed) for auth key."""
        with self._lock:
            now = time.monotonic()
            entry = self._auth_failures.get(key)
            if not entry:
                return 0
            ts_list, cooldown_until = entry
            if cooldown_until > now:
                return max(1, int(cooldown_until - now + 0.999))
            # Prune stale failures outside 10-minute window
            cutoff = now - 600.0
            kept = [t for t in ts_list if t >= cutoff]
            if not kept:
                self._auth_failures.pop(key, None)
            elif len(kept) != len(ts_list):
                self._auth_failures[key] = (kept, 0.0)
            return 0

    def record_auth_failure(self, key: str) -> int:
        """Record a failed password attempt. Allows 5 free attempts per 10m; then progressive cooldown."""
        with self._lock:
            now = time.monotonic()
            cutoff = now - 600.0
            prev_ts, _ = self._auth_failures.get(key, ([], 0.0))
            ts_list = [t for t in prev_ts if t >= cutoff]
            ts_list.append(now)
            count = len(ts_list)
            cooldown = 0
            if count >= 6:
                over = count - 6
                if over == 0:
                    cooldown = 5
                elif over == 1:
                    cooldown = 15
                elif over == 2:
                    cooldown = 30
                else:
                    cooldown = 60
            self._auth_failures[key] = (ts_list, now + cooldown if cooldown else 0.0)
            if len(self._auth_failures) > 256:
                stale_keys = [
                    k for k, (lst, cd) in self._auth_failures.items()
                    if cd <= now and not any(t >= cutoff for t in lst)
                ]
                for sk in stale_keys:
                    self._auth_failures.pop(sk, None)
            return cooldown

    def reset_auth_failures(self, key: str) -> None:
        with self._lock:
            self._auth_failures.pop(key, None)

    # ---- Companion Live Login & Profile Separation ----

    def create_companion_session(self, device_id: str, username: str) -> CompanionSession:
        with self._lock:
            dev = self._devices.get(device_id)
            if not dev or dev.revoked:
                raise PermissionError("DEVICE_REVOKED")
            # Enforce at most one active session per device so orphaned sessions from killed
            # iOS launches never keep Super User keys alive in memory.
            superseded_tokens = [
                tok for tok, old_sess in self._companion_sessions.items()
                if old_sess.device_id == device_id
            ]
            for old_tok in superseded_tokens:
                old_sess = self._companion_sessions.pop(old_tok, None)
                if old_sess is not None:
                    for st in self._stream_tokens.values():
                        if st.session_id == old_sess.session_id:
                            st.revoked = True
            self._maybe_clear_superuser_keys_locked()

            sess = CompanionSession(
                session_id=f"cs_{secrets.token_hex(12)}",
                token=secrets.token_urlsafe(40),
                device_id=device_id,
                username=username,
                profile="default",
                epoch=1,
                superuser_unlocked=False,
            )
            self._companion_sessions[sess.token] = sess
            dev.last_seen_at = time.time()
            self._save_devices()
            return sess

    def get_companion_session(
        self,
        token: str,
        *,
        requested_profile: Optional[str] = None,
        requested_epoch: Optional[int] = None,
    ) -> tuple[CompanionSession, RequestContext]:
        with self._lock:
            sess = self._companion_sessions.get(token)
            if not sess:
                raise PermissionError("SESSION_INVALID")
            dev = self._devices.get(sess.device_id)
            if not dev or dev.revoked:
                del self._companion_sessions[token]
                raise PermissionError("DEVICE_REVOKED")
            if requested_profile is not None and requested_profile != sess.profile:
                raise PermissionError(
                    f"PROFILE_MISMATCH: request targeted '{requested_profile}' but companion session profile is '{sess.profile}'"
                )
            if requested_epoch is not None and requested_epoch != sess.epoch:
                raise PermissionError(
                    f"EPOCH_MISMATCH: request epoch {requested_epoch} is stale (current {sess.epoch})"
                )
            sess.last_active_at = time.time()
            ctx = RequestContext(
                source="companion",
                profile=sess.profile,
                epoch=sess.epoch,
                device_id=sess.device_id,
                session_id=sess.session_id,
            )
            return sess, ctx

    def switch_companion_profile(
        self,
        token: str,
        profile: str,
        *,
        superuser_keys: Optional[ProfileKeys] = None,
    ) -> CompanionSession:
        if profile not in ("default", "superuser"):
            raise ValueError(f"Unknown profile: {profile}")
        with self._lock:
            sess, _ = self.get_companion_session(token)
            if profile == "superuser":
                if superuser_keys is not None:
                    self._superuser_keys = superuser_keys
                if self._superuser_keys is None:
                    raise PermissionError("Super User profile requires password unlock")
                sess.superuser_unlocked = True
            else:
                sess.superuser_unlocked = False
                # Revoke superuser stream tokens for this session
                for st in self._stream_tokens.values():
                    if st.session_id == sess.session_id and st.profile == "superuser":
                        st.revoked = True
            sess.profile = profile
            sess.epoch += 1
            self._maybe_clear_superuser_keys_locked()
            return sess

    def sign_out_companion(self, token: str) -> None:
        with self._lock:
            sess = self._companion_sessions.pop(token, None)
            if sess:
                for st in self._stream_tokens.values():
                    if st.session_id == sess.session_id:
                        st.revoked = True
            self._maybe_clear_superuser_keys_locked()

    def clear_all_companion_sessions(self) -> None:
        """Called when remote access is disabled on PC; retains paired devices."""
        with self._lock:
            self._companion_sessions.clear()
            for st in self._stream_tokens.values():
                st.revoked = True
            self._stream_tokens.clear()
            self._maybe_clear_superuser_keys_locked()

    # ---- Scoped, Expiring, Revocable External Stream Tokens ----

    def issue_stream_token(
        self,
        ctx: RequestContext,
        *,
        video_id: int,
        quality: str = "auto",
        codec: str = "h264",
        container: str = "ts",
        direct_play: bool = False,
        ttl_seconds: int = 3600,
        max_ttl_seconds: int = 21600,
    ) -> StreamToken:
        with self._lock:
            now = time.time()
            # Garbage collect expired tokens
            self._stream_tokens = {
                k: v for k, v in self._stream_tokens.items() if v.expires_at > now and not v.revoked
            }
            eff_ttl = max(60, int(ttl_seconds))
            eff_max = max(eff_ttl, int(max_ttl_seconds))
            tok = StreamToken(
                token=secrets.token_urlsafe(32),
                video_id=video_id,
                device_id=ctx.device_id or "pc-local",
                session_id=ctx.session_id or "pc-local",
                profile=ctx.profile,
                profile_epoch=ctx.epoch,
                quality=quality,
                created_at=now,
                expires_at=now + eff_ttl,
                revoked=False,
                codec=codec,
                container=container,
                direct_play=direct_play,
                max_expires_at=now + eff_max,
            )
            self._stream_tokens[tok.token] = tok
            return tok

    def validate_stream_token(self, token: str, video_id: Optional[int] = None, slide_ttl: bool = True) -> StreamToken:
        with self._lock:
            now = time.time()
            st = self._stream_tokens.get(token)
            if not st or st.revoked or st.expires_at < now:
                raise PermissionError("STREAM_TOKEN_INVALID")
            if video_id is not None and st.video_id != video_id:
                raise PermissionError("STREAM_TOKEN_VIDEO_MISMATCH")
            if st.device_id == "pc-local":
                if st.profile == "superuser":
                    if self._pc_profile != "superuser" or not self._pc_superuser_unlocked or self._superuser_keys is None:
                        st.revoked = True
                        raise PermissionError("STREAM_SESSION_ENDED")
            else:
                dev = self._devices.get(st.device_id)
                if not dev or dev.revoked:
                    st.revoked = True
                    raise PermissionError("DEVICE_REVOKED")
                # Ensure parent session still exists & still matches profile
                matching = [
                    s for s in self._companion_sessions.values()
                    if s.session_id == st.session_id and s.profile == st.profile
                ]
                if not matching:
                    st.revoked = True
                    raise PermissionError("STREAM_SESSION_ENDED")
            if slide_ttl and st.max_expires_at > st.expires_at:
                st.expires_at = min(st.max_expires_at, max(st.expires_at, now + 1800))
            return st

    def revoke_stream_token(self, token: str) -> bool:
        with self._lock:
            st = self._stream_tokens.get(token)
            if not st:
                return False
            st.revoked = True
            return True
