"""Durable configuration storage and runtime path resolution.

Guarantees:
- Atomic writes (temp file + fsync + os.replace) so settings survive forced termination.
- 0.15.2 remote-setting persistence: brand-new installs and older configs missing the
  recorded preference start with remote_enabled=False until explicitly enabled.
- Custom PC model folder saved as an absolute path and returned faithfully on reopen.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from . import APP_VERSION


def _migrate_legacy_data_dir(legacy_dir: Path, target_dir: Path) -> bool:
    """Safely rename a legacy data directory to the current vHotpot folder when upgrading."""
    try:
        if not legacy_dir.is_dir() or target_dir.exists():
            return False
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(legacy_dir, target_dir)
        except OSError:
            shutil.move(str(legacy_dir), str(target_dir))
        return True
    except OSError:
        return False


def _resolve_migrated_data_dir(target: Path, legacy_dirs: list[Path]) -> Path:
    """Use vHotpot when present; otherwise migrate the newest legacy folder.

    If a legacy folder is locked, keep using it for this session so the catalogue
    is not split into an empty new directory.
    """
    target = target.resolve()
    if target.exists():
        return target
    for legacy in legacy_dirs:
        legacy = legacy.resolve()
        if not legacy.is_dir():
            continue
        if _migrate_legacy_data_dir(legacy, target):
            return target
        return legacy
    return target


def get_default_data_dir() -> Path:
    override = os.environ.get("VHOTPOT_DATA_DIR") or os.environ.get("FRAMEKEEP_DATA_DIR")
    if override:
        return Path(override).expanduser().resolve()
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        base = Path(local_app_data)
        return _resolve_migrated_data_dir(base / "vHotpot", [base / "GFramekeep", base / "Framekeep"])
    home = Path.home()
    return _resolve_migrated_data_dir(home / ".vhotpot", [home / ".gframekeep", home / ".framekeep"])


def get_bundled_models_dir() -> Path:
    override = os.environ.get("VHOTPOT_BUNDLED_MODELS_DIR") or os.environ.get("FRAMEKEEP_BUNDLED_MODELS_DIR")
    if override:
        return Path(override).expanduser().resolve()
    # Relative to package/app layout
    here = Path(__file__).resolve().parent
    candidates = [
        here.parent.parent / "models_bundled",
        here.parent / "models_bundled",
        Path(os.environ.get("VHOTPOT_APP_DIR") or os.environ.get("FRAMEKEEP_APP_DIR") or ".") / "models_bundled",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


@dataclass
class RemoteConfig:
    # 0.15.2: Default OFF on fresh installs and upgrades lacking an explicit saved choice.
    enabled: bool = False
    recorded_explicitly: bool = False
    bind_host: str = "0.0.0.0"
    adapter_name: str = "all"
    port: int = 8443
    allow_insecure_http_stream: bool = False
    minimize_to_tray: bool = False
    username: str = ""
    password_hash: str = ""
    bonjour_name: str = "vHotpot PC"


@dataclass
class AISettingsConfig:
    model_folder: str = ""
    selected_tagger: str = "clip-vit-b32"
    combine_adult_with_clip: bool = True
    review_mode: str = "selective"  # selective | qwen_only | full_review
    use_vision_for_faces: bool = True
    prefer_gpu: bool = True
    auto_check_model_updates: bool = True
    model_update_check_interval_hours: int = 24
    last_model_update_check_at: Optional[float] = None
    face_ensemble_enabled: bool = True
    filter_male_costars: bool = True
    hide_male_costar_groups: bool = False
    enable_rotated_face_detection: bool = True
    enable_temporal_tracklets: bool = True
    enable_asnorm_graph_clustering: bool = True
    enable_folder_assisted_grouping: bool = True
    enable_exemplar_quality_gate: bool = True
    enable_scene_aware_sampling: bool = True
    enable_costar_dense_sampling: bool = True
    prefer_512d_backbone: bool = True
    clustering_mode: str = "legacy_pairwise"  # global_graph | legacy_pairwise
    grouping_thresholds_json: str = ""
    enable_body_cues: bool = True
    enable_grouping_adapter: bool = True
    enable_multi_prototypes: bool = True
    enable_incremental_grouping: bool = False
    enable_face_scan_queue: bool = True
    enable_hwaccel_frames: bool = True
    enable_gpu_batching: bool = True


@dataclass
class SuperUserMeta:
    initialized: bool = False
    salt_b64: str = ""
    verifier_b64: str = ""
    kdf: str = "argon2id"
    kdf_params: dict[str, int] = field(
        default_factory=lambda: {"time_cost": 3, "memory_cost": 65536, "parallelism": 2}
    )


@dataclass
class AppConfig:
    version: str = APP_VERSION
    config_schema: int = 4
    remote: RemoteConfig = field(default_factory=RemoteConfig)
    ai: AISettingsConfig = field(default_factory=AISettingsConfig)
    superuser: SuperUserMeta = field(default_factory=SuperUserMeta)
    last_local_port: int = 18421

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any], default_model_folder: Path) -> "AppConfig":
        remote_raw = data.get("remote") or {}
        # 0.15.2: If older installation lacks explicit remote.enabled / recorded_explicitly,
        # keep remote access OFF until explicitly enabled once.
        has_recorded = bool(remote_raw.get("recorded_explicitly", False))
        remote_enabled = bool(remote_raw.get("enabled", False)) if (has_recorded or "enabled" in remote_raw) else False
        if "enabled" not in remote_raw:
            remote_enabled = False
            has_recorded = False

        remote = RemoteConfig(
            enabled=remote_enabled,
            recorded_explicitly=has_recorded,
            bind_host=str(remote_raw.get("bind_host", "0.0.0.0")),
            adapter_name=str(remote_raw.get("adapter_name", "all")),
            port=int(remote_raw.get("port", 8443)),
            allow_insecure_http_stream=bool(remote_raw.get("allow_insecure_http_stream", False)),
            minimize_to_tray=bool(remote_raw.get("minimize_to_tray", False)),
            username=str(remote_raw.get("username", "")),
            password_hash=str(remote_raw.get("password_hash", "")),
            bonjour_name=str(remote_raw.get("bonjour_name", "vHotpot PC")),
        )

        ai_raw = data.get("ai") or {}
        model_folder_raw = str(ai_raw.get("model_folder", "")).strip()
        model_folder = str(Path(model_folder_raw).expanduser().resolve()) if model_folder_raw else str(default_model_folder.resolve())
        review_mode = str(ai_raw.get("review_mode", "selective"))
        if review_mode not in ("selective", "qwen_only", "full_review"):
            review_mode = "selective"
        raw_last_check = ai_raw.get("last_model_update_check_at")
        ai = AISettingsConfig(
            model_folder=model_folder,
            selected_tagger=str(ai_raw.get("selected_tagger", "clip-vit-b32")),
            combine_adult_with_clip=bool(ai_raw.get("combine_adult_with_clip", True)),
            review_mode=review_mode,
            use_vision_for_faces=bool(ai_raw.get("use_vision_for_faces", True)),
            prefer_gpu=bool(ai_raw.get("prefer_gpu", True)),
            auto_check_model_updates=bool(ai_raw.get("auto_check_model_updates", True)),
            model_update_check_interval_hours=max(1, int(ai_raw.get("model_update_check_interval_hours", 24))),
            last_model_update_check_at=float(raw_last_check) if raw_last_check is not None else None,
            face_ensemble_enabled=bool(ai_raw.get("face_ensemble_enabled", True)),
            filter_male_costars=bool(ai_raw.get("filter_male_costars", True)),
            hide_male_costar_groups=bool(ai_raw.get("hide_male_costar_groups", False)),
            enable_rotated_face_detection=bool(ai_raw.get("enable_rotated_face_detection", True)),
            enable_temporal_tracklets=bool(ai_raw.get("enable_temporal_tracklets", True)),
            enable_asnorm_graph_clustering=bool(ai_raw.get("enable_asnorm_graph_clustering", True)),
            enable_folder_assisted_grouping=bool(ai_raw.get("enable_folder_assisted_grouping", True)),
            enable_exemplar_quality_gate=bool(ai_raw.get("enable_exemplar_quality_gate", True)),
            enable_scene_aware_sampling=bool(ai_raw.get("enable_scene_aware_sampling", True)),
            enable_costar_dense_sampling=bool(ai_raw.get("enable_costar_dense_sampling", True)),
            prefer_512d_backbone=bool(ai_raw.get("prefer_512d_backbone", True)),
            clustering_mode=(
                str(ai_raw.get("clustering_mode", "legacy_pairwise") or "legacy_pairwise")
                if str(ai_raw.get("clustering_mode", "legacy_pairwise") or "legacy_pairwise") in ("global_graph", "legacy_pairwise")
                else "legacy_pairwise"
            ),
            grouping_thresholds_json=str(ai_raw.get("grouping_thresholds_json", "") or ""),
            enable_body_cues=bool(ai_raw.get("enable_body_cues", True)),
            enable_grouping_adapter=bool(ai_raw.get("enable_grouping_adapter", True)),
            enable_multi_prototypes=bool(ai_raw.get("enable_multi_prototypes", True)),
            enable_incremental_grouping=bool(ai_raw.get("enable_incremental_grouping", False)),
            enable_face_scan_queue=bool(ai_raw.get("enable_face_scan_queue", True)),
            enable_hwaccel_frames=bool(ai_raw.get("enable_hwaccel_frames", True)),
            enable_gpu_batching=bool(ai_raw.get("enable_gpu_batching", True)),
        )

        su_raw = data.get("superuser") or {}
        su = SuperUserMeta(
            initialized=bool(su_raw.get("initialized", False)),
            salt_b64=str(su_raw.get("salt_b64", "")),
            verifier_b64=str(su_raw.get("verifier_b64", "")),
            kdf=str(su_raw.get("kdf", "argon2id")),
            kdf_params=dict(su_raw.get("kdf_params") or {"time_cost": 3, "memory_cost": 65536, "parallelism": 2}),
        )

        return cls(
            version=APP_VERSION,
            config_schema=int(data.get("config_schema", 2)),
            remote=remote,
            ai=ai,
            superuser=su,
            last_local_port=int(data.get("last_local_port", 18421)),
        )


class ConfigStore:
    """Thread-safe persistent application configuration store."""

    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = (data_dir or get_default_data_dir()).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.data_dir / "config.json"
        self.default_model_dir = (self.data_dir / "models").resolve()
        self.default_model_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._config = self._load()

    def _load(self) -> AppConfig:
        if not self.config_path.exists():
            cfg = AppConfig()
            cfg.ai.model_folder = str(self.default_model_dir)
            _atomic_write_json(self.config_path, cfg.to_dict())
            return cfg
        try:
            raw = json.loads(self.config_path.read_text(encoding="utf-8"))
        except Exception:
            raw = {}
        cfg = AppConfig.from_dict(raw, self.default_model_dir)
        dirty = False
        mf_path = Path(cfg.ai.model_folder)
        if (
            mf_path.name.lower() == "models"
            and mf_path.parent.name.lower() in {"framekeep", "gframekeep", "vhotpot"}
            and not mf_path.exists()
            and self.default_model_dir.exists()
        ):
            cfg.ai.model_folder = str(self.default_model_dir)
            dirty = True
        if cfg.remote.bonjour_name in {"Framekeep PC", "GFramekeep PC"}:
            cfg.remote.bonjour_name = "vHotpot PC"
            dirty = True
        # Schema 3: the 3-step VLM pack is grouping review, not the default bulk tagger.
        if int(cfg.config_schema) < 3:
            if cfg.ai.selected_tagger == "multi-model-vision":
                cfg.ai.selected_tagger = "clip-vit-b32"
            cfg.ai.combine_adult_with_clip = True
            cfg.config_schema = 3
            dirty = True
        # Schema 4: incremental Auto-group defaulted ON in 1.0.9 PRs #8/#11 and could
        # merge lookalikes on the SFace fallback path. Existing installs move to the
        # safer full Auto-group default. Configs cannot distinguish an explicit ON
        # from the old default, so this one-time migration turns incremental off.
        if int(cfg.config_schema) < 4:
            cfg.ai.enable_incremental_grouping = False
            cfg.config_schema = 4
            dirty = True
        if dirty:
            _atomic_write_json(self.config_path, cfg.to_dict())
        return cfg

    @property
    def config(self) -> AppConfig:
        with self._lock:
            return self._config

    def save(self) -> None:
        with self._lock:
            self._config.version = APP_VERSION
            _atomic_write_json(self.config_path, self._config.to_dict())

    def reload(self) -> AppConfig:
        with self._lock:
            self._config = self._load()
            return self._config

    def update_remote(
        self,
        *,
        enabled: Optional[bool] = None,
        bind_host: Optional[str] = None,
        adapter_name: Optional[str] = None,
        port: Optional[int] = None,
        allow_insecure_http_stream: Optional[bool] = None,
        minimize_to_tray: Optional[bool] = None,
        username: Optional[str] = None,
        password_hash: Optional[str] = None,
        bonjour_name: Optional[str] = None,
    ) -> RemoteConfig:
        with self._lock:
            r = self._config.remote
            if enabled is not None:
                r.enabled = bool(enabled)
                r.recorded_explicitly = True
            if bind_host is not None:
                r.bind_host = str(bind_host)
            if adapter_name is not None:
                r.adapter_name = str(adapter_name)
            if port is not None:
                r.port = int(port)
            if allow_insecure_http_stream is not None:
                r.allow_insecure_http_stream = bool(allow_insecure_http_stream)
            if minimize_to_tray is not None:
                r.minimize_to_tray = bool(minimize_to_tray)
            if username is not None:
                r.username = str(username)
            if password_hash is not None:
                r.password_hash = str(password_hash)
            if bonjour_name is not None:
                r.bonjour_name = str(bonjour_name)
            self.save()
            return r

    def update_ai(
        self,
        *,
        model_folder: Optional[str] = None,
        reset_model_folder: bool = False,
        selected_tagger: Optional[str] = None,
        combine_adult_with_clip: Optional[bool] = None,
        review_mode: Optional[str] = None,
        use_vision_for_faces: Optional[bool] = None,
        prefer_gpu: Optional[bool] = None,
        auto_check_model_updates: Optional[bool] = None,
        model_update_check_interval_hours: Optional[int] = None,
        last_model_update_check_at: Optional[float] = None,
        face_ensemble_enabled: Optional[bool] = None,
        filter_male_costars: Optional[bool] = None,
        hide_male_costar_groups: Optional[bool] = None,
        enable_rotated_face_detection: Optional[bool] = None,
        enable_temporal_tracklets: Optional[bool] = None,
        enable_asnorm_graph_clustering: Optional[bool] = None,
        enable_folder_assisted_grouping: Optional[bool] = None,
        enable_exemplar_quality_gate: Optional[bool] = None,
        enable_scene_aware_sampling: Optional[bool] = None,
        enable_costar_dense_sampling: Optional[bool] = None,
        prefer_512d_backbone: Optional[bool] = None,
        clustering_mode: Optional[str] = None,
        grouping_thresholds_json: Optional[str] = None,
        enable_body_cues: Optional[bool] = None,
        enable_grouping_adapter: Optional[bool] = None,
        enable_multi_prototypes: Optional[bool] = None,
        enable_incremental_grouping: Optional[bool] = None,
        enable_face_scan_queue: Optional[bool] = None,
        enable_hwaccel_frames: Optional[bool] = None,
        enable_gpu_batching: Optional[bool] = None,
    ) -> AISettingsConfig:
        with self._lock:
            ai = self._config.ai
            if reset_model_folder:
                self.default_model_dir.mkdir(parents=True, exist_ok=True)
                ai.model_folder = str(self.default_model_dir)
            elif model_folder is not None:
                cleaned = model_folder.strip()
                if not cleaned:
                    raise ValueError("Model folder path cannot be empty.")
                try:
                    resolved = Path(cleaned).expanduser().resolve()
                except OSError as exc:
                    raise ValueError(f"Invalid model folder path '{cleaned}': {exc}") from exc
                if resolved.exists() and not resolved.is_dir():
                    raise ValueError(f"Model folder path is an existing file, not a directory: {resolved}")
                try:
                    resolved.mkdir(parents=True, exist_ok=True)
                except OSError as exc:
                    raise ValueError(f"Cannot access or create model folder '{resolved}': {exc}") from exc
                ai.model_folder = str(resolved)
            if selected_tagger is not None:
                from .models_registry import PACKS_BY_ID
                pack = PACKS_BY_ID.get(selected_tagger)
                if pack is None or pack.family not in ("tagger", "vision_review"):
                    raise ValueError(f"Unsupported tagging model: '{selected_tagger}'.")
                ai.selected_tagger = str(selected_tagger)
            if combine_adult_with_clip is not None:
                ai.combine_adult_with_clip = bool(combine_adult_with_clip)
            if review_mode is not None:
                if review_mode not in ("selective", "qwen_only", "full_review"):
                    raise ValueError(f"Unsupported review_mode: {review_mode}")
                ai.review_mode = review_mode
            if use_vision_for_faces is not None:
                ai.use_vision_for_faces = bool(use_vision_for_faces)
            if prefer_gpu is not None:
                ai.prefer_gpu = bool(prefer_gpu)
            if auto_check_model_updates is not None:
                ai.auto_check_model_updates = bool(auto_check_model_updates)
            if model_update_check_interval_hours is not None:
                ai.model_update_check_interval_hours = max(1, int(model_update_check_interval_hours))
            if last_model_update_check_at is not None:
                ai.last_model_update_check_at = float(last_model_update_check_at)
            if face_ensemble_enabled is not None:
                ai.face_ensemble_enabled = bool(face_ensemble_enabled)
            if filter_male_costars is not None:
                ai.filter_male_costars = bool(filter_male_costars)
            if hide_male_costar_groups is not None:
                ai.hide_male_costar_groups = bool(hide_male_costar_groups)
            if enable_rotated_face_detection is not None:
                ai.enable_rotated_face_detection = bool(enable_rotated_face_detection)
            if enable_temporal_tracklets is not None:
                ai.enable_temporal_tracklets = bool(enable_temporal_tracklets)
            if enable_asnorm_graph_clustering is not None:
                ai.enable_asnorm_graph_clustering = bool(enable_asnorm_graph_clustering)
            if enable_folder_assisted_grouping is not None:
                ai.enable_folder_assisted_grouping = bool(enable_folder_assisted_grouping)
            if enable_exemplar_quality_gate is not None:
                ai.enable_exemplar_quality_gate = bool(enable_exemplar_quality_gate)
            if enable_scene_aware_sampling is not None:
                ai.enable_scene_aware_sampling = bool(enable_scene_aware_sampling)
            if enable_costar_dense_sampling is not None:
                ai.enable_costar_dense_sampling = bool(enable_costar_dense_sampling)
            if prefer_512d_backbone is not None:
                ai.prefer_512d_backbone = bool(prefer_512d_backbone)
            if clustering_mode is not None:
                if clustering_mode not in ("global_graph", "legacy_pairwise"):
                    raise ValueError(f"Unsupported clustering_mode: {clustering_mode}")
                ai.clustering_mode = clustering_mode
            if grouping_thresholds_json is not None:
                raw_th = str(grouping_thresholds_json).strip()
                if raw_th:
                    import math as _math
                    parsed_th = json.loads(raw_th)
                    if not isinstance(parsed_th, dict):
                        raise ValueError("grouping_thresholds_json must be a JSON object")
                    for tk, tv in parsed_th.items():
                        try:
                            fv = float(tv)
                        except (TypeError, ValueError) as exc:
                            raise ValueError(f"Threshold '{tk}' must be a finite number between 0.20 and 0.99") from exc
                        if not _math.isfinite(fv) or not (0.20 <= fv <= 0.99):
                            raise ValueError(f"Threshold '{tk}' must be a finite number between 0.20 and 0.99")
                ai.grouping_thresholds_json = raw_th
            if enable_body_cues is not None:
                ai.enable_body_cues = bool(enable_body_cues)
            if enable_grouping_adapter is not None:
                ai.enable_grouping_adapter = bool(enable_grouping_adapter)
            if enable_multi_prototypes is not None:
                ai.enable_multi_prototypes = bool(enable_multi_prototypes)
            if enable_incremental_grouping is not None:
                ai.enable_incremental_grouping = bool(enable_incremental_grouping)
            if enable_face_scan_queue is not None:
                ai.enable_face_scan_queue = bool(enable_face_scan_queue)
            if enable_hwaccel_frames is not None:
                ai.enable_hwaccel_frames = bool(enable_hwaccel_frames)
            if enable_gpu_batching is not None:
                ai.enable_gpu_batching = bool(enable_gpu_batching)
            self.save()
            return ai

    def profile_dir(self, profile: str) -> Path:
        if profile not in ("default", "superuser"):
            raise ValueError(f"Invalid profile: {profile}")
        d = self.data_dir / "profiles" / profile
        d.mkdir(parents=True, exist_ok=True)
        return d

    def profile_media_dir(self, profile: str, kind: str) -> Path:
        d = self.profile_dir(profile) / "cache" / kind
        d.mkdir(parents=True, exist_ok=True)
        return d

    def tls_dir(self) -> Path:
        d = self.data_dir / "tls"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def model_dir(self) -> Path:
        p = Path(self.config.ai.model_folder).expanduser().resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p
