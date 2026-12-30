"""Persisted nearest-neighbour index for incremental grouping.

Partitions vectors cleanly by explicit embedding space (`adaface`, `w600k`,
`sface`, or `dimN` for generic callers) so mixed 128/512 catalogues and distinct
512-D backbones never misalign indices or dot incompatible vector spaces.
Uses `np.argpartition` top-K selection on search and O(1) swap-with-last removal.
"""

from __future__ import annotations

import io
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .crypto import read_profile_asset, resolve_encrypted_asset_path, write_profile_asset


def _l2_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8
    return arr / norms


def _l2_vec(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    return v / (float(np.linalg.norm(v)) + 1e-8)


class VectorIndex:
    def __init__(self, dim: int = 0):
        self.dim = int(dim)
        self.backend = "numpy"
        # Maps space key ("adaface", "w600k", "sface", or "dimN") -> (ids, L2-normalized matrix)
        self._spaces: dict[str, tuple[list[int], np.ndarray]] = {}
        self._primary_space: Optional[str] = None

    def _space_key(self, dim: int, space: Optional[str]) -> str:
        if space:
            return str(space)
        return f"dim{int(dim)}"

    @property
    def ids(self) -> list[int]:
        seen: list[int] = []
        s: set[int] = set()
        for sp_ids, _mat in self._spaces.values():
            for item_id in sp_ids:
                if item_id not in s:
                    s.add(item_id)
                    seen.append(item_id)
        return seen

    @property
    def vectors(self) -> np.ndarray:
        if self._primary_space and self._primary_space in self._spaces:
            return self._spaces[self._primary_space][1]
        if self._spaces:
            first_key = next(iter(self._spaces))
            return self._spaces[first_key][1]
        return np.zeros((0, max(1, self.dim)), dtype=np.float32)

    @property
    def dims(self) -> list[int]:
        if self._primary_space and self._primary_space in self._spaces:
            sp_ids, mat = self._spaces[self._primary_space]
            return [int(mat.shape[1]) if mat.ndim == 2 and mat.size else self.dim] * len(sp_ids)
        return []

    def build(self, ids: list[int], vectors: np.ndarray, *, space: Optional[str] = None) -> None:
        id_list = [int(i) for i in ids]
        if len(id_list) == 0:
            if space:
                self._spaces.pop(str(space), None)
            else:
                self._spaces.clear()
                self._primary_space = None
            return
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        dim = int(arr.shape[1])
        key = self._space_key(dim, space)
        if space is None:
            self._spaces.clear()
        self._spaces[key] = (id_list, _l2_rows(arr))
        if self._primary_space is None or space is None:
            self._primary_space = key
            self.dim = dim

    def add_or_replace(self, item_id: int, vector: np.ndarray, *, space: Optional[str] = None) -> None:
        iid = int(item_id)
        vec = _l2_vec(vector)
        dim = int(vec.shape[0])
        key = self._space_key(dim, space)
        if key not in self._spaces:
            self._spaces[key] = ([iid], vec.reshape(1, -1))
            if self._primary_space is None:
                self._primary_space = key
                self.dim = dim
            return
        sp_ids, mat = self._spaces[key]
        if iid in sp_ids:
            idx = sp_ids.index(iid)
            if mat.ndim == 2 and mat.shape[1] == dim:
                mat[idx] = vec
                return
            self.remove(iid, space=key)
            sp_ids, mat = self._spaces.get(key, ([], np.zeros((0, dim), dtype=np.float32)))
        sp_ids.append(iid)
        if mat.size == 0 or mat.shape[1] != dim:
            mat = vec.reshape(1, -1)
        else:
            mat = np.vstack([mat, vec.reshape(1, -1)])
        self._spaces[key] = (sp_ids, mat)

    def remove(self, item_id: int, *, space: Optional[str] = None) -> None:
        """O(1) swap-with-last removal of ALL rows for `item_id` across the requested space (or all spaces)."""
        iid = int(item_id)
        keys = [str(space)] if space else list(self._spaces.keys())
        for key in keys:
            entry = self._spaces.get(key)
            if not entry:
                continue
            sp_ids, mat = entry
            if iid not in sp_ids:
                continue
            # Remove every occurrence (multi-prototype rows share the same actress_id).
            last = len(sp_ids) - 1
            idx = 0
            while idx <= last:
                if sp_ids[idx] == iid:
                    if idx < last:
                        sp_ids[idx] = sp_ids[last]
                        mat[idx] = mat[last]
                    sp_ids.pop()
                    last -= 1
                else:
                    idx += 1
            if not sp_ids:
                self._spaces.pop(key, None)
                if self._primary_space == key:
                    self._primary_space = next(iter(self._spaces), None)
            else:
                self._spaces[key] = (sp_ids, mat[: len(sp_ids)])

    def search(self, query: np.ndarray, k: int = 8, *, space: Optional[str] = None) -> list[tuple[int, float]]:
        if not self._spaces:
            return []
        q = _l2_vec(query)
        qdim = int(q.shape[0])
        k_req = max(1, int(k))
        scored: dict[int, float] = {}
        if space is not None:
            candidate_keys = [str(space)] if str(space) in self._spaces else []
        else:
            candidate_keys = [
                key for key, (_ids, mat) in self._spaces.items()
                if mat.size and int(mat.shape[1]) == qdim
            ]
        # Over-fetch raw rows to absorb multiple prototypes per actress ID before deduping.
        row_fetch = max(k_req * 5, k_req + 16)
        for key in candidate_keys:
            sp_ids, mat = self._spaces[key]
            n = min(len(sp_ids), int(mat.shape[0]))
            if n == 0 or int(mat.shape[1]) != qdim:
                continue
            sims = mat[:n] @ q
            eff_fetch = min(n, row_fetch)
            if n > eff_fetch:
                top_idx = np.argpartition(-sims, eff_fetch - 1)[:eff_fetch]
            else:
                top_idx = np.arange(n)
            for i in top_idx:
                ii = int(i)
                iid = int(sp_ids[ii])
                sc = float(sims[ii])
                if iid not in scored or sc > scored[iid]:
                    scored[iid] = sc
        ranked = sorted(scored.items(), key=lambda item: item[1], reverse=True)
        return ranked[:k_req]

    def _serialize_payload(self) -> bytes:
        meta_json = json.dumps({
            "count": len(self.ids),
            "backend": self.backend,
            "dim": self.dim,
            "spaces": sorted(self._spaces.keys()),
        })
        payload: dict[str, Any] = {
            "backend": self.backend,
            "space_keys": np.asarray(list(self._spaces.keys()), dtype=str),
            "primary_space": str(self._primary_space or ""),
            "_meta_json": np.asarray(meta_json, dtype=str),
        }
        for idx, (key, (sp_ids, mat)) in enumerate(self._spaces.items()):
            payload[f"sp_{idx}_ids"] = np.asarray(sp_ids, dtype=np.int32)
            payload[f"sp_{idx}_vecs"] = np.asarray(mat, dtype=np.float32)
        buf = io.BytesIO()
        np.savez_compressed(buf, **payload)
        return buf.getvalue()

    def _load_from_bytes(self, raw: bytes) -> bool:
        try:
            with np.load(io.BytesIO(raw), allow_pickle=False) as data:
                self._spaces = {}
                self._primary_space = None
                if "space_keys" in data.files:
                    keys = [str(k) for k in data["space_keys"].tolist()]
                    for idx, key in enumerate(keys):
                        ik = f"sp_{idx}_ids"
                        vk = f"sp_{idx}_vecs"
                        if ik in data.files and vk in data.files:
                            sp_ids = [int(i) for i in data[ik].tolist()]
                            mat = np.asarray(data[vk], dtype=np.float32)
                            if sp_ids and mat.size:
                                self._spaces[key] = (sp_ids, mat)
                    prim = str(data["primary_space"]) if "primary_space" in data.files else ""
                    self._primary_space = prim if prim in self._spaces else next(iter(self._spaces), None)
                elif "ids" in data.files and "vectors" in data.files:
                    ids = [int(i) for i in data["ids"].tolist()]
                    vecs = np.asarray(data["vectors"], dtype=np.float32)
                    if ids and vecs.size:
                        dim = int(vecs.shape[1])
                        key = self._space_key(dim, "sface" if dim == 128 else None)
                        self._spaces[key] = (ids, vecs)
                        self._primary_space = key
                    if "mixed_ids" in data.files and "mixed_vectors" in data.files:
                        mids = [int(i) for i in data["mixed_ids"].tolist()]
                        mvecs = np.asarray(data["mixed_vectors"], dtype=np.float32)
                        for i, mid in enumerate(mids):
                            if i < len(mvecs):
                                self.add_or_replace(mid, mvecs[i])
                self.dim = int(self.vectors.shape[1]) if self.vectors.size else 0
                self.backend = "numpy"
                return True
        except Exception:
            self._spaces = {}
            self._primary_space = None
            self.dim = 0
            return False

    def save(
        self,
        path: Path,
        *,
        profile: str = "default",
        preview_key: Optional[bytes] = None,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = self._serialize_payload()
        if profile == "superuser":
            if preview_key is None:
                raise ValueError("preview_key is required to save encrypted superuser VectorIndex")
            write_profile_asset(
                path,
                raw,
                profile="superuser",
                preview_key=preview_key,
                aad_label="index:grouping_index.npz",
            )
            # Clean up any legacy plaintext or .fkenc files left from older releases.
            npz = path if path.suffix == ".npz" else Path(str(path) + ".npz")
            for legacy in (path, path.with_suffix(".json"), Path(str(npz) + ".fkenc")):
                try:
                    if legacy.is_file() and not str(legacy).endswith(".vhenc"):
                        legacy.unlink()
                except Exception:
                    pass
            return
        tmp = path.with_suffix(".tmp.npz")
        tmp.write_bytes(raw)
        os.replace(tmp, path)

    def load(
        self,
        path: Path,
        *,
        profile: str = "default",
        preview_key: Optional[bytes] = None,
    ) -> bool:
        npz = path if path.suffix == ".npz" else Path(str(path) + ".npz")
        enc = resolve_encrypted_asset_path(Path(str(npz) + ".vhenc"))
        if profile == "superuser":
            if not enc.is_file() or preview_key is None:
                return False
            try:
                raw = read_profile_asset(
                    enc,
                    profile="superuser",
                    preview_key=preview_key,
                    aad_label="index:grouping_index.npz",
                )
            except Exception:
                return False
            return self._load_from_bytes(raw)
        if not npz.is_file():
            return False
        try:
            raw = npz.read_bytes()
        except Exception:
            return False
        return self._load_from_bytes(raw)

    def add_or_replace_many(self, item_id: int, vectors: np.ndarray, *, space: Optional[str] = None) -> None:
        """Replace all indexed prototype rows for `item_id` in `space` with the rows of `vectors`."""
        iid = int(item_id)
        mat_in = np.asarray(vectors, dtype=np.float32)
        if mat_in.ndim == 1:
            mat_in = mat_in.reshape(1, -1)
        if mat_in.size == 0:
            self.remove(iid, space=space)
            return
        normed = _l2_rows(mat_in)
        dim = int(normed.shape[1])
        key = self._space_key(dim, space)
        self.remove(iid, space=key)
        if key not in self._spaces:
            self._spaces[key] = ([iid] * len(normed), normed)
            if self._primary_space is None:
                self._primary_space = key
                self.dim = dim
            return
        sp_ids, mat = self._spaces[key]
        sp_ids.extend([iid] * len(normed))
        if mat.size == 0 or mat.shape[1] != dim:
            mat = normed
        else:
            mat = np.vstack([mat, normed])
        self._spaces[key] = (sp_ids, mat)


def index_path_for(profile_dir: Path) -> Path:
    return profile_dir / "cache" / "grouping_index.npz"


def rebuild_index_from_db(
    conn: Any,
    dest: Path,
    adapter: Optional[dict[str, Any]] = None,
    *,
    use_adapter: bool = True,
    profile: str = "default",
    preview_key: Optional[bytes] = None,
) -> VectorIndex:
    from .grouping import _is_clean_saved_obs
    from .grouping_adapter import apply_adapter_for_vec, load_adapter
    from .prototypes import build_prototypes

    eff_adapter = adapter
    if eff_adapter is None and use_adapter:
        try:
            eff_adapter = load_adapter(conn)
        except Exception:
            eff_adapter = None
    elif not use_adapter:
        eff_adapter = None

    pinned_by_actress: dict[int, set[int]] = defaultdict(set)
    try:
        for r in conn.execute("SELECT actress_id, observation_id FROM actress_anchor_faces WHERE observation_id IS NOT NULL"):
            pinned_by_actress[int(r[0])].add(int(r[1]))
    except Exception:
        pass

    try:
        rows = conn.execute(
            """
            SELECT id, actress_id, embedding, emb_w600k, emb_adaface,
                   det_score, sharpness, pose_yaw, pose_pitch, bbox_json,
                   occlusion_score, detector_kind
            FROM face_observations
            WHERE actress_id IS NOT NULL AND eligible_cross_video = 1
            ORDER BY actress_id, det_score DESC
            """
        ).fetchall()
    except Exception:
        rows = conn.execute(
            """
            SELECT 0 AS id, actress_id, embedding, emb_w600k, emb_adaface
            FROM face_observations
            WHERE actress_id IS NOT NULL AND eligible_cross_video = 1
            ORDER BY actress_id, det_score DESC
            """
        ).fetchall()

    # Collect clean (and pinned) vectors per (space, actress_id), plus user-uploaded reference embeddings.
    by_space_vecs: dict[str, dict[int, tuple[list[np.ndarray], list[bool]]]] = {
        "adaface": {}, "w600k": {}, "sface": {},
    }
    col_map = (("adaface", "emb_adaface"), ("w600k", "emb_w600k"), ("sface", "embedding"))
    for r in rows:
        d = dict(r)
        aid = int(d["actress_id"])
        oid = int(d.get("id") or 0)
        is_pinned = oid in pinned_by_actress.get(aid, set())
        if ("det_score" in d) and (not is_pinned) and (not _is_clean_saved_obs(d)):
            continue
        for sp, col in col_map:
            blob = d.get(col)
            if not blob:
                continue
            vec = np.frombuffer(blob, dtype=np.float32)
            if eff_adapter and eff_adapter.get("active"):
                try:
                    vec = apply_adapter_for_vec(vec, eff_adapter, space=sp)
                except TypeError:
                    vec = apply_adapter_for_vec(vec, eff_adapter)
            entry = by_space_vecs[sp].setdefault(aid, ([], []))
            entry[0].append(_l2_vec(vec))
            entry[1].append(is_pinned)

    try:
        ref_rows = conn.execute(
            """
            SELECT id, reference_embedding, ref_emb_w600k, ref_emb_adaface
            FROM actresses
            WHERE reference_embedding IS NOT NULL OR ref_emb_w600k IS NOT NULL OR ref_emb_adaface IS NOT NULL
            """
        ).fetchall()
        for rr in ref_rows:
            rd = dict(rr)
            aid = int(rd["id"])
            for sp, col in (("adaface", "ref_emb_adaface"), ("w600k", "ref_emb_w600k"), ("sface", "reference_embedding")):
                blob = rd.get(col)
                if not blob:
                    continue
                vec = np.frombuffer(blob, dtype=np.float32)
                if eff_adapter and eff_adapter.get("active"):
                    try:
                        vec = apply_adapter_for_vec(vec, eff_adapter, space=sp)
                    except TypeError:
                        vec = apply_adapter_for_vec(vec, eff_adapter)
                entry = by_space_vecs[sp].setdefault(aid, ([], []))
                entry[0].insert(0, _l2_vec(vec))
                entry[1].insert(0, True)
    except Exception:
        pass

    index = VectorIndex()
    for sp in ("adaface", "w600k", "sface"):
        items = by_space_vecs[sp]
        if not items:
            continue
        ids = sorted(items.keys())
        all_proto_rows: list[np.ndarray] = []
        kept_ids: list[int] = []
        for aid in ids:
            vecs, pins = items[aid]
            dim = vecs[0].shape[0]
            filt = [(v, p) for v, p in zip(vecs, pins) if v.shape[0] == dim]
            if not filt:
                continue
            mat = np.stack([v for v, _p in filt], axis=0)
            pmask = np.array([p for _v, p in filt], dtype=bool)
            proto = build_prototypes(mat, pinned_mask=pmask if pmask.any() else None)
            for row in proto:
                kept_ids.append(aid)
                all_proto_rows.append(row)
        if kept_ids:
            index.build(kept_ids, np.stack(all_proto_rows, axis=0), space=sp)
    index.save(dest, profile=profile, preview_key=preview_key)
    if profile != "superuser":
        meta = dest.with_suffix(".json")
        meta.write_text(
            json.dumps({"count": len(index.ids), "backend": index.backend, "dim": index.dim, "spaces": sorted(index._spaces.keys())}),
            encoding="utf-8",
        )
    return index
