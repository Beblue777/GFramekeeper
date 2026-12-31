"""Incremental Auto-group: match new or changed videos against existing actresses.

Candidates are retrieved from the current catalogue's prototype index, then
committed only when the same visual gates used by full Auto-group pass.
AdaFace IR-101, ArcFace W600K, and SFace are always compared strictly within
their own matching embedding space, with role contradiction and optional Vision
veto checks enabled.
"""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .crypto import strip_encrypted_suffix
from .grouping import (
    BACKBONE_512_VERY_STRONG,
    SFACE_SANITY_MIN,
    STRONG_SINGLE_MERGE_COS,
    _bytes_to_emb,
    _is_clean_saved_obs,
    _is_distinct_frame,
    _load_bgr_from_profile_or_abs,
    _model_conflict,
    _rebuild_all_prototypes,
    _recompute_primary_actresses,
    _roles_contradict,
    auto_group_saved_faces,
    merge_actress_records,
    persist_borderline_suggestions,
    count_borderline_suggestions,
    persist_merge_provenance,
    persist_vision_vetoes,
    remap_borderline_after_merges,
)
from .grouping_adapter import apply_adapter_for_vec, load_adapter, maybe_retrain_adapter
from .grouping_calibration import active_thresholds
from .prototypes import build_prototypes, consensus_prototype_similarity
from .vector_index import VectorIndex, index_path_for, rebuild_index_from_db


INCREMENTAL_MATCH_COS = 0.62
INCREMENTAL_MATCH_COS_512 = 0.54


def _profile_from_rows(
    rows: list[Any],
    adapter: Optional[dict[str, Any]],
    *,
    pinned_obs_ids: Optional[set[int]] = None,
    enable_exemplar_quality_gate: bool = True,
    reference_vecs: Optional[dict[str, np.ndarray]] = None,
) -> Optional[dict[str, Any]]:
    clean_rows = []
    for r in rows:
        d = dict(r)
        if (not enable_exemplar_quality_gate) or _is_clean_saved_obs(d) or (pinned_obs_ids and int(d.get("id") or 0) in pinned_obs_ids):
            clean_rows.append(d)
    if not clean_rows and not reference_vecs:
        return None

    fprobs = [float(d["female_prob"]) for d in clean_rows if d.get("female_prob") is not None]
    mean_fprob = round(float(np.mean(fprobs)), 4) if fprobs else None
    crop_rel = next((str(d["crop_asset_rel"]) for d in clean_rows if d.get("crop_asset_rel")), None)

    def _build_space(col: str, space: str) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        vecs: list[np.ndarray] = []
        pins: list[bool] = []
        if reference_vecs and reference_vecs.get(space) is not None:
            rvec = reference_vecs[space]
            if adapter and adapter.get("active"):
                try:
                    rvec = apply_adapter_for_vec(rvec, adapter, space=space)
                except TypeError:
                    rvec = apply_adapter_for_vec(rvec, adapter)
            vecs.append(rvec)
            pins.append(True)
        for d in clean_rows:
            blob = d.get(col)
            if not blob:
                continue
            vec = _bytes_to_emb(blob)
            if adapter and adapter.get("active"):
                try:
                    vec = apply_adapter_for_vec(vec, adapter, space=space)
                except TypeError:
                    vec = apply_adapter_for_vec(vec, adapter)
            vecs.append(vec)
            pins.append(bool(pinned_obs_ids and int(d.get("id") or 0) in pinned_obs_ids))
        if not vecs:
            return None, None
        dim = vecs[0].shape[0]
        filtered = [(v, p) for v, p in zip(vecs, pins) if v.shape[0] == dim]
        if not filtered:
            return None, None
        mat = np.stack([v for v, _p in filtered], axis=0)
        pmask = np.array([p for _v, p in filtered], dtype=bool)
        proto = build_prototypes(mat, pinned_mask=pmask if pmask.any() else None)
        return proto, proto[0]

    ada_p, ada_q = _build_space("emb_adaface", "adaface")
    w_p, w_q = _build_space("emb_w600k", "w600k")
    sf_p, sf_q = _build_space("embedding", "sface")
    if ada_p is None and w_p is None and sf_p is None:
        return None
    primary_space = "adaface" if ada_p is not None else ("w600k" if w_p is not None else "sface")
    primary = ada_p if ada_p is not None else (w_p if w_p is not None else sf_p)
    query = ada_q if ada_q is not None else (w_q if w_q is not None else sf_q)
    return {
        "adaface": ada_p,
        "w600k": w_p,
        "sface": sf_p,
        "primary": primary,
        "primary_space": primary_space,
        "query": query,
        "female_prob": mean_fprob,
        "crop_asset_rel": crop_rel,
    }


def _actress_profile(
    conn: Any,
    actress_id: int,
    adapter: Optional[dict[str, Any]],
    *,
    enable_exemplar_quality_gate: bool = True,
) -> Optional[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT id, embedding, emb_w600k, emb_adaface, female_prob, crop_asset_rel,
               det_score, sharpness, pose_yaw, pose_pitch, bbox_json,
               occlusion_score, detector_kind
        FROM face_observations
        WHERE actress_id = ? AND eligible_cross_video = 1
        """,
        (actress_id,),
    ).fetchall()
    pinned: set[int] = set()
    try:
        pinned = {
            int(r[0])
            for r in conn.execute(
                "SELECT observation_id FROM actress_anchor_faces WHERE actress_id = ? AND observation_id IS NOT NULL",
                (actress_id,),
            )
        }
    except Exception:
        pass
    ref_vecs: dict[str, np.ndarray] = {}
    try:
        rr = conn.execute(
            "SELECT reference_embedding, ref_emb_w600k, ref_emb_adaface FROM actresses WHERE id = ?",
            (actress_id,),
        ).fetchone()
        if rr:
            if rr["ref_emb_adaface"]:
                ref_vecs["adaface"] = _bytes_to_emb(rr["ref_emb_adaface"])
            if rr["ref_emb_w600k"]:
                ref_vecs["w600k"] = _bytes_to_emb(rr["ref_emb_w600k"])
            if rr["reference_embedding"]:
                ref_vecs["sface"] = _bytes_to_emb(rr["reference_embedding"])
    except Exception:
        pass
    return _profile_from_rows(
        rows,
        adapter,
        pinned_obs_ids=pinned,
        enable_exemplar_quality_gate=enable_exemplar_quality_gate,
        reference_vecs=ref_vecs or None,
    )


def _space_sim(left: Optional[np.ndarray], right: Optional[np.ndarray], enable_multi: bool) -> Optional[float]:
    if left is None or right is None or left.shape[1] != right.shape[1]:
        return None
    if enable_multi:
        return float(consensus_prototype_similarity(left, right))
    return float(np.dot(left[0], right[0]))


def _pair_allowed_detailed(
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    sface_floor: float,
    floor_512: float,
    enable_multi_prototypes: bool,
    prefer_512d_backbone: bool = True,
) -> tuple[bool, float, float, Optional[float]]:
    ada_score = _space_sim(left.get("adaface"), right.get("adaface"), enable_multi_prototypes)
    w_score = _space_sim(left.get("w600k"), right.get("w600k"), enable_multi_prototypes)
    sf_score = _space_sim(left.get("sface"), right.get("sface"), enable_multi_prototypes)

    # Role contradiction check (matching legacy clustering, with strong SFace >= 0.72 override).
    if _roles_contradict(left.get("female_prob"), right.get("female_prob")) and (sf_score is None or sf_score < 0.72):
        return False, float(sf_score if sf_score is not None else 0.0), float(sface_floor), sf_score

    # Pick richest SHARED backbone space — never compare AdaFace against W600K.
    if prefer_512d_backbone and (ada_score is not None or w_score is not None):
        # Require disagreement check when both 512-D models are present (no silent max() bypass!).
        if ada_score is not None and w_score is not None:
            if (ada_score < 0.32 or w_score < 0.34) and (sf_score is None or sf_score < 0.72):
                return False, min(ada_score, w_score), float(floor_512), sf_score
            score = ada_score if ada_score >= w_score else w_score
        else:
            score = ada_score if ada_score is not None else float(w_score)
        if score < floor_512:
            return False, score, float(floor_512), sf_score
        if sf_score is not None and sf_score < SFACE_SANITY_MIN and score < BACKBONE_512_VERY_STRONG:
            return False, score, float(floor_512), sf_score
        ev = {
            "max_sim": float(sf_score if sf_score is not None else score),
            "adaface_anchor_sim": ada_score,
            "adaface_max_sim": ada_score,
            "w600k_anchor_sim": w_score,
            "w600k_max_sim": w_score,
            "aux_mode": None,
            "aux_anchor_sim": None,
            "aux_max_sim": None,
        }
        if _model_conflict(ev):
            return False, score, float(floor_512), sf_score
        return True, score, float(floor_512), sf_score

    floor = max(float(sface_floor), STRONG_SINGLE_MERGE_COS)
    if sf_score is None:
        return False, 0.0, floor, None
    if sf_score < floor:
        return False, sf_score, floor, sf_score
    return True, sf_score, floor, sf_score


def _pair_allowed(
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    sface_floor: float,
    floor_512: float,
    enable_multi_prototypes: bool,
    prefer_512d_backbone: bool = True,
) -> tuple[bool, float]:
    ok, score, _pf, _sf = _pair_allowed_detailed(
        left,
        right,
        sface_floor=sface_floor,
        floor_512=floor_512,
        enable_multi_prototypes=enable_multi_prototypes,
        prefer_512d_backbone=prefer_512d_backbone,
    )
    return ok, score


def incremental_group_saved_faces(
    *,
    db: Any,
    config_store: Any,
    profile: str,
    preview_key: Optional[bytes] = None,
    face_engine: Any = None,
    vision_reviewer: Any = None,
    progress_cb: Any = None,
    cancel_check: Any = None,
    full_regroup: bool = False,
    save_index: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if full_regroup or not bool(getattr(config_store.config.ai, "enable_incremental_grouping", False)):
        summary = auto_group_saved_faces(
            db=db,
            config_store=config_store,
            profile=profile,
            preview_key=preview_key,
            face_engine=face_engine,
            vision_reviewer=vision_reviewer,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
            save_index=save_index,
        )
        summary["grouping_mode"] = "full"
        summary["grouping_elapsed_sec"] = round(time.perf_counter() - t0, 4)
        if save_index:
            _sync_index(db, config_store, profile, preview_key=preview_key)
        return summary

    ai_cfg = config_store.config.ai
    use_adapter = bool(getattr(ai_cfg, "enable_grouping_adapter", True))
    use_vision = bool(getattr(ai_cfg, "use_vision_for_faces", False))
    prefer_512d = bool(getattr(ai_cfg, "prefer_512d_backbone", True))
    enable_quality_gate = bool(getattr(ai_cfg, "enable_exemplar_quality_gate", True))
    filter_male_costars = bool(getattr(ai_cfg, "filter_male_costars", True))
    review_mode = str(getattr(ai_cfg, "review_mode", "selective") or "selective")
    dest = index_path_for(config_store.profile_dir(profile))
    index = VectorIndex()
    adapter = None
    adapter_retrained = False
    if use_adapter:
        _retrain_res = maybe_retrain_adapter(db)
        adapter_retrained = bool(_retrain_res.get("retrained"))
        with db.read() as conn:
            adapter = load_adapter(conn)

    th = active_thresholds(config_store, db=db)
    sface_floor = float(th.get("incremental_match_cos", th.get("strong_single_merge_cos", INCREMENTAL_MATCH_COS)))
    floor_512 = float(th.get("incremental_match_cos_512", INCREMENTAL_MATCH_COS_512))
    enable_multi = bool(getattr(ai_cfg, "enable_multi_prototypes", True))

    vision_calls = 0
    vision_ready = False
    if use_vision and vision_reviewer is not None:
        try:
            readiness = vision_reviewer.registry.check_active_readiness(
                model_id="multi-model-vision",
                review_mode=review_mode,
            )
            vision_ready = bool(readiness.get("ready")) and bool(getattr(vision_reviewer, "is_runtime_available", lambda: True)())
        except Exception:
            vision_ready = False

    assigned = 0
    examined = 0
    proto_cache: dict[int, dict[str, Any]] = {}
    named: dict[int, tuple[bool, str]] = {}
    excl_adj: dict[int, set[int]] = defaultdict(set)
    merged_singletons: set[int] = set()
    # Remember each singleton's original profile so merging C into {A, B} verifies direct agreement with ALL members.
    singleton_member_profiles: dict[int, list[dict[str, Any]]] = {}
    with db.read() as conn:
        for r in conn.execute("SELECT actress_a, actress_b FROM actress_exclusions"):
            ia, ib = int(r[0]), int(r[1])
            excl_adj[ia].add(ib)
            excl_adj[ib].add(ia)
        # Older/partially rebuilt catalogues may lack the exclusion row even
        # though the two tracks still share a frame. Include unpromoted tiles.
        for key, owners in conn.execute(
            "SELECT frame_key, GROUP_CONCAT(DISTINCT actress_id) FROM face_observations "
            "WHERE actress_id IS NOT NULL AND source_kind != 'reference' "
            "GROUP BY video_id, frame_key HAVING MIN(actress_id) != MAX(actress_id)"
        ):
            if _is_distinct_frame(key):
                ids_in_frame = {int(a) for a in owners.split(",")}
                for aid in ids_in_frame:
                    excl_adj[aid].update(ids_in_frame - {aid})
        rows = conn.execute(
            """
            SELECT v.id AS video_id, v.primary_actress_id AS actress_id, v.primary_actress_locked,
                   a.is_named, a.cover_locked, a.is_favorite, a.reference_embedding IS NOT NULL AS has_reference,
                   COALESCE(gs.group_size, 0) AS group_size
            FROM videos v
            LEFT JOIN actresses a ON a.id = v.primary_actress_id
            LEFT JOIN (
                SELECT primary_actress_id AS aid, COUNT(*) AS group_size
                FROM videos
                WHERE probe_status = 'ok' AND is_missing = 0 AND primary_actress_id IS NOT NULL
                GROUP BY primary_actress_id
            ) gs ON gs.aid = v.primary_actress_id
            WHERE v.probe_status = 'ok' AND v.is_missing = 0 AND v.primary_actress_id IS NOT NULL
            ORDER BY v.id ASC
            """
        ).fetchall()
        candidates = [
            dict(r) for r in rows
            if int(r["group_size"] or 0) <= 1 and not (
                r["is_named"] or r["cover_locked"] or r["is_favorite"] or r["has_reference"] or r["primary_actress_locked"]
            )
        ]
        before_primary = {int(r[0]): r[1] for r in conn.execute(
            "SELECT id, primary_actress_id FROM videos WHERE probe_status = 'ok' AND is_missing = 0"
        )}
        pinned_by_actress: dict[int, set[int]] = defaultdict(set)
        try:
            for r in conn.execute("SELECT actress_id, observation_id FROM actress_anchor_faces WHERE observation_id IS NOT NULL"):
                pinned_by_actress[int(r[0])].add(int(r[1]))
        except Exception:
            pass
        ref_by_actress: dict[int, dict[str, np.ndarray]] = {}
        try:
            for r in conn.execute(
                "SELECT id, reference_embedding, ref_emb_w600k, ref_emb_adaface FROM actresses "
                "WHERE reference_embedding IS NOT NULL OR ref_emb_w600k IS NOT NULL OR ref_emb_adaface IS NOT NULL"
            ):
                rmap: dict[str, np.ndarray] = {}
                if r["ref_emb_adaface"]:
                    rmap["adaface"] = _bytes_to_emb(r["ref_emb_adaface"])
                if r["ref_emb_w600k"]:
                    rmap["w600k"] = _bytes_to_emb(r["ref_emb_w600k"])
                if r["reference_embedding"]:
                    rmap["sface"] = _bytes_to_emb(r["reference_embedding"])
                if rmap:
                    ref_by_actress[int(r["id"])] = rmap
        except Exception:
            pass
        obs_rows = conn.execute(
            """
            SELECT id, video_id, actress_id, embedding, emb_w600k, emb_adaface, female_prob, crop_asset_rel,
                   det_score, sharpness, pose_yaw, pose_pitch, bbox_json,
                   occlusion_score, detector_kind
            FROM face_observations
            WHERE actress_id IS NOT NULL AND eligible_cross_video = 1
            ORDER BY actress_id, det_score DESC, id
            """
        ).fetchall()
        buckets: dict[int, list[Any]] = {}
        for obs in obs_rows:
            buckets.setdefault(int(obs["actress_id"]), []).append(obs)
        # A primary credit on just one video can also be a co-star in others.
        candidates = [
            c for c in candidates
            if all(r["video_id"] == c["video_id"] for r in buckets.get(c["actress_id"], ()))
        ]
        singleton_ids = {int(c["actress_id"]) for c in candidates}
        actress_ids = set(buckets) | set(ref_by_actress)
        # Keep other co-stars indexed, but only primary identities and
        # uploaded references are targets for this incremental operation.
        targets = {int(r["actress_id"]) for r in rows} | set(ref_by_actress)
        multi_or_named_ids = targets - singleton_ids
        for aid in sorted(actress_ids):
            proto = _profile_from_rows(
                buckets.get(aid) or [],
                adapter,
                pinned_obs_ids=pinned_by_actress.get(aid),
                enable_exemplar_quality_gate=enable_quality_gate,
                reference_vecs=ref_by_actress.get(aid),
            )
            if proto is not None:
                proto_cache[aid] = proto
        for r in conn.execute("SELECT id, is_named, name FROM actresses"):
            named[int(r["id"])] = (bool(r["is_named"]), str(r["name"] or ""))

    # We already computed the exact prototypes for scoring. Build the search
    # matrix from that same snapshot. A readable disk index can predate scans,
    # edited references, or a change of adapter or quality settings.
    for sp in ("adaface", "w600k", "sface"):
        ids: list[int] = []
        matrices: list[np.ndarray] = []
        for aid, proto in proto_cache.items():
            mat = proto.get(sp)
            if mat is not None and len(mat):
                ids.extend([aid] * len(mat))
                matrices.append(mat)
        if matrices:
            index.build(ids, np.concatenate(matrices), space=sp)
    del buckets, obs_rows, matrices

    def _vision_veto(
        left: dict[str, Any],
        right: dict[str, Any],
        sim: float,
        pair_floor: float,
        sface_sim: Optional[float],
    ) -> bool:
        nonlocal vision_calls
        if not vision_ready or vision_reviewer is None or sim >= (pair_floor + 0.06) or vision_calls >= 40:
            return False
        ca, cb = left.get("crop_asset_rel"), right.get("crop_asset_rel")
        if not ca or not cb:
            return False
        pa, pb = Path(ca), Path(cb)
        na = strip_encrypted_suffix(pa.name)
        nb = strip_encrypted_suffix(pb.name)
        img_a = _load_bgr_from_profile_or_abs(config_store, profile, preview_key, ca, aad_hint=f"crop:{na}")
        img_b = _load_bgr_from_profile_or_abs(config_store, profile, preview_key, cb, aad_hint=f"crop:{nb}")
        if img_a is None or img_b is None:
            return False
        try:
            vres = vision_reviewer.review_face_pair(
                img_a,
                img_b,
                sface_cosine=float(sface_sim if sface_sim is not None else sim),
                review_mode=review_mode,
            )
            vision_calls += int(vres.get("vision_calls", 1) or 0)
            return vres.get("verdict") == "no_match" and float(vres.get("confidence", 0.0)) >= 0.72
        except Exception:
            return False

    inc_merges: list[tuple[int, int, float]] = []
    inc_committed: set[int] = set()
    inc_provenance: list[dict[str, Any]] = []
    inc_vetoes: list[dict[str, Any]] = []
    inc_borderline: list[dict[str, Any]] = []
    inc_borderline_seen: set[tuple[int, int]] = set()
    cancelled = False
    try:
        for item in candidates:
            if cancel_check and cancel_check():
                cancelled = True
                break
            aid = int(item["actress_id"])
            left = proto_cache.get(aid)
            if left is None:
                continue
            examined += 1
            hit_scores: dict[int, float] = {}
            for sp in (("adaface", "w600k", "sface") if prefer_512d else ("sface",)):
                mat = left.get(sp)
                if mat is None or len(mat) == 0:
                    continue
                for query in (mat if enable_multi else mat[:1]):
                    for other_id, sc in index.search(query, k=9 + len(excl_adj.get(aid, ())), space=sp):
                        if other_id != aid and (other_id not in hit_scores or sc > hit_scores[other_id]):
                            hit_scores[other_id] = sc
            best_multi: tuple[int, float, float, Optional[float]] | None = None
            multi_hits: list[tuple[int, float]] = []
            best_single: tuple[int, float, float, Optional[float]] | None = None
            single_hits: list[tuple[int, float]] = []
            for other_id, _sim in sorted(hit_scores.items(), key=lambda kv: kv[1], reverse=True):
                if other_id == aid or other_id not in targets or other_id in excl_adj.get(aid, ()):
                    continue
                right = proto_cache.get(other_id)
                if right is None:
                    continue
                # Anti-chaining for merged singletons: allow C to join {A, B} ONLY if C passes gates against EVERY member.
                if aid in merged_singletons or other_id in merged_singletons:
                    if any(
                        not _pair_allowed_detailed(
                            lp, rp, sface_floor=sface_floor, floor_512=floor_512,
                            enable_multi_prototypes=enable_multi, prefer_512d_backbone=prefer_512d,
                        )[0]
                        for lp in singleton_member_profiles.get(aid, [left])
                        for rp in singleton_member_profiles.get(other_id, [right])
                    ):
                        continue
                n1 = named.get(aid, (False, ""))
                n2 = named.get(other_id, (False, ""))
                if n1[0] and n2[0] and n1[1].strip() and n2[1].strip() and n1[1].strip().lower() != n2[1].strip().lower():
                    continue
                ok, score, pair_floor, sf_sim = _pair_allowed_detailed(
                    left,
                    right,
                    sface_floor=sface_floor,
                    floor_512=floor_512,
                    enable_multi_prototypes=enable_multi,
                    prefer_512d_backbone=prefer_512d,
                )
                if not ok:
                    if score >= (pair_floor - 0.05) and (sf_sim is None or sf_sim >= SFACE_SANITY_MIN):
                        bkey = (min(aid, other_id), max(aid, other_id))
                        if bkey not in inc_borderline_seen:
                            inc_borderline_seen.add(bkey)
                            ca = left.get("crop_asset_rel") if aid <= other_id else right.get("crop_asset_rel")
                            cb = right.get("crop_asset_rel") if aid <= other_id else left.get("crop_asset_rel")
                            inc_borderline.append({
                                "actress_a": bkey[0],
                                "actress_b": bkey[1],
                                "score": round(float(score), 4),
                                "crop_a": ca,
                                "crop_b": cb,
                                "is_512": bool(pair_floor < sface_floor),
                                "reason": "incremental_borderline",
                            })
                    continue
                if other_id in multi_or_named_ids:
                    multi_hits.append((other_id, score))
                    if best_multi is None or score > best_multi[1]:
                        best_multi = (other_id, score, pair_floor, sf_sim)
                else:
                    single_hits.append((other_id, score))
                    if best_single is None or score > best_single[1]:
                        best_single = (other_id, score, pair_floor, sf_sim)

            def _has_close_incompatible_rival(
                best_cand: tuple[int, float, float, Optional[float]],
                all_hits: list[tuple[int, float]],
            ) -> bool:
                bid, bsc = best_cand[0], best_cand[1]
                bp = proto_cache.get(bid)
                if bp is None:
                    return False
                bn = named.get(bid, (False, ""))
                for oid, osc in all_hits:
                    if oid == bid or (bsc - osc) >= 0.04:
                        continue
                    if oid in excl_adj.get(bid, ()):
                        return True
                    on = named.get(oid, (False, ""))
                    if bn[0] and on[0] and bn[1].strip() and on[1].strip() and bn[1].strip().lower() != on[1].strip().lower():
                        return True
                    op = proto_cache.get(oid)
                    if op is not None and not _pair_allowed_detailed(
                        bp,
                        op,
                        sface_floor=sface_floor,
                        floor_512=floor_512,
                        enable_multi_prototypes=enable_multi,
                        prefer_512d_backbone=prefer_512d,
                    )[0]:
                        return True
                return False

            # Require >= 0.04 rival margin ONLY against an incompatible competing identity
            # (never suppress matches because the same actress has multiple videos!).
            if best_multi is not None and _has_close_incompatible_rival(best_multi, multi_hits):
                oid, osc, opf, _osf = best_multi
                bkey = (min(aid, oid), max(aid, oid))
                if bkey not in inc_borderline_seen:
                    inc_borderline_seen.add(bkey)
                    rp = proto_cache.get(oid) or {}
                    ca = left.get("crop_asset_rel") if aid <= oid else rp.get("crop_asset_rel")
                    cb = rp.get("crop_asset_rel") if aid <= oid else left.get("crop_asset_rel")
                    inc_borderline.append({
                        "actress_a": bkey[0],
                        "actress_b": bkey[1],
                        "score": round(float(osc), 4),
                        "crop_a": ca,
                        "crop_b": cb,
                        "is_512": bool(opf < sface_floor),
                        "reason": "incremental_borderline,asnorm_held",
                    })
                best_multi = None
            if best_single is not None and _has_close_incompatible_rival(best_single, single_hits):
                oid, osc, opf, _osf = best_single
                bkey = (min(aid, oid), max(aid, oid))
                if bkey not in inc_borderline_seen:
                    inc_borderline_seen.add(bkey)
                    rp = proto_cache.get(oid) or {}
                    ca = left.get("crop_asset_rel") if aid <= oid else rp.get("crop_asset_rel")
                    cb = rp.get("crop_asset_rel") if aid <= oid else left.get("crop_asset_rel")
                    inc_borderline.append({
                        "actress_a": bkey[0],
                        "actress_b": bkey[1],
                        "score": round(float(osc), 4),
                        "crop_a": ca,
                        "crop_b": cb,
                        "is_512": bool(opf < sface_floor),
                        "reason": "incremental_borderline,asnorm_held",
                    })
                best_single = None

            # Prefer joining an existing named/multi-video actress over pairing two singletons.
            chosen = best_multi or best_single
            if chosen is not None:
                other_id, chosen_sim, chosen_floor, chosen_sf = chosen
                right = proto_cache[other_id]
                if _vision_veto(left, right, chosen_sim, chosen_floor, chosen_sf):
                    inc_vetoes.append({
                        "actress_a": min(aid, other_id),
                        "actress_b": max(aid, other_id),
                        "confidence": 0.72,
                        "reason": "vision_veto",
                    })
                    excl_adj[aid].add(other_id)
                    excl_adj[other_id].add(aid)
                    continue
                if cancel_check and cancel_check():
                    cancelled = True
                    break
                if other_id in multi_or_named_ids:
                    winner, absorbed = other_id, aid
                else:
                    # Canonical lower-ID-wins for unnamed singleton pairs.
                    winner, absorbed = (min(aid, other_id), max(aid, other_id))
                merged_ok = False
                refreshed = None
                with db.tx() as conn:
                    if merge_actress_records(conn, winner, absorbed, is_manual=False).get("merged"):
                        merged_ok = True
                        refreshed = _actress_profile(
                            conn,
                            winner,
                            adapter,
                            enable_exemplar_quality_gate=enable_quality_gate,
                        )
                if merged_ok:
                    assigned += 1
                    inc_merges.append((winner, absorbed, round(chosen_sim, 4)))
                    inc_committed.add(absorbed)
                    inc_provenance.append({
                        "winner_id": winner,
                        "absorbed_id": absorbed,
                        "rule": "incremental",
                        "score": float(chosen_sim),
                        "max_sim": float(chosen_sf if chosen_sf is not None else chosen_sim),
                        "anchor_sim": float(chosen_sf if chosen_sf is not None else chosen_sim),
                        "consensus_sim": float(chosen_sim),
                    })
                    if winner not in multi_or_named_ids or absorbed in merged_singletons:
                        merged_singletons.add(winner)
                        prev_w = singleton_member_profiles.setdefault(winner, [])
                        if not prev_w:
                            w_orig = proto_cache.get(winner)
                            if w_orig is not None:
                                prev_w.append(w_orig)
                        # Preserve absorbed singleton's member profiles even when winner < absorbed!
                        absorbed_members = singleton_member_profiles.pop(absorbed, None)
                        if absorbed_members:
                            prev_w.extend(absorbed_members)
                        else:
                            a_orig = proto_cache.get(absorbed)
                            if a_orig is not None:
                                prev_w.append(a_orig)
                    absorbed_excls = excl_adj.pop(absorbed, set())
                    for other in absorbed_excls:
                        if other == winner:
                            continue
                        excl_adj[other].discard(absorbed)
                        excl_adj[other].add(winner)
                        excl_adj[winner].add(other)
                    index.remove(absorbed)
                    proto_cache.pop(absorbed, None)
                    if refreshed is not None:
                        proto_cache[winner] = refreshed
                        for sp in ("adaface", "w600k", "sface"):
                            mat = refreshed.get(sp)
                            if mat is not None and len(mat) > 0:
                                index.add_or_replace_many(winner, mat, space=sp)

        # A close card can merge before it is compared with a named neighbour.
        # Recheck each surviving winner so that review pair is not lost.
        if inc_merges and not cancelled:
            winner_map = {int(absorbed): int(winner) for winner, absorbed, _score in inc_merges}

            def _surviving_winner(aid: int) -> int:
                cur = int(aid)
                seen: set[int] = set()
                while cur in winner_map and cur not in seen:
                    seen.add(cur)
                    cur = winner_map[cur]
                return cur

            rechecked: set[int] = set()
            for winner, _absorbed, _score in inc_merges:
                aid = _surviving_winner(int(winner))
                if aid in rechecked:
                    continue
                rechecked.add(aid)
                left = proto_cache.get(aid)
                if left is None:
                    continue
                hit_scores: dict[int, float] = {}
                for sp in (("adaface", "w600k", "sface") if prefer_512d else ("sface",)):
                    mat = left.get(sp)
                    if mat is None or len(mat) == 0:
                        continue
                    for query in (mat if enable_multi else mat[:1]):
                        for other_id, sc in index.search(query, k=9 + len(excl_adj.get(aid, ())), space=sp):
                            if other_id != aid and (other_id not in hit_scores or sc > hit_scores[other_id]):
                                hit_scores[other_id] = sc
                for other_id, _sim in sorted(hit_scores.items(), key=lambda kv: kv[1], reverse=True):
                    if other_id == aid or other_id not in targets or other_id in excl_adj.get(aid, ()):
                        continue
                    right = proto_cache.get(other_id)
                    if right is None:
                        continue
                    n1 = named.get(aid, (False, ""))
                    n2 = named.get(other_id, (False, ""))
                    if n1[0] and n2[0] and n1[1].strip() and n2[1].strip() and n1[1].strip().lower() != n2[1].strip().lower():
                        continue
                    ok, score, pair_floor, sf_sim = _pair_allowed_detailed(
                        left,
                        right,
                        sface_floor=sface_floor,
                        floor_512=floor_512,
                        enable_multi_prototypes=enable_multi,
                        prefer_512d_backbone=prefer_512d,
                    )
                    if ok:
                        continue
                    if score >= (pair_floor - 0.05) and (sf_sim is None or sf_sim >= SFACE_SANITY_MIN):
                        bkey = (min(aid, other_id), max(aid, other_id))
                        if bkey not in inc_borderline_seen:
                            inc_borderline_seen.add(bkey)
                            ca = left.get("crop_asset_rel") if aid <= other_id else right.get("crop_asset_rel")
                            cb = right.get("crop_asset_rel") if aid <= other_id else left.get("crop_asset_rel")
                            inc_borderline.append({
                                "actress_a": bkey[0],
                                "actress_b": bkey[1],
                                "score": round(float(score), 4),
                                "crop_a": ca,
                                "crop_b": cb,
                                "is_512": bool(pair_floor < sface_floor),
                                "reason": "incremental_borderline",
                            })
    finally:
        if vision_calls > 0:
            unload_fn = getattr(getattr(vision_reviewer, "backend", None), "unload", None)
            if callable(unload_fn):
                try:
                    unload_fn()
                except Exception:
                    pass

    if inc_vetoes or inc_provenance or inc_committed or inc_borderline:
        winner_map = {
            int(absorbed): int(winner)
            for winner, absorbed, _score in inc_merges
            if int(absorbed) in inc_committed
        }

        def _surviving(aid: int) -> int:
            cur = int(aid)
            seen: set[int] = set()
            while cur in winner_map and cur not in seen:
                seen.add(cur)
                cur = winner_map[cur]
            return cur

        with db.tx() as conn:
            if inc_vetoes:
                # A vetoed card can still merge with a third card later in this pass.
                persist_vision_vetoes(conn, [
                    {**v, "actress_a": _surviving(v["actress_a"]), "actress_b": _surviving(v["actress_b"])}
                    for v in inc_vetoes
                ])
            if inc_provenance:
                persist_merge_provenance(conn, inc_provenance)
            if inc_committed:
                _recompute_primary_actresses(conn, filter_male_costars=filter_male_costars)
                try:
                    from .grouping_calibration import remap_calibration_after_merges
                    remap_calibration_after_merges(conn, inc_merges, inc_committed)
                except Exception:
                    pass
                remap_borderline_after_merges(conn, inc_merges, inc_committed)
            if inc_borderline:
                filtered_bl = []
                for bp in inc_borderline:
                    sa = _surviving(int(bp["actress_a"]))
                    sb = _surviving(int(bp["actress_b"]))
                    if sa == sb:
                        continue
                    item = dict(bp)
                    if sa > sb:
                        item["actress_a"], item["actress_b"] = sb, sa
                        item["crop_a"], item["crop_b"] = bp.get("crop_b"), bp.get("crop_a")
                    else:
                        item["actress_a"], item["actress_b"] = sa, sb
                    # Persistence keeps the strongest candidate and filters remapped vetoes.
                    filtered_bl.append(item)
                if filtered_bl:
                    persist_borderline_suggestions(conn, filtered_bl)

    if save_index:
        index.save(dest, profile=profile, preview_key=preview_key)
    if enable_multi and assigned > 0:
        try:
            _rebuild_all_prototypes(db, config_store)
        except Exception:
            pass
    with db.read() as conn:
        pending_reviews = count_borderline_suggestions(conn)
        after_primary = {int(r[0]): r[1] for r in conn.execute(
            "SELECT id, primary_actress_id FROM videos WHERE probe_status = 'ok' AND is_missing = 0"
        )}
    videos_displayed = sum(aid is not None for aid in after_primary.values())
    reassigned = sum(aid != before_primary[vid] for vid, aid in after_primary.items() if vid in before_primary)
    elapsed = round(time.perf_counter() - t0, 4)
    if progress_cb and not cancelled:
        progress_cb("Incremental grouping", 1.0, {"groups_merged": assigned, "grouping_elapsed_sec": elapsed})
    return {
        "groups_examined": examined,
        "groups_merged": assigned,
        "groups_split": 0,
        "videos_rechecked": 0,
        "named_outliers_ejected": 0,
        "videos_reassigned": reassigned,
        "cancelled": cancelled,
        "groups_pruned": 0,
        "videos_displayed": videos_displayed,
        "vision_calls": vision_calls,
        "used_vision_review": vision_calls > 0,
        "grouping_mode": "incremental",
        "grouping_elapsed_sec": elapsed,
        "index_backend": index.backend,
        "passes": 1,
        "filename_assisted_merges": 0,
        "folder_assisted_merges": 0,
        "adapter_retrained": adapter_retrained,
        "adapter_active": bool(adapter and adapter.get("active")),
        "pending_reviews": pending_reviews,
    }


def _sync_index(db: Any, config_store: Any, profile: str, preview_key: Optional[bytes] = None) -> None:
    dest = index_path_for(config_store.profile_dir(profile))
    use_adapter = bool(getattr(config_store.config.ai, "enable_grouping_adapter", True))
    with db.read() as conn:
        adapter = None
        if use_adapter:
            try:
                adapter = load_adapter(conn)
            except Exception:
                adapter = None
        rebuild_index_from_db(conn, dest, adapter=adapter, use_adapter=use_adapter, profile=profile, preview_key=preview_key)


def sync_index_after_identity_change(db: Any, config_store: Any, profile: str, preview_key: Optional[bytes] = None) -> None:
    _sync_index(db, config_store, profile, preview_key=preview_key)
