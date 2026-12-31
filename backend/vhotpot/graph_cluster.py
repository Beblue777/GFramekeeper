"""Global mutual-kNN graph clustering with must-link and cannot-link constraints.

Uses Chinese Whispers so the pipeline stays offline with no extra native deps.
Top-K neighbors and borderline candidates are extracted per GEMM tile using
`np.argpartition` so peak memory stays `O(N * K + B^2)` instead of `O(N^2)`.
Consensus prototype similarity is never overridden with raw centroid similarity,
zero-padded prototype rows are masked to `-2.0`, and explicit `must_links` are
protected through anti-chaining and named-actress repair.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Optional

import numpy as np

from .grouping import GroupProfile, _canon_pair, _l2_normalize, _model_conflict, _roles_contradict
from .prototypes import build_prototypes, consensus_prototype_similarity


GRAPH_KNN_K = 8
GRAPH_EDGE_MIN_SFACE = 0.62
GRAPH_EDGE_MIN_512 = 0.50
GRAPH_SFACE_SANITY = 0.42
GRAPH_WHISPER_ITERS = 12
GRAPH_GEMM_BLOCK = 256


def _prepare_space_data(
    groups: list[GroupProfile],
    indices: list[int],
    kind: str,
    enable_multi: bool,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], list[np.ndarray]]:
    """Return `(padded_protos, counts, cents, raw_anchors, raw_protos)` for `indices`."""
    m = len(indices)
    if m == 0:
        return None, None, None, None, []
    anchors: list[np.ndarray] = []
    protos: list[np.ndarray] = []
    for i in indices:
        g = groups[i]
        if kind == "adaface" and g.adaface_anchor is not None:
            anc = _l2_normalize(g.adaface_anchor)
            src = g.adaface_embeddings if g.adaface_embeddings is not None else anc[None]
        elif kind == "w600k" and g.w600k_anchor is not None:
            anc = _l2_normalize(g.w600k_anchor)
            src = g.w600k_embeddings if g.w600k_embeddings is not None else anc[None]
        else:
            anc = _l2_normalize(g.anchor)
            src = g.embeddings
        anchors.append(anc)
        if enable_multi:
            p = build_prototypes(src)
            protos.append(p if len(p) else anc[None])
        else:
            protos.append(anc[None])
    raw_anchors = np.stack(anchors, axis=0).astype(np.float32)
    if not enable_multi or all(len(p) <= 1 for p in protos):
        mat = np.stack([p[0] for p in protos], axis=0).astype(np.float32)
        return mat[:, None, :], np.ones(m, dtype=np.int32), mat, raw_anchors, protos

    k = max(len(p) for p in protos)
    dim = int(protos[0].shape[1])
    padded = np.zeros((m, k, dim), dtype=np.float32)
    counts = np.zeros(m, dtype=np.int32)
    cents = np.zeros((m, dim), dtype=np.float32)
    for idx, p in enumerate(protos):
        c_len = len(p)
        padded[idx, :c_len] = p
        counts[idx] = c_len
        # Anchor consensus centroid on raw observations (not unweighted prototype means) to avoid outlier drift.
        cents[idx] = raw_anchors[idx]
    return padded, counts, cents, raw_anchors, protos


def _tile_proto_sims(
    left: np.ndarray,
    right: np.ndarray,
    left_counts: np.ndarray,
    right_counts: np.ndarray,
    left_cents: np.ndarray,
    right_cents: np.ndarray,
) -> np.ndarray:
    """Compute consensus prototype similarity tile `(bi, bj)` with zero-padding masked to `-2.0`."""
    bi, k, dim = left.shape
    bj = right.shape[0]
    if k == 1:
        return left[:, 0, :] @ right[:, 0, :].T

    gram = (left.reshape(-1, dim) @ right.reshape(-1, dim).T).reshape(bi, k, bj, k)
    # Mask zero-padded prototype slots so np.partition never treats padding 0.0 as a real cosine!
    k_idx = np.arange(k)
    valid_l = k_idx[None, :, None, None] < left_counts[:, None, None, None]
    # gram axes are (left group, left slot, right group, right slot).
    valid_r = k_idx[None, None, None, :] < right_counts[None, None, :, None]
    gram = np.where(valid_l & valid_r, gram, -2.0)

    flat = np.transpose(gram, (0, 2, 1, 3)).reshape(bi, bj, k * k)
    top2 = np.partition(flat, -2, axis=-1)[..., -2:]
    best = top2[..., 1]
    second = top2[..., 0]
    cent = left_cents @ right_cents.T
    tile = np.minimum(best, np.maximum(second, cent))
    one_side = (left_counts[:, None] < 2) | (right_counts[None, :] < 2)
    weak_second = (~one_side) & (second < 0.46)
    tile = np.where(one_side, np.minimum(best, cent + 0.04), tile)
    tile = np.where(weak_second, np.minimum(np.minimum(best, cent), second), tile)
    return tile.astype(np.float32)


def _pair_backbone_conflict(groups: list[GroupProfile], i: int, j: int, sface_sim: float) -> bool:
    ev = {
        "max_sim": float(sface_sim),
        "adaface_anchor_sim": None,
        "adaface_max_sim": None,
        "w600k_anchor_sim": None,
        "w600k_max_sim": None,
        "aux_mode": None,
        "aux_anchor_sim": None,
        "aux_max_sim": None,
    }
    ga, gb = groups[i], groups[j]
    if ga.adaface_anchor is not None and gb.adaface_anchor is not None:
        ev["adaface_anchor_sim"] = float(np.dot(ga.adaface_anchor, gb.adaface_anchor))
        ev["adaface_max_sim"] = ev["adaface_anchor_sim"]
    if ga.w600k_anchor is not None and gb.w600k_anchor is not None:
        ev["w600k_anchor_sim"] = float(np.dot(ga.w600k_anchor, gb.w600k_anchor))
        ev["w600k_max_sim"] = ev["w600k_anchor_sim"]
    try:
        return bool(_model_conflict(ev))
    except Exception:
        return False


def cluster_groups_global_graph(
    groups: list[GroupProfile],
    *,
    exclusions: Optional[set[tuple[int, int]]] = None,
    must_links: Optional[set[tuple[int, int]]] = None,
    sface_floor: float = GRAPH_EDGE_MIN_SFACE,
    floor_512: float = GRAPH_EDGE_MIN_512,
    enable_multi_prototypes: bool = True,
    prefer_512d_backbone: bool = True,
    cancel_check: Optional[Callable[[], bool]] = None,
    vision_pair_reviewer: Optional[Callable[[GroupProfile, GroupProfile, float], dict[str, Any]]] = None,
    vision_batch_reviewer: Optional[Callable[[list[tuple[GroupProfile, GroupProfile, float]]], list[dict[str, Any]]]] = None,
    max_vision_pairs: int = 40,
) -> dict[str, Any]:
    """Cluster groups with tile-based mutual-kNN + Chinese Whispers and hard constraints."""
    n = len(groups)
    empty = {
        "merges": [], "final_clusters": {}, "merge_provenance": [], "groups_merged": 0, "passes": 1,
        "groups_examined": n, "filename_assisted_ids": [], "folder_assisted_ids": [],
        "filename_assisted_merges": 0, "folder_assisted_merges": 0, "vision_calls": 0,
        "vision_vetoes": [], "borderline_pairs": [], "asnorm_rescued": 0, "asnorm_suppressed": 0,
    }
    if n == 0:
        return empty
    id_of = [int(g.group_id) for g in groups]
    index = {gid: i for i, gid in enumerate(id_of)}
    excl = set(exclusions or ())
    explicit = {_canon_pair(a, b) for a, b in must_links or ()}

    # Precompute compact per-space prototype arrays (O(N * K * D), never O(N^2)).
    all_idx = list(range(n))
    sf_pad, sf_cnt, sf_cent, sf_anc, sf_protos = _prepare_space_data(groups, all_idx, "sface", enable_multi_prototypes)
    w_indices = [i for i, g in enumerate(groups) if g.w600k_anchor is not None] if prefer_512d_backbone else []
    w_pos = {gi: pos for pos, gi in enumerate(w_indices)}
    w_pad, w_cnt, w_cent, w_anc, w_protos = _prepare_space_data(groups, w_indices, "w600k", enable_multi_prototypes) if len(w_indices) >= 2 else (None, None, None, None, [])
    a_indices = [i for i, g in enumerate(groups) if g.adaface_anchor is not None] if prefer_512d_backbone else []
    a_pos = {gi: pos for pos, gi in enumerate(a_indices)}
    a_pad, a_cnt, a_cent, a_anc, a_protos = _prepare_space_data(groups, a_indices, "adaface", enable_multi_prototypes) if len(a_indices) >= 2 else (None, None, None, None, [])

    def _sface_anchor_sim(i: int, j: int) -> float:
        return float(np.dot(sf_anc[i], sf_anc[j]))  # type: ignore[index]

    def _pair_metric(i: int, j: int) -> tuple[float, float, bool]:
        """Return `(consensus_score, pair_floor, is_512)` on the richest shared backbone."""
        if i == j:
            return 1.0, float(floor_512 if (i in a_pos or i in w_pos) else sface_floor), (i in a_pos or i in w_pos)
        if i in a_pos and j in a_pos and a_protos:
            pa, pb = a_protos[a_pos[i]], a_protos[a_pos[j]]
            sc = consensus_prototype_similarity(pa, pb) if enable_multi_prototypes else float(np.dot(a_anc[a_pos[i]], a_anc[a_pos[j]]))  # type: ignore[index]
            return float(sc), float(floor_512), True
        if i in w_pos and j in w_pos and w_protos:
            pa, pb = w_protos[w_pos[i]], w_protos[w_pos[j]]
            sc = consensus_prototype_similarity(pa, pb) if enable_multi_prototypes else float(np.dot(w_anc[w_pos[i]], w_anc[w_pos[j]]))  # type: ignore[index]
            return float(sc), float(floor_512), True
        pa, pb = sf_protos[i], sf_protos[j]
        sc = consensus_prototype_similarity(pa, pb) if enable_multi_prototypes else float(np.dot(sf_anc[i], sf_anc[j]))  # type: ignore[index]
        return float(sc), float(sface_floor), False

    def _is_distinct_named(i: int, j: int) -> bool:
        if groups[i].is_named and groups[j].is_named:
            n1 = (groups[i].canonical_name or "").strip().lower()
            n2 = (groups[j].canonical_name or "").strip().lower()
            return bool(n1 and n2 and n1 != n2)
        return False

    # Per-node bounded candidate heap/dict extracted per GEMM tile (O(N * K + B^2) memory).
    knn_cands: list[dict[int, tuple[float, float, bool]]] = [{} for _ in range(n)]
    borderline_seen: set[tuple[int, int]] = set()
    borderline_pairs: list[dict[str, Any]] = []
    block = GRAPH_GEMM_BLOCK

    def _offer_neighbor(src_i: int, dst_j: int, sc: float, pf: float, is_512: bool, space_code: int) -> None:
        if src_i == dst_j:
            return
        # Skip non-authoritative spaces so borderline_pairs & knn_cands always agree with _pair_metric.
        if space_code == 0 and ((src_i in a_pos and dst_j in a_pos) or (src_i in w_pos and dst_j in w_pos)):
            return
        if space_code == 1 and (src_i in a_pos and dst_j in a_pos):
            return
        if sc < pf:
            if sc >= pf - 0.05:
                id_a, id_b = id_of[src_i], id_of[dst_j]
                bkey = _canon_pair(id_a, id_b)
                if bkey not in borderline_seen and bkey not in excl and not _is_distinct_named(src_i, dst_j):
                    sface_sim = _sface_anchor_sim(src_i, dst_j)
                    if _roles_contradict(groups[src_i].female_prob, groups[dst_j].female_prob) and sface_sim < 0.72:
                        return
                    if is_512 and sface_sim < GRAPH_SFACE_SANITY and sc < 0.60:
                        return
                    if _pair_backbone_conflict(groups, src_i, dst_j, sface_sim):
                        return
                    borderline_seen.add(bkey)
                    crop_i = groups[src_i].best_crop_ref
                    crop_j = groups[dst_j].best_crop_ref
                    ca, cb = (crop_i, crop_j) if id_a <= id_b else (crop_j, crop_i)
                    borderline_pairs.append({
                        "actress_a": bkey[0],
                        "actress_b": bkey[1],
                        "score": round(sc, 4),
                        "crop_a": ca,
                        "crop_b": cb,
                        "is_512": is_512,
                        "reason": "graph_borderline",
                    })
            return
        # Always store the richest authoritative backbone score for this neighbor pair.
        prev = knn_cands[src_i].get(dst_j)
        if prev is None or (is_512 and not prev[2]) or (is_512 == prev[2] and sc > prev[0]):
            knn_cands[src_i][dst_j] = (sc, pf, is_512)

    def _scan_space_tiles(
        sub_indices: list[int],
        pad: Optional[np.ndarray],
        cnt: Optional[np.ndarray],
        cent: Optional[np.ndarray],
        floor: float,
        is_512: bool,
        space_code: int,
    ) -> None:
        if pad is None or cnt is None or cent is None or len(sub_indices) < 2:
            return
        m = len(sub_indices)
        # Mask exclusions before top-k selection. Filtering afterwards can
        # leave no candidates when the nearest faces are all known co-stars.
        positions = {id_of[gi]: pos for pos, gi in enumerate(sub_indices)}
        blocked_tiles: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
        for a, b in excl:
            if a not in positions or b not in positions:
                continue
            lo, hi = sorted((positions[a], positions[b]))
            row, col = lo // block, hi // block
            blocked_tiles[row, col].append((lo % block, hi % block))
            if row == col:
                blocked_tiles[row, col].append((hi % block, lo % block))
        top_keep = min(m, GRAPH_KNN_K + 4)
        for i0 in range(0, m, block):
            i1 = min(m, i0 + block)
            for j0 in range(i0, m, block):
                j1 = min(m, j0 + block)
                if cancel_check and cancel_check():
                    return
                tile = _tile_proto_sims(pad[i0:i1], pad[j0:j1], cnt[i0:i1], cnt[j0:j1], cent[i0:i1], cent[j0:j1])
                if i0 == j0:
                    np.fill_diagonal(tile, -2.0)
                for ri, cj in blocked_tiles.get((i0 // block, j0 // block), ()):
                    tile[ri, cj] = -2.0
                bi, bj = tile.shape
                k_row = min(bj, top_keep)
                # Extract top-k per row without sorting all N columns.
                if bj > k_row:
                    row_idx = np.argpartition(-tile, k_row - 1, axis=1)[:, :k_row]
                else:
                    row_idx = np.broadcast_to(np.arange(bj)[None, :], (bi, bj))
                for li in range(bi):
                    gi = sub_indices[i0 + li]
                    for lj in row_idx[li]:
                        sc = float(tile[li, int(lj)])
                        if sc >= floor - 0.05:
                            _offer_neighbor(gi, sub_indices[j0 + int(lj)], sc, floor, is_512, space_code)
                if i0 != j0:
                    k_col = min(bi, top_keep)
                    if bi > k_col:
                        col_idx = np.argpartition(-tile, k_col - 1, axis=0)[:k_col, :]
                    else:
                        col_idx = np.broadcast_to(np.arange(bi)[:, None], (bi, bj))
                    for lj in range(bj):
                        gj = sub_indices[j0 + lj]
                        for li in col_idx[:, lj]:
                            sc = float(tile[int(li), lj])
                            if sc >= floor - 0.05:
                                _offer_neighbor(gj, sub_indices[i0 + int(li)], sc, floor, is_512, space_code)

    _scan_space_tiles(all_idx, sf_pad, sf_cnt, sf_cent, float(sface_floor), False, 0)
    _scan_space_tiles(w_indices, w_pad, w_cnt, w_cent, float(floor_512), True, 1)
    _scan_space_tiles(a_indices, a_pad, a_cnt, a_cent, float(floor_512), True, 2)

    knn: list[set[int]] = [set() for _ in range(n)]
    for i in range(n):
        cands = knn_cands[i]
        if not cands:
            continue
        # Rank by margin above floor so a 0.95 SFace match is never evicted by weak 0.501 512-D neighbors.
        ranked = sorted(cands.items(), key=lambda kv: (kv[1][0] - kv[1][1], 1 if kv[1][2] else 0), reverse=True)
        for j, _meta in ranked[:GRAPH_KNN_K]:
            knn[i].add(j)

    # Clear temporary candidate dicts before building mutual edges.
    knn_cands.clear()

    edges: dict[int, dict[int, float]] = defaultdict(dict)
    vision_vetoes: list[dict[str, Any]] = []
    vision_calls = 0
    candidate_edges: list[tuple[int, int, float, float, float, bool]] = []
    for i in range(n):
        if cancel_check and cancel_check():
            return empty
        for j in knn[i]:
            if i >= j or i not in knn[j]:
                continue
            pair = _canon_pair(id_of[i], id_of[j])
            if pair in excl or _is_distinct_named(i, j):
                continue
            sface_sim = _sface_anchor_sim(i, j)
            if _roles_contradict(groups[i].female_prob, groups[j].female_prob) and sface_sim < 0.72:
                continue
            score, pf, is_512 = _pair_metric(i, j)
            if score < pf:
                continue
            if is_512 and sface_sim < GRAPH_SFACE_SANITY and score < 0.60:
                continue
            if _pair_backbone_conflict(groups, i, j, sface_sim):
                continue
            candidate_edges.append((i, j, score, pf, sface_sim, is_512))

    # Breadth-first batch Vision Review when supported so each GGUF model loads at most once.
    pending_vlm = [
        ce for ce in candidate_edges
        if ce[2] < (ce[3] + 0.06)
    ] if (vision_batch_reviewer is not None or vision_pair_reviewer is not None) else []
    vlm_veto_set: set[tuple[int, int]] = set()
    if pending_vlm:
        pending_vlm.sort(key=lambda ce: ce[2] - ce[3])
        selected_vlm = pending_vlm[:max_vision_pairs]
        if vision_batch_reviewer is not None:
            batch_res = vision_batch_reviewer([(groups[ce[0]], groups[ce[1]], ce[4]) for ce in selected_vlm])
        else:
            batch_res = []
            for ce in selected_vlm:
                try:
                    batch_res.append(vision_pair_reviewer(groups[ce[0]], groups[ce[1]], ce[4]))  # type: ignore[misc]
                except Exception:
                    batch_res.append({"verdict": "uncertain", "confidence": 0.5, "vision_calls": 0})
        for ce, verdict in zip(selected_vlm, batch_res):
            vision_calls += int(verdict.get("vision_calls", 1) or 0)
            if verdict.get("verdict") == "no_match" and float(verdict.get("confidence", 0.0)) >= 0.72:
                vlm_veto_set.add((ce[0], ce[1]))
                # Removing only the edge lets a third face reconnect this pair.
                excl.add(_canon_pair(id_of[ce[0]], id_of[ce[1]]))
                vision_vetoes.append({
                    "actress_a": id_of[ce[0]],
                    "actress_b": id_of[ce[1]],
                    "confidence": float(verdict.get("confidence", 0.0)),
                    "reason": "vision_veto",
                })
    for i, j, score, _pf, _sf, _is512 in candidate_edges:
        if (i, j) in vlm_veto_set:
            continue
        edges[i][j] = score
        edges[j][i] = score

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    valid_must_links: list[tuple[int, int]] = []
    must_link_adj: dict[int, set[int]] = defaultdict(set)
    for a, b in must_links or ():
        if a in index and b in index and _canon_pair(a, b) not in excl:
            ia, ib = index[a], index[b]
            if _is_distinct_named(ia, ib):
                continue
            union(ia, ib)
            valid_must_links.append((ia, ib))
            must_link_adj[ia].add(ib)
            must_link_adj[ib].add(ia)

    labels = [find(i) for i in range(n)]
    rng = np.random.default_rng(17)
    for _ in range(GRAPH_WHISPER_ITERS):
        order = list(range(n))
        rng.shuffle(order)
        changed = False
        for i in order:
            if not edges[i]:
                continue
            votes: dict[int, float] = defaultdict(float)
            for j, w in edges[i].items():
                votes[labels[j]] += w
            best = max(votes, key=lambda lab: (votes[lab], -lab))
            if best != labels[i]:
                labels[i] = best
                changed = True
        if not changed:
            break

    # Re-enforce compatible must_links after Chinese Whispers so they cannot be overwritten.
    for ia, ib in valid_must_links:
        la, lb = labels[ia], labels[ib]
        if la == lb:
            continue
        mems_a = [i for i, lab in enumerate(labels) if lab == la]
        mems_b = [i for i, lab in enumerate(labels) if lab == lb]
        conflict = False
        for ma in mems_a:
            for mb in mems_b:
                if _canon_pair(id_of[ma], id_of[mb]) in excl or _is_distinct_named(ma, mb):
                    conflict = True
                    break
            if conflict:
                break
        if not conflict:
            target = min(la, lb)
            for i in mems_a + mems_b:
                labels[i] = target

    def _communities() -> dict[int, list[int]]:
        comm: dict[int, list[int]] = defaultdict(list)
        for i, lab in enumerate(labels):
            comm[lab].append(i)
        return comm

    sim_cache: dict[tuple[int, int], tuple[float, float]] = {}

    def _cached_sim(i: int, j: int) -> tuple[float, float]:
        key = (i, j) if i <= j else (j, i)
        if key not in sim_cache:
            sc, pf, _is512 = _pair_metric(i, j)
            sim_cache[key] = (sc, pf)
        return sim_cache[key]

    next_label = (max(labels) + 1) if labels else 0

    def _incompatible(i: int, j: int) -> bool:
        pair = _canon_pair(id_of[i], id_of[j])
        if pair in excl:
            return True
        if pair in explicit:
            return False
        sf = _sface_anchor_sim(i, j)
        return ((_roles_contradict(groups[i].female_prob, groups[j].female_prob) and sf < 0.72)
                or _pair_backbone_conflict(groups, i, j, sf))

    # Full cannot-link repair: keep peeling until no excluded pair shares a community.
    changed = True
    guard = 0
    while changed and guard < n * 2:
        guard += 1
        changed = False
        for members in list(_communities().values()):
            for a_i, ia in enumerate(members):
                for ib in members[a_i + 1 :]:
                    if _incompatible(ia, ib):
                        def _mean_sim(idx: int, mem=members) -> float:
                            others = [m for m in mem if m != idx]
                            if not others:
                                return 0.0
                            return float(np.mean([_cached_sim(idx, m)[0] for m in others]))
                        # Prefer peeling the endpoint without an explicit match.
                        a_linked = not must_link_adj[ia].isdisjoint(members)
                        b_linked = not must_link_adj[ib].isdisjoint(members)
                        victim = ia if (a_linked, _mean_sim(ia)) <= (b_linked, _mean_sim(ib)) else ib
                        labels[victim] = next_label
                        next_label += 1
                        changed = True
                        break
                if changed:
                    break

    # Anti-chaining / anti-bridge: keep communities internally cohesive WITHOUT breaking explicit must_links.
    changed = True
    guard = 0
    while changed and guard < n * 2:
        guard += 1
        changed = False
        for members in list(_communities().values()):
            if len(members) < 3:
                continue
            mem_set = set(members)
            bad_margin = 2.0
            sum_margin = 0.0
            pair_count = 0
            for a_i, ma in enumerate(members):
                for mb in members[a_i + 1 :]:
                    sc, pf = _cached_sim(ma, mb)
                    margin = sc - pf
                    pair_count += 1
                    sum_margin += margin
                    if margin < bad_margin:
                        bad_margin = margin
            mean_margin = sum_margin / max(1, pair_count)
            # Check per-pair floor margin (sc - pf) so a mixed 512-D + SFace community cannot bypass SFace's floor!
            if bad_margin < -0.04 or mean_margin < 0.0:
                # Never peel a node that has a must-link peer inside the same community.
                peelable = [idx for idx in members if not (must_link_adj.get(idx, set()) & mem_set)]
                if not peelable:
                    continue
                weakest = min(
                    peelable,
                    key=lambda idx: float(np.mean([(_cached_sim(idx, m)[0] - _cached_sim(idx, m)[1]) for m in members if m != idx])),
                )
                labels[weakest] = next_label
                next_label += 1
                changed = True

    # Named-actress repair: never dump all unnamed members onto named[0].
    # Honor valid_must_links directly (without requiring sc >= pf).
    for members in list(_communities().values()):
        named_idxs = [idx for idx in members if groups[idx].is_named and (groups[idx].canonical_name or "").strip()]
        names = {(groups[idx].canonical_name or "").strip().lower() for idx in named_idxs}
        if len(names) <= 1:
            continue
        name_to_label: dict[str, int] = {}
        name_to_anchor_idxs: dict[str, list[int]] = defaultdict(list)
        for idx in named_idxs:
            nm = (groups[idx].canonical_name or "").strip().lower()
            if nm not in name_to_label:
                name_to_label[nm] = next_label
                next_label += 1
            labels[idx] = name_to_label[nm]
            name_to_anchor_idxs[nm].append(idx)
        for idx in members:
            if idx in named_idxs:
                continue
            # Check explicit must-link first.
            must_nm: Optional[str] = None
            for nm, a_idxs in name_to_anchor_idxs.items():
                if any(ai in must_link_adj.get(idx, set()) for ai in a_idxs):
                    must_nm = nm
                    break
            if must_nm is not None:
                labels[idx] = name_to_label[must_nm]
                continue
            best_nm: Optional[str] = None
            best_margin = -1.0
            for nm, a_idxs in name_to_anchor_idxs.items():
                if any(_canon_pair(id_of[idx], id_of[ai]) in excl for ai in a_idxs):
                    continue
                # Compare each anchor against its own pair floor so mixed 512-D/SFace never borrows the wrong floor!
                best_pair_m = max((sc - pf) for sc, pf in (_cached_sim(idx, ai) for ai in a_idxs))
                if best_pair_m >= 0.0 and best_pair_m > best_margin:
                    best_margin = best_pair_m
                    best_nm = nm
            if best_nm is not None:
                labels[idx] = name_to_label[best_nm]
            else:
                labels[idx] = next_label
                next_label += 1

    final: dict[int, list[int]] = defaultdict(list)
    for i, lab in enumerate(labels):
        final[lab].append(id_of[i])
    merges: list[tuple[int, int, float]] = []
    provenance: list[dict[str, Any]] = []
    for members in final.values():
        if len(members) < 2:
            continue
        named_ids = [gid for gid in members if groups[index[gid]].is_named]
        winner = min(named_ids) if named_ids else min(members)
        wi = index[winner]
        for absorbed in members:
            if absorbed == winner:
                continue
            ai = index[absorbed]
            score, _pf = _cached_sim(wi, ai)
            sface_sc = _sface_anchor_sim(wi, ai)
            merges.append((winner, absorbed, round(score, 4)))
            provenance.append({
                "winner_id": winner,
                "absorbed_id": absorbed,
                "rule": "global_graph",
                "score": score,
                "max_sim": score,
                "anchor_sim": sface_sc,
                "consensus_sim": score,
            })
    # Exclude pairs that ended up merged into the same community or VLM-vetoed from borderline suggestions.
    borderline_pairs = [
        bp for bp in borderline_pairs
        if labels[index[bp["actress_a"]]] != labels[index[bp["actress_b"]]]
        and _canon_pair(bp["actress_a"], bp["actress_b"]) not in excl
    ]
    final_clusters: dict[int, list[int]] = {}
    for members in final.values():
        named_ids = [gid for gid in members if groups[index[gid]].is_named]
        winner = min(named_ids) if named_ids else min(members)
        final_clusters[winner] = sorted(members)
    return {
        "merges": merges,
        "final_clusters": final_clusters,
        "merge_provenance": provenance,
        "groups_merged": len(merges),
        "groups_examined": n,
        "passes": 1,
        "filename_assisted_ids": [],
        "folder_assisted_ids": [],
        "filename_assisted_merges": 0,
        "folder_assisted_merges": 0,
        "vision_calls": vision_calls,
        "vision_vetoes": vision_vetoes,
        "borderline_pairs": borderline_pairs,
        "asnorm_rescued": 0,
        "asnorm_suppressed": 0,
    }
