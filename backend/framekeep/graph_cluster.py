"""Global mutual-kNN graph clustering with must-link and cannot-link constraints.

Uses Chinese Whispers so the pipeline stays offline with no extra native deps.
Similarity is computed with blocked numpy GEMM. Graph commits honor the same
named-actress, cannot-link, 512-D contradiction, and anti-chaining rules as
legacy pairwise grouping.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Optional

import numpy as np

from .grouping import GroupProfile, _canon_pair, _l2_normalize, _model_conflict
from .prototypes import build_prototypes, consensus_prototype_similarity


GRAPH_KNN_K = 8
GRAPH_EDGE_MIN_SFACE = 0.62
GRAPH_EDGE_MIN_512 = 0.50
GRAPH_SFACE_SANITY = 0.42
GRAPH_WHISPER_ITERS = 12
GRAPH_GEMM_BLOCK = 256


def _primary_matrix(groups: list[GroupProfile]) -> tuple[np.ndarray, str, list[str]]:
    kinds = []
    mats = []
    for g in groups:
        if g.adaface_anchor is not None:
            kinds.append("adaface")
            mats.append(g.adaface_anchor)
        elif g.w600k_anchor is not None:
            kinds.append("w600k")
            mats.append(g.w600k_anchor)
        else:
            kinds.append("sface")
            mats.append(g.anchor)
    if len(set(kinds)) != 1 or kinds[0] == "sface":
        mat = np.stack([_l2_normalize(g.anchor) for g in groups], axis=0).astype(np.float32)
        return mat, "sface", ["sface"] * len(groups)
    mat = np.stack([_l2_normalize(v) for v in mats], axis=0).astype(np.float32)
    return mat, kinds[0], kinds


def _blocked_gemm(mat: np.ndarray, block: int = GRAPH_GEMM_BLOCK) -> np.ndarray:
    n = int(mat.shape[0])
    sims = np.zeros((n, n), dtype=np.float32)
    for i0 in range(0, n, block):
        i1 = min(n, i0 + block)
        left = mat[i0:i1]
        for j0 in range(i0, n, block):
            j1 = min(n, j0 + block)
            tile = left @ mat[j0:j1].T
            sims[i0:i1, j0:j1] = tile
            if i0 != j0:
                sims[j0:j1, i0:i1] = tile.T
    np.fill_diagonal(sims, 1.0)
    return sims


def _prototype_sims(groups: list[GroupProfile], kind: str, enabled: bool) -> Optional[np.ndarray]:
    if not enabled:
        return None
    protos = []
    for g in groups:
        src = g.adaface_embeddings if kind == "adaface" and g.adaface_embeddings is not None else (
            g.w600k_embeddings if kind == "w600k" and g.w600k_embeddings is not None else g.embeddings
        )
        protos.append(build_prototypes(src))
    n = len(groups)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float32)
    # Fast path: one prototype per group is just centroid GEMM.
    if all(len(p) <= 1 for p in protos):
        mat = np.stack([p[0] if len(p) else np.zeros(groups[0].anchor.shape[0], dtype=np.float32) for p in protos], axis=0)
        return _blocked_gemm(mat.astype(np.float32))
    k = max(len(p) for p in protos)
    dim = int(protos[0].shape[1]) if len(protos[0]) else int(groups[0].anchor.shape[0])
    padded = np.zeros((n, k, dim), dtype=np.float32)
    counts = np.zeros(n, dtype=np.int32)
    cents = np.zeros((n, dim), dtype=np.float32)
    for i, p in enumerate(protos):
        if len(p) == 0:
            continue
        padded[i, : len(p)] = p
        counts[i] = len(p)
        c = np.mean(p, axis=0)
        cents[i] = c / (float(np.linalg.norm(c)) + 1e-8)
    sims = np.eye(n, dtype=np.float32)
    block = GRAPH_GEMM_BLOCK
    for i0 in range(0, n, block):
        i1 = min(n, i0 + block)
        left = padded[i0:i1]
        for j0 in range(i0, n, block):
            j1 = min(n, j0 + block)
            right = padded[j0:j1]
            # (bi, K, D) @ (bj, D, K) -> (bi, bj, K, K)
            pair = np.einsum("ikd,jkd->ijk", left, right, optimize=True)
            # The einsum above is not a full KxK; compute max via two GEMMs instead.
            flat_l = left.reshape(-1, dim)
            flat_r = right.reshape(-1, dim)
            gram = flat_l @ flat_r.T
            bi, bj = i1 - i0, j1 - j0
            gram = gram.reshape(bi, k, bj, k)
            best = gram.max(axis=(1, 3))
            # Second-best: mask the max cell then take max again.
            masked = gram.copy()
            for a in range(bi):
                for b in range(bj):
                    idx = np.unravel_index(int(np.argmax(gram[a, :, b, :])), (k, k))
                    masked[a, idx[0], b, idx[1]] = -2.0
            second = masked.max(axis=(1, 3))
            cent = cents[i0:i1] @ cents[j0:j1].T
            tile = np.minimum(best, np.maximum(second, cent))
            left_counts = counts[i0:i1][:, None]
            right_counts = counts[j0:j1][None, :]
            one_side = (left_counts < 2) | (right_counts < 2)
            weak_second = (~one_side) & (second < 0.46)
            tile = np.where(one_side, np.minimum(best, cent + 0.04), tile)
            tile = np.where(weak_second, np.minimum(np.minimum(best, cent), second), tile)
            sims[i0:i1, j0:j1] = tile
            if i0 != j0:
                sims[j0:j1, i0:i1] = tile.T
    np.fill_diagonal(sims, 1.0)
    return sims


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
    vision_pair_reviewer: Optional[Callable[[GroupProfile, GroupProfile, float], dict[str, Any]]] = None,
    max_vision_pairs: int = 40,
) -> dict[str, Any]:
    """Cluster groups with mutual-kNN + Chinese Whispers and hard constraints."""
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
    mat, kind, _kinds = _primary_matrix(groups)
    sface_mat = np.stack([_l2_normalize(g.anchor) for g in groups], axis=0).astype(np.float32)
    centroid_sims = _blocked_gemm(mat)
    sface_sims = _blocked_gemm(sface_mat)
    proto_sims = _prototype_sims(groups, kind, enable_multi_prototypes)
    if proto_sims is not None:
        sims = np.minimum(centroid_sims, proto_sims)
    else:
        sims = centroid_sims
    floor = float(floor_512 if kind in ("adaface", "w600k") else sface_floor)
    knn: list[set[int]] = [set() for _ in range(n)]
    for i in range(n):
        order = np.argsort(-sims[i])
        kept = 0
        for j in order:
            j = int(j)
            if j == i:
                continue
            if float(sims[i, j]) < floor:
                break
            knn[i].add(j)
            kept += 1
            if kept >= GRAPH_KNN_K:
                break
    edges: dict[int, dict[int, float]] = defaultdict(dict)
    excl = exclusions or set()
    vision_vetoes: list[dict[str, Any]] = []
    vision_calls = 0
    borderline_pairs: list[dict[str, Any]] = []
    for i in range(n):
        for j in knn[i]:
            if i >= j or i not in knn[j]:
                continue
            pair = _canon_pair(id_of[i], id_of[j])
            if pair in excl:
                continue
            if groups[i].is_named and groups[j].is_named:
                n1 = (groups[i].canonical_name or "").strip().lower()
                n2 = (groups[j].canonical_name or "").strip().lower()
                if n1 and n2 and n1 != n2:
                    continue
            sface_sim = float(sface_sims[i, j])
            score = float(sims[i, j])
            if kind in ("adaface", "w600k") and sface_sim < GRAPH_SFACE_SANITY and score < 0.60:
                continue
            if _pair_backbone_conflict(groups, i, j, sface_sim):
                continue
            if vision_pair_reviewer is not None and vision_calls < max_vision_pairs and score < 0.60:
                try:
                    verdict = vision_pair_reviewer(groups[i], groups[j], sface_sim)
                except Exception:
                    verdict = {"verdict": "uncertain", "confidence": 0.5, "vision_calls": 0}
                vision_calls += int(verdict.get("vision_calls", 1) or 0)
                if verdict.get("verdict") == "no_match" and float(verdict.get("confidence", 0.0)) >= 0.72:
                    vision_vetoes.append({
                        "actress_a": id_of[i],
                        "actress_b": id_of[j],
                        "confidence": float(verdict.get("confidence", 0.0)),
                        "reason": "vision_veto",
                    })
                    continue
            if score < floor + 0.04:
                borderline_pairs.append({
                    "actress_a": min(id_of[i], id_of[j]),
                    "actress_b": max(id_of[i], id_of[j]),
                    "score": score,
                    "reason": "graph_borderline",
                })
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

    for a, b in must_links or ():
        if a in index and b in index and _canon_pair(a, b) not in excl:
            ia, ib = index[a], index[b]
            if groups[ia].is_named and groups[ib].is_named:
                n1 = (groups[ia].canonical_name or "").strip().lower()
                n2 = (groups[ib].canonical_name or "").strip().lower()
                if n1 and n2 and n1 != n2:
                    continue
            union(ia, ib)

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

    def _communities() -> dict[int, list[int]]:
        comm: dict[int, list[int]] = defaultdict(list)
        for i, lab in enumerate(labels):
            comm[lab].append(i)
        return comm

    next_label = (max(labels) + 1) if labels else 0

    # Full cannot-link repair: keep peeling until no excluded pair shares a community.
    changed = True
    guard = 0
    while changed and guard < n * 2:
        guard += 1
        changed = False
        for members in list(_communities().values()):
            for a_i, ia in enumerate(members):
                for ib in members[a_i + 1 :]:
                    if _canon_pair(id_of[ia], id_of[ib]) in excl:
                        def _mean_sim(idx: int, mem=members) -> float:
                            others = [m for m in mem if m != idx]
                            if not others:
                                return 0.0
                            return float(np.mean([sims[idx, m] for m in others]))
                        victim = ia if _mean_sim(ia) <= _mean_sim(ib) else ib
                        labels[victim] = next_label
                        next_label += 1
                        changed = True
                        break
                if changed:
                    break

    # Anti-chaining / anti-bridge: a community must stay internally cohesive.
    changed = True
    guard = 0
    while changed and guard < n * 2:
        guard += 1
        changed = False
        for members in list(_communities().values()):
            if len(members) < 3:
                continue
            sub = sims[np.ix_(members, members)]
            min_cross = float(np.min(sub + np.eye(len(members)) * 2.0))
            mean_cross = float((np.sum(sub) - len(members)) / max(1, len(members) * (len(members) - 1)))
            if min_cross < floor - 0.04 or mean_cross < floor:
                weakest = min(members, key=lambda idx: float(np.mean([sims[idx, m] for m in members if m != idx])))
                labels[weakest] = next_label
                next_label += 1
                changed = True

    # Named-actress repair after community assignment.
    for members in list(_communities().values()):
        named = [(idx, (groups[idx].canonical_name or "").strip().lower()) for idx in members if groups[idx].is_named]
        names = {nm for _idx, nm in named if nm}
        if len(names) <= 1:
            continue
        keep = named[0][1]
        for idx, nm in named:
            if nm and nm != keep:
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
        for absorbed in members:
            if absorbed == winner:
                continue
            score = float(np.dot(
                _l2_normalize(groups[index[winner]].anchor),
                _l2_normalize(groups[index[absorbed]].anchor),
            ))
            merges.append((winner, absorbed, round(score, 4)))
            provenance.append({
                "winner_id": winner,
                "absorbed_id": absorbed,
                "rule": "global_graph",
                "score": score,
                "max_sim": score,
                "anchor_sim": score,
                "consensus_sim": score,
            })
    return {
        "merges": merges,
        "final_clusters": {min(mems): sorted(mems) for mems in final.values()},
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
