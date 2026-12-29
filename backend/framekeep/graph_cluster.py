"""Global mutual-kNN graph clustering with must-link and cannot-link constraints.

Uses Chinese Whispers so the pipeline stays offline with no extra native deps.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Optional

import numpy as np

from .grouping import GroupProfile, _canon_pair, _l2_normalize


GRAPH_KNN_K = 8
GRAPH_EDGE_MIN_SFACE = 0.52
GRAPH_EDGE_MIN_512 = 0.42
GRAPH_WHISPER_ITERS = 12


def _primary_anchor(g: GroupProfile) -> tuple[np.ndarray, str]:
    if g.adaface_anchor is not None:
        return g.adaface_anchor, "adaface"
    if g.w600k_anchor is not None:
        return g.w600k_anchor, "w600k"
    return g.anchor, "sface"


def _edge_floor(kind: str, sface_floor: float = GRAPH_EDGE_MIN_SFACE, floor_512: float = GRAPH_EDGE_MIN_512) -> float:
    return floor_512 if kind in ("adaface", "w600k") else sface_floor


def cluster_groups_global_graph(
    groups: list[GroupProfile],
    *,
    exclusions: Optional[set[tuple[int, int]]] = None,
    must_links: Optional[set[tuple[int, int]]] = None,
    sface_floor: float = GRAPH_EDGE_MIN_SFACE,
    floor_512: float = GRAPH_EDGE_MIN_512,
) -> dict[str, Any]:
    """Cluster groups with mutual-kNN + Chinese Whispers and hard constraints."""
    n = len(groups)
    if n == 0:
        return {"merges": [], "final_clusters": {}, "merge_provenance": [], "groups_merged": 0, "passes": 1}
    id_of = [int(g.group_id) for g in groups]
    index = {gid: i for i, gid in enumerate(id_of)}
    anchors = []
    kinds = []
    for g in groups:
        anc, kind = _primary_anchor(g)
        anchors.append(anc)
        kinds.append(kind)
    # Mixed backbones fall back to SFace for a common space.
    if len(set(kinds)) != 1 or kinds[0] == "sface":
        mat = np.stack([g.anchor for g in groups], axis=0).astype(np.float32)
        kind = "sface"
    else:
        mat = np.stack(anchors, axis=0).astype(np.float32)
        kind = kinds[0]
    # Prototype-aware similarity: a strong match to any prototype counts, but
    # consensus still caps a single lucky prototype from bridging two people.
    try:
        from .prototypes import build_prototypes, consensus_prototype_similarity
        protos = []
        for g in groups:
            src = g.adaface_embeddings if kind == "adaface" and g.adaface_embeddings is not None else (
                g.w600k_embeddings if kind == "w600k" and g.w600k_embeddings is not None else g.embeddings
            )
            protos.append(build_prototypes(src))
        sims = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            sims[i, i] = 1.0
            for j in range(i + 1, n):
                s = consensus_prototype_similarity(protos[i], protos[j])
                sims[i, j] = sims[j, i] = s
    except Exception:
        sims = mat @ mat.T
    floor = _edge_floor(kind, sface_floor=sface_floor, floor_512=floor_512)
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
    for i in range(n):
        for j in knn[i]:
            if i not in knn[j]:
                continue  # mutual kNN only
            pair = _canon_pair(id_of[i], id_of[j])
            if pair in excl:
                continue
            # Named actresses with different names never share a community.
            if groups[i].is_named and groups[j].is_named:
                n1 = (groups[i].canonical_name or "").strip().lower()
                n2 = (groups[j].canonical_name or "").strip().lower()
                if n1 and n2 and n1 != n2:
                    continue
            edges[i][j] = float(sims[i, j])
            edges[j][i] = float(sims[j, i])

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
            union(index[a], index[b])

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

    # Enforce cannot-link: split the weaker member out of a contaminated community.
    communities: dict[int, list[int]] = defaultdict(list)
    for i, lab in enumerate(labels):
        communities[lab].append(i)
    next_label = (max(communities) + 1) if communities else 0
    for members in list(communities.values()):
        for a_i, ia in enumerate(members):
            for ib in members[a_i + 1 :]:
                if _canon_pair(id_of[ia], id_of[ib]) in excl:
                    # Move the node with weaker mean similarity to the rest.
                    def _mean_sim(idx: int) -> float:
                        others = [m for m in members if m != idx]
                        if not others:
                            return 0.0
                        return float(np.mean([sims[idx, m] for m in others]))
                    victim = ia if _mean_sim(ia) <= _mean_sim(ib) else ib
                    labels[victim] = next_label
                    next_label += 1

    # Anti-bridge: a community must stay internally cohesive.
    communities = defaultdict(list)
    for i, lab in enumerate(labels):
        communities[lab].append(i)
    for members in list(communities.values()):
        if len(members) < 3:
            continue
        sub = sims[np.ix_(members, members)]
        min_cross = float(np.min(sub + np.eye(len(members)) * 2.0))
        if min_cross < floor - 0.06:
            # Peel the weakest member into its own group.
            weakest = min(members, key=lambda idx: float(np.mean([sims[idx, m] for m in members if m != idx])))
            labels[weakest] = next_label
            next_label += 1

    final: dict[int, list[int]] = defaultdict(list)
    for i, lab in enumerate(labels):
        final[lab].append(id_of[i])
    merges: list[tuple[int, int, float]] = []
    provenance: list[dict[str, Any]] = []
    for members in final.values():
        if len(members) < 2:
            continue
        winner = min(members)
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
        "vision_calls": 0,
        "vision_vetoes": [],
        "borderline_pairs": [],
        "asnorm_rescued": 0,
        "asnorm_suppressed": 0,
    }
