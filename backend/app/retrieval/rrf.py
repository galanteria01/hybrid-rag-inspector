from __future__ import annotations

from typing import Optional


def weighted_rrf(
    results_by_retriever: dict[str, list[tuple[str, int]]],
    weights: Optional[dict[str, float]] = None,
    k: int = 60,
    top_n: int = 35,
) -> list[tuple[str, float, dict[str, int]]]:
    """
    Weighted Reciprocal Rank Fusion.
    results_by_retriever: {"dense": [(chunk_id, rank)], "bm25": [...], "graph": [...]}
    weights: optional per-retriever multiplier (default 1.0 each).
    Returns: [(chunk_id, rrf_score, {retriever: rank})] sorted desc, top_n.
    """
    if weights is None:
        weights = {name: 1.0 for name in results_by_retriever}

    # Collect all chunk_ids and their per-retriever ranks
    per_chunk_ranks: dict[str, dict[str, int]] = {}
    for retriever, ranked in results_by_retriever.items():
        for chunk_id, rank in ranked:
            if chunk_id not in per_chunk_ranks:
                per_chunk_ranks[chunk_id] = {}
            per_chunk_ranks[chunk_id][retriever] = rank

    # Compute RRF score
    scored: list[tuple[str, float, dict[str, int]]] = []
    for chunk_id, ranks in per_chunk_ranks.items():
        score = 0.0
        for retriever, rank in ranks.items():
            w = weights.get(retriever, 1.0)
            score += w * (1.0 / (k + rank))
        scored.append((chunk_id, score, ranks))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_n]
