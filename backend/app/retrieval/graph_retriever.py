from __future__ import annotations

import logging
from typing import Optional

import networkx as nx
import numpy as np

from app.core.schemas import Chunk
from app.retrieval.qdrant_hybrid import QdrantHybridStore

logger = logging.getLogger(__name__)

GRAPH_SEED_THRESHOLD = 0.78


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def extract_query_entities(
    query: str,
    extractor_client=None,
    model: str = "",
) -> list[str]:
    """Extract entity names from query. Falls back to naive split if no LLM."""
    if extractor_client is None:
        # Naive fallback: treat significant words as entities
        import re
        tokens = re.findall(r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*|[a-z]{4,}", query)
        return list(dict.fromkeys(tokens))[:5]
    try:
        resp = extractor_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "Extract key entity names from the user query. Return JSON: {\"entities\": [\"...\"]}."},
                {"role": "user", "content": query},
            ],
            response_format={"type": "json_object"},
        )
        import json
        content = resp.choices[0].message.content or "{}"
        data = json.loads(content)
        entities = data.get("entities", [])
        if isinstance(entities, list):
            return [str(e).strip() for e in entities if str(e).strip()]
        return []
    except Exception as e:
        logger.info("extract_query_entities fallback: %s", e)
        return []


def _embed_texts(embedding_client, model: str, texts: list[str]) -> list[np.ndarray]:
    if embedding_client is None or not texts:
        # Random embeddings for offline mode
        rng = np.random.default_rng(0)
        dim = 1536
        return [rng.standard_normal(dim) for _ in texts]
    resp = embedding_client.embeddings.create(model=model, input=texts)
    sorted_data = sorted(resp.data, key=lambda d: d.index)
    return [np.array(d.embedding, dtype=float) for d in sorted_data]


def seed_nodes(
    graph: nx.MultiDiGraph,
    entities: list[str],
    embedding_client=None,
    model: str = "",
    top_k: int = 3,
    threshold: float = GRAPH_SEED_THRESHOLD,
) -> list[str]:
    """Return graph node names matching query entities above threshold."""
    if not entities or len(graph.nodes) == 0:
        return []
    node_names = list(graph.nodes)
    # Embed both sets in one batch per entity? Batch all to reduce calls.
    all_texts = entities + node_names
    embs = _embed_texts(embedding_client, model, all_texts)
    ent_embs = embs[: len(entities)]
    node_embs = embs[len(entities) :]

    seeds: set[str] = set()
    for ent, e_emb in zip(entities, ent_embs):
        scores = [(node_names[i], _cosine(e_emb, n_emb)) for i, n_emb in enumerate(node_embs)]
        # Filter by threshold, sort desc
        filtered = [(n, s) for n, s in scores if s >= threshold]
        filtered.sort(key=lambda x: x[1], reverse=True)
        for n, _ in filtered[:top_k]:
            seeds.add(n)
        # Also exact case-insensitive match
        for n in node_names:
            if n.lower() == ent.lower():
                seeds.add(n)
    return list(seeds)


def two_hop_bridge_paths(
    graph: nx.MultiDiGraph,
    seeds: list[str],
    top_n: int = 15,
) -> tuple[list[tuple[str, float]], list[dict]]:
    """
    Bidirectional BFS depth 2 from seed nodes.
    Score: bridge edges (nodes connecting 2 seeds) = 1.0, 1-hop neighbors = 0.5.
    Collect source chunk_ids from edges/nodes.
    Returns (ranked chunk_id+score list, traverse edges for UI subgraph).
    """
    if not seeds or len(graph.nodes) == 0:
        return [], []

    seeds_set = set(seeds)
    # Undirected view for BFS
    ug = graph.to_undirected() if not isinstance(graph, nx.Graph) or graph.is_directed() else graph

    # Collect candidates via BFS
    chunk_scores: dict[str, float] = {}
    traversed: list[dict] = []
    seen_edges: set[tuple[str, str, int]] = set()

    # For each seed, BFS depth 2
    for seed in seeds:
        if seed not in graph:
            continue
        # 1-hop neighbors
        neighbors_1: set[str] = set()
        for nbr in ug.neighbors(seed):
            neighbors_1.add(nbr)
            # Edge trace for subgraph
            if graph.has_edge(seed, nbr):
                for k, data in graph[seed][nbr].items():
                    key = (seed, nbr, k)
                    if key not in seen_edges:
                        seen_edges.add(key)
                        traversed.append({
                            "source": seed, "target": nbr,
                            "relation": data.get("relation", ""),
                            "chunk_id": data.get("chunk_id"),
                            "score": 0.5,
                        })
                        # Collect chunk_ids from bridge edges
                        cid = data.get("chunk_id")
                        if cid:
                            chunk_scores[cid] = max(chunk_scores.get(cid, 0), 0.5)
            if graph.has_edge(nbr, seed):
                for k, data in graph[nbr][seed].items():
                    key = (nbr, seed, k)
                    if key not in seen_edges:
                        seen_edges.add(key)
                        traversed.append({
                            "source": nbr, "target": seed,
                            "relation": data.get("relation", ""),
                            "chunk_id": data.get("chunk_id"),
                            "score": 0.5,
                        })
                        cid = data.get("chunk_id")
                        if cid:
                            chunk_scores[cid] = max(chunk_scores.get(cid, 0), 0.5)
            # Node chunk_ids for 1-hop nodes
            for node in (seed, nbr):
                for cid in graph.nodes[node].get("chunk_ids", []):
                    chunk_scores[cid] = max(chunk_scores.get(cid, 0), 0.5)

        # 2-hop: from each 1-hop neighbor
        for mid in neighbors_1:
            for nbr2 in ug.neighbors(mid):
                if nbr2 == seed:
                    continue
                # Bridge if nbr2 connects to another seed
                is_bridge = nbr2 in seeds_set or any(
                    nbr2 in set(ug.neighbors(s)) for s in seeds_set
                )
                score = 1.0 if is_bridge else 0.5
                if graph.has_edge(mid, nbr2):
                    for k, data in graph[mid][nbr2].items():
                        key = (mid, nbr2, k)
                        if key not in seen_edges:
                            seen_edges.add(key)
                            traversed.append({
                                "source": mid, "target": nbr2,
                                "relation": data.get("relation", ""),
                                "chunk_id": data.get("chunk_id"),
                                "score": score,
                            })
                            cid = data.get("chunk_id")
                            if cid:
                                chunk_scores[cid] = max(chunk_scores.get(cid, 0), score)
                if graph.has_edge(nbr2, mid):
                    for k, data in graph[nbr2][mid].items():
                        key = (nbr2, mid, k)
                        if key not in seen_edges:
                            seen_edges.add(key)
                            traversed.append({
                                "source": nbr2, "target": mid,
                                "relation": data.get("relation", ""),
                                "chunk_id": data.get("chunk_id"),
                                "score": score,
                            })
                            cid = data.get("chunk_id")
                            if cid:
                                chunk_scores[cid] = max(chunk_scores.get(cid, 0), score)

    # Sort chunk_ids by score desc, take top 15
    ranked = sorted(chunk_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return ranked, traversed


def hydrate_chunks(
    chunk_ids: list[str],
    store: QdrantHybridStore,
) -> list[Chunk]:
    return store.get_chunks(chunk_ids)


def graph_search(
    query: str,
    graph: nx.MultiDiGraph,
    store: QdrantHybridStore,
    extractor_client=None,
    extractor_model: str = "",
    embedding_client=None,
    embedding_model: str = "",
    top_k: int = 15,
) -> tuple[list[tuple[str, int]], list[dict]]:
    """
    Full graph retrieval: entity extraction → seed nodes → 2-hop BFS.
    Returns ([(chunk_id, rank)], traversed_edges).
    """
    entities = extract_query_entities(query, extractor_client, extractor_model)
    seeds = seed_nodes(graph, entities, embedding_client, embedding_model)
    ranked_chunks, traversed = two_hop_bridge_paths(graph, seeds, top_n=top_k)
    # Convert scores to ranks
    ranked = [(cid, rank) for rank, (cid, _) in enumerate(ranked_chunks, start=1)]
    return ranked, traversed
