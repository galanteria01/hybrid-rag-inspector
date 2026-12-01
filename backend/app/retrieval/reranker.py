from __future__ import annotations

import logging
from typing import Optional

import httpx

from app.core.schemas import Chunk

logger = logging.getLogger(__name__)

_reranker = None
_reranker_model_name: Optional[str] = None

# Fallback keyword-overlap scorer when cross-encoder not available
def _keyword_score(query: str, text: str) -> float:
    q_terms = set(query.lower().split())
    t_terms = set(text.lower().split())
    if not q_terms:
        return 0.0
    overlap = len(q_terms & t_terms) / len(q_terms)
    return overlap


def get_reranker(model_name: str = "BAAI/bge-reranker-v2-m3"):
    global _reranker, _reranker_model_name
    if _reranker is not None and _reranker_model_name == model_name:
        return _reranker
    try:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(model_name, max_length=512, trust_remote_code=False)
        _reranker_model_name = model_name
        logger.info("Loaded CrossEncoder %s", model_name)
        return _reranker
    except Exception as e:
        logger.warning("Failed to load CrossEncoder %s: %s — using keyword fallback", model_name, e)
        _reranker = None
        return None


def _rerank_via_api(
    query: str,
    chunks: list[Chunk],
    model_name: str,
    base_url: str,
    api_key: str = "",
    timeout: float = 30.0,
) -> Optional[list[tuple[Chunk, float]]]:
    """
    Call a hosted rerank API. Tries two path variants and two response shapes.
    Request: POST {base_url}/rerank  with {model, query, documents: [str]}
    Response shapes handled:
      - Cohere-style:  {results: [{index, relevance_score}]}
      - TEI-style:     [{index, score}]  or  {scores: [float]}
      - Generic:       {scores: [...]} or {data: [{index, score}]}
    Returns None on failure so caller can fall back.
    """
    base = base_url.rstrip("/")
    if not base:
        return None
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = {"model": model_name, "query": query, "documents": [c.text for c in chunks]}

    candidates = [f"{base}/rerank", f"{base}/v1/rerank", f"{base}/reranking"]
    for url in candidates:
        try:
            resp = httpx.post(url, json=body, headers=headers, timeout=timeout)
            if resp.status_code == 404:
                continue
            resp.raise_for_status()
            data = resp.json()
            # Normalize to list of scores aligned to input order
            scores: Optional[list[float]] = None

            if isinstance(data, list):
                # TEI: list of {index, score} or plain scores
                if data and isinstance(data[0], dict):
                    # [{index, score/relevance_score}]
                    by_idx = {}
                    for item in data:
                        idx = item.get("index")
                        sc = item.get("relevance_score", item.get("score", 0))
                        if idx is not None:
                            by_idx[int(idx)] = float(sc)
                    scores = [by_idx.get(i, 0.0) for i in range(len(chunks))]
                elif data and isinstance(data[0], (int, float)):
                    scores = [float(s) for s in data]

            elif isinstance(data, dict):
                if "results" in data and isinstance(data["results"], list):
                    by_idx = {}
                    for item in data["results"]:
                        idx = item.get("index")
                        sc = item.get("relevance_score", item.get("score", 0))
                        if idx is not None:
                            by_idx[int(idx)] = float(sc)
                    scores = [by_idx.get(i, 0.0) for i in range(len(chunks))]
                elif "scores" in data and isinstance(data["scores"], list):
                    scores = [float(s) for s in data["scores"]]
                elif "data" in data and isinstance(data["data"], list):
                    # Some providers: {data: [{index, score}]}
                    by_idx = {}
                    for item in data["data"]:
                        idx = item.get("index", item.get("idx"))
                        sc = item.get("score", item.get("relevance_score", 0))
                        if idx is not None:
                            by_idx[int(idx)] = float(sc)
                    if by_idx:
                        scores = [by_idx.get(i, 0.0) for i in range(len(chunks))]

            if scores is not None:
                # Sigmoid-normalize if scores look like logits (|score| > 1.5)
                if scores and any(abs(s) > 1.5 for s in scores):
                    import math
                    scores = [1 / (1 + math.exp(-s)) for s in scores]
                scored = list(zip(chunks, scores))
                scored.sort(key=lambda x: x[1], reverse=True)
                return scored

            logger.warning("Rerank API %s returned unrecognized shape: %s", url, str(data)[:400])

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                continue
            logger.warning("Rerank API %s HTTP %s: %s", url, e.response.status_code, e.response.text[:300])
        except Exception as e:
            logger.warning("Rerank API %s failed: %s", url, e)

    return None


def rerank(
    query: str,
    chunks: list[Chunk],
    top_k: int = 5,
    model_name: str = "BAAI/bge-reranker-v2-m3",
    base_url: str = "",
    api_key: str = "",
) -> list[tuple[Chunk, float]]:
    """
    Rerank chunks by relevance to query. Returns top_k (chunk, score) sorted desc.
    Priority:
      1. If base_url is set -> hosted rerank API (httpx), with api_key if provided.
      2. Else local CrossEncoder (sentence-transformers).
      3. Else keyword overlap fallback.
    Scores are 0..1.
    """
    if not chunks:
        return []

    # 1) Hosted API path
    if base_url and base_url.strip():
        result = _rerank_via_api(query, chunks, model_name, base_url.strip(), api_key or "")
        if result is not None:
            return result[:top_k]
        logger.info("Rerank API unavailable, falling back to local/keyword")

    # 2) Local CrossEncoder
    model = get_reranker(model_name)
    if model is not None:
        try:
            pairs = [(query, c.text) for c in chunks]
            scores = model.predict(pairs)
            # bge-reranker-v2-m3 returns logits; apply sigmoid for 0..1
            import numpy as np
            scores = 1 / (1 + np.exp(-np.array(scores, dtype=float)))
            scored = list(zip(chunks, scores.tolist()))
            scored.sort(key=lambda x: x[1], reverse=True)
            return scored[:top_k]
        except Exception as e:
            logger.warning("CrossEncoder predict failed, keyword fallback: %s", e)

    # 3) Keyword fallback
    scored = [(c, _keyword_score(query, c.text)) for c in chunks]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]
