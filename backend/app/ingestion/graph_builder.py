from __future__ import annotations

import json
import logging
import math
import pathlib
from typing import Optional

import networkx as nx
import numpy as np

from app.core.schemas import Chunk, Triplet, TripletList

logger = logging.getLogger(__name__)

# Matching threshold for graph retriever seed nodes
ENTITY_MATCH_THRESHOLD = 0.78
# Threshold for merging duplicate entity names into canonical nodes
ENTITY_MERGE_THRESHOLD = 0.92

SYSTEM_PROMPT_TRIPLETS = (
    "You are a knowledge graph extractor. Given the text chunk, extract all "
    "factual subject-relation-object triplets. Use concise entity names. "
    "Return ONLY valid JSON with a top-level key 'triplets' containing an array "
    "of objects with keys subject, relation, object, chunk_id."
)

CORRECTIVE_PROMPT = (
    "Your previous output was not valid JSON for TripletList. "
    "Return ONLY valid JSON: {\"triplets\": [{\"subject\": \"...\", \"relation\": \"...\", \"object\": \"...\", \"chunk_id\": \"...\"}]} "
    "with no extra text, no markdown fences."
)

QUERY_ENTITY_PROMPT = (
    "Extract the key entity names from the user query. "
    "Return ONLY valid JSON: {\"entities\": [\"...\", \"...\"]}."
)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def extract_triplets(
    text: str,
    chunk_id: str,
    extractor_client,
    model: str,
) -> TripletList:
    """
    Provider-safe triplet extraction with fallback:
      1. Try client.chat.completions.parse(..., response_format=TripletList)
      2. On any exception, fall back to create(..., response_format json_object) + manual validation
      3. On validation failure, retry once with corrective prompt; if still failing return empty.
    Returns TripletList (possibly empty) and logs PROVIDER_SCHEMA_FALLBACK when used.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_TRIPLETS},
        {"role": "user", "content": f"chunk_id={chunk_id}\n\n{text}"},
    ]

    # Attempt 1: structured parse
    try:
        resp = extractor_client.chat.completions.parse(
            model=model,
            messages=messages,
            response_format=TripletList,
        )
        parsed = resp.choices[0].message.parsed
        if isinstance(parsed, TripletList):
            for t in parsed.triplets:
                if not t.chunk_id:
                    t.chunk_id = chunk_id
            return parsed
        # Some providers return parsed as dict inside message
        if parsed is not None:
            tl = TripletList.model_validate(parsed if isinstance(parsed, dict) else parsed)
            for t in tl.triplets:
                if not t.chunk_id:
                    t.chunk_id = chunk_id
            return tl
    except Exception as e:
        logger.info("Triplet parse() fallback triggered for %s: %s", chunk_id, e)

    # Attempt 2: json_object fallback
    try:
        resp = extractor_client.chat.completions.create(
            model=model,
            messages=messages,
            response_format={"type": "json_object"},
        )
        content = resp.choices[0].message.content or "{}"
        tl = TripletList.model_validate_json(content)
        for t in tl.triplets:
            if not t.chunk_id:
                t.chunk_id = chunk_id
        # Mark fallback was used (caller can check via flag if needed)
        logger.info("PROVIDER_SCHEMA_FALLBACK used for %s", chunk_id)
        return tl
    except Exception as e:
        logger.warning("Triplet json_object validation failed for %s: %s — retrying with corrective prompt", chunk_id, e)

    # Attempt 3: retry with corrective prompt
    try:
        messages.append({"role": "user", "content": CORRECTIVE_PROMPT})
        resp = extractor_client.chat.completions.create(
            model=model,
            messages=messages,
            response_format={"type": "json_object"},
        )
        content = resp.choices[0].message.content or "{}"
        tl = TripletList.model_validate_json(content)
        for t in tl.triplets:
            if not t.chunk_id:
                t.chunk_id = chunk_id
        return tl
    except Exception as e:
        logger.error("Triplet extraction failed after retry for %s: %s", chunk_id, e)
        return TripletList(triplets=[])


def normalize_entities(
    triplets: list[Triplet],
    graph: nx.MultiDiGraph,
    embedding_client=None,
    embedding_model: str = "",
    merge_threshold: float = ENTITY_MERGE_THRESHOLD,
) -> dict[str, str]:
    """
    Add triplets to graph, merging near-duplicate entity names.
    If embedding_client provided, use embeddings to merge (cosine >= 0.92).
    Otherwise use exact string match only.
    Returns mapping original_name -> canonical_name.
    """
    # Collect unique entity names
    names = set()
    for t in triplets:
        names.add(t.subject.strip())
        names.add(t.object.strip())
    names = {n for n in names if n}

    # Build canonical mapping
    canon: dict[str, str] = {}

    if embedding_client is not None and names:
        # Embed all unique names
        name_list = list(names)
        try:
            resp = embedding_client.embeddings.create(model=embedding_model, input=name_list)
            embs = {name_list[i]: np.array(d.embedding, dtype=float) for i, d in enumerate(resp.data)}
            canonical_names: list[str] = []
            canonical_embs: list[np.ndarray] = []
            for n in name_list:
                emb = embs[n]
                merged = None
                for c_name, c_emb in zip(canonical_names, canonical_embs):
                    if _cosine(emb, c_emb) >= merge_threshold:
                        merged = c_name
                        break
                if merged is not None:
                    canon[n] = merged
                else:
                    canon[n] = n
                    canonical_names.append(n)
                    canonical_embs.append(emb)
        except Exception as e:
            logger.warning("normalize_entities embedding failed, falling back to exact match: %s", e)
            for n in names:
                canon[n] = n
    else:
        for n in names:
            # Case-insensitive dedup
            lower_map = {k.lower(): k for k in canon.values()}
            key = n.lower()
            if key in lower_map:
                canon[n] = lower_map[key]
            else:
                canon[n] = n

    # Add nodes + edges to graph
    for t in triplets:
        subj = canon.get(t.subject.strip(), t.subject.strip())
        obj = canon.get(t.object.strip(), t.object.strip())
        if subj not in graph:
            graph.add_node(subj, chunk_ids=[])
        if obj not in graph:
            graph.add_node(obj, chunk_ids=[])
        # Track chunk_ids on nodes
        if t.chunk_id:
            for node in (subj, obj):
                cids = graph.nodes[node].get("chunk_ids", [])
                if t.chunk_id not in cids:
                    cids.append(t.chunk_id)
                    graph.nodes[node]["chunk_ids"] = cids
        graph.add_edge(subj, obj, relation=t.relation, chunk_id=t.chunk_id)

    return canon


def build_graph_from_chunks(
    chunks: list[Chunk],
    extractor_client=None,
    extractor_model: str = "",
    embedding_client=None,
    embedding_model: str = "",
    existing_graph: Optional[nx.MultiDiGraph] = None,
) -> nx.MultiDiGraph:
    """
    Build or extend a graph from chunks. If extractor_client is None, parse triplets
    heuristically (no LLM) — useful for offline/eval mode.
    """
    graph = existing_graph if existing_graph is not None else nx.MultiDiGraph()

    all_triplets: list[Triplet] = []
    for ch in chunks:
        if extractor_client is not None:
            tl = extract_triplets(ch.text, ch.chunk_id, extractor_client, extractor_model)
            all_triplets.extend(tl.triplets)
        else:
            # No LLM: skip triplet extraction (graph will be empty, retrieval falls back to dense+bm25)
            pass

    if all_triplets:
        normalize_entities(
            all_triplets,
            graph,
            embedding_client=embedding_client,
            embedding_model=embedding_model,
        )

    return graph


def persist_graph(graph: nx.MultiDiGraph, path: str | pathlib.Path) -> None:
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = nx.node_link_data(graph, edges="edges")
    # Ensure JSON serializable
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_graph(path: str | pathlib.Path) -> nx.MultiDiGraph:
    p = pathlib.Path(path)
    if not p.exists():
        return nx.MultiDiGraph()
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    return nx.node_link_graph(data, edges="edges")
