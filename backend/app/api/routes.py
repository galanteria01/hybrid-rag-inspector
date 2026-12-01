from __future__ import annotations

import asyncio
import io
import json
import logging
import re
import time
import uuid
from typing import AsyncGenerator, Optional

import networkx as nx
from fastapi import APIRouter, Depends, File, UploadFile
from fastapi.responses import JSONResponse
from sse_starlette.sse import EventSourceResponse

from app.core.config import ModelRegistry, Settings, get_registry, get_settings
from app.core.schemas import (
    ActiveModelsMeta,
    Chunk,
    EvidenceChunk,
    FailureDiagnostic,
    FailureType,
    GraphEdgeTrace,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from app.diagnostics.failure_analyzer import LatencyTracker, expand_boundary_chunks, verify_citations
from app.ingestion.chunker import split_parent_child
from app.ingestion.graph_builder import build_graph_from_chunks, load_graph, persist_graph

logger = logging.getLogger(__name__)

router = APIRouter()

# Global shared state — initialized in main.py lifespan
_graph: nx.MultiDiGraph = nx.MultiDiGraph()
_store = None  # QdrantHybridStore
_chunks_by_id: dict[str, Chunk] = {}


def get_graph() -> nx.MultiDiGraph:
    return _graph


def set_graph(g: nx.MultiDiGraph):
    global _graph
    _graph = g


def get_store():
    return _store


def set_store(s):
    global _store
    _store = s


def get_chunks_map() -> dict[str, Chunk]:
    return _chunks_by_id


# --- Helpers ---

def _extract_text_from_pdf(data: bytes) -> list[tuple[int, str]]:
    """Return list of (page_number, text) per page."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        pages: list[tuple[int, str]] = []
        for i, page in enumerate(reader.pages):
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""
            pages.append((i, text))
        return pages
    except Exception as e:
        logger.warning("PDF parse failed: %s", e)
        return []


def _extract_text_from_file(filename: str, data: bytes) -> list[tuple[int, str]]:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        return _extract_text_from_pdf(data)
    # Plain text fallback
    try:
        text = data.decode("utf-8", errors="ignore")
        return [(0, text)]
    except Exception:
        return [(0, "")]


async def _run_retrievals(
    query: str,
    store,
    graph: nx.MultiDiGraph,
    registry: ModelRegistry,
    settings: Settings,
    rrf_weights: Optional[dict[str, float]] = None,
) -> tuple[dict[str, list[tuple[str, int]]], list[dict], list[FailureDiagnostic]]:
    """Run dense, sparse, graph retrievals in parallel; return results + diagnostics."""
    diagnostics: list[FailureDiagnostic] = []

    # Prepare clients (may be None if no key)
    embedding_client = None
    extractor_client = None
    try:
        embedding_client = registry.embedding_client()
    except Exception:
        pass
    try:
        extractor_client = registry.extractor_client()
    except Exception:
        pass

    async def dense():
        try:
            return await asyncio.to_thread(store.dense_search, query, 20)
        except Exception as e:
            logger.warning("dense search error: %s", e)
            return []

    async def sparse():
        try:
            return await asyncio.to_thread(store.sparse_search, query, 20)
        except Exception as e:
            logger.warning("sparse search error: %s", e)
            return []

    async def graph_search_fn():
        try:
            from app.retrieval.graph_retriever import graph_search
            ranked, traversed = await asyncio.to_thread(
                graph_search,
                query, graph, store,
                extractor_client, settings.extractor_model,
                embedding_client, settings.embedding_model,
            )
            return ranked, traversed
        except Exception as e:
            logger.warning("graph search error: %s", e)
            return [], []

    dense_res, sparse_res, graph_tuple = await asyncio.gather(dense(), sparse(), graph_search_fn())
    graph_res, traversed = graph_tuple

    if not graph_res:
        diagnostics.append(
            FailureDiagnostic(
                type=FailureType.GRAPH_DISCONNECTED,
                message="Graph produced no candidates (seeds empty or no path within 2 hops); relying on dense+BM25",
            )
        )

    results = {"dense": dense_res, "bm25": sparse_res, "graph": graph_res}
    return results, traversed, diagnostics


def _build_evidence(
    fused: list[tuple[str, float, dict[str, int]]],
    reranked: list[tuple[Chunk, float]],
    chunks_by_id: dict[str, Chunk],
    rrf_scores: dict[str, float],
    retriever_ranks: dict[str, dict[str, int]],
) -> list[EvidenceChunk]:
    """Convert ranked chunks + rerank scores into EvidenceChunk list."""
    # Map rerank scores
    rerank_map = {c.chunk_id: s for c, s in reranked}
    # Use reranked order if available, else fused order
    if reranked:
        ordered_ids = [c.chunk_id for c, _ in reranked]
    else:
        ordered_ids = [cid for cid, _, _ in fused]

    evidence: list[EvidenceChunk] = []
    for cid in ordered_ids:
        ch = chunks_by_id.get(cid)
        if ch is None:
            continue
        evidence.append(
            EvidenceChunk(
                chunk_id=ch.chunk_id,
                doc_id=ch.doc_id,
                page_number=ch.page_number,
                text=ch.text,
                parent_text=ch.parent_text,
                expanded_to_parent=False,
                rrf_score=rrf_scores.get(cid),
                rerank_score=rerank_map.get(cid),
                retriever_ranks=retriever_ranks.get(cid),
                token_count=ch.token_count,
            )
        )
    return evidence


# --- Endpoints ---

@router.get("/health")
def health(
    settings: Settings = Depends(get_settings),
    registry: ModelRegistry = Depends(get_registry),
):
    meta = registry.active_models_meta()
    return {"status": "ok", "models": meta, "graph_nodes": len(_graph.nodes), "graph_edges": len(_graph.edges)}


@router.post("/ingest", response_model=IngestResponse)
async def ingest(
    files: list[UploadFile] = File(...),
    settings: Settings = Depends(get_settings),
    registry: ModelRegistry = Depends(get_registry),
):
    global _graph, _chunks_by_id
    store = get_store()
    if store is None:
        # Lazily create store if not initialized via lifespan
        from app.retrieval.qdrant_hybrid import QdrantHybridStore
        try:
            emb_client = registry.embedding_client()
        except Exception:
            emb_client = None
        store = QdrantHybridStore(
            qdrant_url=settings.qdrant_url,
            qdrant_api_key=settings.qdrant_api_key,
            embedding_dim=settings.embedding_dim,
            embedding_client=emb_client,
            embedding_model=settings.embedding_model,
        )
        set_store(store)

    all_chunks: list[Chunk] = []
    doc_ids: list[str] = []

    for upload in files:
        data = await upload.read()
        filename = upload.filename or f"doc_{uuid.uuid4().hex[:6]}"
        doc_id = filename.rsplit(".", 1)[0].replace(" ", "_")[:40] or f"doc_{uuid.uuid4().hex[:6]}"
        # Ensure unique doc_id
        base_doc_id = doc_id
        counter = 1
        while doc_id in doc_ids:
            doc_id = f"{base_doc_id}_{counter}"
            counter += 1
        doc_ids.append(doc_id)

        pages = _extract_text_from_file(filename, data)
        if not pages:
            # Empty file — still record doc_id
            continue
        for page_num, text in pages:
            if not text.strip():
                continue
            chunks = split_parent_child(text, doc_id=doc_id, page_number=page_num)
            all_chunks.extend(chunks)
            for ch in chunks:
                _chunks_by_id[ch.chunk_id] = ch

    if not all_chunks:
        return IngestResponse(doc_ids=doc_ids, chunk_count=0, triplet_count=0, node_count=len(_graph.nodes), edge_count=len(_graph.edges))

    # Upsert to Qdrant
    try:
        store.upsert_chunks(all_chunks)
    except Exception as e:
        logger.error("Qdrant upsert failed: %s", e)

    # Build graph
    extractor_client = None
    embedding_client = None
    try:
        extractor_client = registry.extractor_client()
    except Exception:
        pass
    try:
        embedding_client = registry.embedding_client()
    except Exception:
        pass

    # Only run LLM graph extraction if we have a real API key (not empty)
    has_key = bool(settings.openai_api_key and settings.openai_api_key != "sk-test" and "test" not in settings.openai_api_key.lower() or settings.extractor_api_key)
    # Simpler: attempt extraction; graph_builder will handle failures
    try:
        if extractor_client is not None and (settings.openai_api_key or settings.extractor_api_key):
            _graph = build_graph_from_chunks(
                all_chunks,
                extractor_client=extractor_client,
                extractor_model=settings.extractor_model,
                embedding_client=embedding_client,
                embedding_model=settings.embedding_model,
                existing_graph=_graph,
            )
        else:
            # No LLM — graph stays as-is
            pass
    except Exception as e:
        logger.warning("Graph build failed: %s", e)

    # Persist graph
    try:
        persist_graph(_graph, settings.graph_path)
    except Exception as e:
        logger.warning("Graph persist failed: %s", e)

    # Count triplets as edges
    triplet_count = len(_graph.edges)

    return IngestResponse(
        doc_ids=doc_ids,
        chunk_count=len(all_chunks),
        triplet_count=triplet_count,
        node_count=len(_graph.nodes),
        edge_count=len(_graph.edges),
    )


@router.post("/query")
async def query(
    body: QueryRequest,
    settings: Settings = Depends(get_settings),
    registry: ModelRegistry = Depends(get_registry),
):
    store = get_store()
    if store is None:
        from app.retrieval.qdrant_hybrid import QdrantHybridStore
        try:
            emb_client = registry.embedding_client()
        except Exception:
            emb_client = None
        store = QdrantHybridStore(
            qdrant_url=settings.qdrant_url,
            qdrant_api_key=settings.qdrant_api_key,
            embedding_dim=settings.embedding_dim,
            embedding_client=emb_client,
            embedding_model=settings.embedding_model,
        )
        set_store(store)

    graph = get_graph()
    latency = LatencyTracker()
    latency.start("total")
    latency.start("retrieval")

    # --- Retrieval ---
    results, traversed_raw, diag_graph = await _run_retrievals(
        body.query, store, graph, registry, settings, body.rrf_weights
    )
    latency.end("retrieval")

    # --- RRF ---
    latency.start("rrf")
    from app.retrieval.rrf import weighted_rrf
    fused = weighted_rrf(results, weights=body.rrf_weights, k=settings.rrf_k, top_n=settings.rrf_top_n)
    latency.end("rrf")

    rrf_scores = {cid: score for cid, score, _ in fused}
    retriever_ranks = {cid: ranks for cid, _, ranks in fused}

    # Hydrate chunks for reranking
    candidate_ids = [cid for cid, _, _ in fused]
    candidates = store.get_chunks(candidate_ids)
    # Fallback to in-memory map
    if not candidates:
        candidates = [c for cid in candidate_ids if (c := _chunks_by_id.get(cid)) is not None]

    # Build chunks_by_id for boundary expansion
    chunks_map = {c.chunk_id: c for c in candidates}
    chunks_map.update(_chunks_by_id)

    # --- Rerank ---
    latency.start("rerank")
    from app.retrieval.reranker import rerank
    reranked = rerank(
        body.query, candidates,
        top_k=body.top_k,
        model_name=settings.reranker_model,
        base_url=settings.resolved_reranker_base_url,
        api_key=settings.resolved_reranker_api_key,
    )
    latency.end("rerank")

    diagnostics: list[FailureDiagnostic] = list(diag_graph)
    abstained = False

    # --- Low-confidence check + one query-expansion retry ---
    max_score = max((s for _, s in reranked), default=0.0)
    if reranked and max_score < settings.rerank_threshold:
        diagnostics.append(
            FailureDiagnostic(
                type=FailureType.LOW_CONFIDENCE_RETRIEVAL,
                message=f"Max rerank score {max_score:.3f} below threshold {settings.rerank_threshold}; attempting query expansion",
                details={"max_score": max_score, "threshold": settings.rerank_threshold},
            )
        )
        # Query expansion retry
        try:
            exp_client = registry.extractor_client()
            resp = exp_client.chat.completions.create(
                model=settings.extractor_model,
                messages=[
                    {"role": "system", "content": "Rewrite the user query to be more specific and keyword-rich for retrieval. Return ONLY the rewritten query text."},
                    {"role": "user", "content": body.query},
                ],
            )
            expanded_query = (resp.choices[0].message.content or body.query).strip()
            if expanded_query and expanded_query != body.query:
                # Rerun retrieval with expanded query
                results2, traversed2, _ = await _run_retrievals(
                    expanded_query, store, graph, registry, settings, body.rrf_weights
                )
                # Merge results (prefer original but add expanded)
                fused2 = weighted_rrf(results2, weights=body.rrf_weights, k=settings.rrf_k, top_n=settings.rrf_top_n)
                candidate_ids2 = [cid for cid, _, _ in fused2]
                candidates2 = store.get_chunks(candidate_ids2)
                if not candidates2:
                    candidates2 = [c for cid in candidate_ids2 if (c := _chunks_by_id.get(cid)) is not None]
                reranked2 = rerank(
                    expanded_query, candidates2,
                    top_k=body.top_k,
                    model_name=settings.reranker_model,
                    base_url=settings.resolved_reranker_base_url,
                    api_key=settings.resolved_reranker_api_key,
                )
                max_score2 = max((s for _, s in reranked2), default=0.0)
                if max_score2 >= settings.rerank_threshold:
                    reranked = reranked2
                    candidates = candidates2
                    # Update fused scores
                    rrf_scores = {cid: score for cid, score, _ in fused2}
                    retriever_ranks = {cid: ranks for cid, _, ranks in fused2}
                    max_score = max_score2
                    traversed_raw = traversed_raw + traversed2
                    diagnostics.append(
                        FailureDiagnostic(
                            type=FailureType.LOW_CONFIDENCE_RETRIEVAL,
                            message=f"Query expansion improved max score to {max_score2:.3f}",
                            details={"expanded_query": expanded_query, "max_score": max_score2},
                        )
                    )
                else:
                    # Still low — abstain
                    abstained = True
                    diagnostics.append(
                        FailureDiagnostic(
                            type=FailureType.LOW_CONFIDENCE_RETRIEVAL,
                            message=f"Abstaining: max rerank {max_score2:.3f} still below threshold after expansion",
                            details={"expanded_query": expanded_query, "max_score": max_score2, "abstained": True},
                        )
                    )
        except Exception as e:
            logger.info("Query expansion failed: %s", e)
            abstained = True

    # --- Evidence + boundary expansion ---
    evidence = _build_evidence(fused if not reranked else [], reranked, chunks_map, rrf_scores, retriever_ranks)
    # If reranked, evidence already in reranked order; if we used fused fallback, evidence from fused
    if not reranked and fused:
        # Build evidence from fused but without rerank scores
        evidence = _build_evidence(fused, [], chunks_map, rrf_scores, retriever_ranks)
        # Apply rerank scores where available
    evidence, boundary_diags = expand_boundary_chunks(evidence, chunks_map)
    diagnostics.extend(boundary_diags)

    valid_chunk_ids = {e.chunk_id for e in evidence}
    traversed_subgraph = [
        GraphEdgeTrace(
            source=t["source"], target=t["target"],
            relation=t.get("relation", ""),
            chunk_id=t.get("chunk_id"),
            score=t.get("score"),
        )
        for t in traversed_raw
    ]

    # If abstained, return immediately without synthesis
    if abstained or not evidence:
        latency.end("total")
        meta = ActiveModelsMeta(**registry.active_models_meta())
        response = QueryResponse(
            answer="I don't have enough information to answer this question based on the available documents." if abstained else "",
            evidence=evidence,
            traversed_subgraph=traversed_subgraph,
            diagnostics=diagnostics,
            latency_ms=latency.as_dict(),
            models_used=meta,
            abstained=abstained,
        )
        if not body.stream:
            return response

        async def abstain_gen():
            payload = response.model_dump(mode="json")
            yield {"event": "telemetry", "data": json.dumps(payload)}
        return EventSourceResponse(abstain_gen())

    # Non-streaming path
    if not body.stream:
        # Synchronous synthesis
        answer = ""
        try:
            synth_client = registry.synthesis_client()
            context = "\n\n".join(f"[{e.chunk_id}] {e.text}" for e in evidence)
            messages = [
                {"role": "system", "content": "Answer the user question using ONLY the provided context. Cite chunks as [chunk_id] after each claim. If insufficient information, say so."},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {body.query}"},
            ]
            resp = synth_client.chat.completions.create(
                model=settings.synthesis_model,
                messages=messages,
            )
            answer = resp.choices[0].message.content or ""
        except Exception as e:
            logger.warning("Synthesis failed: %s", e)
            answer = evidence[0].text[:500] if evidence else ""

        # Citation verification
        answer, cite_diags = verify_citations(answer, valid_chunk_ids)
        diagnostics.extend(cite_diags)
        latency.end("total")
        meta = ActiveModelsMeta(**registry.active_models_meta())
        return QueryResponse(
            answer=answer,
            evidence=evidence,
            traversed_subgraph=traversed_subgraph,
            diagnostics=diagnostics,
            latency_ms=latency.as_dict(),
            models_used=meta,
            abstained=False,
        )

    # Streaming path — EventSourceResponse
    async def event_gen() -> AsyncGenerator[dict, None]:
        full_answer = ""
        latency_stream = LatencyTracker()
        latency_stream._durations = dict(latency.as_dict())

        # Stream tokens from synthesis
        try:
            synth_async = registry.synthesis_async_client()
            context = "\n\n".join(f"[{e.chunk_id}] {e.text}" for e in evidence)
            messages = [
                {"role": "system", "content": "Answer the user question using ONLY the provided context. Cite chunks as [chunk_id] after each claim. If insufficient information, say so."},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {body.query}"},
            ]
            latency_stream.start("synthesis")
            stream = await synth_async.chat.completions.create(
                model=settings.synthesis_model,
                messages=messages,
                stream=True,
            )
            async for chunk in stream:
                delta = chunk.choices[0].delta.content or ""
                if delta:
                    full_answer += delta
                    yield {"event": "token", "data": json.dumps({"token": delta})}
            latency_stream.end("synthesis")
        except Exception as e:
            logger.warning("Streaming synthesis failed: %s — falling back to evidence snippet", e)
            fallback = evidence[0].text[:800] if evidence else "No answer available."
            full_answer = fallback
            # Emit fallback as tokens
            for word in fallback.split(" "):
                yield {"event": "token", "data": json.dumps({"token": word + " "})}

        # Post-generation citation verification (after stream)
        nonlocal_diagnostics = list(diagnostics)
        _, cite_diags = verify_citations(full_answer, valid_chunk_ids)
        nonlocal_diagnostics.extend(cite_diags)
        latency_stream.end("total")
        latency_payload = {**latency.as_dict(), **latency_stream.as_dict()}
        meta = ActiveModelsMeta(**registry.active_models_meta())
        telemetry = QueryResponse(
            answer=full_answer,
            evidence=evidence,
            traversed_subgraph=traversed_subgraph,
            diagnostics=nonlocal_diagnostics,
            latency_ms=latency_payload,
            models_used=meta,
            abstained=False,
        )
        yield {"event": "telemetry", "data": json.dumps(telemetry.model_dump(mode="json"))}

    return EventSourceResponse(event_gen())


@router.get("/graph")
def get_graph_endpoint():
    """Return graph as node-link data for debugging."""
    g = get_graph()
    data = nx.node_link_data(g, edges="edges")
    return data
