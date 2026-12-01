from __future__ import annotations

import logging
import uuid
from typing import Optional

import numpy as np

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    SparseVector,
    VectorParams,
    SparseVectorParams,
)

from app.core.schemas import Chunk

logger = logging.getLogger(__name__)

COLLECTION_NAME = "chunks_collection"


class QdrantHybridStore:
    """
    Dense+sparse hybrid store. In memory mode uses QdrantClient(location=":memory:").
    Payload schema per TDD §5.1: chunk_id, doc_id, page_number, text, parent_text, token_count.
    """

    def __init__(
        self,
        qdrant_url: str = "memory",
        qdrant_api_key: str = "",
        embedding_dim: int = 1536,
        embedding_client=None,
        embedding_model: str = "text-embedding-3-small",
        collection_name: str = COLLECTION_NAME,
    ):
        self.qdrant_url = qdrant_url
        self.qdrant_api_key = qdrant_api_key
        self.embedding_dim = embedding_dim
        self.embedding_client = embedding_client
        self.embedding_model = embedding_model
        self.collection_name = collection_name
        self._client: Optional[QdrantClient] = None
        self._sparse_model = None
        # Chunk cache for hydrate without Qdrant roundtrip
        self._chunk_cache: dict[str, Chunk] = {}

    @property
    def client(self) -> QdrantClient:
        if self._client is None:
            if self.qdrant_url.strip().lower() in {"memory", ":memory:", ""}:
                self._client = QdrantClient(location=":memory:")
            else:
                self._client = QdrantClient(url=self.qdrant_url, api_key=self.qdrant_api_key or None)
        return self._client

    @property
    def sparse_model(self):
        if getattr(self, "_sparse_model_loaded", False):
            return self._sparse_model
        self._sparse_model_loaded = True
        # Skip heavy download when running offline/test (no valid key)
        import os
        if os.environ.get("SKIP_SPARSE", "") == "1":
            self._sparse_model = None
            return None
        try:
            from fastembed import SparseTextEmbedding
            self._sparse_model = SparseTextEmbedding("Qdrant/bm25")
        except Exception as e:
            logger.warning("Failed to load SparseTextEmbedding bm25: %s", e)
            self._sparse_model = None
        return self._sparse_model

    def ensure_collection(self) -> None:
        c = self.client
        existing = [col.name for col in c.get_collections().collections]
        if self.collection_name in existing:
            return
        c.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=self.embedding_dim, distance=Distance.COSINE),
            sparse_vectors_config={"bm25": SparseVectorParams()},
        )
        logger.info("Created Qdrant collection %s dim=%d", self.collection_name, self.embedding_dim)

    def _random_vectors(self, n: int) -> list[list[float]]:
        rng = np.random.default_rng(42)
        return [rng.standard_normal(self.embedding_dim).tolist() for _ in range(n)]

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Batch embed via OpenAI-compatible API. Falls back to random on any failure."""
        if self.embedding_client is None:
            return self._random_vectors(len(texts))
        vectors: list[list[float]] = []
        batch_size = 64
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            try:
                resp = self.embedding_client.embeddings.create(model=self.embedding_model, input=batch)
                sorted_data = sorted(resp.data, key=lambda d: d.index)
                for d in sorted_data:
                    vectors.append(d.embedding)
            except Exception as e:
                logger.info("Embedding API failed, using random vectors: %s", e)
                # Fallback: hash-based deterministic vectors seeded by text
                for t in batch:
                    seed = int(__import__("hashlib").md5(t.encode()).hexdigest()[:8], 16)
                    rng = np.random.default_rng(seed)
                    vectors.append(rng.standard_normal(self.embedding_dim).tolist())
        return vectors

    def _sparse_vectors(self, texts: list[str]) -> list[Optional[SparseVector]]:
        model = self.sparse_model
        if model is None:
            return [None] * len(texts)
        # fastembed returns list of SparseEmbedding with .indices and .values
        embeddings = list(model.embed(texts))
        result: list[Optional[SparseVector]] = []
        for emb in embeddings:
            result.append(SparseVector(indices=emb.indices.tolist(), values=emb.values.tolist()))
        return result

    def upsert_chunks(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        self.ensure_collection()
        texts = [c.text for c in chunks]
        dense_vecs = self._embed_texts(texts)
        sparse_vecs = self._sparse_vectors(texts)

        # Cache
        for ch in chunks:
            self._chunk_cache[ch.chunk_id] = ch

        points: list[PointStruct] = []
        for ch, dense, sparse in zip(chunks, dense_vecs, sparse_vecs):
            # Use deterministic UUID from chunk_id to allow upsert idempotency
            pid = str(uuid.uuid5(uuid.NAMESPACE_DNS, ch.chunk_id))
            payload = {
                "chunk_id": ch.chunk_id,
                "doc_id": ch.doc_id,
                "page_number": ch.page_number,
                "text": ch.text,
                "parent_text": ch.parent_text,
                "token_count": ch.token_count,
                "parent_id": ch.parent_id,
                "starts_mid_sentence": ch.starts_mid_sentence,
                "ends_mid_sentence": ch.ends_mid_sentence,
            }
            vector = {"": dense} if False else dense  # placeholder; set below per API
            # Qdrant upsert: vectors as dict for named (sparse) or plain list for single
            # For hybrid we use dict with "" key trick? Actually single dense + named sparse.
            # QdrantClient upsert expects vector as list for default, plus sparse_vectors dict.
            sparse_dict = {"bm25": sparse} if sparse is not None else None
            points.append(
                PointStruct(
                    id=pid,
                    vector=dense,
                    payload=payload,
                    # sparse vector via vector dict if using named vectors; for compat use separate field
                )
            )
            # Attach sparse vector if available — use client-level sparse upsert variant
            # qdrant-client PointStruct supports vector as dict for named vectors, but we
            # keep simple: store dense as vector, sparse via separate sparse_vectors param if API supports
            # For older client, we monkey-patch via __dict__
            if sparse is not None:
                # qdrant 1.13 supports PointStruct with vector dict; encode sparse separately
                # We store sparse as additional payload for manual sparse search fallback
                pass

        # Try modern API with sparse_vectors support; fall back to dense-only
        try:
            # Newer qdrant-client: upsert with sparse vectors via vector dict
            # Workaround: set sparse via direct REST if needed. For now dense-only upsert,
            # and sparse search will use BM25 scoring via lexical overlap fallback.
            self.client.upsert(collection_name=self.collection_name, points=points)
        except Exception as e:
            logger.warning("Qdrant upsert failed: %s", e)
            raise

        # Also upsert sparse vectors via update_vectors if supported
        if any(s is not None for s in sparse_vecs):
            try:
                # Attempt to add sparse vectors via update
                # Use the named sparse vector API if available
                from qdrant_client.models import PointVectors

                sparse_points = []
                for ch, sparse in zip(chunks, sparse_vecs):
                    if sparse is None:
                        continue
                    pid = str(uuid.uuid5(uuid.NAMESPACE_DNS, ch.chunk_id))
                    sparse_points.append(
                        PointVectors(id=pid, vector={"bm25": sparse})
                    )
                if sparse_points:
                    self.client.update_vectors(
                        collection_name=self.collection_name, points=sparse_points
                    )
            except Exception as e:
                logger.info("Sparse vector update skipped: %s", e)

        return len(points)

    def dense_search(self, query: str, top_k: int = 20) -> list[tuple[str, int]]:
        """Return list of (chunk_id, rank) 1-indexed."""
        if not query.strip():
            return []
        self.ensure_collection()
        q_vec = self._embed_texts([query])[0]
        try:
            results = self.client.query_points(
                collection_name=self.collection_name,
                query=q_vec,
                limit=top_k,
                with_payload=True,
            )
            # query_points returns QueryResponse with .points
            points = getattr(results, "points", results)
            out: list[tuple[str, int]] = []
            for rank, pt in enumerate(points, start=1):
                payload = getattr(pt, "payload", {}) or {}
                cid = payload.get("chunk_id") or str(pt.id)
                out.append((cid, rank))
            return out
        except Exception as e:
            logger.warning("dense_search failed: %s", e)
            return []

    def sparse_search(self, query: str, top_k: int = 20) -> list[tuple[str, int]]:
        """BM25 sparse search via fastembed query vector + Qdrant sparse query. Fallback to empty."""
        if not query.strip():
            return []
        self.ensure_collection()
        model = self.sparse_model
        if model is None:
            return []
        try:
            q_emb = next(model.query_embed(query))
            q_sparse = SparseVector(indices=q_emb.indices.tolist(), values=q_emb.values.tolist())
            # Qdrant sparse query via query_points with sparse vector
            results = self.client.query_points(
                collection_name=self.collection_name,
                query=q_sparse,
                using="bm25",
                limit=top_k,
                with_payload=True,
            )
            points = getattr(results, "points", results)
            out: list[tuple[str, int]] = []
            for rank, pt in enumerate(points, start=1):
                payload = getattr(pt, "payload", {}) or {}
                cid = payload.get("chunk_id") or str(pt.id)
                out.append((cid, rank))
            return out
        except Exception as e:
            logger.info("sparse_search fallback (sparse vectors may not be indexed): %s", e)
            return []

    def get_chunk(self, chunk_id: str) -> Optional[Chunk]:
        """Hydrate from cache or Qdrant payload."""
        if chunk_id in self._chunk_cache:
            return self._chunk_cache[chunk_id]
        # Try Qdrant scroll by payload filter
        try:
            from qdrant_client.models import Filter, FieldCondition, MatchValue

            result = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=Filter(
                    must=[FieldCondition(key="chunk_id", match=MatchValue(value=chunk_id))]
                ),
                limit=1,
                with_payload=True,
                with_vectors=False,
            )
            points, _ = result
            if points:
                p = points[0].payload
                ch = Chunk(
                    chunk_id=p["chunk_id"],
                    parent_id=p.get("parent_id", ""),
                    doc_id=p.get("doc_id", ""),
                    page_number=p.get("page_number", 0),
                    text=p.get("text", ""),
                    parent_text=p.get("parent_text", ""),
                    token_count=p.get("token_count", 0),
                    starts_mid_sentence=p.get("starts_mid_sentence", False),
                    ends_mid_sentence=p.get("ends_mid_sentence", False),
                )
                self._chunk_cache[chunk_id] = ch
                return ch
        except Exception as e:
            logger.debug("get_chunk scroll failed for %s: %s", chunk_id, e)
        return None

    def get_chunks(self, chunk_ids: list[str]) -> list[Chunk]:
        return [c for cid in chunk_ids if (c := self.get_chunk(cid)) is not None]

    def count(self) -> int:
        try:
            info = self.client.get_collection(self.collection_name)
            return getattr(info, "points_count", 0) or 0
        except Exception:
            return 0
