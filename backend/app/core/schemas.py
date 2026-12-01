from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class FailureType(str, Enum):
    LOW_CONFIDENCE_RETRIEVAL = "LOW_CONFIDENCE_RETRIEVAL"
    CHUNK_BOUNDARY_TRUNCATION = "CHUNK_BOUNDARY_TRUNCATION"
    UNSUPPORTED_CITATION = "UNSUPPORTED_CITATION"
    GRAPH_DISCONNECTED = "GRAPH_DISCONNECTED"
    PROVIDER_SCHEMA_FALLBACK = "PROVIDER_SCHEMA_FALLBACK"


class ActiveModelsMeta(BaseModel):
    embedding_model: str
    embedding_dim: int
    embedding_base_url: str = ""
    extractor_model: str
    extractor_base_url: str = ""
    synthesis_model: str
    synthesis_base_url: str = ""
    reranker_model: str
    reranker_base_url: str = ""
    reranker_mode: str = "local"
    qdrant_mode: str


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User question")
    top_k: int = Field(default=5, ge=1, le=20)
    rrf_weights: Optional[dict[str, float]] = Field(default=None, description="Per-retriever RRF weights")
    stream: bool = Field(default=True)


# --- Internal ingestion models ---

class Chunk(BaseModel):
    chunk_id: str
    parent_id: str
    doc_id: str
    page_number: int
    text: str
    parent_text: str = ""
    token_count: int = 0
    starts_mid_sentence: bool = False
    ends_mid_sentence: bool = False


class Triplet(BaseModel):
    subject: str
    relation: str
    object: str = Field(alias="object", validation_alias="object")
    chunk_id: str = ""

    model_config = {"populate_by_name": True}


class TripletList(BaseModel):
    triplets: list[Triplet] = Field(default_factory=list)


# --- API response models ---

class EvidenceChunk(BaseModel):
    chunk_id: str
    doc_id: str
    page_number: int
    text: str
    parent_text: Optional[str] = None
    expanded_to_parent: bool = False
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None
    retriever_ranks: Optional[dict[str, int]] = None
    token_count: Optional[int] = None


class GraphEdgeTrace(BaseModel):
    source: str
    target: str
    relation: str
    chunk_id: Optional[str] = None
    score: Optional[float] = None


class FailureDiagnostic(BaseModel):
    type: FailureType
    message: str
    details: Optional[dict[str, Any]] = None


class QueryResponse(BaseModel):
    answer: str = ""
    evidence: list[EvidenceChunk] = Field(default_factory=list)
    traversed_subgraph: list[GraphEdgeTrace] = Field(default_factory=list)
    diagnostics: list[FailureDiagnostic] = Field(default_factory=list)
    latency_ms: Optional[dict[str, float]] = None
    models_used: Optional[ActiveModelsMeta] = None
    abstained: bool = False


class IngestResponse(BaseModel):
    doc_ids: list[str] = Field(default_factory=list)
    chunk_count: int = 0
    triplet_count: int = 0
    node_count: int = 0
    edge_count: int = 0
