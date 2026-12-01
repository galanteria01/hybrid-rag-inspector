// Mirrors backend/app/core/schemas.py

export type FailureType =
  | "LOW_CONFIDENCE_RETRIEVAL"
  | "CHUNK_BOUNDARY_TRUNCATION"
  | "UNSUPPORTED_CITATION"
  | "GRAPH_DISCONNECTED"
  | "PROVIDER_SCHEMA_FALLBACK";

export interface ActiveModelsMeta {
  embedding_model: string;
  embedding_dim: number;
  extractor_model: string;
  synthesis_model: string;
  reranker_model: string;
  qdrant_mode: string;
}

export interface QueryRequest {
  query: string;
  top_k: number;
  rrf_weights?: Record<string, number> | null;
  stream?: boolean;
}

export interface EvidenceChunk {
  chunk_id: string;
  doc_id: string;
  page_number: number;
  text: string;
  parent_text?: string | null;
  expanded_to_parent: boolean;
  rrf_score?: number | null;
  rerank_score?: number | null;
  retriever_ranks?: Record<string, number> | null;
  token_count?: number | null;
}

export interface GraphEdgeTrace {
  source: string;
  target: string;
  relation: string;
  chunk_id?: string | null;
  score?: number | null;
}

export interface FailureDiagnostic {
  type: FailureType;
  message: string;
  details?: Record<string, unknown> | null;
}

export interface QueryResponse {
  answer: string;
  evidence: EvidenceChunk[];
  traversed_subgraph: GraphEdgeTrace[];
  diagnostics: FailureDiagnostic[];
  latency_ms?: Record<string, number> | null;
  models_used?: ActiveModelsMeta | null;
  abstained: boolean;
}

export interface HealthResponse {
  status: string;
  models: ActiveModelsMeta;
  graph_nodes: number;
  graph_edges: number;
}

export interface IngestResponse {
  doc_ids: string[];
  chunk_count: number;
  triplet_count: number;
  node_count: number;
  edge_count: number;
}

// Chat log entry
export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  streaming?: boolean;
}

// RRF weight presets
export type RrfWeights = Record<string, number>;

export const RRF_PRESETS: Record<string, RrfWeights> = {
  Balanced: { dense: 1.0, sparse: 1.0, graph: 1.0 },
  "Dense-heavy": { dense: 2.0, sparse: 0.5, graph: 0.8 },
  "Sparse-heavy": { dense: 0.5, sparse: 2.0, graph: 0.8 },
  "Graph-heavy": { dense: 0.8, sparse: 0.8, graph: 2.0 },
};
