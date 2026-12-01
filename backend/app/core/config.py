from __future__ import annotations

from functools import lru_cache
from typing import Optional

from openai import AsyncOpenAI, OpenAI
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Provider defaults (fallback for per-role fields when empty)
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_base_url: str = Field(default="https://api.openai.com/v1", alias="OPENAI_BASE_URL")

    # --- Per-role models (all OpenAI-compatible via base_url + api_key) ---
    embedding_model: str = Field(default="text-embedding-3-small", alias="EMBEDDING_MODEL")
    embedding_dim: int = Field(default=1536, alias="EMBEDDING_DIM")
    embedding_base_url: str = Field(default="", alias="EMBEDDING_BASE_URL")
    embedding_api_key: str = Field(default="", alias="EMBEDDING_API_KEY")

    extractor_model: str = Field(default="gpt-4o-mini", alias="EXTRACTOR_MODEL")
    extractor_base_url: str = Field(default="", alias="EXTRACTOR_BASE_URL")
    extractor_api_key: str = Field(default="", alias="EXTRACTOR_API_KEY")

    synthesis_model: str = Field(default="gpt-4o-mini", alias="SYNTHESIS_MODEL")
    synthesis_base_url: str = Field(default="", alias="SYNTHESIS_BASE_URL")
    synthesis_api_key: str = Field(default="", alias="SYNTHESIS_API_KEY")

    # Reranker — local HF CrossEncoder by default; set *_BASE_URL to use a hosted rerank API
    # Supported API shape: POST {base_url}/rerank  or  {base_url}/v1/rerank
    #   body: {model, query, documents: [str]}  -> {results: [{index, relevance_score}]}
    reranker_model: str = Field(default="BAAI/bge-reranker-v2-m3", alias="RERANKER_MODEL")
    reranker_base_url: str = Field(default="", alias="RERANKER_BASE_URL")
    reranker_api_key: str = Field(default="", alias="RERANKER_API_KEY")

    qdrant_url: str = Field(default="memory", alias="QDRANT_URL")
    qdrant_api_key: str = Field(default="", alias="QDRANT_API_KEY")

    graph_path: str = Field(default="./data/graph.json", alias="GRAPH_PATH")

    rrf_k: int = Field(default=60, alias="RRF_K")
    rrf_top_n: int = Field(default=35, alias="RRF_TOP_N")
    rerank_top_k: int = Field(default=5, alias="RERANK_TOP_K")
    rerank_threshold: float = Field(default=0.35, alias="RERANK_THRESHOLD")
    graph_seed_threshold: float = Field(default=0.78, alias="GRAPH_SEED_THRESHOLD")
    graph_entity_merge_threshold: float = Field(default=0.92, alias="GRAPH_ENTITY_MERGE_THRESHOLD")
    entity_match_threshold: float = Field(default=0.78, alias="ENTITY_MATCH_THRESHOLD")

    @property
    def qdrant_mode(self) -> str:
        return "memory" if self.qdrant_url.strip().lower() in {"memory", ":memory:", ""} else "http"

    # --- Resolved per-role endpoints (per-role base_url/api_key with openai_* fallback) ---
    @property
    def resolved_embedding_base_url(self) -> str:
        return (self.embedding_base_url or self.openai_base_url).rstrip("/")

    @property
    def resolved_embedding_api_key(self) -> str:
        return self.embedding_api_key or self.openai_api_key

    @property
    def resolved_extractor_base_url(self) -> str:
        return (self.extractor_base_url or self.openai_base_url).rstrip("/")

    @property
    def resolved_extractor_api_key(self) -> str:
        return self.extractor_api_key or self.openai_api_key

    @property
    def resolved_extractor_model(self) -> str:
        return self.extractor_model

    @property
    def resolved_synthesis_base_url(self) -> str:
        return (self.synthesis_base_url or self.openai_base_url).rstrip("/")

    @property
    def resolved_synthesis_api_key(self) -> str:
        return self.synthesis_api_key or self.openai_api_key

    @property
    def resolved_synthesis_model(self) -> str:
        return self.synthesis_model

    @property
    def resolved_reranker_base_url(self) -> str:
        return self.reranker_base_url.rstrip("/")

    @property
    def resolved_reranker_api_key(self) -> str:
        return self.reranker_api_key or self.openai_api_key

    @property
    def reranker_mode(self) -> str:
        """'api' when RERANKER_BASE_URL is set, else 'local' (HF CrossEncoder)."""
        return "api" if self.reranker_base_url.strip() else "local"


class ModelRegistry:
    """Factory for OpenAI-compatible clients keyed by role."""

    def __init__(self, settings: Settings):
        self.settings = settings

    def embedding_client(self) -> OpenAI:
        return OpenAI(
            api_key=self.settings.resolved_embedding_api_key or "sk-test",
            base_url=self.settings.resolved_embedding_base_url,
        )

    def extractor_client(self) -> OpenAI:
        return OpenAI(
            api_key=self.settings.resolved_extractor_api_key or "sk-test",
            base_url=self.settings.resolved_extractor_base_url,
        )

    def synthesis_client(self) -> OpenAI:
        return OpenAI(
            api_key=self.settings.resolved_synthesis_api_key or "sk-test",
            base_url=self.settings.resolved_synthesis_base_url,
        )

    def synthesis_async_client(self) -> AsyncOpenAI:
        return AsyncOpenAI(
            api_key=self.settings.resolved_synthesis_api_key or "sk-test",
            base_url=self.settings.resolved_synthesis_base_url,
        )

    def active_models_meta(self) -> dict:
        s = self.settings
        return {
            "embedding_model": s.embedding_model,
            "embedding_dim": s.embedding_dim,
            "embedding_base_url": s.resolved_embedding_base_url,
            "extractor_model": s.extractor_model,
            "extractor_base_url": s.resolved_extractor_base_url,
            "synthesis_model": s.synthesis_model,
            "synthesis_base_url": s.resolved_synthesis_base_url,
            "reranker_model": s.reranker_model,
            "reranker_base_url": s.resolved_reranker_base_url,
            "reranker_mode": s.reranker_mode,
            "qdrant_mode": s.qdrant_mode,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

def get_registry() -> ModelRegistry:
    return ModelRegistry(get_settings())
