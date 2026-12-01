from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import get_registry, get_settings

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: load graph + init store
    settings = get_settings()
    registry = get_registry()

    # Load persisted graph if exists
    try:
        from app.ingestion.graph_builder import load_graph
        from pathlib import Path
        if Path(settings.graph_path).exists():
            g = load_graph(settings.graph_path)
            from app.api.routes import set_graph
            set_graph(g)
            logger.info("Loaded graph: %d nodes, %d edges", len(g.nodes), len(g.edges))
    except Exception as e:
        logger.warning("Graph load failed: %s", e)

    # Init Qdrant store
    try:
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
        from app.api.routes import set_store
        set_store(store)
        logger.info("Qdrant store initialized mode=%s", settings.qdrant_mode)
    except Exception as e:
        logger.warning("Store init failed: %s", e)

    yield
    # Shutdown: persist graph
    try:
        from app.api.routes import get_graph
        from app.ingestion.graph_builder import persist_graph
        g = get_graph()
        if len(g.nodes) > 0:
            persist_graph(g, settings.graph_path)
            logger.info("Persisted graph to %s", settings.graph_path)
    except Exception as e:
        logger.warning("Graph persist on shutdown failed: %s", e)


app = FastAPI(title="Hybrid GraphRAG Engine", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from app.api.routes import router

app.include_router(router)
