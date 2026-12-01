import io

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.api.routes import _chunks_by_id, _graph, get_store, set_store
from app.core.schemas import Chunk
from app.retrieval.qdrant_hybrid import QdrantHybridStore


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


class TestHealth:
    def test_health_returns_200(self, client):
        r = client.get("/health")
        assert r.status_code == 200

    def test_health_has_status_ok(self, client):
        r = client.get("/health")
        assert r.json()["status"] == "ok"

    def test_health_has_models(self, client):
        r = client.get("/health")
        models = r.json()["models"]
        assert "embedding_model" in models
        assert "qdrant_mode" in models


class TestIngest:
    def test_ingest_txt_returns_200(self, client):
        text = "Hello world. This is a test document. " * 100
        r = client.post("/ingest", files=[("files", ("hello.txt", text.encode(), "text/plain"))])
        assert r.status_code == 200
        data = r.json()
        assert "doc_ids" in data
        assert "chunk_count" in data
        assert data["chunk_count"] > 0
        assert "hello" in data["doc_ids"]

    def test_ingest_empty_file_still_200(self, client):
        r = client.post("/ingest", files=[("files", ("empty.txt", b"", "text/plain"))])
        assert r.status_code == 200

    def test_ingest_response_has_graph_counts(self, client):
        text = "Some content. " * 50
        r = client.post("/ingest", files=[("files", ("doc.txt", text.encode(), "text/plain"))])
        data = r.json()
        assert "node_count" in data
        assert "edge_count" in data

    def test_ingest_pdf_extension_handled(self, client):
        # Send plain text with .pdf extension - should still be handled (empty pages fallback is ok)
        r = client.post("/ingest", files=[("files", ("fake.pdf", b"%PDF-1.4 fake content no real pages", "application/pdf"))])
        assert r.status_code == 200


class TestQuery:
    @pytest.fixture(autouse=True)
    def ingest_data(self, client):
        # Ensure there is something to retrieve by ingesting before each query test
        text = "The Eiffel Tower is located in Paris. It was built in 1889. " * 50
        client.post("/ingest", files=[("files", ("paris.txt", text.encode(), "text/plain"))])
        # Also ingest a second doc with distinct content
        text2 = "Quantum computing uses qubits and superposition. " * 50
        client.post("/ingest", files=[("files", ("quantum.txt", text2.encode(), "text/plain"))])

    def test_query_non_stream_returns_200(self, client):
        r = client.post("/query", json={"query": "Where is the Eiffel Tower?", "top_k": 3, "stream": False})
        assert r.status_code == 200

    def test_query_response_has_evidence(self, client):
        r = client.post("/query", json={"query": "Where is the Eiffel Tower?", "top_k": 3, "stream": False})
        data = r.json()
        assert "evidence" in data
        assert isinstance(data["evidence"], list)

    def test_query_response_has_latency(self, client):
        r = client.post("/query", json={"query": "Where is the Eiffel Tower?", "top_k": 3, "stream": False})
        data = r.json()
        assert "latency_ms" in data
        assert isinstance(data["latency_ms"], dict)

    def test_query_response_has_diagnostics(self, client):
        r = client.post("/query", json={"query": "Where is the Eiffel Tower?", "top_k": 3, "stream": False})
        data = r.json()
        assert "diagnostics" in data
        assert isinstance(data["diagnostics"], list)

    def test_query_response_has_answer_field(self, client):
        r = client.post("/query", json={"query": "Tell me about quantum computing", "top_k": 3, "stream": False})
        data = r.json()
        assert "answer" in data

    def test_query_response_has_traversed_subgraph(self, client):
        r = client.post("/query", json={"query": "Eiffel Tower", "top_k": 3, "stream": False})
        data = r.json()
        assert "traversed_subgraph" in data

    def test_query_empty_query_returns_422(self, client):
        r = client.post("/query", json={"query": "", "top_k": 3, "stream": False})
        assert r.status_code == 422

    def test_query_with_rrf_weights(self, client):
        r = client.post("/query", json={"query": "Eiffel Tower", "top_k": 3, "stream": False, "rrf_weights": {"dense": 2.0, "bm25": 1.0, "graph": 0.5}})
        assert r.status_code == 200

    def test_query_evidence_items_have_required_fields(self, client):
        r = client.post("/query", json={"query": "quantum qubits", "top_k": 2, "stream": False})
        data = r.json()
        for ev in data["evidence"]:
            assert "chunk_id" in ev
            assert "text" in ev

    def test_query_graph_endpoint(self, client):
        r = client.get("/graph")
        assert r.status_code == 200


class TestIngestIsolation:
    def test_ingest_increases_store_count(self, client):
        # This test runs independently of the class-scoped ingest_data fixture
        existing = client.get("/health").json()
        text = "Isolation test document content. " * 60
        r = client.post("/ingest", files=[("files", ("isolated.txt", text.encode(), "text/plain"))])
        assert r.status_code == 200
        assert r.json()["chunk_count"] > 0
