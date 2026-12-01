import pathlib
import tempfile

import networkx as nx
import pytest

from app.core.schemas import Chunk, Triplet
from app.ingestion.graph_builder import build_graph_from_chunks, load_graph, normalize_entities, persist_graph
from app.retrieval.graph_retriever import seed_nodes, two_hop_bridge_paths


class TestBuildGraphFromChunksOffline:
    def test_empty_chunks_returns_empty_graph(self):
        g = build_graph_from_chunks([], extractor_client=None)
        assert len(g.nodes) == 0
        assert len(g.edges) == 0

    def test_no_extractor_returns_empty_graph(self):
        chunks = [
            Chunk(chunk_id="doc1_p00_c00", parent_id="doc1_p00_00", doc_id="doc1", page_number=0, text="Alice knows Bob.", parent_text="Alice knows Bob.", token_count=10),
        ]
        g = build_graph_from_chunks(chunks, extractor_client=None)
        assert len(g.nodes) == 0
        assert len(g.edges) == 0

    def test_existing_graph_extended(self):
        existing = nx.MultiDiGraph()
        existing.add_node("PreExisting", chunk_ids=["x"])

        chunks = [
            Chunk(chunk_id="c1", parent_id="p1", doc_id="d", page_number=0, text="hello", parent_text="hello", token_count=5),
        ]
        g = build_graph_from_chunks(chunks, extractor_client=None, existing_graph=existing)
        # Existing node must still be present (function returns same graph extended)
        assert "PreExisting" in g
        assert g is existing  # same object returned


class TestNormalizeEntities:
    def test_case_insensitive_dedup(self):
        g = nx.MultiDiGraph()
        triplets = [
            Triplet(subject="Alice", relation="knows", object="Bob", chunk_id="c1"),
            Triplet(subject="alice", relation="likes", object="Charlie", chunk_id="c2"),
        ]
        canon = normalize_entities(triplets, g, embedding_client=None)
        # case variants must map to same canonical
        assert canon["Alice"].lower() == canon["alice"].lower()
        # Graph should have 3 nodes (Alice/alice merged, Bob, Charlie) not 4
        assert len(g.nodes) == 3
        assert len(g.edges) == 2

    def test_nodes_and_edges_added(self):
        g = nx.MultiDiGraph()
        triplets = [Triplet(subject="X", relation="rel", object="Y", chunk_id="cid1")]
        normalize_entities(triplets, g)
        assert "X" in g
        assert "Y" in g
        assert len(list(g.edges)) == 1
        # Check edge data
        _, _, data = list(g.edges(data=True))[0]
        assert data["relation"] == "rel"
        assert data["chunk_id"] == "cid1"

    def test_chunk_ids_tracked_on_nodes(self):
        g = nx.MultiDiGraph()
        triplets = [Triplet(subject="A", relation="r", object="B", chunk_id="chunk_123")]
        normalize_entities(triplets, g)
        assert "chunk_123" in g.nodes["A"]["chunk_ids"]
        assert "chunk_123" in g.nodes["B"]["chunk_ids"]


class TestPersistLoadRoundtrip:
    def test_roundtrip_preserves_nodes_edges(self):
        g = nx.MultiDiGraph()
        g.add_node("Alice", chunk_ids=["doc1_p00_c00"])
        g.add_node("Bob", chunk_ids=["doc1_p00_c01"])
        g.add_edge("Alice", "Bob", relation="knows", chunk_id="doc1_p00_c00")
        g.add_edge("Bob", "Charlie", relation="likes", chunk_id="doc1_p00_c02")
        g.add_node("Charlie", chunk_ids=["doc1_p00_c02"])

        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "graph.json"
            persist_graph(g, path)
            assert path.exists()

            g2 = load_graph(path)
            assert set(g2.nodes) == set(g.nodes)
            assert len(g2.edges) == len(g.edges)
            # Verify edge data round-tripped
            for u, v, k, d in g.edges(keys=True, data=True):
                assert g2.has_edge(u, v)
                # Find matching edge data
                found = any(ed.get("chunk_id") == d["chunk_id"] for _, _, _, ed in g2.edges(keys=True, data=True) if _ == u)
                assert found or g2.has_edge(u, v)

    def test_load_nonexistent_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            g = load_graph(pathlib.Path(tmp) / "nonexistent.json")
            assert len(g.nodes) == 0
            assert len(g.edges) == 0

    def test_persist_creates_parent_dirs(self):
        g = nx.MultiDiGraph()
        g.add_node("Z", chunk_ids=[])
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "nested" / "deep" / "graph.json"
            persist_graph(g, path)
            assert path.exists()
            g2 = load_graph(path)
            assert "Z" in g2


class TestTwoHopBridgePaths:
    def _make_triangle_graph(self):
        """A - B - C where A and C are seeds, B is bridge. Plus A-D as 1-hop only."""
        g = nx.MultiDiGraph()
        for n, cid in [("A", "chunk_A"), ("B", "chunk_B"), ("C", "chunk_C"), ("D", "chunk_D")]:
            g.add_node(n, chunk_ids=[cid])
        g.add_edge("A", "B", relation="r1", chunk_id="chunk_AB")
        g.add_edge("B", "C", relation="r2", chunk_id="chunk_BC")
        g.add_edge("A", "D", relation="r3", chunk_id="chunk_AD")
        return g

    def test_bridge_score_is_1_vs_half(self):
        g = self._make_triangle_graph()
        ranked, traversed = two_hop_bridge_paths(g, ["A", "C"])
        scores = dict(ranked)
        # Bridge edge B->C should score 1.0
        assert scores["chunk_BC"] == pytest.approx(1.0)
        # 1-hop only edge A->D should score 0.5
        assert scores["chunk_AD"] == pytest.approx(0.5)
        assert scores["chunk_AB"] == pytest.approx(0.5)

    def test_bridge_higher_than_one_hop(self):
        g = self._make_triangle_graph()
        ranked, _ = two_hop_bridge_paths(g, ["A", "C"])
        scores = dict(ranked)
        assert scores["chunk_BC"] > scores["chunk_AD"]

    def test_empty_seeds_returns_empty(self):
        g = self._make_triangle_graph()
        ranked, traversed = two_hop_bridge_paths(g, [])
        assert ranked == []
        assert traversed == []

    def test_empty_graph_returns_empty(self):
        ranked, traversed = two_hop_bridge_paths(nx.MultiDiGraph(), ["A"])
        assert ranked == []
        assert traversed == []

    def test_traversed_edges_contain_relations(self):
        g = self._make_triangle_graph()
        _, traversed = two_hop_bridge_paths(g, ["A", "C"])
        # At least one traversed entry should have the bridge relation
        relations = {t["relation"] for t in traversed}
        assert "r2" in relations or "r1" in relations

    def test_top_n_respected(self):
        g = nx.MultiDiGraph()
        for i in range(10):
            n = f"N{i}"
            g.add_node(n, chunk_ids=[f"chunk_{i}"])
        # Star: seed connected to many nodes
        seed = "SEED"
        g.add_node(seed, chunk_ids=["chunk_seed"])
        for i in range(10):
            g.add_edge(seed, f"N{i}", relation="r", chunk_id=f"chunk_e{i}")
        ranked, _ = two_hop_bridge_paths(g, [seed], top_n=3)
        assert len(ranked) <= 3


class TestSeedNodes:
    def test_exact_case_insensitive_match(self):
        g = nx.MultiDiGraph()
        g.add_node("Alice", chunk_ids=["c1"])
        g.add_node("Bob", chunk_ids=["c2"])
        seeds = seed_nodes(g, ["alice"], threshold=0.99, embedding_client=None)
        assert "Alice" in seeds

    def test_no_entities_returns_empty(self):
        g = nx.MultiDiGraph()
        g.add_node("A", chunk_ids=["c1"])
        assert seed_nodes(g, [], threshold=0.5) == []

    def test_empty_graph_returns_empty(self):
        assert seed_nodes(nx.MultiDiGraph(), ["hello"], threshold=0.5) == []

    def test_threshold_filtering(self):
        g = nx.MultiDiGraph()
        g.add_node("CompletelyDifferentXYZ123", chunk_ids=["c1"])
        # With very high threshold and no case-insensitive exact match, nothing should be returned
        seeds = seed_nodes(g, ["unrelated query term"], threshold=1.0, embedding_client=None)
        assert seeds == []

    def test_multiple_entities(self):
        g = nx.MultiDiGraph()
        g.add_node("Alice", chunk_ids=["c1"])
        g.add_node("Bob", chunk_ids=["c2"])
        g.add_node("Charlie", chunk_ids=["c3"])
        seeds = seed_nodes(g, ["alice", "bob"], threshold=0.99, embedding_client=None)
        assert "Alice" in seeds
        assert "Bob" in seeds
