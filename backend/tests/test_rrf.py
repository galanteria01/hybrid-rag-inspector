import pytest

from app.retrieval.rrf import weighted_rrf


class TestWeightedRRF:
    def test_empty_inputs_returns_empty(self):
        assert weighted_rrf({}) == []

    def test_empty_retrievers_each_empty(self):
        assert weighted_rrf({"dense": [], "bm25": []}) == []

    def test_single_retriever_rank_order(self):
        results = {"dense": [("a", 1), ("b", 2), ("c", 3)]}
        fused = weighted_rrf(results, k=60, top_n=10)
        # Rank 1 should score higher than rank 2
        assert fused[0][0] == "a"
        assert fused[1][0] == "b"
        assert fused[2][0] == "c"
        # Scores decreasing
        assert fused[0][1] > fused[1][1] > fused[2][1]

    def test_equal_weights_shared_doc_ranks_highest(self):
        # b appears in both retrievers -> should outrank single-source docs
        results = {
            "dense": [("a", 1), ("b", 2)],
            "bm25": [("b", 1), ("c", 2)],
        }
        fused = weighted_rrf(results, k=60)
        # b is in both lists, so highest combined score
        assert fused[0][0] == "b"
        # a and c only in one retriever; both should be behind b
        ids = [x[0] for x in fused]
        assert ids.index("a") > 0
        assert ids.index("c") > 0

    def test_three_retrievers(self):
        results = {
            "dense": [("x", 1), ("y", 2)],
            "bm25": [("y", 1), ("z", 2)],
            "graph": [("y", 1), ("x", 2)],
        }
        fused = weighted_rrf(results, k=60)
        # y appears in all three retrievers -> highest
        assert fused[0][0] == "y"
        # x appears in two, z in one -> x before z
        ids = [x[0] for x in fused]
        assert ids.index("x") < ids.index("z")

    def test_weight_scaling(self):
        results = {
            "dense": [("a", 1)],
            "bm25": [("b", 1)],
        }
        # Boost dense 10x; a should win
        fused = weighted_rrf(results, weights={"dense": 10.0, "bm25": 1.0}, k=60)
        assert fused[0][0] == "a"
        # Reverse boost
        fused2 = weighted_rrf(results, weights={"dense": 1.0, "bm25": 10.0}, k=60)
        assert fused2[0][0] == "b"

    def test_default_weight_is_one(self):
        results = {"dense": [("a", 1)], "bm25": [("b", 1)]}
        fused_default = weighted_rrf(results, k=60)
        fused_explicit = weighted_rrf(results, weights={"dense": 1.0, "bm25": 1.0}, k=60)
        # Same ordering and scores when weights default to 1.0
        assert [x[0] for x in fused_default] == [x[0] for x in fused_explicit]
        assert fused_default[0][1] == pytest.approx(fused_explicit[0][1])

    def test_rank_ordering_formula(self):
        # RRF score = sum w * 1/(k+rank)
        results = {"dense": [("a", 1), ("b", 2)]}
        k = 60
        fused = weighted_rrf(results, k=k)
        expected_a = 1.0 / (k + 1)
        expected_b = 1.0 / (k + 2)
        scores = {cid: s for cid, s, _ in fused}
        assert scores["a"] == pytest.approx(expected_a)
        assert scores["b"] == pytest.approx(expected_b)

    def test_top_n_truncation(self):
        results = {"dense": [(f"doc{i}", i) for i in range(1, 21)]}
        fused = weighted_rrf(results, k=60, top_n=5)
        assert len(fused) == 5
        # Top 5 should be rank 1..5
        assert [x[0] for x in fused] == [f"doc{i}" for i in range(1, 6)]

    def test_per_retriever_ranks_preserved(self):
        results = {
            "dense": [("a", 1), ("b", 3)],
            "bm25": [("a", 2), ("c", 1)],
        }
        fused = weighted_rrf(results, k=60)
        by_id = {cid: ranks for cid, _, ranks in fused}
        assert by_id["a"] == {"dense": 1, "bm25": 2}
        assert by_id["b"] == {"dense": 3}
        assert by_id["c"] == {"bm25": 1}

    def test_k_parameter_affects_scores(self):
        results = {"dense": [("a", 1)]}
        low_k = weighted_rrf(results, k=1)
        high_k = weighted_rrf(results, k=100)
        # With higher k, score is lower (1/(k+rank) decreases)
        assert low_k[0][1] > high_k[0][1]
