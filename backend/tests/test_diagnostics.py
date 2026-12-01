import pytest

from app.core.schemas import Chunk, EvidenceChunk, FailureType
from app.diagnostics.failure_analyzer import CITATION_RE, expand_boundary_chunks, verify_citations


class TestVerifyCitations:
    def test_no_citations_no_diagnostic(self):
        answer, diags = verify_citations("No citations here at all.", {"chunk_abc"})
        assert answer == "No citations here at all."
        assert diags == []

    def test_valid_citation_preserved(self):
        answer, diags = verify_citations("Hello [chunk_ok] world", {"chunk_ok"})
        assert "[chunk_ok]" in answer
        assert diags == []

    def test_invalid_citation_stripped(self):
        answer, diags = verify_citations("Claim [chunk_bad] here", {"chunk_good"})
        assert "[chunk_bad]" not in answer
        assert len(diags) == 1
        assert diags[0].type == FailureType.UNSUPPORTED_CITATION

    def test_mixed_valid_invalid_keeps_valid(self):
        answer, diags = verify_citations("Cite [chunk_good] and [chunk_bad]", {"chunk_good"})
        assert "[chunk_good]" in answer
        assert "[chunk_bad]" not in answer
        assert len(diags) == 1
        assert "chunk_bad" in diags[0].details["invalid_citations"]

    def test_multiple_invalid_all_stripped(self):
        answer, diags = verify_citations("[chunk_a] and [chunk_b] and [chunk_c]", {"chunk_b"})
        assert "[chunk_a]" not in answer
        assert "[chunk_c]" not in answer
        assert "[chunk_b]" in answer
        assert len(diags) == 1
        invalid = diags[0].details["invalid_citations"]
        assert "chunk_a" in invalid
        assert "chunk_c" in invalid

    def test_duplicate_invalid_both_stripped(self):
        answer, diags = verify_citations("[chunk_bad] again [chunk_bad]", {"chunk_good"})
        assert "[chunk_bad]" not in answer
        assert "chunk_bad" in diags[0].details["invalid_citations"]

    def test_non_chunk_brackets_not_treated_as_citations(self):
        answer, diags = verify_citations("[hello] and [123] brackets", {"chunk_ok"})
        assert "[hello]" in answer
        assert "[123]" in answer
        assert diags == []

    def test_empty_answer_no_diagnostic(self):
        answer, diags = verify_citations("", {"chunk_ok"})
        assert answer == ""
        assert diags == []

    def test_citation_pattern_regex(self):
        assert CITATION_RE.search("[chunk_abc]")
        assert CITATION_RE.search("[chunk_ABC_123]")
        assert CITATION_RE.search("[chunk_test_01]")
        assert not CITATION_RE.search("[not_chunk]")
        assert not CITATION_RE.search("[chunk-abc]")  # hyphen not allowed

    def test_preserves_surrounding_text(self):
        answer, _ = verify_citations("Before [chunk_bad] after", {"chunk_good"})
        assert "Before" in answer
        assert "after" in answer


class TestExpandBoundaryChunks:
    def _make_chunk(self, chunk_id, starts_mid=False, ends_mid=False, parent_text="PARENT FULL"):
        return Chunk(
            chunk_id=chunk_id, parent_id="p0", doc_id="d", page_number=0,
            text="child text snippet", parent_text=parent_text, token_count=10,
            starts_mid_sentence=starts_mid, ends_mid_sentence=ends_mid,
        )

    def _make_evidence(self, chunk_id, text="child text snippet"):
        return EvidenceChunk(chunk_id=chunk_id, doc_id="d", page_number=0, text=text)

    def test_no_flag_no_expansion(self):
        ch = self._make_chunk("c1", starts_mid=False, ends_mid=False)
        ev = self._make_evidence("c1")
        expanded, diags = expand_boundary_chunks([ev], {"c1": ch})
        assert expanded[0].text == "child text snippet"
        assert expanded[0].expanded_to_parent is False
        assert diags == []

    def test_starts_mid_expands(self):
        ch = self._make_chunk("c1", starts_mid=True)
        ev = self._make_evidence("c1")
        expanded, diags = expand_boundary_chunks([ev], {"c1": ch})
        assert expanded[0].text == "PARENT FULL"
        assert expanded[0].expanded_to_parent is True
        assert len(diags) == 1
        assert diags[0].type == FailureType.CHUNK_BOUNDARY_TRUNCATION

    def test_ends_mid_expands(self):
        ch = self._make_chunk("c1", ends_mid=True)
        ev = self._make_evidence("c1")
        expanded, diags = expand_boundary_chunks([ev], {"c1": ch})
        assert expanded[0].expanded_to_parent is True

    def test_both_flags_still_single_diagnostic(self):
        ch = self._make_chunk("c1", starts_mid=True, ends_mid=True)
        ev = self._make_evidence("c1")
        expanded, diags = expand_boundary_chunks([ev], {"c1": ch})
        assert expanded[0].expanded_to_parent is True
        assert len(diags) == 1

    def test_missing_chunk_in_map_no_expansion(self):
        ev = self._make_evidence("c_missing")
        expanded, diags = expand_boundary_chunks([ev], {})
        assert expanded[0].text == "child text snippet"
        assert diags == []

    def test_multiple_evidence_only_flagged_expand(self):
        ch1 = self._make_chunk("c1", starts_mid=True, parent_text="PARENT_A")
        ch2 = self._make_chunk("c2", starts_mid=False, ends_mid=False, parent_text="PARENT_B")
        ev1 = self._make_evidence("c1")
        ev2 = self._make_evidence("c2")
        expanded, diags = expand_boundary_chunks([ev1, ev2], {"c1": ch1, "c2": ch2})
        assert expanded[0].expanded_to_parent is True
        assert expanded[1].expanded_to_parent is False
        assert len(diags) == 1

    def test_expansion_preserves_chunk_id(self):
        ch = self._make_chunk("c1", starts_mid=True)
        ev = self._make_evidence("c1")
        expanded, _ = expand_boundary_chunks([ev], {"c1": ch})
        assert expanded[0].chunk_id == "c1"

    def test_diagnostic_contains_chunk_id(self):
        ch = self._make_chunk("c1", starts_mid=True)
        ev = self._make_evidence("c1")
        _, diags = expand_boundary_chunks([ev], {"c1": ch})
        assert diags[0].details["chunk_id"] == "c1"

    def test_empty_evidence_returns_empty(self):
        expanded, diags = expand_boundary_chunks([], {})
        assert expanded == []
        assert diags == []
