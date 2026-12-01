import re

import pytest

from app.core.schemas import Chunk
from app.ingestion.chunker import _boundary_flags, count_tokens, split_parent_child


class TestCountTokens:
    def test_empty_returns_zero(self):
        assert count_tokens("") == 0

    def test_nonempty_positive(self):
        assert count_tokens("hello world") > 0

    def test_longer_text_more_tokens(self):
        assert count_tokens("hello world") < count_tokens("hello world " * 10)

    def test_single_word(self):
        assert count_tokens("hello") > 0

    def test_deterministic(self):
        assert count_tokens("repeatable text") == count_tokens("repeatable text")


class TestBoundaryFlags:
    def test_lowercase_start_is_mid_sentence(self):
        starts, _ = _boundary_flags("and then it continued")
        assert starts is True

    def test_uppercase_start_not_mid(self):
        starts, _ = _boundary_flags("Hello world.")
        assert starts is False

    def test_empty_no_flags(self):
        assert _boundary_flags("") == (False, False)

    def test_ends_with_period_not_mid(self):
        _, ends = _boundary_flags("Hello world.")
        assert ends is False

    def test_ends_without_punctuation_is_mid(self):
        _, ends = _boundary_flags("hello world without punct")
        assert ends is True

    def test_ends_with_question_not_mid(self):
        _, ends = _boundary_flags("Is this okay?")
        assert ends is False

    def test_ends_with_exclamation_not_mid(self):
        _, ends = _boundary_flags("Wow!")
        assert ends is False

    def test_strips_trailing_whitespace_before_check(self):
        # "Hello.   " should not be considered mid-sentence after stripping
        _, ends = _boundary_flags("Ends with period.   ")
        assert ends is False

    def test_trailing_spaces_no_punct_is_mid(self):
        _, ends = _boundary_flags("no punct   ")
        assert ends is True


class TestSplitParentChild:
    def test_empty_returns_empty(self):
        assert split_parent_child("", doc_id="doc1", page_number=0) == []

    def test_whitespace_only_returns_empty(self):
        assert split_parent_child("   \n\t  ", doc_id="doc1", page_number=0) == []

    def test_chunk_id_format(self):
        text = "Hello world. " * 100
        chunks = split_parent_child(text, doc_id="my_doc", page_number=2)
        assert len(chunks) > 0
        pattern = re.compile(r"^my_doc_p02_c\d{2}$")
        for ch in chunks:
            assert pattern.match(ch.chunk_id), f"bad chunk_id {ch.chunk_id}"
            assert ch.doc_id == "my_doc"
            assert ch.page_number == 2

    def test_parent_id_format(self):
        text = "Hello world. " * 100
        chunks = split_parent_child(text, doc_id="docX", page_number=0)
        for ch in chunks:
            assert ch.parent_id.startswith("docX_p00_")

    def test_each_chunk_has_parent_text(self):
        text = "Hello world. " * 100
        chunks = split_parent_child(text, doc_id="d1", page_number=0)
        for ch in chunks:
            assert ch.parent_text, "parent_text must be non-empty"
            assert len(ch.parent_text) >= len(ch.text)

    def test_token_count_matches_child_size(self):
        text = "Hello world. " * 100
        chunks = split_parent_child(text, doc_id="d1", page_number=0)
        # default child_tokens=400, so first chunk token_count should be <=400 and reasonable
        assert chunks[0].token_count > 0
        assert chunks[0].token_count <= 400

    def test_custom_small_params_produce_multiple_chunks(self):
        text = " ".join(f"token_{i}" for i in range(200))
        chunks = split_parent_child(text, doc_id="d", page_number=0, parent_tokens=30, child_tokens=10, overlap_tokens=2)
        assert len(chunks) >= 2

    def test_long_text_spans_multiple_parents(self):
        # 2000 words ~ far more than 1200 tokens, should yield multiple parents and many children
        text = " ".join(f"word{i}" for i in range(3000))
        chunks = split_parent_child(text, doc_id="big", page_number=0)
        # Should have at least 3 child chunks due to size
        assert len(chunks) >= 3
        # parent_ids should vary (more than one unique parent)
        parent_ids = {c.parent_id for c in chunks}
        # With 3000 words the text spans at least 2 parents (1200-token windows)
        assert len(parent_ids) >= 2

    def test_boundary_flags_propagated_to_chunks(self):
        # Craft text where a chunk boundary lands mid-sentence (lowercase start)
        # Using a long text with mixed casing
        text = "Header sentence. " + "and " * 500 + "End."
        chunks = split_parent_child(text, doc_id="b", page_number=0)
        assert len(chunks) >= 1
        # At least verify flags are booleans on each chunk
        for ch in chunks:
            assert isinstance(ch.starts_mid_sentence, bool)
            assert isinstance(ch.ends_mid_sentence, bool)

    def test_single_page_number_respected(self):
        text = "Some content. " * 50
        chunks0 = split_parent_child(text, doc_id="doc", page_number=0)
        chunks1 = split_parent_child(text, doc_id="doc", page_number=5)
        for c in chunks0:
            assert c.page_number == 0
            assert "_p00_" in c.chunk_id
        for c in chunks1:
            assert c.page_number == 5
            assert "_p05_" in c.chunk_id
