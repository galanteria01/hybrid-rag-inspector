from __future__ import annotations

import hashlib

import tiktoken

from app.core.schemas import Chunk

# Tokenizer — lazily initialized, with offline fallback
_enc = None


def _get_encoding():
    global _enc
    if _enc is None:
        try:
            _enc = tiktoken.get_encoding("cl100k_base")
        except Exception:
            # Offline/SSL failure — use word-count approximation (4 chars ≈ 1 token)
            class _FallbackEnc:
                def encode(self, text: str) -> list[int]:
                    # Return pseudo-tokens: hash each word to an int for stable lengths
                    if not text:
                        return []
                    # Approx: ~0.75 tokens per word, but keep integer token counts close
                    words = text.split()
                    # Rough: 1 token per ~4 chars, minimum 1 per word
                    tokens: list[int] = []
                    for w in words:
                        n = max(1, (len(w) + 2) // 4)
                        h = int(hashlib.md5(w.encode()).hexdigest()[:8], 16)
                        tokens.extend([h % 100000] * n)
                    return tokens

                def decode(self, tokens: list[int]) -> str:
                    # Cannot perfectly reconstruct; caller should use token slices differently.
                    # For fallback we work at word level in split_parent_child fallback path.
                    return ""

            _enc = _FallbackEnc()
    return _enc


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_get_encoding().encode(text))


def _boundary_flags(text: str) -> tuple[bool, bool]:
    """Return (starts_mid_sentence, ends_mid_sentence) per spec."""
    if not text:
        return False, False
    starts_mid = bool(text) and text[0].islower()
    stripped = text.rstrip()
    ends_mid = not stripped.endswith((".", "!", "?", '"', "'"))
    return starts_mid, ends_mid


def split_parent_child(
    text: str,
    doc_id: str,
    page_number: int,
    parent_tokens: int = 1200,
    child_tokens: int = 400,
    overlap_tokens: int = 60,
) -> list[Chunk]:
    """
    Split text into parent ~1200-token windows and child ~400-token sub-chunks
    with 60-token overlap. Each child carries its parent's text as parent_text.
    Chunk IDs: {doc_id}_p{page}_c{idx:02d} and {doc_id}_p{page}_{parent_idx} for uniqueness.
    """
    if not text or not text.strip():
        return []

    # Try real tokenizer; if fallback (decode returns ""), use word-level splitting
    enc = _get_encoding()
    is_fallback = getattr(enc, "decode", None) is not None and enc.decode([1, 2, 3]) == ""

    if is_fallback:
        words = text.split()
        if not words:
            return []
        chunks: list[Chunk] = []
        RATIO = 0.75
        parent_words = max(1, int(parent_tokens * RATIO))
        child_words = max(1, int(child_tokens * RATIO))
        overlap_words = max(0, int(overlap_tokens * RATIO))
        child_step = max(1, child_words - overlap_words)
        # Build parent windows
        parent_texts: list[str] = []
        for p_start in range(0, len(words), parent_words):
            parent_texts.append(" ".join(words[p_start : p_start + parent_words]))
        for p_idx, p_text in enumerate(parent_texts):
            p_words = p_text.split()
            for c_start in range(0, len(p_words), child_step):
                c_end = min(c_start + child_words, len(p_words))
                if c_end - c_start < 3:
                    break
                child_text = " ".join(p_words[c_start:c_end])
                token_count = c_end - c_start  # approx
                starts_mid, ends_mid = _boundary_flags(child_text)
                base_idx = len(chunks)
                chunk_id = f"{doc_id}_p{page_number:02d}_c{base_idx:02d}"
                parent_id = f"{doc_id}_p{page_number:02d}_{p_idx:02d}"
                chunks.append(Chunk(
                    chunk_id=chunk_id, parent_id=parent_id, doc_id=doc_id,
                    page_number=page_number, text=child_text, parent_text=p_text,
                    token_count=token_count, starts_mid_sentence=starts_mid, ends_mid_sentence=ends_mid,
                ))
                if c_end >= len(p_words):
                    break
        return chunks

    tokens = enc.encode(text)
    total = len(tokens)

    # Build parent windows: sliding with no overlap (contiguous)
    parent_texts: list[str] = []
    parent_token_spans: list[tuple[int, int]] = []  # (start_token, end_token)
    for start in range(0, total, parent_tokens):
        end = min(start + parent_tokens, total)
        parent_texts.append(enc.decode(tokens[start:end]))
        parent_token_spans.append((start, end))

    chunks: list[Chunk] = []

    for p_idx, (p_text, (p_start, p_end)) in enumerate(zip(parent_texts, parent_token_spans)):
        p_tokens = enc.encode(p_text)
        p_len = len(p_tokens)

        # Child chunks within this parent
        child_step = child_tokens - overlap_tokens
        base_idx = len(chunks)

        for c_start in range(0, p_len, child_step):
            c_end = min(c_start + child_tokens, p_len)
            if c_end - c_start < 20:
                break
            child_text = enc.decode(p_tokens[c_start:c_end])
            token_count = c_end - c_start
            starts_mid, ends_mid = _boundary_flags(child_text)
            chunk_id = f"{doc_id}_p{page_number:02d}_c{base_idx:02d}"
            parent_id = f"{doc_id}_p{page_number:02d}_{p_idx:02d}"
            chunks.append(Chunk(
                chunk_id=chunk_id, parent_id=parent_id, doc_id=doc_id,
                page_number=page_number, text=child_text, parent_text=p_text,
                token_count=token_count, starts_mid_sentence=starts_mid, ends_mid_sentence=ends_mid,
            ))
            if c_end >= p_len:
                break

    return chunks
