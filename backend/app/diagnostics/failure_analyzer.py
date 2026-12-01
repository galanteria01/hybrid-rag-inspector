from __future__ import annotations

import logging
import re
import time
from typing import Optional

from app.core.schemas import Chunk, EvidenceChunk, FailureDiagnostic, FailureType

logger = logging.getLogger(__name__)

# Citation pattern: [chunk_<id>] e.g. [chunk_doc1_p01_c02]
CITATION_RE = re.compile(r"\[(chunk_[a-zA-Z0-9_]+)\]")


def verify_citations(
    answer: str,
    valid_chunk_ids: set[str],
) -> tuple[str, list[FailureDiagnostic]]:
    """Strip unsupported citations; return (cleaned_answer, diagnostics)."""
    invalid: list[str] = []
    for m in CITATION_RE.finditer(answer):
        cid = m.group(1)
        if cid not in valid_chunk_ids:
            invalid.append(cid)

    diagnostics: list[FailureDiagnostic] = []
    if invalid:
        # Strip invalid citations from answer
        cleaned = answer
        for cid in invalid:
            cleaned = cleaned.replace(f"[{cid}]", "")
        diagnostics.append(
            FailureDiagnostic(
                type=FailureType.UNSUPPORTED_CITATION,
                message=f"Stripped {len(invalid)} unsupported citation(s): {', '.join(invalid)}",
                details={"invalid_citations": invalid},
            )
        )
        return cleaned, diagnostics
    return answer, []


def expand_boundary_chunks(
    evidence: list[EvidenceChunk],
    chunks_by_id: dict[str, Chunk],
) -> tuple[list[EvidenceChunk], list[FailureDiagnostic]]:
    """If top chunk has boundary flag, swap child text for parent_text."""
    diagnostics: list[FailureDiagnostic] = []
    expanded = []
    for ev in evidence:
        ch = chunks_by_id.get(ev.chunk_id)
        needs_expand = False
        if ch is not None and (ch.starts_mid_sentence or ch.ends_mid_sentence):
            needs_expand = True
        if needs_expand and ch is not None:
            ev = ev.model_copy(update={
                "text": ch.parent_text or ev.text,
                "parent_text": ch.parent_text,
                "expanded_to_parent": True,
            })
            diagnostics.append(
                FailureDiagnostic(
                    type=FailureType.CHUNK_BOUNDARY_TRUNCATION,
                    message=f"Expanded {ev.chunk_id} to parent context (boundary truncation)",
                    details={"chunk_id": ev.chunk_id},
                )
            )
        expanded.append(ev)
    # Only emit one diagnostic per affected chunk; if none, no diagnostic
    return expanded, diagnostics


class LatencyTracker:
    def __init__(self):
        self._starts: dict[str, float] = {}
        self._durations: dict[str, float] = {}

    def start(self, stage: str):
        self._starts[stage] = time.perf_counter()

    def end(self, stage: str):
        if stage in self._starts:
            self._durations[stage] = (time.perf_counter() - self._starts[stage]) * 1000

    def as_dict(self) -> dict[str, float]:
        return dict(self._durations)
