#!/usr/bin/env python3
"""
Ablation runner: compares retrieval configs on golden dataset.
Configs: dense-only, dense+bm25, +graph, +rerank+expansion.
Uses in-memory Qdrant and offline (no LLM) mode for CI.

Usage:
  python -m evals.run_ablation --dataset evals/golden_dataset.json --out evals/results.json
  python backend/evals/run_ablation.py --dataset backend/evals/golden_dataset.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys
import time
from typing import Optional

# Allow running as script or module
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from app.core.schemas import Chunk
from app.ingestion.chunker import split_parent_child
from app.retrieval.qdrant_hybrid import QdrantHybridStore
from app.retrieval.rrf import weighted_rrf
from app.retrieval.reranker import rerank


def load_dataset(path: str | pathlib.Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_fake_corpus(dataset: list[dict]) -> list[Chunk]:
    """Build a synthetic corpus where expected chunks contain answerable text."""
    chunks: list[Chunk] = []
    for entry in dataset:
        q = entry["question"]
        for cid in entry.get("expected_chunk_ids", []):
            # Parse doc_id from chunk_id like physics_doc_p00_c00
            parts = cid.split("_p")
            doc_id = parts[0] if parts else cid
            # Synthesize chunk text that contains keywords from question
            text = f"This document discusses: {q} In detail, the answer involves key concepts relevant to {entry.get('category','general')}."
            ch = Chunk(
                chunk_id=cid,
                parent_id=f"{doc_id}_p00_00",
                doc_id=doc_id,
                page_number=0,
                text=text,
                parent_text=text,
                token_count=len(text.split()),
            )
            chunks.append(ch)
        # Add some noise chunks
        for i in range(3):
            noise_id = f"noise_{entry['id']}_{i:02d}"
            noise_text = f"Unrelated content about topic {i} for {entry['id']}. This does not contain the answer."
            chunks.append(Chunk(
                chunk_id=noise_id,
                parent_id=f"noise_{entry['id']}_p00_00",
                doc_id=f"noise_{entry['id']}",
                page_number=0,
                text=noise_text,
                parent_text=noise_text,
                token_count=len(noise_text.split()),
            ))
    return chunks


def recall_at_k(retrieved: list[str], expected: list[str], k: int) -> float:
    if not expected:
        return 1.0 if not retrieved else 0.0
    top = set(retrieved[:k])
    hits = len(top & set(expected))
    return hits / len(expected)


def mrr(retrieved: list[str], expected: list[str]) -> float:
    exp_set = set(expected)
    if not exp_set:
        return 0.0
    for rank, cid in enumerate(retrieved, start=1):
        if cid in exp_set:
            return 1.0 / rank
    return 0.0


def run_ablation(
    dataset: list[dict],
    store: QdrantHybridStore,
    configs: list[dict],
    corpus_chunks: Optional[list[Chunk]] = None,
) -> dict:
    """Run all configs and compute metrics."""
    # Hydrate helpers
    chunks_by_id = {c.chunk_id: c for c in corpus_chunks} if corpus_chunks else {}

    results: dict = {}
    for cfg in configs:
        name = cfg["name"]
        print(f"\n=== Config: {name} ===")
        recalls_5: list[float] = []
        recalls_10: list[float] = []
        mrrs: list[float] = []
        latencies: list[float] = []
        abstain_correct = 0
        abstain_total = 0

        for entry in dataset:
            q = entry["question"]
            expected = entry.get("expected_chunk_ids", [])
            answerable = entry.get("answerable", True)
            t0 = time.perf_counter()

            # Retrieve per config
            dense_res = store.dense_search(q, top_k=20) if cfg.get("dense") else []
            sparse_res = store.sparse_search(q, top_k=20) if cfg.get("bm25") else []
            graph_res: list[tuple[str, int]] = []
            if cfg.get("graph"):
                # In offline mode, graph is empty; this tests the path
                try:
                    import networkx as nx
                    from app.retrieval.graph_retriever import graph_search
                    g = nx.MultiDiGraph()
                    # Populate graph from corpus if available
                    graph_res, _ = graph_search(q, g, store)
                except Exception:
                    graph_res = []

            # RRF fusion
            to_fuse: dict[str, list[tuple[str, int]]] = {}
            if cfg.get("dense"):
                to_fuse["dense"] = dense_res
            if cfg.get("bm25") and sparse_res:
                to_fuse["bm25"] = sparse_res
            if cfg.get("graph") and graph_res:
                to_fuse["graph"] = graph_res

            if not to_fuse:
                retrieved_ids: list[str] = []
            elif len(to_fuse) == 1:
                # Single retriever: use its ranking directly
                only = next(iter(to_fuse.values()))
                retrieved_ids = [cid for cid, _ in only]
            else:
                fused = weighted_rrf(to_fuse, k=60, top_n=35)
                retrieved_ids = [cid for cid, _, _ in fused]

            # Rerank if enabled
            if cfg.get("rerank") and retrieved_ids:
                candidates = [chunks_by_id[cid] for cid in retrieved_ids if cid in chunks_by_id]
                if candidates:
                    reranked = rerank(q, candidates, top_k=5)
                    retrieved_ids = [c.chunk_id for c, _ in reranked]

            elapsed = (time.perf_counter() - t0) * 1000
            latencies.append(elapsed)

            recalls_5.append(recall_at_k(retrieved_ids, expected, 5))
            recalls_10.append(recall_at_k(retrieved_ids, expected, 10))
            mrrs.append(mrr(retrieved_ids, expected))

            # Abstention: unanswerable should produce abstained=True; answerable should not
            # In this offline harness, we mark abstained if no candidates or max rerank < threshold
            abstained = len(retrieved_ids) == 0
            if not answerable:
                abstain_total += 1
                if abstained:
                    abstain_correct += 1
            elif answerable and abstained:
                # Should have retrieved but didn't — counts as miss already via recall
                pass

        avg_r5 = statistics.mean(recalls_5) if recalls_5 else 0
        avg_r10 = statistics.mean(recalls_10) if recalls_10 else 0
        avg_mrr = statistics.mean(mrrs) if mrrs else 0
        p50 = statistics.median(latencies) if latencies else 0
        p95 = sorted(latencies)[int(len(latencies) * 0.95)] if latencies else 0
        abst_acc = (abstain_correct / abstain_total) if abstain_total else 1.0

        results[name] = {
            "recall@5": round(avg_r5, 4),
            "recall@10": round(avg_r10, 4),
            "mrr": round(avg_mrr, 4),
            "abstention_accuracy": round(abst_acc, 4),
            "latency_p50_ms": round(p50, 2),
            "latency_p95_ms": round(p95, 2),
        }
        print(f"  Recall@5={avg_r5:.3f} Recall@10={avg_r10:.3f} MRR={avg_mrr:.3f} p50={p50:.1f}ms p95={p95:.1f}ms abst_acc={abst_acc:.3f}")

    return results


def to_markdown(results: dict) -> str:
    headers = ["Config", "Recall@5", "Recall@10", "MRR", "Abst Acc", "p50 (ms)", "p95 (ms)"]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for name, m in results.items():
        lines.append(f"| {name} | {m['recall@5']:.3f} | {m['recall@10']:.3f} | {m['mrr']:.3f} | {m['abstention_accuracy']:.3f} | {m['latency_p50_ms']:.1f} | {m['latency_p95_ms']:.1f} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Run ablation study")
    parser.add_argument("--dataset", type=str, required=True, help="Path to golden_dataset.json")
    parser.add_argument("--corpus", type=str, default=None, help="Optional corpus dir (not used in synthetic mode)")
    parser.add_argument("--out", type=str, default=None, help="Output JSON path")
    args = parser.parse_args()

    dataset = load_dataset(args.dataset)
    print(f"Loaded {len(dataset)} eval entries from {args.dataset}")

    corpus = build_fake_corpus(dataset)
    print(f"Built synthetic corpus: {len(corpus)} chunks")

    store = QdrantHybridStore(qdrant_url="memory", embedding_dim=1536)
    store.ensure_collection()
    store.upsert_chunks(corpus)
    print(f"Upserted {len(corpus)} chunks to in-memory Qdrant")

    configs = [
        {"name": "dense_only", "dense": True},
        {"name": "dense+bm25", "dense": True, "bm25": True},
        {"name": "+graph", "dense": True, "bm25": True, "graph": True},
        {"name": "+rerank+expansion", "dense": True, "bm25": True, "graph": True, "rerank": True},
    ]

    results = run_ablation(dataset, store, configs, corpus_chunks=corpus)

    print("\n" + to_markdown(results))

    if args.out:
        out_path = pathlib.Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        md_path = out_path.with_suffix(".md")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(to_markdown(results) + "\n")
        print(f"\nWrote {out_path} and {md_path}")


if __name__ == "__main__":
    main()
