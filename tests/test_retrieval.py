"""Tests for HybridRetriever (TF-IDF + LSA/SVD + RRF + persistence)."""

from pathlib import Path

from rag_eval.models import Chunk
from rag_eval.retrieval import HybridRetriever


def _sample_chunks() -> list[Chunk]:
    return [
        Chunk(
            chunk_id="sec#0",
            doc_id="sec",
            content="All production data at rest must use AES-256 encryption with 90-day KMS key rotation.",
        ),
        Chunk(
            chunk_id="sec#1",
            doc_id="sec",
            content="Audit logs must be retained in immutable append-only storage for 365 days.",
        ),
        Chunk(
            chunk_id="sla#0",
            doc_id="sla",
            content="On-call engineers must acknowledge Sev-1 alerts within 15 minutes.",
        ),
        Chunk(
            chunk_id="sla#1",
            doc_id="sla",
            content="The inference API maintains an uptime SLA of 99.95% across two availability zones.",
        ),
    ]


def test_hybrid_retrieval_ranking_and_persistence(tmp_path: Path) -> None:
    retriever = HybridRetriever()
    total = retriever.add_chunks(_sample_chunks())
    assert total == 4
    assert retriever.is_indexed

    results = retriever.retrieve("What is the AES-256 KMS key rotation policy?", top_k=2)
    assert len(results) == 2
    assert results[0].chunk.chunk_id == "sec#0"
    assert results[0].score > 0.0
    assert results[0].rank == 1

    index_file = tmp_path / "index.json"
    retriever.save(index_file)
    reloaded = HybridRetriever.load(index_file)
    assert len(reloaded.chunks) == 4
    reloaded_results = reloaded.retrieve("Sev-1 alert acknowledgment time", top_k=1)
    assert reloaded_results[0].chunk.chunk_id == "sla#0"


def test_tiny_corpus_and_empty_query() -> None:
    retriever = HybridRetriever()
    retriever.add_chunks([Chunk(chunk_id="only#0", doc_id="only", content="Kubernetes ingress TLS.")])
    assert retriever.retrieve("", top_k=2) == []
    res = retriever.retrieve("Kubernetes TLS", top_k=2)
    assert len(res) == 1
    assert res[0].chunk.chunk_id == "only#0"
