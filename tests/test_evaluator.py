"""Tests for automated Faithfulness, Relevance, and Citation Groundedness evaluation."""

from rag_eval.evaluator import RAGEvaluator
from rag_eval.models import Chunk, RAGResponse, RetrievedChunk


def _retrieved() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk=Chunk(
                chunk_id="sec#0",
                doc_id="sec",
                content="Production data at rest must be encrypted using AES-256 with KMS keys rotated every 90 days.",
            ),
            score=0.88,
            rank=1,
        )
    ]


def test_evaluator_scores_grounded_cited_answer_high() -> None:
    resp = RAGResponse(
        query="What encryption and key rotation are required for production data at rest?",
        answer="Production data at rest must be encrypted using AES-256 with KMS keys rotated every 90 days [sec#0].",
        retrieved_chunks=_retrieved(),
        citations_used=["sec#0"],
    )
    result = RAGEvaluator().evaluate_response(resp, expected_doc_ids=["sec"])
    assert result.scores.faithfulness >= 0.8
    assert result.scores.citation_groundedness >= 0.8
    assert result.scores.answer_relevance >= 0.6
    assert result.scores.passed is True
    assert result.invalid_citations == []


def test_evaluator_penalizes_hallucinated_citations_and_unsupported_claims() -> None:
    resp = RAGResponse(
        query="What encryption is required for production data at rest?",
        answer="Production data uses quantum-resistant lattice ciphers rotated hourly [fake#99].",
        retrieved_chunks=_retrieved(),
        citations_used=["fake#99"],
    )
    result = RAGEvaluator().evaluate_response(resp)
    assert result.scores.faithfulness < 0.5
    assert result.scores.citation_groundedness == 0.0
    assert result.scores.passed is False
    assert "fake#99" in result.invalid_citations


def test_evaluator_grounded_refusal_on_empty_context() -> None:
    resp = RAGResponse(
        query="What is the office Wi-Fi password?",
        answer="I could not find sufficient information in the indexed documents to answer this question.",
        retrieved_chunks=[],
        citations_used=[],
    )
    result = RAGEvaluator().evaluate_response(resp)
    assert result.scores.faithfulness == 1.0
    assert result.scores.citation_groundedness == 1.0
    assert result.scores.passed is True
