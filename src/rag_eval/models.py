"""Core Pydantic data models for RAG ingestion, retrieval, generation, and evaluation."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class Document(BaseModel):
    """Raw input document before chunking."""

    doc_id: str = Field(..., description="Unique identifier for the document.")
    content: str = Field(..., description="Full text content of the document.")
    source: str = Field(default="unknown", description="Origin path, URI, or label.")
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """A single indexed text chunk derived from a Document."""

    chunk_id: str = Field(..., description="Unique chunk identifier (e.g., doc_id#0).")
    doc_id: str
    content: str
    source: str = "unknown"
    chunk_index: int = 0
    start_char: int = 0
    end_char: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """Chunk returned by the hybrid retriever with scoring breakdown."""

    chunk: Chunk
    score: float = Field(..., description="Combined hybrid relevance score.")
    lexical_score: float = 0.0
    semantic_score: float = 0.0
    rank: int = 1


class ProviderConfig(BaseModel):
    """Configuration for the multi-provider LLM adapter."""

    provider: Literal["local", "openai", "bedrock"] = "local"
    model: str = "local-extractive-v1"
    api_key: str | None = None
    base_url: str | None = None
    region_name: str = "us-east-1"
    temperature: float = 0.0
    max_tokens: int = 512
    timeout_seconds: float = 30.0


class RAGResponse(BaseModel):
    """Structured output from the RAG pipeline."""

    query: str
    answer: str
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    citations_used: list[str] = Field(default_factory=list)
    provider: str = "local"
    model: str = "local-extractive-v1"
    latency_ms: float = 0.0


class ClaimCheck(BaseModel):
    """Verification result for a single sentence/claim in the generated answer."""

    claim: str
    supported: bool
    support_score: float
    best_chunk_id: str | None = None
    cited_chunk_ids: list[str] = Field(default_factory=list)
    citation_valid: bool = True


class EvalScores(BaseModel):
    """Automated RAG evaluation metrics in [0.0, 1.0]."""

    faithfulness: float = Field(..., ge=0.0, le=1.0)
    answer_relevance: float = Field(..., ge=0.0, le=1.0)
    context_relevance: float = Field(..., ge=0.0, le=1.0)
    citation_groundedness: float = Field(..., ge=0.0, le=1.0)
    overall_score: float = Field(..., ge=0.0, le=1.0)
    passed: bool = True


class EvalCase(BaseModel):
    """Single evaluation input case."""

    case_id: str
    query: str
    reference_answer: str | None = None
    expected_doc_ids: list[str] = Field(default_factory=list)


class EvalResult(BaseModel):
    """Detailed evaluation output for a single query/response pair."""

    case_id: str
    query: str
    answer: str
    scores: EvalScores
    claim_checks: list[ClaimCheck] = Field(default_factory=list)
    valid_citations: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class BatchEvalReport(BaseModel):
    """Aggregated evaluation report across a dataset of EvalCases."""

    total_cases: int
    passed_cases: int
    pass_rate: float
    mean_faithfulness: float
    mean_answer_relevance: float
    mean_context_relevance: float
    mean_citation_groundedness: float
    mean_overall_score: float
    results: list[EvalResult] = Field(default_factory=list)
