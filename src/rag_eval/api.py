"""FastAPI service exposing RAG ingestion, querying, and automated evaluation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag_eval.evaluator import RAGEvaluator
from rag_eval.models import (
    BatchEvalReport,
    Document,
    EvalCase,
    ProviderConfig,
    RAGResponse,
)
from rag_eval.pipeline import RAGPipeline
from rag_eval.retrieval import HybridRetriever


class IngestRequest(BaseModel):
    """Payload for indexing one or more documents."""

    documents: list[Document] = Field(..., min_length=1)
    chunk_size: int = Field(default=500, ge=50, le=4000)
    chunk_overlap: int = Field(default=80, ge=0, le=1000)


class IngestResponse(BaseModel):
    """Result of document ingestion."""

    documents_ingested: int
    total_chunks: int


class QueryRequest(BaseModel):
    """Payload for RAG query."""

    query: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=20)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)
    evaluate: bool = Field(default=False)


class QueryWithEvalResponse(BaseModel):
    """RAG response optionally paired with automated evaluation scores."""

    rag: RAGResponse
    evaluation: dict[str, Any] | None = None


class EvaluateRequest(BaseModel):
    """Payload for batch RAG evaluation."""

    cases: list[EvalCase] = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=20)


def create_app(
    pipeline: RAGPipeline | None = None,
    evaluator: RAGEvaluator | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Enterprise RAG & Eval Kit API",
        description="Hybrid RAG pipeline with automated faithfulness, relevance, and citation groundedness evaluation.",
        version="0.1.0",
    )

    if pipeline is None:
        index_path = os.getenv("RAG_INDEX_PATH")
        retriever = (
            HybridRetriever.load(index_path)
            if index_path and Path(index_path).exists()
            else HybridRetriever()
        )
        provider_cfg = ProviderConfig(
            provider=os.getenv("RAG_PROVIDER", "local"),  # type: ignore[arg-type]
            model=os.getenv("RAG_MODEL", "local-extractive-v1"),
            base_url=os.getenv("OPENAI_BASE_URL"),
            region_name=os.getenv("AWS_REGION", "us-east-1"),
        )
        pipeline = RAGPipeline(retriever=retriever, provider_config=provider_cfg)

    evaluator = evaluator or RAGEvaluator()
    app.state.pipeline = pipeline
    app.state.evaluator = evaluator

    @app.get("/health")
    def health() -> dict[str, Any]:
        p: RAGPipeline = app.state.pipeline
        return {
            "status": "ok",
            "indexed_chunks": len(p.retriever.chunks),
            "provider": p.provider.config.provider,
            "model": p.provider.config.model,
        }

    @app.get("/stats")
    def stats() -> dict[str, Any]:
        p: RAGPipeline = app.state.pipeline
        chunks = p.retriever.chunks
        unique_docs = len({c.doc_id for c in chunks})
        return {
            "total_chunks": len(chunks),
            "unique_documents": unique_docs,
            "provider": p.provider.config.provider,
            "model": p.provider.config.model,
        }

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(req: IngestRequest) -> IngestResponse:
        if req.chunk_overlap >= req.chunk_size:
            raise HTTPException(
                status_code=422, detail="chunk_overlap must be smaller than chunk_size."
            )
        p: RAGPipeline = app.state.pipeline
        p.chunk_size = req.chunk_size
        p.chunk_overlap = req.chunk_overlap
        total_chunks = p.ingest_documents(req.documents)
        return IngestResponse(
            documents_ingested=len(req.documents),
            total_chunks=total_chunks,
        )

    @app.post("/query", response_model=QueryWithEvalResponse)
    def query(req: QueryRequest) -> QueryWithEvalResponse:
        p: RAGPipeline = app.state.pipeline
        if not p.retriever.is_indexed:
            raise HTTPException(
                status_code=400,
                detail="No documents are indexed yet. Call POST /ingest first.",
            )
        rag_resp = p.query(req.query, top_k=req.top_k, min_score=req.min_score)
        eval_dict = None
        if req.evaluate:
            ev: RAGEvaluator = app.state.evaluator
            eval_dict = ev.evaluate_response(rag_resp).model_dump()
        return QueryWithEvalResponse(rag=rag_resp, evaluation=eval_dict)

    @app.post("/evaluate", response_model=BatchEvalReport)
    def evaluate(req: EvaluateRequest) -> BatchEvalReport:
        p: RAGPipeline = app.state.pipeline
        if not p.retriever.is_indexed:
            raise HTTPException(
                status_code=400,
                detail="No documents are indexed yet. Call POST /ingest first.",
            )
        ev: RAGEvaluator = app.state.evaluator
        return ev.evaluate_batch(p, req.cases, top_k=req.top_k)

    return app


app = create_app()
