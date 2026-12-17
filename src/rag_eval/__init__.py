"""Enterprise RAG & Automated LLM Evaluation Kit."""

from rag_eval.models import (
    BatchEvalReport,
    Chunk,
    Document,
    EvalCase,
    EvalResult,
    EvalScores,
    ProviderConfig,
    RAGResponse,
    RetrievedChunk,
)
from rag_eval.pipeline import RAGPipeline
from rag_eval.evaluator import RAGEvaluator

__all__ = [
    "BatchEvalReport",
    "Chunk",
    "Document",
    "EvalCase",
    "EvalResult",
    "EvalScores",
    "ProviderConfig",
    "RAGPipeline",
    "RAGEvaluator",
    "RAGResponse",
    "RetrievedChunk",
]

__version__ = "0.1.0"
