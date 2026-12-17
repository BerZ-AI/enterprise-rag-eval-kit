"""End-to-end RAG pipeline combining HybridRetriever and multi-provider generation."""

from __future__ import annotations

import re
import time
from typing import Iterable

from rag_eval.ingestion import chunk_documents
from rag_eval.models import Chunk, Document, ProviderConfig, RAGResponse, RetrievedChunk
from rag_eval.providers import BaseLLMProvider, create_provider
from rag_eval.retrieval import HybridRetriever

CITATION_PATTERN = re.compile(r"\[([a-zA-Z0-9_\-./]+#\d+)\]")

SYSTEM_PROMPT = (
    "You are an enterprise RAG assistant. Answer the user's question strictly using "
    "the provided context chunks. Cite every factual claim inline using the exact "
    "chunk identifier in square brackets, e.g., [doc_id#0]. If the context does not "
    "contain enough information, state that clearly without fabricating details."
)


class RAGPipeline:
    """Orchestrates document indexing, hybrid retrieval, and grounded LLM generation."""

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        provider: BaseLLMProvider | None = None,
        provider_config: ProviderConfig | None = None,
        chunk_size: int = 500,
        chunk_overlap: int = 80,
    ) -> None:
        self.retriever = retriever or HybridRetriever()
        self.provider_config = provider_config or ProviderConfig()
        self.provider = provider or create_provider(self.provider_config)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def ingest_documents(self, documents: Iterable[Document]) -> int:
        """Chunk and index an iterable of Documents. Returns total indexed chunks."""
        chunks = chunk_documents(
            documents, chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap
        )
        return self.retriever.add_chunks(chunks)

    def ingest_chunks(self, chunks: Iterable[Chunk]) -> int:
        """Index pre-chunked Chunks directly."""
        return self.retriever.add_chunks(chunks)

    @staticmethod
    def build_user_prompt(query: str, retrieved: list[RetrievedChunk]) -> str:
        """Format retrieved chunks and query into a grounded prompt."""
        if not retrieved:
            context_block = "(No relevant context chunks retrieved.)"
        else:
            lines = []
            for rc in retrieved:
                lines.append(f"[{rc.chunk.chunk_id}] (source={rc.chunk.source})\n{rc.chunk.content}")
            context_block = "\n\n".join(lines)

        return (
            f"Context:\n{context_block}\n\n"
            f"Question: {query}\n\n"
            "Answer (cite sources using [chunk_id]):"
        )

    @staticmethod
    def extract_citations(answer: str) -> list[str]:
        """Extract unique `[chunk_id]` citations in order of appearance."""
        seen: set[str] = set()
        ordered: list[str] = []
        for match in CITATION_PATTERN.findall(answer):
            if match not in seen:
                seen.add(match)
                ordered.append(match)
        return ordered

    def query(self, query: str, top_k: int = 4, min_score: float = 0.0) -> RAGResponse:
        """Retrieve relevant context and generate a cited answer."""
        start = time.perf_counter()
        retrieved = self.retriever.retrieve(query, top_k=top_k, min_score=min_score)
        user_prompt = self.build_user_prompt(query, retrieved)
        answer = self.provider.generate(
            SYSTEM_PROMPT,
            user_prompt,
            query=query,
            context_chunks=retrieved,
        )
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        citations = self.extract_citations(answer)

        return RAGResponse(
            query=query,
            answer=answer,
            retrieved_chunks=retrieved,
            citations_used=citations,
            provider=self.provider.config.provider,
            model=self.provider.config.model,
            latency_ms=latency_ms,
        )
