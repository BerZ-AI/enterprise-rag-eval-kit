"""Multi-provider LLM adapter supporting Local Offline, OpenAI-compatible, and AWS Bedrock."""

from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod
from typing import Any

import boto3
import httpx

from rag_eval.models import ProviderConfig, RetrievedChunk

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "how", "in", "is", "it", "of", "on", "or", "that", "the", "this",
    "to", "was", "what", "when", "where", "which", "who", "why", "will", "with",
}


class BaseLLMProvider(ABC):
    """Abstract base class for LLM generation providers."""

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        query: str | None = None,
        context_chunks: list[RetrievedChunk] | None = None,
    ) -> str:
        """Generate a completion given system/user prompts and optional retrieved context."""


class LocalOfflineProvider(BaseLLMProvider):
    """Deterministic offline extractive-grounded generator for CI and air-gapped runs.

    Selects the highest-overlap sentences from retrieved context chunks and
    formats them with explicit `[chunk_id]` citations so faithfulness and citation
    groundedness can be verified end-to-end without external API keys.
    """

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        query: str | None = None,
        context_chunks: list[RetrievedChunk] | None = None,
    ) -> str:
        chunks = context_chunks or []
        if not chunks:
            return (
                "I could not find sufficient information in the indexed documents "
                "to answer this question."
            )

        q_text = query or user_prompt
        q_tokens = self._content_tokens(q_text)

        scored_sentences: list[tuple[float, str, str]] = []
        seen_sentences: set[str] = set()

        for rc in chunks:
            sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(rc.chunk.content) if s.strip()]
            for sent in sentences:
                norm = sent.lower()
                if norm in seen_sentences or len(sent) < 12:
                    continue
                seen_sentences.add(norm)
                s_tokens = self._content_tokens(sent)
                if not s_tokens:
                    continue
                overlap = len(q_tokens & s_tokens)
                jaccard = overlap / max(1, len(q_tokens | s_tokens))
                # Combine token overlap with retriever score
                score = 0.65 * jaccard + 0.35 * rc.score + (0.15 if overlap > 0 else 0.0)
                scored_sentences.append((score, sent, rc.chunk.chunk_id))

        if not scored_sentences:
            top = chunks[0]
            return f"{top.chunk.content.strip()} [{top.chunk.chunk_id}]"

        scored_sentences.sort(key=lambda item: item[0], reverse=True)
        selected = scored_sentences[:3]
        # Keep only sentences that have reasonable relevance if at least one matches well
        if selected[0][0] > 0.2:
            selected = [item for item in selected if item[0] >= 0.12] or selected[:1]

        parts = []
        for _, sent, chunk_id in selected:
            clean = sent.rstrip()
            if clean.endswith((".", "!", "?")):
                parts.append(f"{clean[:-1]} [{chunk_id}]{clean[-1]}")
            else:
                parts.append(f"{clean} [{chunk_id}].")
        return " ".join(parts)

    @staticmethod
    def _content_tokens(text: str) -> set[str]:
        return {
            tok.lower()
            for tok in _TOKEN_RE.findall(text)
            if tok.lower() not in _STOPWORDS and len(tok) > 1
        }


class OpenAICompatibleProvider(BaseLLMProvider):
    """Adapter for OpenAI and OpenAI-compatible HTTP endpoints (vLLM, Ollama, LiteLLM)."""

    def __init__(
        self,
        config: ProviderConfig,
        http_client: httpx.Client | None = None,
    ) -> None:
        super().__init__(config)
        self.base_url = (
            config.base_url
            or os.getenv("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.api_key = config.api_key or os.getenv("OPENAI_API_KEY")
        self._client = http_client

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        query: str | None = None,
        context_chunks: list[RetrievedChunk] | None = None,
    ) -> str:
        if not self.api_key and "api.openai.com" in self.base_url:
            raise RuntimeError(
                "OPENAI_API_KEY is required for OpenAI API calls. "
                "Set api_key in ProviderConfig or OPENAI_API_KEY env var."
            )

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

        url = f"{self.base_url}/chat/completions"
        if self._client is not None:
            resp = self._client.post(url, json=payload, headers=headers, timeout=self.config.timeout_seconds)
        else:
            with httpx.Client(timeout=self.config.timeout_seconds) as client:
                resp = client.post(url, json=payload, headers=headers)

        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"Empty choices returned from OpenAI-compatible endpoint: {data}")
        return str(choices[0]["message"]["content"]).strip()


class BedrockProvider(BaseLLMProvider):
    """Adapter for AWS Bedrock Runtime using the unified Converse API."""

    def __init__(
        self,
        config: ProviderConfig,
        bedrock_client: Any | None = None,
    ) -> None:
        super().__init__(config)
        self._client = bedrock_client or boto3.client(
            "bedrock-runtime", region_name=config.region_name
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        query: str | None = None,
        context_chunks: list[RetrievedChunk] | None = None,
    ) -> str:
        response = self._client.converse(
            modelId=self.config.model,
            system=[{"text": system_prompt}],
            messages=[
                {
                    "role": "user",
                    "content": [{"text": user_prompt}],
                }
            ],
            inferenceConfig={
                "maxTokens": self.config.max_tokens,
                "temperature": self.config.temperature,
            },
        )
        output_msg = response.get("output", {}).get("message", {})
        content_blocks = output_msg.get("content", [])
        texts = [block["text"] for block in content_blocks if "text" in block]
        if not texts:
            raise RuntimeError(f"No text content returned by Bedrock Converse API: {response}")
        return "\n".join(texts).strip()


def create_provider(config: ProviderConfig | None = None) -> BaseLLMProvider:
    """Instantiate an LLM provider from a ProviderConfig."""
    cfg = config or ProviderConfig()
    if cfg.provider == "local":
        return LocalOfflineProvider(cfg)
    if cfg.provider == "openai":
        return OpenAICompatibleProvider(cfg)
    if cfg.provider == "bedrock":
        return BedrockProvider(cfg)
    raise ValueError(f"Unsupported provider: {cfg.provider}")
