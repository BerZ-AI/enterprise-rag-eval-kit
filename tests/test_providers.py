"""Tests for multi-provider LLM adapters (Local, OpenAI-compatible, Bedrock)."""

from unittest.mock import MagicMock
import httpx
import pytest

from rag_eval.models import Chunk, ProviderConfig, RetrievedChunk
from rag_eval.providers import (
    BedrockProvider,
    LocalOfflineProvider,
    OpenAICompatibleProvider,
    create_provider,
)


def test_local_offline_provider() -> None:
    provider = create_provider(ProviderConfig(provider="local"))
    assert isinstance(provider, LocalOfflineProvider)

    # Empty context triggers grounded refusal
    refusal = provider.generate("sys", "user", query="Unknown?", context_chunks=[])
    assert "could not find sufficient information" in refusal.lower()

    rc = RetrievedChunk(
        chunk=Chunk(
            chunk_id="doc#0",
            doc_id="doc",
            content="Data at rest uses AES-256 encryption with 90-day key rotation.",
        ),
        score=0.8,
        rank=1,
    )
    answer = provider.generate(
        "sys", "user", query="What encryption is used at rest?", context_chunks=[rc]
    )
    assert "[doc#0]" in answer
    assert "AES-256" in answer


def test_openai_compatible_provider_with_mock_transport() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        assert request.headers["Authorization"] == "Bearer test-key"
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Encrypted with AES-256 [doc#0]."}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cfg = ProviderConfig(provider="openai", model="gpt-4o-mini", api_key="test-key")
    provider = OpenAICompatibleProvider(cfg, http_client=client)
    out = provider.generate("system", "user")
    assert out == "Encrypted with AES-256 [doc#0]."


def test_openai_missing_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg = ProviderConfig(provider="openai", model="gpt-4o-mini", api_key=None)
    provider = OpenAICompatibleProvider(cfg)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        provider.generate("system", "user")


def test_bedrock_provider_with_mock_client() -> None:
    mock_client = MagicMock()
    mock_client.converse.return_value = {
        "output": {
            "message": {
                "content": [{"text": "Sev-1 alerts must be acknowledged within 15 minutes [sla#0]."}]
            }
        }
    }
    cfg = ProviderConfig(
        provider="bedrock",
        model="anthropic.claude-3-5-sonnet-20241022-v2:0",
        region_name="us-east-1",
    )
    provider = BedrockProvider(cfg, bedrock_client=mock_client)
    out = provider.generate("system", "user")
    assert "[sla#0]" in out
    mock_client.converse.assert_called_once()
