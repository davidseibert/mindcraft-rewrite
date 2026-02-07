"""Tests for the EmbeddingService."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mindcraft_brain.embeddings.service import MAX_INPUT_CHARS, EmbeddingService


def _make_embed_response(embeddings: list[list[float]]):
    """Create a mock OpenAI embeddings response."""
    data = []
    for i, emb in enumerate(embeddings):
        item = MagicMock()
        item.index = i
        item.embedding = emb
        data.append(item)
    resp = MagicMock()
    resp.data = data
    return resp


def _make_service() -> tuple[EmbeddingService, MagicMock]:
    """Create an EmbeddingService with a mocked OpenAI client."""
    with patch("mindcraft_brain.embeddings.service.openai") as mock_openai_mod:
        mock_client = AsyncMock()
        mock_openai_mod.AsyncOpenAI.return_value = mock_client
        svc = EmbeddingService(model="test-model")
    return svc, mock_client


def test_is_available():
    svc, _ = _make_service()
    assert svc.is_available is True


def test_is_available_false_when_no_client():
    """is_available is False when _client is None."""
    svc, _ = _make_service()
    svc._client = None
    assert svc.is_available is False


@pytest.mark.asyncio
async def test_embed_single():
    svc, mock_client = _make_service()
    expected = [0.1, 0.2, 0.3]
    mock_client.embeddings.create = AsyncMock(
        return_value=_make_embed_response([expected])
    )

    result = await svc.embed("hello world")
    assert result == expected
    mock_client.embeddings.create.assert_called_once()


@pytest.mark.asyncio
async def test_embed_truncates_long_input():
    svc, mock_client = _make_service()
    mock_client.embeddings.create = AsyncMock(
        return_value=_make_embed_response([[0.1]])
    )

    long_text = "x" * (MAX_INPUT_CHARS + 1000)
    await svc.embed(long_text)

    call_args = mock_client.embeddings.create.call_args
    actual_input = call_args.kwargs.get("input") or call_args[1].get("input")
    assert len(actual_input) == MAX_INPUT_CHARS


@pytest.mark.asyncio
async def test_embed_batch():
    svc, mock_client = _make_service()
    expected = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
    mock_client.embeddings.create = AsyncMock(
        return_value=_make_embed_response(expected)
    )

    result = await svc.embed_batch(["a", "b", "c"])
    assert result == expected


@pytest.mark.asyncio
async def test_embed_unavailable_raises():
    svc, _ = _make_service()
    svc._client = None

    with pytest.raises(RuntimeError, match="unavailable"):
        await svc.embed("hello")


@pytest.mark.asyncio
async def test_embed_batch_unavailable_raises():
    svc, _ = _make_service()
    svc._client = None

    with pytest.raises(RuntimeError, match="unavailable"):
        await svc.embed_batch(["hello"])


def test_custom_model_name():
    svc, _ = _make_service()
    # Override model after construction for test
    svc.model = "custom-embedding-v2"
    assert svc.model == "custom-embedding-v2"


def test_similarity_delegates():
    svc, _ = _make_service()
    result = svc.similarity([1.0, 0.0], [0.0, 1.0])
    assert result == pytest.approx(0.0)


def test_fallback_similarity_delegates():
    svc, _ = _make_service()
    result = svc.fallback_similarity("hello world", "hello world")
    assert result == pytest.approx(1.0)
