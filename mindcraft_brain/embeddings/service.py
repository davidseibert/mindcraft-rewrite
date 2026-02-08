"""Async embedding service wrapping OpenAI API."""

from __future__ import annotations

import logging
import os

import openai

from mindcraft_brain.embeddings.similarity import cosine_similarity, word_overlap_score

logger = logging.getLogger(__name__)

# OpenAI text-embedding-3-small has an 8191 token limit; we truncate chars
# as a rough approximation (tokens < chars for English).
MAX_INPUT_CHARS = 8191


class EmbeddingService:
    """Async embedding service using the OpenAI API."""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.model = model
        self._client = openai.AsyncOpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY"),
            base_url=base_url or os.environ.get("OPENAI_BASE_URL"),
        )

    @property
    def is_available(self) -> bool:
        """Whether the embedding service can make API calls."""
        return self._client is not None

    async def embed(self, text: str) -> list[float]:
        """Embed a single text string. Truncates at MAX_INPUT_CHARS."""
        if not self.is_available:
            raise RuntimeError("Embedding service unavailable")
        truncated = text[:MAX_INPUT_CHARS]
        response = await self._client.embeddings.create(
            model=self.model, input=truncated
        )
        return response.data[0].embedding

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts in a single API call."""
        if not self.is_available:
            raise RuntimeError("Embedding service unavailable")
        truncated = [t[:MAX_INPUT_CHARS] for t in texts]
        response = await self._client.embeddings.create(
            model=self.model, input=truncated
        )
        # API returns data sorted by index
        sorted_data = sorted(response.data, key=lambda d: d.index)
        return [d.embedding for d in sorted_data]

    def similarity(self, a: list[float], b: list[float]) -> float:
        """Cosine similarity between two embedding vectors."""
        return cosine_similarity(a, b)

    def fallback_similarity(self, text1: str, text2: str) -> float:
        """Word-overlap (Jaccard) similarity — no embeddings needed."""
        return word_overlap_score(text1, text2)
