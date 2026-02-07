"""Skill documentation library with embedding-based semantic search.

Ports ``src/agent/library/skill_library.js``.  Loads pre-extracted JSDoc
from ``skill_docs.json``, embeds the summaries, and provides top-N
retrieval for the ``$CODE_DOCS`` prompt placeholder.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from mindcraft_brain.embeddings.similarity import cosine_similarity, word_overlap_score

if TYPE_CHECKING:
    from mindcraft_brain.embeddings.service import EmbeddingService

logger = logging.getLogger(__name__)

DEFAULT_SKILL_DOCS_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "skill_docs.json"
)

ALWAYS_SHOW_SKILLS = ["skills.placeBlock", "skills.wait", "skills.breakBlockAt"]

DEFAULT_SELECT_NUM = 5

HEADER = "#### RELEVANT CODE DOCS ###"


class SkillLibrary:
    """Embedding-based skill documentation retrieval.

    Falls back to word-overlap scoring when embeddings are unavailable.
    """

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        skill_docs_path: str | Path = DEFAULT_SKILL_DOCS_PATH,
        select_num: int = DEFAULT_SELECT_NUM,
    ) -> None:
        self._embedding_service = embedding_service
        self._skill_docs_path = Path(skill_docs_path)
        self.select_num = select_num

        # Loaded at init() time
        self._docs: list[dict] = []
        self._embeddings: list[list[float]] | None = None

    async def init(self) -> None:
        """Load skill docs and embed their summaries."""
        self._docs = self._load_docs()
        logger.info("Loaded %d skill docs from %s", len(self._docs), self._skill_docs_path)

        if self._embedding_service and self._embedding_service.is_available:
            try:
                summaries = [d["summary"] for d in self._docs]
                self._embeddings = await self._embedding_service.embed_batch(summaries)
                logger.info("Embedded %d skill docs", len(self._embeddings))
            except Exception:
                logger.warning("Failed to embed skill docs, falling back to word overlap", exc_info=True)
                self._embeddings = None
        else:
            logger.info("No embedding service — using word overlap fallback")

    def _load_docs(self) -> list[dict]:
        """Load skill_docs.json from disk."""
        if not self._skill_docs_path.exists():
            logger.warning("skill_docs.json not found at %s", self._skill_docs_path)
            return []
        text = self._skill_docs_path.read_text(encoding="utf-8")
        return json.loads(text)

    async def get_relevant(self, query: str, select_num: int | None = None) -> str:
        """Return formatted documentation string for the most relevant skills.

        With embeddings: cosine similarity ranking.
        Without: word-overlap (Jaccard) fallback.
        Always includes ALWAYS_SHOW_SKILLS.
        """
        if not self._docs:
            return ""

        n = select_num if select_num is not None else self.select_num

        # Special case: return all docs
        if n == -1:
            selected = list(range(len(self._docs)))
        else:
            scored = await self._score_docs(query)
            # Sort by score descending, take top N
            scored.sort(key=lambda x: x[1], reverse=True)
            selected = [idx for idx, _ in scored[:n]]

        # Always include the always-show skills
        always_indices = {
            i
            for i, d in enumerate(self._docs)
            if d["name"] in ALWAYS_SHOW_SKILLS
        }
        selected_set = set(selected) | always_indices
        selected = sorted(selected_set)

        # Build output
        parts = [self._docs[i]["doc"] for i in selected]
        if not parts:
            return ""

        return HEADER + "\n" + "\n### ".join(parts)

    async def _score_docs(self, query: str) -> list[tuple[int, float]]:
        """Score all docs against the query. Returns (index, score) pairs."""
        if self._embeddings is not None and self._embedding_service:
            try:
                query_embedding = await self._embedding_service.embed(query)
                return [
                    (i, cosine_similarity(query_embedding, emb))
                    for i, emb in enumerate(self._embeddings)
                ]
            except Exception:
                logger.warning("Embedding query failed, falling back to word overlap", exc_info=True)

        # Fallback: word overlap on summaries
        return [
            (i, word_overlap_score(query, d["summary"]))
            for i, d in enumerate(self._docs)
        ]
