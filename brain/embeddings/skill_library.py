"""Skill documentation library with embedding-based semantic search.

Ports ``src/agent/library/skill_library.js``.  Loads pre-extracted JSDoc
from ``skill_docs.json``, embeds the summaries, and provides top-N
retrieval for the ``$CODE_DOCS`` prompt placeholder.
"""

from __future__ import annotations

import json
import logfire
from pathlib import Path

from pydantic_ai import Embedder

from brain.embeddings.similarity import cosine_similarity, word_overlap_score

log = logfire.with_tags("embeddings")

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
        embedder: Embedder | None = None,
        skill_docs_path: str | Path = DEFAULT_SKILL_DOCS_PATH,
        select_num: int = DEFAULT_SELECT_NUM,
    ) -> None:
        self._embedder = embedder
        self._skill_docs_path = Path(skill_docs_path)
        self.select_num = select_num

        # Loaded at init() time
        self._docs: list[dict] = []
        self._embeddings: list[list[float]] | None = None

    async def init(self) -> None:
        """Load skill docs and embed their summaries."""
        self._docs = self._load_docs()
        log.info("Loaded {num_docs} skill docs from {path}", num_docs=len(self._docs), path=str(self._skill_docs_path))

        if self._embedder is not None:
            try:
                summaries = [d["summary"] for d in self._docs]
                result = await self._embedder.embed_documents(summaries)
                self._embeddings = [list(emb) for emb in result.embeddings]
                log.info("Embedded {num_docs} skill docs", num_docs=len(self._embeddings))
            except Exception:
                log.warn("Failed to embed skill docs, falling back to word overlap", _exc_info=True)
                self._embeddings = None
        else:
            log.info("No embedder — using word overlap fallback")

    def _load_docs(self) -> list[dict]:
        """Load skill_docs.json from disk."""
        if not self._skill_docs_path.exists():
            log.warn("skill_docs.json not found at {path}", path=str(self._skill_docs_path))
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
        if self._embeddings is not None and self._embedder is not None:
            try:
                result = await self._embedder.embed_query(query)
                query_embedding = list(result.embeddings[0])
                return [
                    (i, cosine_similarity(query_embedding, emb))
                    for i, emb in enumerate(self._embeddings)
                ]
            except Exception:
                log.warn("Embedding query failed, falling back to word overlap", _exc_info=True)

        # Fallback: word overlap on summaries
        return [
            (i, word_overlap_score(query, d["summary"]))
            for i, d in enumerate(self._docs)
        ]
