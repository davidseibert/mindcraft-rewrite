"""Tests for SkillLibrary."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from mindcraft_brain.embeddings.skill_library import (
    ALWAYS_SHOW_SKILLS,
    HEADER,
    SkillLibrary,
)


SAMPLE_DOCS = [
    {
        "name": "skills.craftRecipe",
        "doc": "skills.craftRecipe\nCraft the given item.",
        "summary": "skills.craftRecipe\nCraft the given item.",
    },
    {
        "name": "skills.placeBlock",
        "doc": "skills.placeBlock\nPlace a block at the position.",
        "summary": "skills.placeBlock\nPlace a block.",
    },
    {
        "name": "skills.wait",
        "doc": "skills.wait\nWait for milliseconds.",
        "summary": "skills.wait\nWait for milliseconds.",
    },
    {
        "name": "skills.breakBlockAt",
        "doc": "skills.breakBlockAt\nBreak the block at position.",
        "summary": "skills.breakBlockAt\nBreak the block.",
    },
    {
        "name": "skills.attackNearest",
        "doc": "skills.attackNearest\nAttack nearest mob.",
        "summary": "skills.attackNearest\nAttack nearest mob.",
    },
    {
        "name": "world.getPosition",
        "doc": "world.getPosition\nGet the bot position.",
        "summary": "world.getPosition\nGet the bot position.",
    },
]


@pytest.fixture
def docs_file(tmp_path) -> Path:
    p = tmp_path / "skill_docs.json"
    p.write_text(json.dumps(SAMPLE_DOCS), encoding="utf-8")
    return p


def _make_embedding_service(embeddings: list[list[float]] | None = None):
    """Create a mock EmbeddingService."""
    svc = MagicMock()
    svc.is_available = embeddings is not None

    if embeddings is not None:
        svc.embed_batch = AsyncMock(return_value=embeddings)
        # embed returns a vector that's most similar to the first doc
        svc.embed = AsyncMock(return_value=embeddings[0] if embeddings else [])
    else:
        svc.embed_batch = AsyncMock(side_effect=RuntimeError("unavailable"))
        svc.embed = AsyncMock(side_effect=RuntimeError("unavailable"))

    return svc


# --- init ---


@pytest.mark.asyncio
async def test_init_loads_docs(docs_file):
    lib = SkillLibrary(skill_docs_path=docs_file)
    await lib.init()
    assert len(lib._docs) == len(SAMPLE_DOCS)


@pytest.mark.asyncio
async def test_init_embeds_docs(docs_file):
    embeddings = [[float(i)] * 3 for i in range(len(SAMPLE_DOCS))]
    svc = _make_embedding_service(embeddings)
    lib = SkillLibrary(embedding_service=svc, skill_docs_path=docs_file)
    await lib.init()
    assert lib._embeddings == embeddings
    svc.embed_batch.assert_called_once()


@pytest.mark.asyncio
async def test_init_fallback_on_embed_failure(docs_file):
    svc = MagicMock()
    svc.is_available = True
    svc.embed_batch = AsyncMock(side_effect=RuntimeError("API error"))
    lib = SkillLibrary(embedding_service=svc, skill_docs_path=docs_file)
    await lib.init()
    assert lib._embeddings is None  # Fell back gracefully
    assert len(lib._docs) == len(SAMPLE_DOCS)


@pytest.mark.asyncio
async def test_init_missing_file(tmp_path):
    lib = SkillLibrary(skill_docs_path=tmp_path / "nonexistent.json")
    await lib.init()
    assert lib._docs == []


# --- get_relevant ---


@pytest.mark.asyncio
async def test_get_relevant_with_embeddings(docs_file):
    """With embeddings, top-N docs are returned by cosine similarity."""
    # Make embeddings where doc 0 (craftRecipe) is closest to query
    embeddings = [
        [1.0, 0.0, 0.0],  # craftRecipe — close to query
        [0.5, 0.5, 0.0],  # placeBlock (always show)
        [0.3, 0.3, 0.3],  # wait (always show)
        [0.2, 0.2, 0.5],  # breakBlockAt (always show)
        [0.0, 1.0, 0.0],  # attackNearest
        [0.0, 0.0, 1.0],  # getPosition
    ]
    svc = _make_embedding_service(embeddings)
    # Query embedding is same as doc 0 → doc 0 has highest similarity
    svc.embed = AsyncMock(return_value=[1.0, 0.0, 0.0])

    lib = SkillLibrary(embedding_service=svc, skill_docs_path=docs_file, select_num=2)
    await lib.init()

    result = await lib.get_relevant("craft a recipe")
    assert HEADER in result
    assert "skills.craftRecipe" in result
    # Always-show docs should be present
    assert "skills.placeBlock" in result
    assert "skills.wait" in result
    assert "skills.breakBlockAt" in result


@pytest.mark.asyncio
async def test_get_relevant_word_overlap_fallback(docs_file):
    """Without embeddings, word overlap is used."""
    lib = SkillLibrary(skill_docs_path=docs_file, select_num=2)
    await lib.init()

    result = await lib.get_relevant("attack nearest mob")
    assert HEADER in result
    # attackNearest should rank high due to word overlap
    assert "skills.attackNearest" in result
    # Always-show docs
    assert "skills.placeBlock" in result


@pytest.mark.asyncio
async def test_get_relevant_always_show_included(docs_file):
    """Always-show skills are included even if not in top-N."""
    lib = SkillLibrary(skill_docs_path=docs_file, select_num=1)
    await lib.init()

    result = await lib.get_relevant("something irrelevant xyz")
    for skill in ALWAYS_SHOW_SKILLS:
        assert skill in result, f"{skill} should always be shown"


@pytest.mark.asyncio
async def test_get_relevant_select_all(docs_file):
    """select_num=-1 returns all docs."""
    lib = SkillLibrary(skill_docs_path=docs_file)
    await lib.init()

    result = await lib.get_relevant("anything", select_num=-1)
    for doc in SAMPLE_DOCS:
        assert doc["name"] in result


@pytest.mark.asyncio
async def test_get_relevant_empty_query(docs_file):
    """Empty query still returns always-show docs."""
    lib = SkillLibrary(skill_docs_path=docs_file, select_num=1)
    await lib.init()

    result = await lib.get_relevant("")
    for skill in ALWAYS_SHOW_SKILLS:
        assert skill in result


@pytest.mark.asyncio
async def test_get_relevant_no_docs(tmp_path):
    """Empty library returns empty string."""
    lib = SkillLibrary(skill_docs_path=tmp_path / "nonexistent.json")
    await lib.init()

    result = await lib.get_relevant("craft")
    assert result == ""


@pytest.mark.asyncio
async def test_output_format_has_header(docs_file):
    """Output starts with the expected header."""
    lib = SkillLibrary(skill_docs_path=docs_file, select_num=1)
    await lib.init()

    result = await lib.get_relevant("craft")
    assert result.startswith(HEADER)


@pytest.mark.asyncio
async def test_get_relevant_embedding_query_fails_gracefully(docs_file):
    """If embed() fails at query time, falls back to word overlap."""
    embeddings = [[float(i)] * 3 for i in range(len(SAMPLE_DOCS))]
    svc = _make_embedding_service(embeddings)
    lib = SkillLibrary(embedding_service=svc, skill_docs_path=docs_file, select_num=2)
    await lib.init()

    # Now make embed() fail at query time
    svc.embed = AsyncMock(side_effect=RuntimeError("API down"))

    result = await lib.get_relevant("attack mob")
    # Should still work via fallback
    assert HEADER in result
