"""Pure Python similarity utilities (no numpy dependency)."""

from __future__ import annotations

import math
import re


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors.

    Returns 0.0 if either vector has zero magnitude.
    """
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} vs {len(b)}")

    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))

    if mag_a == 0.0 or mag_b == 0.0:
        return 0.0

    return dot / (mag_a * mag_b)


def _get_words(text: str) -> list[str]:
    """Extract lowercased alphabetic words from text."""
    # Strip non-alpha characters, lowercase, split on whitespace
    cleaned = re.sub(r"[^a-zA-Z\s]", "", text)
    return [w for w in cleaned.lower().split() if w]


def word_overlap_score(text1: str, text2: str) -> float:
    """Compute Jaccard similarity on word sets."""
    words1 = set(_get_words(text1))
    words2 = set(_get_words(text2))

    if not words1 or not words2:
        return 0.0

    intersection = words1 & words2
    union = words1 | words2

    return len(intersection) / len(union)
