"""Tests for similarity utilities."""

import math

import pytest

from mindcraft_brain.embeddings.similarity import (
    _get_words,
    cosine_similarity,
    word_overlap_score,
)


# --- cosine_similarity ---


def test_cosine_identical_vectors():
    v = [1.0, 2.0, 3.0]
    assert cosine_similarity(v, v) == pytest.approx(1.0)


def test_cosine_orthogonal_vectors():
    a = [1.0, 0.0]
    b = [0.0, 1.0]
    assert cosine_similarity(a, b) == pytest.approx(0.0)


def test_cosine_opposite_vectors():
    a = [1.0, 2.0, 3.0]
    b = [-1.0, -2.0, -3.0]
    assert cosine_similarity(a, b) == pytest.approx(-1.0)


def test_cosine_zero_vector_returns_zero():
    a = [0.0, 0.0, 0.0]
    b = [1.0, 2.0, 3.0]
    assert cosine_similarity(a, b) == 0.0
    assert cosine_similarity(b, a) == 0.0


def test_cosine_both_zero_vectors():
    a = [0.0, 0.0]
    b = [0.0, 0.0]
    assert cosine_similarity(a, b) == 0.0


def test_cosine_mismatched_lengths_raises():
    with pytest.raises(ValueError, match="length mismatch"):
        cosine_similarity([1.0, 2.0], [1.0, 2.0, 3.0])


def test_cosine_known_value():
    """45 degrees: cos(45) ≈ 0.7071."""
    a = [1.0, 0.0]
    b = [1.0, 1.0]
    expected = 1.0 / math.sqrt(2)
    assert cosine_similarity(a, b) == pytest.approx(expected, abs=1e-6)


# --- word_overlap_score ---


def test_word_overlap_identical():
    assert word_overlap_score("hello world", "hello world") == pytest.approx(1.0)


def test_word_overlap_disjoint():
    assert word_overlap_score("hello world", "foo bar") == pytest.approx(0.0)


def test_word_overlap_partial():
    # "hello" in common, union = {"hello", "world", "foo"} = 3
    assert word_overlap_score("hello world", "hello foo") == pytest.approx(1.0 / 3.0)


def test_word_overlap_empty_first():
    assert word_overlap_score("", "hello") == 0.0


def test_word_overlap_empty_second():
    assert word_overlap_score("hello", "") == 0.0


def test_word_overlap_both_empty():
    assert word_overlap_score("", "") == 0.0


def test_word_overlap_ignores_punctuation():
    assert word_overlap_score("hello, world!", "hello world") == pytest.approx(1.0)


# --- _get_words ---


def test_get_words_basic():
    assert _get_words("Hello World") == ["hello", "world"]


def test_get_words_strips_punctuation():
    assert _get_words("craft_recipe(bot, 'stone')") == ["craftrecipebot", "stone"]


def test_get_words_empty():
    assert _get_words("") == []


def test_get_words_numbers_stripped():
    assert _get_words("item123 count") == ["item", "count"]
