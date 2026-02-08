"""Tests for the bot_responder module."""

from unittest.mock import AsyncMock, patch

import pytest

from mindcraft_brain.conversation.bot_responder import (
    BOT_RESPONDER_TEMPLATE,
    should_respond_to_bot,
)


def test_template_has_required_placeholders():
    assert "$NAME" in BOT_RESPONDER_TEMPLATE
    assert "$ACTION" in BOT_RESPONDER_TEMPLATE
    assert "$TO_SUMMARIZE" in BOT_RESPONDER_TEMPLATE


def test_template_has_examples():
    assert "ignore" in BOT_RESPONDER_TEMPLATE
    assert "respond" in BOT_RESPONDER_TEMPLATE


@pytest.mark.asyncio
async def test_should_respond_returns_true():
    """When LLM outputs 'respond', function returns True."""
    mock_result = AsyncMock()
    mock_result.output = "respond"

    with patch("mindcraft_brain.conversation.bot_responder.Agent") as MockAgent:
        mock_agent_instance = MockAgent.return_value
        mock_agent_instance.run = AsyncMock(return_value=mock_result)

        result = await should_respond_to_bot(
            "test-model", "andy", "collecting dirt", "Come help me!"
        )
        assert result is True


@pytest.mark.asyncio
async def test_should_respond_returns_false():
    """When LLM outputs 'ignore', function returns False."""
    mock_result = AsyncMock()
    mock_result.output = "ignore"

    with patch("mindcraft_brain.conversation.bot_responder.Agent") as MockAgent:
        mock_agent_instance = MockAgent.return_value
        mock_agent_instance.run = AsyncMock(return_value=mock_result)

        result = await should_respond_to_bot(
            "test-model", "andy", "building a house", "What biome?"
        )
        assert result is False


@pytest.mark.asyncio
async def test_should_respond_strips_and_lowercases():
    """Function handles whitespace and casing."""
    mock_result = AsyncMock()
    mock_result.output = "  Respond  \n"

    with patch("mindcraft_brain.conversation.bot_responder.Agent") as MockAgent:
        mock_agent_instance = MockAgent.return_value
        mock_agent_instance.run = AsyncMock(return_value=mock_result)

        result = await should_respond_to_bot(
            "test-model", "andy", "idle", "hello"
        )
        assert result is True


@pytest.mark.asyncio
async def test_should_respond_defaults_true_on_error():
    """On LLM error, defaults to True (respond)."""
    with patch("mindcraft_brain.conversation.bot_responder.Agent") as MockAgent:
        mock_agent_instance = MockAgent.return_value
        mock_agent_instance.run = AsyncMock(side_effect=Exception("API error"))

        result = await should_respond_to_bot(
            "test-model", "andy", "idle", "hello"
        )
        assert result is True
