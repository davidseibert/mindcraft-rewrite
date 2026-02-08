"""Unit tests for PydanticAIBrain._build_messages() — no LLM calls needed."""

from __future__ import annotations

from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart

from mindcraft_brain.brain.pydantic_brain import PydanticAIBrain
from mindcraft_brain.models.protocol import ChatMessage


def test_simple_user_message():
    """Single user message → extracted as user_prompt, empty history."""
    history = [ChatMessage(role="user", content="Hello!")]
    user_prompt, messages = PydanticAIBrain._build_messages(history)

    assert user_prompt == "Hello!"
    assert messages == []


def test_user_assistant_exchange():
    """User/assistant exchange → ModelRequest/ModelResponse, last user extracted."""
    history = [
        ChatMessage(role="user", content="Hi"),
        ChatMessage(role="assistant", content="Hello there!"),
        ChatMessage(role="user", content="What can you do?"),
    ]
    user_prompt, messages = PydanticAIBrain._build_messages(history)

    assert user_prompt == "What can you do?"
    assert len(messages) == 2

    # First is a ModelRequest with user content
    assert isinstance(messages[0], ModelRequest)
    assert len(messages[0].parts) == 1
    assert isinstance(messages[0].parts[0], UserPromptPart)
    assert messages[0].parts[0].content == "Hi"

    # Second is a ModelResponse with text
    assert isinstance(messages[1], ModelResponse)
    assert len(messages[1].parts) == 1
    assert isinstance(messages[1].parts[0], TextPart)
    assert messages[1].parts[0].content == "Hello there!"


def test_system_role_prefixed():
    """System messages get 'SYSTEM: ' prefix and become UserPromptPart."""
    history = [
        ChatMessage(role="system", content="You are a bot."),
        ChatMessage(role="user", content="Hi"),
    ]
    user_prompt, messages = PydanticAIBrain._build_messages(history)

    assert user_prompt == "Hi"
    assert len(messages) == 1
    assert isinstance(messages[0], ModelRequest)
    assert messages[0].parts[0].content == "SYSTEM: You are a bot."


def test_empty_history():
    """Empty history → empty user_prompt and empty messages."""
    user_prompt, messages = PydanticAIBrain._build_messages([])

    assert user_prompt == ""
    assert messages == []


def test_assistant_at_end():
    """If last message is assistant, user_prompt is empty, all in history."""
    history = [
        ChatMessage(role="user", content="Hi"),
        ChatMessage(role="assistant", content="Hello!"),
    ]
    user_prompt, messages = PydanticAIBrain._build_messages(history)

    # Last message is assistant (ModelResponse), so no extraction
    assert user_prompt == ""
    assert len(messages) == 2


def test_multiple_system_messages():
    """Multiple system messages all get SYSTEM: prefix."""
    history = [
        ChatMessage(role="system", content="Rule 1"),
        ChatMessage(role="system", content="Rule 2"),
        ChatMessage(role="user", content="Go"),
    ]
    user_prompt, messages = PydanticAIBrain._build_messages(history)

    assert user_prompt == "Go"
    assert len(messages) == 2
    assert messages[0].parts[0].content == "SYSTEM: Rule 1"
    assert messages[1].parts[0].content == "SYSTEM: Rule 2"
