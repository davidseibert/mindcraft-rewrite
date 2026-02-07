"""Tests for ConversationHistory."""

from __future__ import annotations

import json
import os

import pytest
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.test import TestModel

from mindcraft_brain.history.conversation import (
    ConversationHistory,
    MemoryFile,
    chat_dicts_to_messages,
    messages_to_chat_dicts,
    stringify_turns,
)

TEST_MODEL = TestModel()


@pytest.fixture
def conv(tmp_path):
    """ConversationHistory with small max_messages for testing summarization."""
    return ConversationHistory(
        agent_name="andy",
        model=TEST_MODEL,
        bots_dir=str(tmp_path / "bots"),
        max_messages=8,
    )


# ------------------------------------------------------------------
# add() role mapping
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_add_user_message(conv):
    await conv.add("steve", "hello bot")
    assert len(conv.messages) == 1
    msg = conv.messages[0]
    assert isinstance(msg, ModelRequest)
    assert msg.parts[0].content == "steve: hello bot"


@pytest.mark.asyncio
async def test_add_system_message(conv):
    await conv.add("system", "world loaded")
    assert len(conv.messages) == 1
    msg = conv.messages[0]
    assert isinstance(msg, ModelRequest)
    assert msg.parts[0].content == "SYSTEM: world loaded"


@pytest.mark.asyncio
async def test_add_assistant_message(conv):
    await conv.add("andy", "hi there!")
    assert len(conv.messages) == 1
    msg = conv.messages[0]
    assert isinstance(msg, ModelResponse)
    assert msg.parts[0].content == "hi there!"


# ------------------------------------------------------------------
# Summarization
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_summarize_triggers_at_max_messages(conv):
    """When messages reach max_messages, summarization trims them."""
    conv.max_messages = 6
    for i in range(6):
        # Alternate user/assistant so we don't hit the leading-assistant edge case
        if i % 2 == 0:
            await conv.add("steve", f"msg {i}")
        else:
            await conv.add("andy", f"reply {i}")

    # After summarization, messages should be fewer than 6
    assert len(conv.messages) < 6
    # Memory should have been set (TestModel returns something)
    assert isinstance(conv.memory, str)


@pytest.mark.asyncio
async def test_summarize_removes_leading_assistant(conv):
    """Leading assistant messages in remainder get moved to chunk."""
    conv.max_messages = 4
    # Fill: user, assistant, assistant, user  (4 msgs → triggers summarize)
    await conv.add("steve", "hello")
    await conv.add("andy", "hi")
    await conv.add("andy", "what's up")
    # The 4th message triggers summarization (max_messages=4)
    await conv.add("steve", "build a house")

    # After summarization the remaining messages should not start with assistant
    if conv.messages:
        assert not isinstance(conv.messages[0], ModelResponse)


@pytest.mark.asyncio
async def test_memory_truncation(conv):
    """Memory gets truncated to 500 chars + suffix."""
    conv.memory = ""

    # Manually call _summarize_memories with a chunk
    chunk = [
        ModelRequest(parts=[UserPromptPart(content="a" * 100)]),
    ]

    # The TestModel will return its default response — patch the summary agent
    # to return a long string
    original_run = conv._summary_agent.run

    class FakeLongResult:
        output = "x" * 600

    async def fake_run(prompt):
        return FakeLongResult()

    conv._summary_agent.run = fake_run
    await conv._summarize_memories(chunk)
    conv._summary_agent.run = original_run

    assert len(conv.memory) > 500
    assert "Memory truncated" in conv.memory


# ------------------------------------------------------------------
# update_from_result
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_update_from_result(conv):
    """update_from_result replaces messages and triggers summarization if needed."""
    conv.max_messages = 4
    new_msgs = [
        ModelRequest(parts=[UserPromptPart(content="a")]),
        ModelResponse(parts=[TextPart(content="b")]),
        ModelRequest(parts=[UserPromptPart(content="c")]),
        ModelResponse(parts=[TextPart(content="d")]),
    ]
    await conv.update_from_result(new_msgs)
    # Should have triggered summarization (4 >= max_messages=4)
    assert len(conv.messages) < 4


# ------------------------------------------------------------------
# Persistence
# ------------------------------------------------------------------


def test_save_load_roundtrip(conv, tmp_path):
    """Save then load, verify memory + turns survive."""
    conv.memory = "I like diamonds"
    conv.messages = [
        ModelRequest(parts=[UserPromptPart(content="steve: hello")]),
        ModelResponse(parts=[TextPart(content="hi there")]),
    ]
    conv.save()

    conv2 = ConversationHistory(
        agent_name="andy",
        model=TEST_MODEL,
        bots_dir=str(tmp_path / "bots"),
    )
    data = conv2.load()
    assert data is not None
    assert data.memory == "I like diamonds"
    assert len(data.turns) == 2
    assert conv2.memory == "I like diamonds"
    assert len(conv2.messages) == 2


def test_save_format_backward_compatible(conv, tmp_path):
    """Read raw JSON after save, verify keys match JS format."""
    conv.memory = "test memory"
    conv.messages = [
        ModelRequest(parts=[UserPromptPart(content="steve: hi")]),
    ]
    conv.save(self_prompting_state=1, self_prompt="build a house")

    with open(conv._memory_fp) as f:
        raw = json.load(f)

    assert set(raw.keys()) == {
        "memory",
        "turns",
        "self_prompting_state",
        "self_prompt",
        "taskStart",
        "last_sender",
    }
    assert raw["memory"] == "test memory"
    assert raw["self_prompting_state"] == 1
    assert raw["self_prompt"] == "build a house"


def test_load_nonexistent_file(conv):
    """Returns None when memory.json doesn't exist."""
    result = conv.load()
    assert result is None


def test_clear(conv):
    """Resets both memory and messages."""
    conv.memory = "something"
    conv.messages = [ModelResponse(parts=[TextPart(content="hi")])]
    conv.clear()
    assert conv.memory == ""
    assert conv.messages == []


# ------------------------------------------------------------------
# Module-level helpers
# ------------------------------------------------------------------


def test_messages_to_chat_dicts():
    msgs = [
        ModelRequest(parts=[UserPromptPart(content="SYSTEM: world loaded")]),
        ModelRequest(parts=[UserPromptPart(content="steve: hello")]),
        ModelResponse(parts=[TextPart(content="hi there")]),
    ]
    result = messages_to_chat_dicts(msgs)
    assert result == [
        {"role": "system", "content": "world loaded"},
        {"role": "user", "content": "steve: hello"},
        {"role": "assistant", "content": "hi there"},
    ]


def test_messages_to_chat_dicts_with_tools():
    """Tool calls and returns are included in output."""
    msgs = [
        ModelResponse(parts=[
            TextPart(content="Let me check"),
            ToolCallPart(tool_name="goToPlayer", args={"name": "steve"}, tool_call_id="t1"),
        ]),
        ModelRequest(parts=[
            ToolReturnPart(tool_name="goToPlayer", content="Arrived at steve", tool_call_id="t1"),
        ]),
    ]
    result = messages_to_chat_dicts(msgs)
    assert len(result) == 2
    assert "[Called tool: goToPlayer" in result[0]["content"]
    assert result[0]["role"] == "assistant"
    assert "[Tool goToPlayer returned:" in result[1]["content"]
    assert result[1]["role"] == "system"


def test_chat_dicts_to_messages():
    turns = [
        {"role": "system", "content": "world loaded"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
    msgs = chat_dicts_to_messages(turns)
    assert len(msgs) == 3
    # system → ModelRequest with SYSTEM: prefix
    assert isinstance(msgs[0], ModelRequest)
    assert msgs[0].parts[0].content == "SYSTEM: world loaded"
    # user → ModelRequest
    assert isinstance(msgs[1], ModelRequest)
    assert msgs[1].parts[0].content == "hello"
    # assistant → ModelResponse
    assert isinstance(msgs[2], ModelResponse)
    assert msgs[2].parts[0].content == "hi"


def test_stringify_turns():
    turns = [
        {"role": "user", "content": "steve: hello"},
        {"role": "assistant", "content": "hi there!"},
        {"role": "system", "content": "mob nearby"},
    ]
    result = stringify_turns(turns)
    assert "User input: steve: hello" in result
    assert "Your output:\nhi there!" in result
    assert "System output: mob nearby" in result


def test_messages_to_chat_dicts_empty():
    assert messages_to_chat_dicts([]) == []


def test_chat_dicts_to_messages_empty():
    assert chat_dicts_to_messages([]) == []
