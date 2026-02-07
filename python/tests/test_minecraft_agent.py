"""Tests for MinecraftAgent."""

import asyncio
import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic_ai.models.test import TestModel

from mindcraft_brain.agent.minecraft_agent import (
    TOOL_USE_SYSTEM_TEMPLATE,
    MinecraftAgent,
    _run_used_tools,
    messages_to_chat_dicts,
)
from mindcraft_brain.history.conversation import ConversationHistory
from mindcraft_brain.tools.commands import ALL_COMMANDS

# Use PydanticAI TestModel to avoid needing real API keys
TEST_MODEL = TestModel()


@pytest.fixture
def mock_bridge():
    bridge = MagicMock()
    bridge.sio = MagicMock()
    bridge.sio.emit = AsyncMock()
    bridge.send_chat_output = AsyncMock()
    bridge._pending_execute_commands = {}
    bridge._pending_build_prompts = {}
    return bridge


@pytest.fixture
def tmp_bots_dir(tmp_path):
    return str(tmp_path / "bots")


def _make_agent(mock_bridge, tmp_bots_dir=None, **kwargs):
    """Create a MinecraftAgent using TestModel to avoid API key issues."""
    agent = MinecraftAgent.__new__(MinecraftAgent)
    agent.bridge = mock_bridge
    agent.agent_name = kwargs.get("agent_name", "andy")
    agent.model = "test"

    from mindcraft_brain.tools.commands import ALL_COMMANDS
    from mindcraft_brain.tools.tool_builder import build_tools, filter_commands

    blocked = kwargs.get("blocked_commands")
    available = filter_commands(ALL_COMMANDS, blocked)
    agent.tools = build_tools(available, agent._execute_command)

    from pydantic_ai import Agent
    agent.agent = Agent(TEST_MODEL, tools=agent.tools)

    bots_dir = tmp_bots_dir or "./bots"
    agent.conversation = ConversationHistory(
        agent.agent_name, TEST_MODEL, bots_dir
    )

    from mindcraft_brain.history.memory_bank import MemoryBank
    agent.memory_bank = MemoryBank()

    agent._system_prompt = ""
    agent.goal = None
    agent._self_prompt_task = None
    agent._self_prompt_active = False
    agent._deadline = None
    return agent


def test_agent_creates_tools(mock_bridge):
    agent = _make_agent(mock_bridge)
    assert len(agent.tools) == len(ALL_COMMANDS)


def test_agent_filters_blocked_commands(mock_bridge):
    agent = _make_agent(mock_bridge, blocked_commands=["newAction", "stop"])
    assert len(agent.tools) == len(ALL_COMMANDS) - 2
    tool_names = {t.name for t in agent.tools}
    assert "newAction" not in tool_names
    assert "stop" not in tool_names


def test_agent_has_persistent_history(mock_bridge):
    agent = _make_agent(mock_bridge)
    assert agent.conversation.messages == []


def test_agent_default_system_prompt_empty(mock_bridge):
    agent = _make_agent(mock_bridge)
    assert agent._system_prompt == ""


def test_messages_to_chat_dicts_empty():
    assert messages_to_chat_dicts([]) == []


def test_run_used_tools_no_tools():
    """Test _run_used_tools with a mock result that has no tool calls."""
    from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart

    mock_result = MagicMock()
    mock_result.all_messages.return_value = [
        ModelRequest(parts=[UserPromptPart(content="hello")]),
        ModelResponse(parts=[TextPart(content="hi there")]),
    ]
    assert _run_used_tools(mock_result) is False


def test_run_used_tools_with_tools():
    """Test _run_used_tools with a mock result that includes tool calls."""
    from pydantic_ai.messages import ModelResponse, TextPart

    mock_part = MagicMock()
    mock_part.tool_name = "goToPlayer"

    mock_result = MagicMock()
    mock_result.all_messages.return_value = [
        ModelResponse(parts=[mock_part]),
    ]
    assert _run_used_tools(mock_result) is True


@pytest.mark.asyncio
async def test_execute_command_sends_to_bridge(mock_bridge):
    agent = _make_agent(mock_bridge)

    # Simulate the future being resolved immediately
    async def fake_emit(event, data):
        if event == "brain-execute-command":
            req_id = data["id"]
            future = agent.bridge._pending_execute_commands.get(req_id)
            if future and not future.done():
                future.set_result("Block placed.")

    mock_bridge.sio.emit = fake_emit

    result = await agent._execute_command("placeHere", '!placeHere("stone")')
    assert result == "Block placed."


@pytest.mark.asyncio
async def test_request_build_prompt(mock_bridge):
    agent = _make_agent(mock_bridge)

    async def fake_emit(event, data):
        if event == "brain-build-prompt":
            req_id = data["id"]
            future = agent.bridge._pending_build_prompts.get(req_id)
            if future and not future.done():
                future.set_result("You are a helpful Minecraft bot.")

    mock_bridge.sio.emit = fake_emit

    prompt = await agent._request_build_prompt()
    assert prompt == "You are a helpful Minecraft bot."


@pytest.mark.asyncio
async def test_request_build_prompt_sends_template(mock_bridge):
    """Verify _request_build_prompt includes a template with $MEMORY pre-replaced."""
    agent = _make_agent(mock_bridge)
    agent.conversation.memory = "I found diamonds"
    emitted_data = {}

    async def capture_emit(event, data):
        if event == "brain-build-prompt":
            emitted_data.update(data)
            req_id = data["id"]
            future = agent.bridge._pending_build_prompts.get(req_id)
            if future and not future.done():
                future.set_result("Built prompt")

    mock_bridge.sio.emit = capture_emit

    await agent._request_build_prompt()

    # Template field must be present
    assert "template" in emitted_data
    template = emitted_data["template"]

    # Must include game-state variables (JS will fill these)
    assert "$NAME" in template
    assert "$STATS" in template
    assert "$INVENTORY" in template

    # $MEMORY should be pre-replaced with the actual memory
    assert "$MEMORY" not in template
    assert "I found diamonds" in template

    # Must NOT include old command-docs/examples variables
    assert "$COMMAND_DOCS" not in template
    assert "$EXAMPLES" not in template

    # Must NOT contain old !commandName syntax
    assert "!commandName" not in template


def test_tool_use_template_no_bang_syntax():
    """The TOOL_USE_SYSTEM_TEMPLATE must not use !commandName syntax."""
    assert "!commandName" not in TOOL_USE_SYSTEM_TEMPLATE
    assert "$COMMAND_DOCS" not in TOOL_USE_SYSTEM_TEMPLATE
    assert "$EXAMPLES" not in TOOL_USE_SYSTEM_TEMPLATE
    assert "calling tools" in TOOL_USE_SYSTEM_TEMPLATE


def test_self_prompt_text_no_bang_syntax():
    """Self-prompt strings in the module must not reference !commandName."""
    import inspect
    source = inspect.getsource(MinecraftAgent)
    assert "!commandName" not in source
    assert "call a tool" in source
