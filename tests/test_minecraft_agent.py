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
)
from mindcraft_brain.history.conversation import ConversationHistory, messages_to_chat_dicts
from mindcraft_brain.models.state import (
    ActionState,
    AgentFullState,
    Equipment,
    GameplayState,
    InventoryState,
    ModesState,
    NearbyState,
    Position,
    SurroundingsState,
)
from mindcraft_brain.tools.commands import ALL_COMMANDS
from mindcraft_brain.tools.focus import (
    DEFAULT_FOCUS,
    FOCUS_AREAS,
    build_all_focused_tool_sets,
    get_tools_for_focus,
    make_set_focus_tool,
)

# Use PydanticAI TestModel to avoid needing real API keys
TEST_MODEL = TestModel()


def _make_full_state(name: str = "andy") -> AgentFullState:
    """Build a realistic AgentFullState for tests."""
    return AgentFullState(
        name=name,
        gameplay=GameplayState(
            position=Position(x=10.5, y=64.0, z=-20.25),
            dimension="overworld",
            gamemode="survival",
            health=18,
            hunger=15,
            biome="plains",
            weather="Clear",
            timeOfDay=3000,
            timeLabel="Morning",
        ),
        action=ActionState(current="Idle", isIdle=True),
        surroundings=SurroundingsState(
            below="dirt", legs="air", head="air", firstBlockAboveHead="stone",
        ),
        inventory=InventoryState(
            counts={"oak_log": 5},
            stacksUsed=1,
            totalSlots=36,
            equipment=Equipment(),
        ),
        nearby=NearbyState(
            humanPlayers=["steve"],
            botPlayers=[],
            entityTypes=["zombie"],
            blockTypes=["dirt", "stone"],
            entityCounts={"zombie": 2},
        ),
        modes=ModesState(summary="(Modes: survival_instinct: ON)"),
    )


@pytest.fixture
def mock_bridge():
    bridge = MagicMock()
    bridge.sio = MagicMock()
    bridge.sio.emit = AsyncMock()
    bridge.send_chat_output = AsyncMock()
    bridge._pending_execute_commands = {}
    bridge.agent_states = {"andy": _make_full_state("andy")}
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
    agent.skill_library = kwargs.get("skill_library")

    blocked = kwargs.get("blocked_commands")
    initial_focus = kwargs.get("initial_focus", DEFAULT_FOCUS)

    # All Python-native tools removed from ALL_COMMANDS — no filtering needed
    commands_for_tools = list(ALL_COMMANDS)

    # Build focus-based tools
    agent._current_focus = initial_focus
    agent._focused_tools = build_all_focused_tool_sets(
        commands_for_tools, agent._execute_command, blocked
    )
    agent._set_focus_tool = make_set_focus_tool(agent)

    # Code generation
    agent.code_generator = None
    if kwargs.get("allow_insecure_coding"):
        from mindcraft_brain.codegen.code_generator import CodeGenerator
        agent.code_generator = CodeGenerator(
            bridge=mock_bridge, model="test", agent_name=agent.agent_name,
            skill_library=agent.skill_library,
        )
        new_action_tool = agent._make_new_action_tool()
        agent._focused_tools["control"] = agent._focused_tools["control"] + [new_action_tool]

    # Memory tools — Python-native, added to gather focus
    memory_tools = agent._make_memory_tools()
    agent._focused_tools["gather"] = agent._focused_tools["gather"] + memory_tools

    # Goal + clearChat tools — Python-native, added to control focus
    goal_tool = agent._make_goal_tool()
    clear_chat_tool = agent._make_clear_chat_tool()
    agent._focused_tools["control"] = agent._focused_tools["control"] + [goal_tool, clear_chat_tool]

    # Wiki search — native Python tool added to craft focus
    wiki_tool = agent._make_search_wiki_tool()
    agent._focused_tools["craft"] = agent._focused_tools["craft"] + [wiki_tool]

    from pydantic_ai import Agent
    agent.agent = Agent(TEST_MODEL)

    bots_dir = tmp_bots_dir or "./bots"
    agent.conversation = ConversationHistory(
        agent.agent_name, TEST_MODEL, bots_dir
    )

    from mindcraft_brain.history.memory_bank import MemoryBank
    agent.memory_bank = MemoryBank()

    agent._command_lock = asyncio.Lock()
    agent._system_prompt = ""
    agent.goal = None
    agent._self_prompt_task = None
    agent._self_prompt_active = False
    agent._self_prompt_paused = False
    agent._deadline = None

    # ConversationManager
    from mindcraft_brain.conversation.manager import ConversationManager
    agent.convo_manager = ConversationManager(
        bridge=mock_bridge,
        agent_name=agent.agent_name,
        model="test",
        command_lock=agent._command_lock,
        handle_message_fn=agent._handle_message_for_convo,
        pause_self_prompter_fn=agent.pause_self_prompting,
        resume_self_prompter_fn=agent._resume_self_prompting,
        is_self_prompter_paused_fn=lambda: agent._self_prompt_paused,
    )

    # Build conversation tools and add to converse focus
    convo_tools = agent._make_conversation_tools()
    agent._focused_tools["converse"] = agent._focused_tools["converse"] + convo_tools

    # endGoal native tool
    agent._end_goal_tool = agent._make_end_goal_tool()

    return agent


def test_agent_creates_focused_tools(mock_bridge):
    """Agent creates tool sets for each focus area, not all 55 at once."""
    agent = _make_agent(mock_bridge)
    # Should have one tool set per focus area
    assert set(agent._focused_tools.keys()) == set(FOCUS_AREAS.keys())
    # Default focus should have fewer tools than ALL_COMMANDS
    default_tools = agent._focused_tools[DEFAULT_FOCUS]
    assert len(default_tools) < len(ALL_COMMANDS)


def test_agent_default_focus(mock_bridge):
    """Agent defaults to the DEFAULT_FOCUS."""
    agent = _make_agent(mock_bridge)
    assert agent._current_focus == DEFAULT_FOCUS


def test_agent_custom_initial_focus(mock_bridge):
    """Agent can be initialized with a custom focus."""
    agent = _make_agent(mock_bridge, initial_focus="craft")
    assert agent._current_focus == "craft"


def test_agent_get_current_tools_includes_set_focus(mock_bridge):
    """_get_current_tools includes the setFocus meta-tool."""
    agent = _make_agent(mock_bridge)
    tools = agent._get_current_tools()
    tool_names = {t.name for t in tools}
    assert "setFocus" in tool_names


def test_agent_get_current_tools_count(mock_bridge):
    """_get_current_tools returns focus tools + native tools + setFocus + endGoal."""
    agent = _make_agent(mock_bridge)
    tools = agent._get_current_tools()
    # For "gather" focus: command tools from focus + 3 memory native tools
    # + setFocus + endGoal = focus_commands + 5
    expected_count = len(get_tools_for_focus(DEFAULT_FOCUS)) + 5
    assert len(tools) == expected_count


def test_agent_filters_blocked_commands(mock_bridge):
    """Blocked commands are excluded from all focus areas."""
    agent = _make_agent(mock_bridge, blocked_commands=["stats", "collectBlocks"])
    for focus, tools in agent._focused_tools.items():
        tool_names = {t.name for t in tools}
        assert "stats" not in tool_names, f"stats found in focus '{focus}'"
        # collectBlocks only in focuses that include it
        if "collectBlocks" in {t.name for t in tools}:
            pytest.fail(f"collectBlocks found in focus '{focus}'")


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

    result = await agent._execute_command("placeHere", {"type": "stone"})
    assert result == "Block placed."


def test_refresh_system_prompt_from_state(mock_bridge):
    """refresh_system_prompt renders locally from bridge state."""
    agent = _make_agent(mock_bridge)
    agent.conversation.memory = "I found diamonds"

    agent.refresh_system_prompt()

    prompt = agent._system_prompt
    # Should contain rendered data from the mock state
    assert "andy" in prompt
    assert "I found diamonds" in prompt
    assert "STATS" in prompt
    assert "Health: 18 / 20" in prompt
    assert "INVENTORY" in prompt
    assert "oak_log: 5" in prompt
    # No unresolved placeholders
    assert "$NAME" not in prompt
    assert "$STATS" not in prompt
    assert "$INVENTORY" not in prompt
    assert "$MEMORY" not in prompt


def test_refresh_system_prompt_no_state(mock_bridge):
    """refresh_system_prompt keeps old prompt when no state available."""
    agent = _make_agent(mock_bridge)
    agent._system_prompt = "old prompt"
    mock_bridge.agent_states = {}  # No state

    agent.refresh_system_prompt()

    assert agent._system_prompt == "old prompt"


def test_refresh_system_prompt_includes_goal(mock_bridge):
    """refresh_system_prompt includes goal when set."""
    agent = _make_agent(mock_bridge)
    agent.goal = "mine diamonds"

    agent.refresh_system_prompt()

    assert 'YOUR CURRENT ASSIGNED GOAL: "mine diamonds"' in agent._system_prompt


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
    assert "make progress" in source


# --- Skill library integration ---


def test_agent_accepts_skill_library(mock_bridge):
    """Agent can be constructed with a skill_library parameter."""
    mock_lib = MagicMock()
    agent = _make_agent(mock_bridge)
    agent.skill_library = mock_lib
    assert agent.skill_library is mock_lib


@pytest.mark.asyncio
async def test_init_calls_skill_library_init(mock_bridge):
    """init() calls skill_library.init() when present."""
    mock_lib = MagicMock()
    mock_lib.init = AsyncMock()
    agent = _make_agent(mock_bridge)
    agent.skill_library = mock_lib

    await agent.init()
    mock_lib.init.assert_called_once()


@pytest.mark.asyncio
async def test_init_works_without_skill_library(mock_bridge):
    """init() succeeds when no skill_library is set."""
    agent = _make_agent(mock_bridge)
    agent.skill_library = None
    await agent.init()  # Should not raise


# --- Code generation integration ---


def test_agent_with_coding_has_code_generator(mock_bridge):
    """Agent with allow_insecure_coding=True creates a code_generator."""
    agent = _make_agent(mock_bridge, allow_insecure_coding=True)
    assert agent.code_generator is not None


def test_agent_without_coding_has_no_code_generator(mock_bridge):
    """Agent with allow_insecure_coding=False has no code_generator."""
    agent = _make_agent(mock_bridge)
    assert agent.code_generator is None


def test_new_action_tool_present_in_control_when_coding_enabled(mock_bridge):
    """newAction tool appears in control focus when coding is enabled."""
    agent = _make_agent(mock_bridge, allow_insecure_coding=True)
    control_tools = agent._focused_tools["control"]
    tool_names = {t.name for t in control_tools}
    assert "newAction" in tool_names


def test_new_action_tool_absent_when_coding_disabled(mock_bridge):
    """newAction tool not present in any focus when coding is disabled."""
    agent = _make_agent(mock_bridge)
    for focus, tools in agent._focused_tools.items():
        tool_names = {t.name for t in tools}
        assert "newAction" not in tool_names, f"newAction found in focus '{focus}'"


def test_new_action_not_in_command_forwarded_tools(mock_bridge):
    """newAction should not appear as a command-forwarded tool in any focus."""
    agent = _make_agent(mock_bridge)
    for focus, tools in agent._focused_tools.items():
        tool_names = {t.name for t in tools}
        assert "newAction" not in tool_names


# --- Conversation tools integration ---


def test_convo_tools_in_converse_focus(mock_bridge):
    """startConversation and endConversation tools appear in converse focus."""
    agent = _make_agent(mock_bridge)
    converse_tools = agent._focused_tools["converse"]
    tool_names = {t.name for t in converse_tools}
    assert "startConversation" in tool_names
    assert "endConversation" in tool_names


def test_convo_tools_not_in_other_focuses(mock_bridge):
    """startConversation/endConversation only appear in converse focus."""
    agent = _make_agent(mock_bridge)
    for focus, tools in agent._focused_tools.items():
        if focus == "converse":
            continue
        tool_names = {t.name for t in tools}
        assert "startConversation" not in tool_names, f"startConversation in {focus}"
        assert "endConversation" not in tool_names, f"endConversation in {focus}"


def test_agent_has_convo_manager(mock_bridge):
    """Agent creates a ConversationManager."""
    agent = _make_agent(mock_bridge)
    assert agent.convo_manager is not None


def test_agent_pause_resume_state(mock_bridge):
    """pause/resume self-prompting state flags work."""
    agent = _make_agent(mock_bridge)
    assert agent._self_prompt_paused is False


def test_end_goal_tool_always_available(mock_bridge):
    """endGoal tool appears in all focus areas."""
    agent = _make_agent(mock_bridge)
    for focus in FOCUS_AREAS:
        agent._current_focus = focus
        tools = agent._get_current_tools()
        tool_names = {t.name for t in tools}
        assert "endGoal" in tool_names, f"endGoal missing from focus '{focus}'"


@pytest.mark.asyncio
async def test_end_goal_stops_self_prompt(mock_bridge):
    """endGoal tool sets _self_prompt_active to False."""
    agent = _make_agent(mock_bridge)
    agent._self_prompt_active = True
    agent.goal = "mine diamonds"

    # Call the endGoal tool's underlying function directly
    result = await agent._end_goal_tool.function()
    assert agent._self_prompt_active is False
    assert agent.goal is None
    assert "Stopping" in result
