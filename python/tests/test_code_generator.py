"""Tests for CodeGenerator."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.test import TestModel

from mindcraft_brain.codegen.code_generator import (
    CODING_SYSTEM_TEMPLATE,
    MAX_ATTEMPTS,
    MAX_NO_CODE,
    CodeGenerator,
    _extract_code_block,
    _sanitize_code,
)
from mindcraft_brain.models.protocol import CodeExecutionResult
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


# --- Helpers ---


def _make_full_state(name: str = "andy") -> AgentFullState:
    return AgentFullState(
        name=name,
        gameplay=GameplayState(
            position=Position(x=10.5, y=64.0, z=-20.25),
            dimension="overworld", gamemode="survival",
            health=18, hunger=15, biome="plains", weather="Clear",
            timeOfDay=3000, timeLabel="Morning",
        ),
        action=ActionState(current="Idle", isIdle=True),
        surroundings=SurroundingsState(
            below="dirt", legs="air", head="air", firstBlockAboveHead="stone",
        ),
        inventory=InventoryState(
            counts={"oak_log": 5}, stacksUsed=1, totalSlots=36, equipment=Equipment(),
        ),
        nearby=NearbyState(
            humanPlayers=["steve"], botPlayers=[], entityTypes=["zombie"],
            blockTypes=["dirt", "stone"], entityCounts={"zombie": 2},
        ),
        modes=ModesState(summary="(Modes: survival_instinct: ON)"),
    )


def _make_bridge():
    bridge = MagicMock()
    bridge.sio = MagicMock()
    bridge.sio.emit = AsyncMock()
    bridge.agent_states = {"andy": _make_full_state("andy")}
    bridge._pending_execute_code = {}
    return bridge


def _make_generator(bridge=None, skill_library=None):
    bridge = bridge or _make_bridge()
    gen = CodeGenerator.__new__(CodeGenerator)
    gen.bridge = bridge
    gen.model = "test"
    gen.agent_name = "andy"
    gen.skill_library = skill_library
    gen.code_timeout_mins = -1
    gen.relevant_docs_count = 5
    gen.coding_agent = TestModel()
    # Replace coding_agent with a proper PydanticAI Agent using TestModel
    from pydantic_ai import Agent
    gen.coding_agent = Agent(TestModel())
    return gen


# --- _extract_code_block tests ---


class TestExtractCodeBlock:
    def test_basic(self):
        text = "Here is code:\n```\nconst x = 1;\n```"
        assert _extract_code_block(text) == "const x = 1;"

    def test_with_language_prefix(self):
        text = "```javascript\nawait skills.placeBlock(bot);\n```"
        assert _extract_code_block(text) == "await skills.placeBlock(bot);"

    def test_no_code_block(self):
        text = "I don't want to write code."
        assert _extract_code_block(text) is None

    def test_single_backtick_not_matched(self):
        text = "Use `console.log()` to debug"
        assert _extract_code_block(text) is None

    def test_multiple_code_blocks_returns_first(self):
        text = "```\nfirst\n```\n```\nsecond\n```"
        assert _extract_code_block(text) == "first"

    def test_empty_code_block(self):
        text = "```\n```"
        assert _extract_code_block(text) == ""


# --- _sanitize_code tests ---


class TestSanitizeCode:
    def test_strips_javascript_prefix(self):
        assert _sanitize_code("javascript\nconst x = 1;") == "const x = 1;"

    def test_strips_js_prefix(self):
        assert _sanitize_code("js\nconst x = 1;") == "const x = 1;"

    def test_strips_Javascript_prefix(self):
        assert _sanitize_code("Javascript\nconst x = 1;") == "const x = 1;"

    def test_noop_for_clean_code(self):
        assert _sanitize_code("const x = 1;") == "const x = 1;"

    def test_strips_whitespace(self):
        assert _sanitize_code("  const x = 1;  ") == "const x = 1;"


# --- CodeGenerator tests ---


class TestGenerateCode:
    @pytest.mark.asyncio
    async def test_success_first_attempt(self):
        """Code generation succeeds on first attempt."""
        bridge = _make_bridge()
        bridge.execute_code = AsyncMock(return_value=CodeExecutionResult(
            output="Block placed at (10, 64, -20)", success=True,
        ))
        gen = _make_generator(bridge)

        # Patch the coding agent to return code in a backtick block
        code_response = "```javascript\nawait skills.placeBlock(bot, 'dirt', 10, 64, -20);\n```"
        with patch.object(gen.coding_agent, "run", new_callable=AsyncMock) as mock_run:
            mock_result = MagicMock()
            mock_result.output = code_response
            mock_run.return_value = mock_result

            result = await gen.generate_code("place a dirt block", [])

        assert "Agent wrote this code" in result
        assert "Block placed" in result
        bridge.execute_code.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_retries_on_lint_error(self):
        """Code generation retries when lint error occurs."""
        bridge = _make_bridge()
        lint_result = CodeExecutionResult(
            output="", lint_error="Unknown function: skills.foobar", success=False,
        )
        success_result = CodeExecutionResult(
            output="Done", success=True,
        )
        bridge.execute_code = AsyncMock(side_effect=[lint_result, success_result])
        gen = _make_generator(bridge)

        code_response = "```\nawait skills.placeBlock(bot);\n```"
        with patch.object(gen.coding_agent, "run", new_callable=AsyncMock) as mock_run:
            mock_result = MagicMock()
            mock_result.output = code_response
            mock_run.return_value = mock_result

            result = await gen.generate_code("build", [])

        assert "Agent wrote this code" in result
        assert bridge.execute_code.await_count == 2

    @pytest.mark.asyncio
    async def test_retries_on_runtime_error(self):
        """Code generation retries when runtime error occurs."""
        bridge = _make_bridge()
        err_result = CodeExecutionResult(
            output="partial output", runtime_error="TypeError: x is not a function", success=False,
        )
        success_result = CodeExecutionResult(output="Done", success=True)
        bridge.execute_code = AsyncMock(side_effect=[err_result, success_result])
        gen = _make_generator(bridge)

        code_response = "```\nawait skills.placeBlock(bot);\n```"
        with patch.object(gen.coding_agent, "run", new_callable=AsyncMock) as mock_run:
            mock_result = MagicMock()
            mock_result.output = code_response
            mock_run.return_value = mock_result

            result = await gen.generate_code("build", [])

        assert "Agent wrote this code" in result
        assert bridge.execute_code.await_count == 2

    @pytest.mark.asyncio
    async def test_no_code_retry_and_max_failures(self):
        """Stops after MAX_NO_CODE consecutive no-code responses."""
        bridge = _make_bridge()
        gen = _make_generator(bridge)

        no_code_response = "I'm thinking about what to do..."
        with patch.object(gen.coding_agent, "run", new_callable=AsyncMock) as mock_run:
            mock_result = MagicMock()
            mock_result.output = no_code_response
            mock_run.return_value = mock_result

            result = await gen.generate_code("build", [])

        assert "would not write code" in result
        assert mock_run.await_count == MAX_NO_CODE

    @pytest.mark.asyncio
    async def test_max_attempts_exhausted(self):
        """Returns failure message after MAX_ATTEMPTS."""
        bridge = _make_bridge()
        bridge.execute_code = AsyncMock(return_value=CodeExecutionResult(
            output="", runtime_error="Error", success=False,
        ))
        gen = _make_generator(bridge)

        code_response = "```\nawait skills.placeBlock(bot);\n```"
        with patch.object(gen.coding_agent, "run", new_callable=AsyncMock) as mock_run:
            mock_result = MagicMock()
            mock_result.output = code_response
            mock_run.return_value = mock_result

            result = await gen.generate_code("build", [])

        assert f"failed after {MAX_ATTEMPTS} attempts" in result
        assert mock_run.await_count == MAX_ATTEMPTS

    @pytest.mark.asyncio
    async def test_calls_skill_library(self):
        """CodeGenerator uses skill_library.get_relevant for coding docs."""
        bridge = _make_bridge()
        bridge.execute_code = AsyncMock(return_value=CodeExecutionResult(
            output="Done", success=True,
        ))

        mock_lib = MagicMock()
        mock_lib.get_relevant = AsyncMock(return_value="### skills.placeBlock\nPlace a block")
        gen = _make_generator(bridge, skill_library=mock_lib)

        code_response = "```\nawait skills.placeBlock(bot);\n```"
        with patch.object(gen.coding_agent, "run", new_callable=AsyncMock) as mock_run:
            mock_result = MagicMock()
            mock_result.output = code_response
            mock_run.return_value = mock_result

            await gen.generate_code("place a block", [])

        mock_lib.get_relevant.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_works_without_skill_library(self):
        """CodeGenerator works when no skill library is available."""
        bridge = _make_bridge()
        bridge.execute_code = AsyncMock(return_value=CodeExecutionResult(
            output="Done", success=True,
        ))
        gen = _make_generator(bridge, skill_library=None)

        code_response = "```\nawait skills.placeBlock(bot);\n```"
        with patch.object(gen.coding_agent, "run", new_callable=AsyncMock) as mock_run:
            mock_result = MagicMock()
            mock_result.output = code_response
            mock_run.return_value = mock_result

            result = await gen.generate_code("build", [])

        assert "Agent wrote this code" in result


class TestCodingTemplate:
    def test_has_code_docs_placeholder(self):
        assert "$CODE_DOCS" in CODING_SYSTEM_TEMPLATE

    def test_has_stats_placeholder(self):
        assert "$STATS" in CODING_SYSTEM_TEMPLATE

    def test_has_inventory_placeholder(self):
        assert "$INVENTORY" in CODING_SYSTEM_TEMPLATE

    def test_has_memory_placeholder(self):
        assert "$MEMORY" in CODING_SYSTEM_TEMPLATE

    def test_no_examples_placeholder(self):
        """$EXAMPLES is intentionally omitted (uses !command() syntax)."""
        assert "$EXAMPLES" not in CODING_SYSTEM_TEMPLATE

    def test_instructs_codeblocks(self):
        assert "codeblock" in CODING_SYSTEM_TEMPLATE.lower()


class TestBuildCodingSystemPrompt:
    @pytest.mark.asyncio
    async def test_renders_state(self):
        """System prompt includes rendered state data."""
        gen = _make_generator()
        prompt = await gen._build_coding_system_prompt("place a block")
        assert "andy" in prompt
        assert "Health: 18" in prompt
        assert "$NAME" not in prompt

    @pytest.mark.asyncio
    async def test_no_state_fallback(self):
        """Falls back to basic template when no state available."""
        bridge = _make_bridge()
        bridge.agent_states = {}
        gen = _make_generator(bridge)
        prompt = await gen._build_coding_system_prompt("place a block")
        assert "andy" in prompt
        assert "$NAME" not in prompt
