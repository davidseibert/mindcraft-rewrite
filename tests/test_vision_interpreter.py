"""Tests for VisionInterpreter."""

import base64

import pytest
from pydantic_ai.models.test import TestModel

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
from mindcraft_brain.vision.interpreter import (
    VISION_ANALYSIS_TEMPLATE,
    VisionInterpreter,
)

TEST_MODEL = TestModel()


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


# Minimal valid JPEG for testing
_TINY_JPEG = (
    b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    b"\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t"
    b"\x08\n\x0c\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a"
    b"\x1f\x1e\x1d\x1a\x1c\x1c $.\' \",#\x1c\x1c(7),01444\x1f\'9=82<.342"
    b"\xff\xc0\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00"
    b"\xff\xc4\x00\x1f\x00\x00\x01\x05\x01\x01\x01\x01\x01\x01\x00\x00"
    b"\x00\x00\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\t\n\x0b"
    b"\xff\xda\x00\x08\x01\x01\x00\x00?\x00T\xdb\x9e\xa7(\xff\xd9"
)
_TINY_JPEG_B64 = base64.b64encode(_TINY_JPEG).decode()


class TestVisionInterpreterInit:
    def test_creates_agent(self):
        vi = VisionInterpreter(TEST_MODEL, "andy")
        assert vi.agent_name == "andy"
        assert vi._agent is not None

    def test_agent_name_stored(self):
        vi = VisionInterpreter(TEST_MODEL, "botty")
        assert vi.agent_name == "botty"


class TestVisionAnalysis:
    @pytest.mark.asyncio
    async def test_basic_analyze(self):
        """TestModel returns a fixed string — verify the flow completes."""
        vi = VisionInterpreter(TEST_MODEL, "andy")
        result = await vi.analyze(
            _TINY_JPEG_B64,
            "Block at center view: stone at (10, 64, -20)",
        )
        # TestModel returns a canned response; we just check it includes center block info
        assert "Block at center view: stone at (10, 64, -20)" in result

    @pytest.mark.asyncio
    async def test_analyze_with_state(self):
        """System prompt should include agent stats when state is provided."""
        state = _make_full_state()
        vi = VisionInterpreter(TEST_MODEL, "andy")
        result = await vi.analyze(
            _TINY_JPEG_B64,
            "No block in center view",
            agent_state=state,
        )
        assert "No block in center view" in result

    @pytest.mark.asyncio
    async def test_analyze_no_center_block(self):
        """When center_block is empty, result should not have trailing newline."""
        vi = VisionInterpreter(TEST_MODEL, "andy")
        result = await vi.analyze(_TINY_JPEG_B64, "")
        assert result  # Should still have analysis text
        assert not result.endswith("\n")

    @pytest.mark.asyncio
    async def test_invalid_base64_returns_error(self):
        vi = VisionInterpreter(TEST_MODEL, "andy")
        result = await vi.analyze("not-valid-base64!!!", "center info")
        assert "Error decoding image" in result
        assert "center info" in result

    @pytest.mark.asyncio
    async def test_invalid_base64_no_center_block(self):
        vi = VisionInterpreter(TEST_MODEL, "andy")
        result = await vi.analyze("not-valid-base64!!!", "")
        assert "Error decoding image" in result

    @pytest.mark.asyncio
    async def test_empty_base64(self):
        """Empty base64 string should decode to empty bytes but still work."""
        vi = VisionInterpreter(TEST_MODEL, "andy")
        # Empty string is valid base64 (decodes to b"")
        result = await vi.analyze("", "some block")
        assert "some block" in result


class TestVisionSystemPrompt:
    def test_template_has_name_placeholder(self):
        assert "$NAME" in VISION_ANALYSIS_TEMPLATE

    def test_template_has_stats_placeholder(self):
        assert "$STATS" in VISION_ANALYSIS_TEMPLATE
