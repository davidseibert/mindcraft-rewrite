"""Tests for the system prompt renderer."""

import pytest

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
from mindcraft_brain.prompt.renderer import (
    format_entities,
    format_inventory,
    format_nearby_blocks,
    format_stats,
    render_system_prompt,
)


def _make_state(**overrides) -> AgentFullState:
    """Build an AgentFullState with sensible defaults, accepting overrides."""
    defaults = dict(
        name="andy",
        gameplay=GameplayState(
            position=Position(x=123.45, y=67.89, z=-234.56),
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
            below="dirt",
            legs="air",
            head="air",
            firstBlockAboveHead="oak_log",
        ),
        inventory=InventoryState(
            counts={"oak_log": 5, "cobblestone": 12, "dirt": 0},
            stacksUsed=2,
            totalSlots=36,
            equipment=Equipment(helmet="iron_helmet"),
        ),
        nearby=NearbyState(
            humanPlayers=["steve", "alex"],
            botPlayers=["bob"],
            entityTypes=["zombie", "cow"],
            blockTypes=["oak_log", "dirt", "stone"],
            entityCounts={"zombie": 3, "cow": 2},
        ),
        modes=ModesState(summary="(Modes: survival_instinct: ON)"),
    )
    defaults.update(overrides)
    return AgentFullState(**defaults)


# --- format_stats ---


def test_format_stats_basic():
    state = _make_state()
    result = format_stats(state)
    assert "STATS" in result
    assert "Position: x: 123.45, y: 67.89, z: -234.56" in result
    assert "Gamemode: survival" in result
    assert "Health: 18 / 20" in result
    assert "Hunger: 15 / 20" in result
    assert "Biome: plains" in result
    assert "Weather: Clear" in result
    assert "Time: Morning" in result
    assert "Current Action: Idle" in result
    assert "Nearby Human Players: steve, alex" in result
    assert "Nearby Bot Players: bob" in result
    assert "survival_instinct: ON" in result


def test_format_stats_empty_players():
    state = _make_state(
        nearby=NearbyState(
            humanPlayers=[],
            botPlayers=[],
            entityTypes=[],
        )
    )
    result = format_stats(state)
    assert "Nearby Human Players: None." in result
    assert "Nearby Bot Players: None." in result


# --- format_entities ---


def test_format_entities_with_counts():
    state = _make_state()
    result = format_entities(state)
    assert "NEARBY_ENTITIES" in result
    assert "Human player: steve" in result
    assert "Human player: alex" in result
    assert "Bot player: bob" in result
    assert "3 zombie(s)" in result
    assert "2 cow(s)" in result


def test_format_entities_empty():
    state = _make_state(
        nearby=NearbyState(
            humanPlayers=[],
            botPlayers=[],
            entityTypes=[],
            entityCounts={},
        )
    )
    result = format_entities(state)
    assert result == "NEARBY_ENTITIES: none"


# --- format_nearby_blocks ---


def test_format_nearby_blocks_basic():
    state = _make_state()
    result = format_nearby_blocks(state)
    assert "NEARBY_BLOCKS" in result
    assert "- oak_log" in result
    assert "- dirt" in result
    assert "- stone" in result
    assert "Block Below: dirt" in result
    assert "Block at Legs: air" in result
    assert "Block at Head: air" in result
    assert "First Solid Block Above Head: oak_log" in result


def test_format_nearby_blocks_empty():
    state = _make_state(
        nearby=NearbyState(
            humanPlayers=[],
            botPlayers=[],
            entityTypes=[],
            blockTypes=[],
        )
    )
    result = format_nearby_blocks(state)
    assert result == "NEARBY_BLOCKS: none"


# --- format_inventory ---


def test_format_inventory_basic():
    state = _make_state()
    result = format_inventory(state)
    assert "INVENTORY" in result
    assert "- oak_log: 5" in result
    assert "- cobblestone: 12" in result
    # Zero-count items excluded
    assert "dirt: 0" not in result
    assert "WEARING:" in result
    assert "Head: iron_helmet" in result


def test_format_inventory_empty():
    state = _make_state(
        inventory=InventoryState(
            counts={},
            stacksUsed=0,
            totalSlots=36,
            equipment=Equipment(),
        )
    )
    result = format_inventory(state)
    assert "INVENTORY: Nothing" in result
    assert "WEARING:" in result
    assert "Nothing" in result


def test_format_inventory_creative():
    state = _make_state(
        gameplay=GameplayState(
            position=Position(x=0, y=64, z=0),
            dimension="overworld",
            gamemode="creative",
            health=20,
            hunger=20,
            biome="plains",
            weather="Clear",
            timeOfDay=6000,
            timeLabel="Afternoon",
        ),
    )
    result = format_inventory(state)
    assert "infinite items in creative mode" in result


def test_format_inventory_no_equipment():
    state = _make_state(
        inventory=InventoryState(
            counts={"stone": 1},
            stacksUsed=1,
            totalSlots=36,
            equipment=Equipment(),
        )
    )
    result = format_inventory(state)
    assert "WEARING:" in result
    # Last line should say Nothing for equipment
    lines = result.split("\n")
    wearing_idx = next(i for i, l in enumerate(lines) if "WEARING:" in l)
    assert "Nothing" in lines[wearing_idx + 1]


# --- render_system_prompt ---


TEMPLATE = (
    "You are $NAME. $SELF_PROMPT"
    "Memory: '$MEMORY'\n$STATS\n$INVENTORY\nAction: $ACTION\n$CODE_DOCS"
)


def test_render_replaces_all_vars():
    state = _make_state()
    result = render_system_prompt(
        TEMPLATE, state, "andy", memory="found diamonds", goal="get wood"
    )
    assert "$NAME" not in result
    assert "$STATS" not in result
    assert "$INVENTORY" not in result
    assert "$MEMORY" not in result
    assert "$SELF_PROMPT" not in result
    assert "$ACTION" not in result

    assert "You are andy." in result
    assert "found diamonds" in result
    assert "STATS" in result
    assert "INVENTORY" in result


def test_render_with_goal():
    state = _make_state()
    result = render_system_prompt(TEMPLATE, state, "andy", goal="mine diamonds")
    assert 'YOUR CURRENT ASSIGNED GOAL: "mine diamonds"' in result


def test_render_no_goal():
    state = _make_state()
    result = render_system_prompt(TEMPLATE, state, "andy")
    assert "YOUR CURRENT ASSIGNED GOAL" not in result


def test_render_no_unknown_placeholders():
    """After rendering, no $UPPERCASE placeholders should remain."""
    state = _make_state()
    result = render_system_prompt(TEMPLATE, state, "andy", memory="hi")
    import re
    remaining = re.findall(r"\$[A-Z_]+", result)
    assert remaining == [], f"Unknown placeholders remain: {remaining}"


def test_render_code_docs_replaced():
    """$CODE_DOCS placeholder is replaced with provided code_docs."""
    state = _make_state()
    result = render_system_prompt(
        TEMPLATE, state, "andy",
        code_docs="#### RELEVANT CODE DOCS ###\nskills.placeBlock\nPlace a block.",
    )
    assert "$CODE_DOCS" not in result
    assert "#### RELEVANT CODE DOCS ###" in result
    assert "skills.placeBlock" in result


def test_render_code_docs_default_empty():
    """$CODE_DOCS defaults to empty string when not provided."""
    state = _make_state()
    result = render_system_prompt(TEMPLATE, state, "andy")
    assert "$CODE_DOCS" not in result
