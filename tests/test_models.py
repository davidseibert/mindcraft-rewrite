"""Unit tests for Pydantic state and protocol models."""

import pytest

from mindcraft_brain.models.state import AgentFullState, AgentStatus
from mindcraft_brain.models.protocol import BrainPromptRequest


SAMPLE_FULL_STATE = {
    "name": "andy",
    "gameplay": {
        "position": {"x": 100.5, "y": 64.0, "z": -200.25},
        "dimension": "overworld",
        "gamemode": "survival",
        "health": 20,
        "hunger": 18,
        "biome": "plains",
        "weather": "Clear",
        "timeOfDay": 6000,
        "timeLabel": "Afternoon",
    },
    "action": {
        "current": "Idle",
        "isIdle": True,
    },
    "surroundings": {
        "below": "grass_block",
        "legs": "air",
        "head": "air",
        "firstBlockAboveHead": None,
    },
    "inventory": {
        "counts": {"oak_log": 12, "cobblestone": 64, "iron_ingot": 5},
        "stacksUsed": 3,
        "totalSlots": 36,
        "equipment": {
            "helmet": None,
            "chestplate": "iron_chestplate",
            "leggings": None,
            "boots": None,
            "mainHand": "iron_pickaxe",
        },
    },
    "nearby": {
        "humanPlayers": ["dave"],
        "botPlayers": ["jill"],
        "entityTypes": ["cow", "chicken"],
    },
    "modes": {
        "summary": "self_preservation: ON, cowardice: OFF",
    },
}

SAMPLE_AGENT_STATUS = {
    "name": "andy",
    "in_game": True,
    "viewerPort": 3000,
    "socket_connected": True,
}


class TestAgentFullState:
    def test_parses_valid_state(self):
        state = AgentFullState.model_validate(SAMPLE_FULL_STATE)
        assert state.name == "andy"
        assert state.gameplay.position.x == 100.5
        assert state.gameplay.health == 20
        assert state.gameplay.weather == "Clear"
        assert state.action.isIdle is True
        assert state.surroundings.below == "grass_block"
        assert state.surroundings.firstBlockAboveHead is None
        assert state.inventory.counts["oak_log"] == 12
        assert state.inventory.equipment.chestplate == "iron_chestplate"
        assert state.inventory.equipment.helmet is None
        assert state.nearby.humanPlayers == ["dave"]
        assert state.nearby.entityTypes == ["cow", "chicken"]
        assert "self_preservation" in state.modes.summary

    def test_round_trip_json(self):
        state = AgentFullState.model_validate(SAMPLE_FULL_STATE)
        dumped = state.model_dump()
        reparsed = AgentFullState.model_validate(dumped)
        assert reparsed == state

    def test_empty_inventory(self):
        data = {**SAMPLE_FULL_STATE}
        data["inventory"] = {
            "counts": {},
            "stacksUsed": 0,
            "totalSlots": 36,
            "equipment": {},
        }
        state = AgentFullState.model_validate(data)
        assert state.inventory.counts == {}
        assert state.inventory.equipment.helmet is None

    def test_missing_optional_firstBlockAboveHead(self):
        data = {**SAMPLE_FULL_STATE}
        data["surroundings"] = {
            "below": "stone",
            "legs": "air",
            "head": "air",
        }
        state = AgentFullState.model_validate(data)
        assert state.surroundings.firstBlockAboveHead is None


class TestAgentStatus:
    def test_parses_valid_status(self):
        status = AgentStatus.model_validate(SAMPLE_AGENT_STATUS)
        assert status.name == "andy"
        assert status.in_game is True
        assert status.viewerPort == 3000
        assert status.socket_connected is True

    def test_no_viewer_port(self):
        data = {**SAMPLE_AGENT_STATUS, "viewerPort": None}
        status = AgentStatus.model_validate(data)
        assert status.viewerPort is None


class TestBrainPromptRequest:
    def test_round_trip(self):
        data = {
            "agent_name": "andy",
            "id": "req-001",
            "history": [
                {"role": "system", "content": "You are a helpful Minecraft bot."},
                {"role": "user", "content": "Hello andy!"},
                {"role": "assistant", "content": "Hi there!"},
            ],
            "system_prompt": "You are a Minecraft bot named andy.",
        }
        request = BrainPromptRequest.model_validate(data)
        assert request.agent_name == "andy"
        assert len(request.history) == 3
        assert request.history[0].role == "system"

        dumped = request.model_dump()
        reparsed = BrainPromptRequest.model_validate(dumped)
        assert reparsed == request
