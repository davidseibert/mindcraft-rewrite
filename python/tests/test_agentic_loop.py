"""Tests for the agentic loop — mocks bridge and brain."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mindcraft_brain.loop.agentic_loop import AgenticLoop
from mindcraft_brain.models.protocol import (
    BrainPromptRequest,
    ChatMessage,
    CommandInfo,
    HandleMessageSettings,
    HistoryEntry,
)

SAMPLE_COMMANDS = [
    CommandInfo(name="!goToPlayer", is_action=True),
    CommandInfo(name="!attack", is_action=True),
    CommandInfo(name="!stats", is_action=False),
    CommandInfo(name="!inventory", is_action=False),
    CommandInfo(name="!stop", is_action=True),
]

SETTINGS = HandleMessageSettings(max_commands=10, show_command_syntax="full")


def make_bridge():
    bridge = MagicMock()
    bridge.send_history_sync = AsyncMock()
    bridge.send_chat_output = AsyncMock()
    bridge.send_handle_message_done = AsyncMock()
    bridge._pending_build_prompts = {}
    bridge._pending_execute_commands = {}
    bridge.sio = MagicMock()
    bridge.sio.emit = AsyncMock()
    return bridge


def make_brain(responses: list[str]):
    brain = MagicMock()
    call_count = 0

    async def generate_response(request: BrainPromptRequest) -> str:
        nonlocal call_count
        if call_count < len(responses):
            resp = responses[call_count]
            call_count += 1
            return resp
        return ""

    brain.generate_response = generate_response
    return brain


@pytest.fixture
def history():
    return [ChatMessage(role="user", content="Hello")]


class TestAgenticLoopChatResponse:
    @pytest.mark.asyncio
    async def test_simple_chat_response(self, history):
        """LLM returns a plain chat message — loop ends after one iteration."""
        bridge = make_bridge()
        brain = make_brain(["Hello! How can I help you today?"])
        loop = AgenticLoop(bridge, brain, "andy")

        # Mock the build-prompt round-trip
        async def mock_emit(event, data):
            if event == "brain-build-prompt":
                # Simulate JS returning the prompt
                future = bridge._pending_build_prompts.get(data["id"])
                if future:
                    future.set_result("You are a helpful Minecraft bot.")

        bridge.sio.emit = mock_emit

        used_command = await loop.handle_message(
            "steve", "Hello", 5, history, "", SETTINGS, SAMPLE_COMMANDS
        )

        assert used_command is False
        # Should have sent chat output
        bridge.send_chat_output.assert_called_once()
        args = bridge.send_chat_output.call_args
        assert args[0][0] == "andy"
        assert "Hello" in args[0][1]


class TestAgenticLoopCommand:
    @pytest.mark.asyncio
    async def test_command_then_chat(self, history):
        """LLM returns command → result → chat response (multi-step)."""
        bridge = make_bridge()
        brain = make_brain([
            "Let me check. !stats",
            "Your stats look good!",
        ])
        loop = AgenticLoop(bridge, brain, "andy")

        async def mock_emit(event, data):
            if event == "brain-build-prompt":
                future = bridge._pending_build_prompts.get(data["id"])
                if future:
                    future.set_result("System prompt")
            elif event == "brain-execute-command":
                future = bridge._pending_execute_commands.get(data["id"])
                if future:
                    future.set_result("Health: 20, Position: 0, 64, 0")

        bridge.sio.emit = mock_emit

        used_command = await loop.handle_message(
            "steve", "How am I doing?", 5, history, "", SETTINGS, SAMPLE_COMMANDS
        )

        assert used_command is True
        # Should have sent chat output for the final response
        bridge.send_chat_output.assert_called_once()


class TestAgenticLoopHallucination:
    @pytest.mark.asyncio
    async def test_hallucination_retry(self, history):
        """LLM hallucinates (FROM OTHER BOT) — retries and gets valid response."""
        bridge = make_bridge()
        brain = make_brain([
            "(FROM OTHER BOT) Hey there!",
            "Hello! I'm andy.",
        ])
        loop = AgenticLoop(bridge, brain, "andy")

        async def mock_emit(event, data):
            if event == "brain-build-prompt":
                future = bridge._pending_build_prompts.get(data["id"])
                if future:
                    future.set_result("System prompt")

        bridge.sio.emit = mock_emit

        used_command = await loop.handle_message(
            "steve", "Hi", 5, history, "", SETTINGS, SAMPLE_COMMANDS
        )

        assert used_command is False
        bridge.send_chat_output.assert_called_once()


class TestAgenticLoopMaxResponses:
    @pytest.mark.asyncio
    async def test_max_responses_limit(self, history):
        """Loop stops after max_responses iterations."""
        bridge = make_bridge()
        # All responses are commands — loop should stop at max
        brain = make_brain([
            "!stats",
            "!stats",
            "!stats",
            "!stats",
        ])
        loop = AgenticLoop(bridge, brain, "andy")

        async def mock_emit(event, data):
            if event == "brain-build-prompt":
                future = bridge._pending_build_prompts.get(data["id"])
                if future:
                    future.set_result("System prompt")
            elif event == "brain-execute-command":
                future = bridge._pending_execute_commands.get(data["id"])
                if future:
                    future.set_result("Stats result")

        bridge.sio.emit = mock_emit

        used_command = await loop.handle_message(
            "steve", "Check stats", 2, history, "", SETTINGS, SAMPLE_COMMANDS
        )

        assert used_command is True


class TestAgenticLoopCommandNotFound:
    @pytest.mark.asyncio
    async def test_command_not_found(self, history):
        """LLM hallucinates a command that doesn't exist — adds error, continues."""
        bridge = make_bridge()
        brain = make_brain([
            "!fly",
            "Sorry, I can't fly. How else can I help?",
        ])
        loop = AgenticLoop(bridge, brain, "andy")

        async def mock_emit(event, data):
            if event == "brain-build-prompt":
                future = bridge._pending_build_prompts.get(data["id"])
                if future:
                    future.set_result("System prompt")

        bridge.sio.emit = mock_emit

        used_command = await loop.handle_message(
            "steve", "Fly!", 5, history, "", SETTINGS, SAMPLE_COMMANDS
        )

        assert used_command is False
        bridge.send_chat_output.assert_called_once()
        # Should have synced error message to history
        sync_calls = bridge.send_history_sync.call_args_list
        error_synced = any(
            any("does not exist" in e.content for e in call[0][1])
            for call in sync_calls
        )
        assert error_synced
