"""Tests for MindcraftBridge agent lifecycle methods."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mindcraft_brain.bridge.client import MindcraftBridge
from mindcraft_brain.models.state import AgentStatus


@pytest.fixture
def bridge():
    b = MindcraftBridge.__new__(MindcraftBridge)
    b.sio = MagicMock()
    b.sio.call = AsyncMock()
    b.sio.emit = AsyncMock()
    b.agent_states = {}
    b.agent_statuses = []
    return b


class TestCreateAgent:
    @pytest.mark.asyncio
    async def test_success(self, bridge):
        bridge.sio.call.return_value = {"success": True}
        await bridge.create_agent({"profile": {"name": "andy"}})
        bridge.sio.call.assert_awaited_once_with(
            "create-agent", {"profile": {"name": "andy"}}, timeout=60
        )

    @pytest.mark.asyncio
    async def test_custom_timeout(self, bridge):
        bridge.sio.call.return_value = {"success": True}
        await bridge.create_agent({"profile": {"name": "andy"}}, timeout=30)
        bridge.sio.call.assert_awaited_once_with(
            "create-agent", {"profile": {"name": "andy"}}, timeout=30
        )

    @pytest.mark.asyncio
    async def test_error_raises_runtime_error(self, bridge):
        bridge.sio.call.return_value = {"error": "Agent already exists"}
        with pytest.raises(RuntimeError, match="Agent already exists"):
            await bridge.create_agent({"profile": {"name": "andy"}})

    @pytest.mark.asyncio
    async def test_none_result_ok(self, bridge):
        """Server may return None on success (no error)."""
        bridge.sio.call.return_value = None
        await bridge.create_agent({"profile": {"name": "andy"}})

    @pytest.mark.asyncio
    async def test_success_dict_no_error(self, bridge):
        """Result with success=True and no error key is fine."""
        bridge.sio.call.return_value = {"success": True}
        await bridge.create_agent({"profile": {"name": "andy"}})


class TestDestroyAgent:
    @pytest.mark.asyncio
    async def test_emits_destroy(self, bridge):
        await bridge.destroy_agent("andy")
        bridge.sio.emit.assert_awaited_once_with("destroy-agent", "andy")


class TestWaitForAgentInGame:
    @pytest.mark.asyncio
    async def test_agent_already_in_game(self, bridge):
        bridge.agent_statuses = [
            AgentStatus(name="andy", in_game=True, socket_connected=True),
        ]
        await bridge.wait_for_agent_in_game("andy", timeout=5, poll_interval=0.01)

    @pytest.mark.asyncio
    async def test_agent_appears_after_poll(self, bridge):
        call_count = 0

        async def fake_sleep(secs):
            nonlocal call_count
            call_count += 1
            if call_count >= 2:
                bridge.agent_statuses = [
                    AgentStatus(name="andy", in_game=True, socket_connected=True),
                ]

        with patch("mindcraft_brain.bridge.client.asyncio.sleep", fake_sleep):
            await bridge.wait_for_agent_in_game("andy", timeout=10, poll_interval=0.01)

    @pytest.mark.asyncio
    async def test_timeout_raises(self, bridge):
        bridge.agent_statuses = []
        with pytest.raises(TimeoutError, match="andy"):
            await bridge.wait_for_agent_in_game("andy", timeout=0.05, poll_interval=0.01)

    @pytest.mark.asyncio
    async def test_agent_not_in_game_yet(self, bridge):
        bridge.agent_statuses = [
            AgentStatus(name="andy", in_game=False, socket_connected=True),
        ]
        with pytest.raises(TimeoutError):
            await bridge.wait_for_agent_in_game("andy", timeout=0.05, poll_interval=0.01)
