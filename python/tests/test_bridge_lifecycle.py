"""Tests for MindcraftBridge agent lifecycle methods."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mindcraft_brain.bridge.client import MindcraftBridge
from mindcraft_brain.models.protocol import CodeExecutionResult
from mindcraft_brain.models.state import AgentStatus


@pytest.fixture
def bridge():
    b = MindcraftBridge.__new__(MindcraftBridge)
    b.sio = MagicMock()
    b.sio.call = AsyncMock()
    b.sio.emit = AsyncMock()
    b.agent_states = {}
    b.agent_statuses = []
    b._pending_execute_code = {}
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


class TestExecuteCode:
    @pytest.mark.asyncio
    async def test_sends_correct_event(self, bridge):
        """execute_code emits brain-execute-code with correct payload."""
        # Simulate immediate result
        async def fake_emit(event, data):
            if event == "brain-execute-code":
                req_id = data["id"]
                future = bridge._pending_execute_code.get(req_id)
                if future and not future.done():
                    future.set_result(CodeExecutionResult(
                        output="Done", success=True,
                    ))

        bridge.sio.emit = fake_emit
        result = await bridge.execute_code("andy", "await skills.wait(bot, 1);")
        assert result.success is True
        assert result.output == "Done"

    @pytest.mark.asyncio
    async def test_result_resolves_future(self, bridge):
        """execute_code correctly resolves when result arrives."""
        async def fake_emit(event, data):
            if event == "brain-execute-code":
                req_id = data["id"]
                future = bridge._pending_execute_code.get(req_id)
                if future and not future.done():
                    future.set_result(CodeExecutionResult(
                        output="output text",
                        lint_error="bad code",
                        success=False,
                    ))

        bridge.sio.emit = fake_emit
        result = await bridge.execute_code("andy", "bad code")
        assert result.success is False
        assert result.lint_error == "bad code"
        assert result.output == "output text"

    @pytest.mark.asyncio
    async def test_timeout_returns_error(self, bridge):
        """execute_code returns error result on timeout."""
        # Don't resolve the future — let it time out
        result = await bridge.execute_code("andy", "code", timeout=0.05)
        assert result.success is False
        assert "timed out" in result.runtime_error
