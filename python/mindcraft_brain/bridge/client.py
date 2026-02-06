"""Async socket.io client that bridges Python brain to JS MindServer."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Coroutine

import socketio

from mindcraft_brain.models.protocol import BrainPromptRequest, BrainPromptResponse
from mindcraft_brain.models.state import AgentFullState, AgentStatus

logger = logging.getLogger(__name__)

PromptHandler = Callable[[BrainPromptRequest], Coroutine[Any, Any, str]]


class MindcraftBridge:
    """Async socket.io client connecting to the JS MindServer."""

    def __init__(self, server_url: str = "http://localhost:8080") -> None:
        self.server_url = server_url
        self.sio = socketio.AsyncClient()
        self.agent_states: dict[str, AgentFullState] = {}
        self.agent_statuses: list[AgentStatus] = []
        self._prompt_handler: PromptHandler | None = None
        self._state_event = asyncio.Event()
        self._register_handlers()

    def _register_handlers(self) -> None:
        @self.sio.event
        async def connect():
            logger.info("Connected to MindServer at %s", self.server_url)

        @self.sio.event
        async def disconnect():
            logger.info("Disconnected from MindServer")

        @self.sio.on("state-update")
        async def on_state_update(data: dict[str, Any]):
            for agent_name, state_data in data.items():
                if "error" in state_data:
                    logger.warning("Error in state for %s: %s", agent_name, state_data["error"])
                    continue
                try:
                    self.agent_states[agent_name] = AgentFullState.model_validate(state_data)
                except Exception as e:
                    logger.warning("Failed to parse state for %s: %s", agent_name, e)
            self._state_event.set()

        @self.sio.on("agents-status")
        async def on_agents_status(data: list[dict[str, Any]]):
            self.agent_statuses = [AgentStatus.model_validate(s) for s in data]
            logger.info(
                "Agents status: %s",
                [(s.name, "in_game" if s.in_game else "offline") for s in self.agent_statuses],
            )

        @self.sio.on("bot-output")
        async def on_bot_output(agent_name: str, message: str):
            logger.info("[%s] %s", agent_name, message)

        @self.sio.on("brain-prompt-request")
        async def on_brain_prompt_request(data: dict[str, Any]):
            request = BrainPromptRequest.model_validate(data)
            if self._prompt_handler:
                try:
                    response = await self._prompt_handler(request)
                    await self.send_prompt_response(request.agent_name, request.id, response)
                except Exception as e:
                    logger.error("Prompt handler error for %s: %s", request.agent_name, e)
            else:
                logger.warning("Received brain-prompt-request but no handler registered")

    def set_prompt_handler(self, handler: PromptHandler) -> None:
        """Register a callback for when JS requests an LLM response (Phase 1)."""
        self._prompt_handler = handler

    async def connect(self) -> None:
        await self.sio.connect(self.server_url)
        # Tell MindServer we want state updates
        await self.sio.emit("listen-to-agents")

    async def disconnect(self) -> None:
        await self.sio.disconnect()

    async def register_as_brain(self, agent_name: str) -> None:
        """Register this connection as the brain for a named agent."""
        await self.sio.emit("brain-connect", {"agent_name": agent_name})
        logger.info("Registered as brain for agent: %s", agent_name)

    async def send_command(self, agent_name: str, command: str) -> None:
        """Send a command to an agent (e.g. chat message or !command)."""
        await self.sio.emit("brain-execute-command", {
            "agent_name": agent_name,
            "command": command,
        })

    async def send_prompt_response(self, agent_name: str, request_id: str, response: str) -> None:
        """Send an LLM response back to the JS agent (Phase 1)."""
        msg = BrainPromptResponse(agent_name=agent_name, id=request_id, response=response)
        await self.sio.emit("brain-prompt-response", msg.model_dump())

    async def wait_for_state(self, timeout: float = 10.0) -> dict[str, AgentFullState]:
        """Wait until at least one state update is received."""
        self._state_event.clear()
        await asyncio.wait_for(self._state_event.wait(), timeout=timeout)
        return self.agent_states
