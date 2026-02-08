"""Async socket.io client that bridges Python brain to JS MindServer."""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any, Callable, Coroutine

import socketio

from mindcraft_brain.models.protocol import (
    BrainHandleMessage,
    BrainPromptRequest,
    BrainPromptResponse,
    CodeExecutionResult,
    HistoryEntry,
    VisionCaptureResult,
)
from mindcraft_brain.models.state import AgentFullState, AgentStatus

logger = logging.getLogger(__name__)

PromptHandler = Callable[[BrainPromptRequest], Coroutine[Any, Any, str]]
HandleMessageHandler = Callable[[BrainHandleMessage], Coroutine[Any, Any, None]]
SelfPromptHandler = Callable[[str, str, str | None], Coroutine[Any, Any, None]]
BotChatHandler = Callable[[str, str, str, bool, bool], Coroutine[Any, Any, None]]


class MindcraftBridge:
    """Async socket.io client connecting to the JS MindServer."""

    def __init__(self, server_url: str = "http://localhost:8080") -> None:
        self.server_url = server_url
        self.sio = socketio.AsyncClient()
        self.agent_states: dict[str, AgentFullState] = {}
        self.agent_statuses: list[AgentStatus] = []
        self._prompt_handler: PromptHandler | None = None
        self._handle_message_handler: HandleMessageHandler | None = None
        self._self_prompt_handler: SelfPromptHandler | None = None
        self._bot_chat_handler: BotChatHandler | None = None
        self._state_event = asyncio.Event()
        # Phase 2: pending request-response maps
        self._pending_build_prompts: dict[str, asyncio.Future[str]] = {}
        self._pending_execute_commands: dict[str, asyncio.Future[str | None]] = {}
        self._pending_server_commands: dict[str, asyncio.Future[None]] = {}
        self._pending_execute_code: dict[str, asyncio.Future[CodeExecutionResult]] = {}
        self._pending_vision_capture: dict[str, asyncio.Future[VisionCaptureResult]] = {}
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

        # Phase 1: JS asks Python for an LLM response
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

        # Phase 2: JS delegates full handleMessage to Python
        @self.sio.on("brain-handle-message")
        async def on_brain_handle_message(data: dict[str, Any]):
            msg = BrainHandleMessage.model_validate(data)
            if self._handle_message_handler:
                try:
                    await self._handle_message_handler(msg)
                except Exception as e:
                    logger.exception("handle-message handler error for %s: %s", msg.agent_name, e)
                    # Still send done so JS doesn't hang
                    await self.send_handle_message_done(msg.agent_name, msg.id, False)
            else:
                logger.warning("Received brain-handle-message but no handler registered")
                await self.send_handle_message_done(msg.agent_name, msg.id, False)

        # Phase 2: JS returns built system prompt
        @self.sio.on("brain-build-prompt-result")
        async def on_brain_build_prompt_result(data: dict[str, Any]):
            request_id = data.get("id")
            future = self._pending_build_prompts.pop(request_id, None)
            if future and not future.done():
                future.set_result(data.get("system_prompt", ""))
            else:
                logger.warning("Received brain-build-prompt-result for unknown id: %s", request_id)

        # Phase 2: JS returns command execution result
        @self.sio.on("brain-execute-command-result")
        async def on_brain_execute_command_result(data: dict[str, Any]):
            request_id = data.get("id")
            future = self._pending_execute_commands.pop(request_id, None)
            if future and not future.done():
                future.set_result(data.get("result"))
            else:
                logger.warning("Received brain-execute-command-result for unknown id: %s", request_id)

        # Server command result (e.g. /give, /clear)
        @self.sio.on("brain-server-command-result")
        async def on_brain_server_command_result(data: dict[str, Any]):
            request_id = data.get("id")
            future = self._pending_server_commands.pop(request_id, None)
            if future and not future.done():
                future.set_result(None)
            else:
                logger.warning("Received brain-server-command-result for unknown id: %s", request_id)

        # Batch server commands result
        @self.sio.on("brain-server-commands-result")
        async def on_brain_server_commands_result(data: dict[str, Any]):
            request_id = data.get("id")
            future = self._pending_server_commands.pop(request_id, None)
            if future and not future.done():
                future.set_result(None)
            else:
                logger.warning("Received brain-server-commands-result for unknown id: %s", request_id)

        # Phase 7a: JS returns code execution result
        @self.sio.on("brain-execute-code-result")
        async def on_brain_execute_code_result(data: dict[str, Any]):
            request_id = data.get("id")
            future = self._pending_execute_code.pop(request_id, None)
            if future and not future.done():
                future.set_result(CodeExecutionResult(
                    output=data.get("output", ""),
                    lint_error=data.get("lint_error"),
                    runtime_error=data.get("runtime_error"),
                    success=data.get("success", False),
                ))
            else:
                logger.warning("Received brain-execute-code-result for unknown id: %s", request_id)

        # Phase 7c: JS returns vision capture result
        @self.sio.on("brain-vision-capture-result")
        async def on_brain_vision_capture_result(data: dict[str, Any]):
            request_id = data.get("id")
            future = self._pending_vision_capture.pop(request_id, None)
            if future and not future.done():
                future.set_result(VisionCaptureResult(
                    image_base64=data.get("image_base64", ""),
                    center_block=data.get("center_block", ""),
                    success=data.get("success", False),
                    error=data.get("error"),
                ))
            else:
                logger.warning("Received brain-vision-capture-result for unknown id: %s", request_id)

        # Phase 2: Self-prompter control from JS
        @self.sio.on("brain-self-prompt-start")
        async def on_brain_self_prompt_start(data: dict[str, Any]):
            if self._self_prompt_handler:
                await self._self_prompt_handler(
                    data.get("agent_name", ""), "start", data.get("prompt")
                )

        @self.sio.on("brain-self-prompt-pause")
        async def on_brain_self_prompt_pause(data: dict[str, Any]):
            if self._self_prompt_handler:
                await self._self_prompt_handler(
                    data.get("agent_name", ""), "pause", None
                )

        @self.sio.on("brain-self-prompt-stop")
        async def on_brain_self_prompt_stop(data: dict[str, Any]):
            if self._self_prompt_handler:
                await self._self_prompt_handler(
                    data.get("agent_name", ""), "stop", None
                )

        # Phase 9: Incoming bot-to-bot chat from JS
        @self.sio.on("brain-bot-chat")
        async def on_brain_bot_chat(data: dict[str, Any]):
            if self._bot_chat_handler:
                await self._bot_chat_handler(
                    data.get("agent_name", ""),
                    data.get("sender", ""),
                    data.get("message", ""),
                    data.get("start", False),
                    data.get("end", False),
                )
            else:
                logger.warning("Received brain-bot-chat but no handler registered")

    # --- Handler registration ---

    def set_prompt_handler(self, handler: PromptHandler) -> None:
        """Register a callback for when JS requests an LLM response (Phase 1)."""
        self._prompt_handler = handler

    def set_handle_message_handler(self, handler: HandleMessageHandler) -> None:
        """Register a callback for when JS delegates full handleMessage (Phase 2)."""
        self._handle_message_handler = handler

    def set_self_prompt_handler(self, handler: SelfPromptHandler) -> None:
        """Register a callback for self-prompter control signals."""
        self._self_prompt_handler = handler

    def set_bot_chat_handler(self, handler: BotChatHandler) -> None:
        """Register a callback for incoming bot-to-bot chat messages."""
        self._bot_chat_handler = handler

    # --- Connection ---

    async def connect(self) -> None:
        await self.sio.connect(self.server_url)
        await self.sio.emit("listen-to-agents")

    async def disconnect(self) -> None:
        await self.sio.disconnect()

    async def register_as_brain(self, agent_name: str, mode: str = "agentic") -> None:
        """Register this connection as the brain for a named agent."""
        await self.sio.emit("brain-connect", {"agent_name": agent_name, "mode": mode})
        logger.info("Registered as brain for agent: %s (mode=%s)", agent_name, mode)

    # --- Phase 1 send methods ---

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

    # --- Phase 2 send methods ---

    async def send_handle_message_done(
        self, agent_name: str, request_id: str, used_command: bool
    ) -> None:
        """Signal that the agentic loop is finished."""
        await self.sio.emit("brain-handle-message-done", {
            "id": request_id,
            "agent_name": agent_name,
            "used_command": used_command,
        })

    async def send_chat_output(self, agent_name: str, message: str, source: str) -> None:
        """Send a chat message to display in Minecraft."""
        await self.sio.emit("brain-chat-output", {
            "agent_name": agent_name,
            "message": message,
            "source": source,
        })

    async def send_history_sync(self, agent_name: str, entries: list[HistoryEntry]) -> None:
        """Send history entries to persist in JS."""
        await self.sio.emit("brain-history-sync", {
            "agent_name": agent_name,
            "entries": [e.model_dump() for e in entries],
        })

    async def send_server_command(
        self, agent_name: str, command: str, timeout: float = 10.0,
        wait: bool = True,
    ) -> None:
        """Send a raw server command (e.g. /give, /clear) via bot.chat().

        When *wait* is False the command is fired and the method returns
        immediately without waiting for a result callback.  Useful when
        the caller is not the registered brain (results are routed to
        the brain socket, not the sender).
        """
        request_id = uuid.uuid4().hex
        await self.sio.emit("brain-server-command", {
            "id": request_id,
            "agent_name": agent_name,
            "command": command,
        })
        if not wait:
            return
        loop = asyncio.get_event_loop()
        future: asyncio.Future[None] = loop.create_future()
        self._pending_server_commands[request_id] = future
        try:
            await asyncio.wait_for(future, timeout=timeout)
        except asyncio.TimeoutError:
            self._pending_server_commands.pop(request_id, None)
            logger.warning("Server command timed out: %s", command)

    async def send_server_commands(
        self, agent_name: str, commands: list[str], timeout: float = 30.0,
        wait: bool = True,
    ) -> None:
        """Send a batch of server commands in a single round-trip.

        The JS side executes them sequentially with a small delay between
        each ``bot.chat()`` call, then sends one result back.
        """
        if not commands:
            return
        request_id = uuid.uuid4().hex
        await self.sio.emit("brain-server-commands", {
            "id": request_id,
            "agent_name": agent_name,
            "commands": commands,
        })
        if not wait:
            return
        loop = asyncio.get_event_loop()
        future: asyncio.Future[None] = loop.create_future()
        self._pending_server_commands[request_id] = future
        try:
            await asyncio.wait_for(future, timeout=timeout)
        except asyncio.TimeoutError:
            self._pending_server_commands.pop(request_id, None)
            logger.warning("Batch server commands timed out (%d commands)", len(commands))

    async def execute_code(
        self, agent_name: str, code: str, timeout: float = 300.0
    ) -> CodeExecutionResult:
        """Send generated code to JS for SES sandbox execution.

        Returns a :class:`CodeExecutionResult` with output, errors, and success flag.
        """
        request_id = uuid.uuid4().hex
        loop = asyncio.get_event_loop()
        future: asyncio.Future[CodeExecutionResult] = loop.create_future()
        self._pending_execute_code[request_id] = future
        await self.sio.emit("brain-execute-code", {
            "id": request_id,
            "agent_name": agent_name,
            "code": code,
        })
        try:
            return await asyncio.wait_for(future, timeout=timeout)
        except asyncio.TimeoutError:
            self._pending_execute_code.pop(request_id, None)
            logger.warning("Code execution timed out after %.0fs", timeout)
            return CodeExecutionResult(
                output="", runtime_error=f"Code execution timed out after {timeout:.0f}s", success=False,
            )

    # --- Phase 7c: Vision capture ---

    async def capture_vision(
        self,
        agent_name: str,
        look_type: str,
        params: dict[str, Any],
        timeout: float = 10.0,
    ) -> VisionCaptureResult:
        """Ask JS to look at a target, capture a screenshot, and return it.

        Args:
            agent_name: The agent performing the capture.
            look_type: ``"player"`` or ``"position"``.
            params: For player: ``{player_name, direction}``. For position: ``{x, y, z}``.
            timeout: Seconds to wait for the capture result.

        Returns:
            A :class:`VisionCaptureResult` with base64 image and center block info.
        """
        request_id = uuid.uuid4().hex
        loop = asyncio.get_event_loop()
        future: asyncio.Future[VisionCaptureResult] = loop.create_future()
        self._pending_vision_capture[request_id] = future
        await self.sio.emit("brain-vision-capture", {
            "id": request_id,
            "agent_name": agent_name,
            "look_type": look_type,
            "params": params,
        })
        try:
            return await asyncio.wait_for(future, timeout=timeout)
        except asyncio.TimeoutError:
            self._pending_vision_capture.pop(request_id, None)
            logger.warning("Vision capture timed out after %.0fs", timeout)
            return VisionCaptureResult(
                error=f"Vision capture timed out after {timeout:.0f}s", success=False,
            )

    # --- Phase 9: Bot-to-bot chat ---

    async def send_bot_chat(
        self, agent_name: str, target: str, message: str,
        start: bool = False, end: bool = False,
    ) -> None:
        """Send a bot-to-bot chat message via MindServer."""
        await self.sio.emit("brain-send-bot-chat", {
            "agent_name": agent_name,
            "target": target,
            "message": message,
            "start": start,
            "end": end,
        })

    # --- Agent lifecycle ---

    async def create_agent(
        self, settings: dict[str, Any], timeout: float = 60
    ) -> None:
        """Create a new agent via MindServer's create-agent event.

        Args:
            settings: Agent settings dict (must include ``profile`` with at least ``name``).
            timeout: Seconds to wait for the server callback.

        Raises:
            RuntimeError: If the server returns an error.
        """
        result = await self.sio.call("create-agent", settings, timeout=timeout)
        if isinstance(result, dict) and result.get("error"):
            raise RuntimeError(result["error"])

    async def destroy_agent(self, agent_name: str) -> None:
        """Destroy an agent (fire-and-forget)."""
        await self.sio.emit("destroy-agent", agent_name)
        logger.info("Sent destroy-agent for %s", agent_name)

    async def wait_for_agent_in_game(
        self, agent_name: str, timeout: float = 120, poll_interval: float = 2.0
    ) -> None:
        """Poll agent_statuses until the named agent shows ``in_game=True``.

        Raises:
            TimeoutError: If the agent doesn't appear in time.
        """
        deadline = asyncio.get_event_loop().time() + timeout
        while asyncio.get_event_loop().time() < deadline:
            for status in self.agent_statuses:
                if status.name == agent_name and status.in_game:
                    logger.info("Agent %s is in game", agent_name)
                    return
            await asyncio.sleep(poll_interval)
        raise TimeoutError(
            f"Agent {agent_name!r} did not appear in game within {timeout}s"
        )

    # --- Utility ---

    async def wait_for_state(self, timeout: float = 10.0) -> dict[str, AgentFullState]:
        """Wait until at least one state update is received."""
        self._state_event.clear()
        await asyncio.wait_for(self._state_event.wait(), timeout=timeout)
        return self.agent_states
