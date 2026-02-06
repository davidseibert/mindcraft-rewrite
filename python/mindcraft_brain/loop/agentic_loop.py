"""Agentic loop — runs LLM → detect command → execute → get result → loop.

Port of the inner handleMessage loop from src/agent/agent.js (lines 317-379).
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import TYPE_CHECKING
from uuid import uuid4

from mindcraft_brain.loop.command_utils import (
    command_exists,
    contains_command,
    is_action,
    trunc_command_message,
)
from mindcraft_brain.models.protocol import (
    BrainBuildPromptResult,
    BrainExecuteCommandResult,
    ChatMessage,
    CommandInfo,
    HandleMessageSettings,
    HistoryEntry,
)

if TYPE_CHECKING:
    from mindcraft_brain.bridge.client import MindcraftBridge
    from mindcraft_brain.brain.base import BaseBrain

logger = logging.getLogger(__name__)


class AgenticLoop:
    """Runs the multi-step reasoning loop: LLM → command → execute → loop."""

    def __init__(
        self,
        bridge: MindcraftBridge,
        brain: BaseBrain,
        agent_name: str,
    ) -> None:
        self.bridge = bridge
        self.brain = brain
        self.agent_name = agent_name
        self.last_history: list[ChatMessage] = []

    async def handle_message(
        self,
        source: str,
        message: str,
        max_responses: int | None,
        history: list[ChatMessage],
        behavior_log: str,
        settings: HandleMessageSettings,
        command_list: list[CommandInfo],
    ) -> bool:
        """Run the agentic loop. Returns True if any command was used."""
        used_command = False
        local_history = list(history)

        if max_responses is None or max_responses == -1:
            max_responses = 999  # effectively infinite

        # Add behavior log if present
        if behavior_log:
            entry = ChatMessage(role="system", content=behavior_log)
            local_history.append(entry)
            await self.bridge.send_history_sync(
                self.agent_name, [HistoryEntry(name="system", content=behavior_log)]
            )

        # Add the incoming message
        entry = ChatMessage(role="user" if source != "system" and source != self.agent_name else "system", content=message)
        local_history.append(entry)
        await self.bridge.send_history_sync(
            self.agent_name, [HistoryEntry(name=source, content=message)]
        )

        for i in range(max_responses):
            # 1. Request system prompt from JS
            system_prompt = await self._request_build_prompt(local_history)

            # 2. Call LLM
            from mindcraft_brain.models.protocol import BrainPromptRequest
            request = BrainPromptRequest(
                agent_name=self.agent_name,
                id=str(uuid4()),
                history=local_history,
                system_prompt=system_prompt,
            )
            try:
                res = await self.brain.generate_response(request)
            except Exception as e:
                logger.error("LLM call failed: %s", e)
                break

            if not res or not res.strip():
                logger.warning("Empty LLM response")
                break

            # 3. Check hallucination
            if "(FROM OTHER BOT)" in res:
                logger.warning("LLM hallucinated message as another bot, retrying...")
                continue

            # 4. Strip </think> tags
            if "</think>" in res:
                res = res.split("</think>", 1)[1]

            # 5. Detect command
            command_name = contains_command(res)

            if command_name:
                res = trunc_command_message(res)
                # Add assistant response to local history + sync
                local_history.append(ChatMessage(role="assistant", content=res))
                await self.bridge.send_history_sync(
                    self.agent_name, [HistoryEntry(name=self.agent_name, content=res)]
                )

                # Validate command exists
                if not command_exists(command_name, command_list):
                    error_msg = f"Command {command_name} does not exist."
                    local_history.append(ChatMessage(role="system", content=error_msg))
                    await self.bridge.send_history_sync(
                        self.agent_name, [HistoryEntry(name="system", content=error_msg)]
                    )
                    logger.warning("Agent hallucinated command: %s", command_name)
                    continue

                # Send execute command to JS (includes chat output)
                execute_result = await self._request_execute_command(
                    command_name, res, source
                )

                used_command = True

                if execute_result is not None:
                    local_history.append(ChatMessage(role="system", content=execute_result))
                    await self.bridge.send_history_sync(
                        self.agent_name,
                        [HistoryEntry(name="system", content=execute_result)],
                    )
                else:
                    break  # null result means stop

            else:
                # Chat response — add to history + send to display
                local_history.append(ChatMessage(role="assistant", content=res))
                await self.bridge.send_history_sync(
                    self.agent_name, [HistoryEntry(name=self.agent_name, content=res)]
                )
                await self.bridge.send_chat_output(self.agent_name, res, source)
                break

        self.last_history = local_history
        return used_command

    async def _request_build_prompt(self, history: list[ChatMessage]) -> str:
        """Ask JS to build the system prompt via brain-build-prompt round-trip."""
        request_id = str(uuid4())
        future: asyncio.Future[str] = asyncio.get_event_loop().create_future()
        self.bridge._pending_build_prompts[request_id] = future

        await self.bridge.sio.emit(
            "brain-build-prompt",
            {"id": request_id, "agent_name": self.agent_name, "history": [m.model_dump() for m in history]},
        )

        return await asyncio.wait_for(future, timeout=30.0)

    async def _request_execute_command(
        self, command: str, full_response: str, source: str
    ) -> str | None:
        """Ask JS to execute a command via brain-execute-command round-trip."""
        request_id = str(uuid4())
        future: asyncio.Future[str | None] = asyncio.get_event_loop().create_future()
        self.bridge._pending_execute_commands[request_id] = future

        await self.bridge.sio.emit(
            "brain-execute-command",
            {
                "id": request_id,
                "agent_name": self.agent_name,
                "command": command,
                "full_response": full_response,
                "source": source,
            },
        )

        return await asyncio.wait_for(future, timeout=120.0)
