"""Conversation history with in-memory summarization.

Ports the JS ``History`` class (src/agent/history.js) to Python,
using PydanticAI ``ModelMessage`` as the native message format.
"""

from __future__ import annotations

import json
import logfire
from typing import Any

from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

log = logfire.with_tags("history")

# Default from JS settings.max_messages — caller can override.
DEFAULT_MAX_MESSAGES = 20
SUMMARY_CHUNK_SIZE = 5
MEMORY_MAX_CHARS = 500

# Matches the original JS ``saving_memory`` prompt template.
SAVING_MEMORY_PROMPT = (
    "You are a minecraft bot named $NAME that has been talking and playing "
    "minecraft by using commands. Update your memory by summarizing the "
    "following conversation and your old memory in your next response. "
    "Prioritize preserving important facts, things you've learned, useful "
    "tips, and long term reminders. Do Not record stats, inventory, or docs! "
    "Only save transient information from your chat history. You're limited "
    "to 500 characters, so be extremely brief and minimize words. Compress "
    "useful information. \nOld Memory: '$MEMORY'\nRecent conversation: "
    "\n$TO_SUMMARIZE\nSummarize your old memory and recent conversation "
    "into a new memory, and respond only with the unwrapped memory text: "
)


class ConversationHistory:
    """Manages conversation messages and in-memory summarization."""

    def __init__(
        self,
        agent_name: str,
        model: Any,
        max_messages: int = DEFAULT_MAX_MESSAGES,
    ) -> None:
        self.agent_name = agent_name
        self.model = model
        self.max_messages = max_messages

        self.messages: list[ModelMessage] = []
        self.memory: str = ""

        # Lightweight summarization agent (no tools).
        self._summary_agent = Agent(model)

    # ------------------------------------------------------------------
    # Adding messages
    # ------------------------------------------------------------------

    async def add(self, name: str, content: str) -> None:
        """Add a message with JS-compatible role mapping.

        - ``"system"`` → system-prefixed user prompt
        - agent's own name → assistant response
        - anything else → user message with ``"name: content"`` prefix
        """
        if name == "system":
            self.messages.append(
                ModelRequest(parts=[UserPromptPart(content=f"SYSTEM: {content}")])
            )
        elif name == self.agent_name:
            self.messages.append(ModelResponse(parts=[TextPart(content=content)]))
        else:
            self.messages.append(
                ModelRequest(parts=[UserPromptPart(content=f"{name}: {content}")])
            )

        if len(self.messages) >= self.max_messages:
            await self._summarize_and_trim()

    async def update_from_result(self, all_messages: list[ModelMessage]) -> None:
        """Replace messages with PydanticAI run output, then check summarization."""
        self.messages = list(all_messages)
        if len(self.messages) >= self.max_messages:
            await self._summarize_and_trim()

    # ------------------------------------------------------------------
    # Summarization
    # ------------------------------------------------------------------

    async def _summarize_and_trim(self) -> None:
        """Splice oldest messages, summarize them, append to full history."""
        chunk = self.messages[:SUMMARY_CHUNK_SIZE]
        self.messages = self.messages[SUMMARY_CHUNK_SIZE:]

        # Keep moving messages into the chunk until the remainder starts with
        # a clean user prompt.  This avoids orphaned tool returns (ToolReturnPart
        # without a preceding ToolCallPart) which OpenAI rejects, and also
        # handles the JS-equivalent rule of moving leading assistant messages.
        while self.messages and not _is_user_prompt(self.messages[0]):
            chunk.append(self.messages.pop(0))

        await self._summarize_memories(chunk)

    async def _summarize_memories(self, chunk: list[ModelMessage]) -> None:
        """Call a no-tools LLM to summarize the chunk into memory."""
        turns = messages_to_chat_dicts(chunk)
        to_summarize = stringify_turns(turns)

        prompt = SAVING_MEMORY_PROMPT.replace("$NAME", self.agent_name)
        prompt = prompt.replace("$MEMORY", self.memory)
        prompt = prompt.replace("$TO_SUMMARIZE", to_summarize)

        try:
            result = await self._summary_agent.run(prompt)
            new_memory = result.output or ""

            # Strip </think> tags (reasoning models)
            if "</think>" in new_memory:
                new_memory = new_memory.split("</think>", 1)[1]

            new_memory = new_memory.strip()
            if len(new_memory) > MEMORY_MAX_CHARS:
                new_memory = (
                    new_memory[:MEMORY_MAX_CHARS]
                    + "...(Memory truncated to 500 chars. Compress it more next time)"
                )
            self.memory = new_memory
            log.info("Memory updated ({num_chars} chars)", num_chars=len(self.memory))
        except Exception:
            log.exception("Failed to summarize memories")

    def clear(self) -> None:
        """Reset messages and memory."""
        self.messages = []
        self.memory = ""

    # ------------------------------------------------------------------
    # Chat-dict helpers (for JS interop and summarization)
    # ------------------------------------------------------------------


def _is_user_prompt(msg: ModelMessage) -> bool:
    """Return True if *msg* is a ModelRequest containing a UserPromptPart.

    Tool-return-only requests and ModelResponse (assistant) messages return False,
    so the trimmer keeps pulling them into the chunk until it reaches a real user turn.
    """
    if not isinstance(msg, ModelRequest):
        return False
    return any(isinstance(p, UserPromptPart) for p in msg.parts)


def messages_to_chat_dicts(messages: list[ModelMessage]) -> list[dict[str, str]]:
    """Convert PydanticAI ``ModelMessage`` list to ``[{role, content}]`` dicts.

    Includes tool calls as ``[Called tool: name(args)]`` and tool returns
    as system messages so they appear in summarization and history.
    """
    result: list[dict[str, str]] = []
    for msg in messages:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, UserPromptPart):
                    content = part.content if isinstance(part.content, str) else str(part.content)
                    if content.startswith("SYSTEM: "):
                        result.append({"role": "system", "content": content[8:]})
                    else:
                        result.append({"role": "user", "content": content})
                elif isinstance(part, ToolReturnPart):
                    result.append({
                        "role": "system",
                        "content": f"[Tool {part.tool_name} returned: {part.content}]",
                    })
        elif isinstance(msg, ModelResponse):
            parts_text: list[str] = []
            for part in msg.parts:
                if isinstance(part, TextPart):
                    parts_text.append(part.content)
                elif isinstance(part, ToolCallPart):
                    args = json.dumps(part.args) if isinstance(part.args, dict) else str(part.args)
                    parts_text.append(f"[Called tool: {part.tool_name}({args})]")
            if parts_text:
                result.append({"role": "assistant", "content": "\n".join(parts_text)})
    return result


def chat_dicts_to_messages(turns: list[dict[str, str]]) -> list[ModelMessage]:
    """Convert ``[{role, content}]`` dicts back to ``ModelMessage`` list.

    Tool structure is lost (which is fine for loaded context).
    """
    messages: list[ModelMessage] = []
    for turn in turns:
        role = turn.get("role", "user")
        content = turn.get("content", "")
        if role == "assistant":
            messages.append(ModelResponse(parts=[TextPart(content=content)]))
        elif role == "system":
            messages.append(
                ModelRequest(parts=[UserPromptPart(content=f"SYSTEM: {content}")])
            )
        else:
            messages.append(
                ModelRequest(parts=[UserPromptPart(content=content)])
            )
    return messages


def stringify_turns(turns: list[dict[str, str]]) -> str:
    """Format turns as human-readable text matching JS ``stringifyTurns()``.

    - ``assistant`` → ``"Your output:\\n..."``
    - ``system`` → ``"System output: ..."``
    - ``user`` → ``"User input: ..."``
    """
    parts: list[str] = []
    for turn in turns:
        role = turn.get("role", "user")
        content = turn.get("content", "")
        if role == "assistant":
            parts.append(f"Your output:\n{content}")
        elif role == "system":
            parts.append(f"System output: {content}")
        else:
            parts.append(f"User input: {content}")
    return "\n".join(parts)
