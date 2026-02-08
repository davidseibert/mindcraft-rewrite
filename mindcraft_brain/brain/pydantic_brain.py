"""PydanticAI-powered brain implementation."""

from __future__ import annotations

import logging
from typing import Sequence

from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)

from mindcraft_brain.brain.base import BaseBrain
from mindcraft_brain.models.protocol import BrainPromptRequest, ChatMessage

logger = logging.getLogger(__name__)


class PydanticAIBrain(BaseBrain):
    """Brain that delegates LLM calls to PydanticAI."""

    def __init__(self, model: str = "openai:gpt-4.1-nano") -> None:
        self.model = model
        self.agent = Agent(model)

    @staticmethod
    def _build_messages(
        history: list[ChatMessage],
    ) -> tuple[str, list[ModelMessage]]:
        """Convert JS-style {role, content} history to PydanticAI format.

        Returns (last_user_prompt, prior_message_history).
        PydanticAI expects the last user message as `user_prompt` arg,
        and all prior messages as `message_history`.
        System messages are folded into UserPromptPart with "SYSTEM: " prefix.
        """
        messages: list[ModelMessage] = []

        for msg in history:
            if msg.role == "assistant":
                messages.append(
                    ModelResponse(parts=[TextPart(content=msg.content)])
                )
            else:
                # user and system both become ModelRequest with UserPromptPart
                content = msg.content
                if msg.role == "system":
                    content = f"SYSTEM: {content}"
                messages.append(
                    ModelRequest(parts=[UserPromptPart(content=content)])
                )

        # Extract the last user message as user_prompt
        if messages and isinstance(messages[-1], ModelRequest):
            last_request = messages.pop()
            # Get the text from the last request's UserPromptPart
            last_user_prompt = ""
            for part in last_request.parts:
                if isinstance(part, UserPromptPart):
                    last_user_prompt = part.content if isinstance(part.content, str) else str(part.content)
                    break
            return last_user_prompt, messages

        # Fallback: no user message at end (shouldn't happen in normal flow)
        return "", messages

    async def generate_response(self, request: BrainPromptRequest) -> str:
        """Generate an LLM response using PydanticAI."""
        user_prompt, message_history = self._build_messages(request.history)

        if not user_prompt:
            user_prompt = "(continue)"

        logger.info(
            "Calling PydanticAI: model=%s, history_len=%d, prompt_len=%d",
            self.model,
            len(message_history),
            len(user_prompt),
        )

        result = await self.agent.run(
            user_prompt,
            message_history=message_history,
            instructions=request.system_prompt,
        )
        return result.output
