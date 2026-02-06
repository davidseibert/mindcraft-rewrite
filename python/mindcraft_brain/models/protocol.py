"""Pydantic models for the brain-body bridge protocol."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str


class BrainConnectMessage(BaseModel):
    agent_name: str


class BrainExecuteCommand(BaseModel):
    agent_name: str
    command: str


class BrainPromptRequest(BaseModel):
    """JS asks Python for an LLM response (Phase 1)."""
    agent_name: str
    id: str
    history: list[ChatMessage]
    system_prompt: str


class BrainPromptResponse(BaseModel):
    """Python returns an LLM response to JS (Phase 1)."""
    agent_name: str
    id: str
    response: str
