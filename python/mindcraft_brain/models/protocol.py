"""Pydantic models for the brain-body bridge protocol."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str


class BrainConnectMessage(BaseModel):
    agent_name: str
    mode: str = "prompt"  # "prompt" (Phase 1) or "agentic" (Phase 2)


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


# --- Phase 2 models ---


class CommandInfo(BaseModel):
    name: str
    is_action: bool


class HandleMessageSettings(BaseModel):
    max_commands: int
    show_command_syntax: str  # "full" | "shortened" | "none"


class BrainHandleMessage(BaseModel):
    """JS asks Python to run the full agentic loop."""
    id: str
    agent_name: str
    source: str
    message: str
    max_responses: int | None = None  # None or -1 means unlimited
    history: list[ChatMessage]
    behavior_log: str
    settings: HandleMessageSettings
    command_list: list[CommandInfo]
    blocked_commands: list[str] = []


class BrainHandleMessageDone(BaseModel):
    """Python signals the agentic loop is finished."""
    id: str
    agent_name: str
    used_command: bool


class BrainBuildPrompt(BaseModel):
    """Python asks JS to build the system prompt."""
    id: str
    agent_name: str
    history: list[ChatMessage]
    template: str | None = None


class BrainBuildPromptResult(BaseModel):
    """JS returns the built system prompt."""
    id: str
    agent_name: str
    system_prompt: str


class BrainExecuteCommandRequest(BaseModel):
    """Python asks JS to execute a command."""
    id: str
    agent_name: str
    command: str
    full_response: str
    source: str


class BrainExecuteCommandResult(BaseModel):
    """JS returns the command execution result."""
    id: str
    agent_name: str
    result: str | None


class BrainChatOutput(BaseModel):
    """Python sends a chat message to display in Minecraft."""
    agent_name: str
    message: str
    source: str


class HistoryEntry(BaseModel):
    name: str
    content: str


class BrainHistorySync(BaseModel):
    """Python sends history entries to persist in JS."""
    agent_name: str
    entries: list[HistoryEntry]


class BrainSelfPromptControl(BaseModel):
    """JS sends self-prompter control signals to Python."""
    agent_name: str
    action: str  # "start" | "pause" | "stop"
    prompt: str | None = None


class CodeExecutionResult(BaseModel):
    """Result of executing generated code in the JS SES sandbox."""
    output: str = ""
    lint_error: str | None = None
    runtime_error: str | None = None
    success: bool = False


class VisionCaptureResult(BaseModel):
    """Result of a vision capture request (lookAt + screenshot)."""
    image_base64: str = ""
    center_block: str = ""
    success: bool = False
    error: str | None = None
