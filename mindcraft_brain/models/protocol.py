"""Pydantic models for the brain-body bridge protocol."""

from __future__ import annotations

from pydantic import BaseModel


class BrainHandleMessage(BaseModel):
    """JS asks Python to run the full agentic loop."""
    id: str
    agent_name: str
    source: str
    message: str
    behavior_log: str = ""


class BrainHandleMessageDone(BaseModel):
    """Python signals the agentic loop is finished."""
    id: str
    agent_name: str
    used_command: bool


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
