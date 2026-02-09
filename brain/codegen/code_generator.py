"""Code generation via PydanticAI — generates JS code and sends it to JS for SES sandbox execution.

Mirrors the retry loop in ``coder.js.generateCode()`` but runs the LLM call
in Python while delegating staging/linting/execution to JS via the bridge.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import logfire
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart

from brain.models.protocol import CodeExecutionResult
from brain.prompt.renderer import render_system_prompt

if TYPE_CHECKING:
    from brain.bridge.client import MindcraftBridge
    from brain.embeddings.skill_library import SkillLibrary
    from brain.models.state import AgentFullState

log = logfire.with_tags("codegen")

MAX_ATTEMPTS = 5
MAX_NO_CODE = 3

# Coding system prompt template — matches ``_default.json`` ``coding`` template
# minus ``$EXAMPLES`` (which uses ``!command()`` syntax incompatible with tool-use).
CODING_SYSTEM_TEMPLATE = (
    "You are an intelligent mineflayer bot $NAME that plays minecraft by writing "
    "javascript codeblocks. Given the conversation, use the provided skills and "
    "world functions to write a js codeblock that controls the mineflayer bot "
    "``` // using this syntax ```. The code will be executed and you will receive "
    "it's output. If an error occurs, write another codeblock and try to fix the "
    "problem. Be maximally efficient, creative, and correct. Be mindful of "
    "previous actions. Do not use commands !likeThis, only use codeblocks. The "
    "code is asynchronous and MUST USE AWAIT for all async function calls, and "
    "must contain at least one await. You have `Vec3`, `skills`, and `world` "
    "imported, and the mineflayer `bot` is given. Do not import other libraries. "
    "Do not use setTimeout or setInterval. Do not speak conversationally, only "
    "use codeblocks. Do any planning in comments. This is extremely important to "
    "me, think step-by-step, take a deep breath and good luck! \n"
    "$SELF_PROMPT\n"
    "Summarized memory:'$MEMORY'\n$STATS\n$INVENTORY\n$CODE_DOCS\n"
    "Conversation:"
)


def _extract_code_block(text: str) -> str | None:
    """Extract code from the first triple-backtick fenced block.

    Returns ``None`` if no code block is found.
    """
    # Match ``` optionally followed by a language tag, then content, then ```
    match = re.search(r"```(?:\w*\n?)(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


def _sanitize_code(code: str) -> str:
    """Strip leading language identifiers (``javascript``, ``js``, etc.)."""
    code = code.strip()
    for prefix in ("Javascript", "javascript", "js"):
        if code.startswith(prefix):
            return code[len(prefix):].strip()
    return code


class CodeGenerator:
    """Generates JS code via a PydanticAI agent and executes it in the JS SES sandbox."""

    def __init__(
        self,
        bridge: MindcraftBridge,
        model: str,
        agent_name: str,
        skill_library: SkillLibrary | None = None,
        code_timeout_mins: float = -1,
        relevant_docs_count: int = 5,
    ) -> None:
        self.bridge = bridge
        self.model = model
        self.agent_name = agent_name
        self.skill_library = skill_library
        self.code_timeout_mins = code_timeout_mins
        self.relevant_docs_count = relevant_docs_count

        # Separate PydanticAI agent for code generation (no tools — pure text)
        self.coding_agent = Agent(model)

    async def generate_code(
        self,
        prompt: str,
        conversation_messages: list[ModelMessage],
        conversation_memory: str = "",
        goal: str | None = None,
    ) -> str:
        """Run the code generation + execution retry loop.

        Args:
            prompt: The user's action request (e.g. "build a dirt platform").
            conversation_messages: Current conversation history for context.
            goal: The agent's current self-prompting goal, if any.

        Returns:
            Summary string describing the generated code and its output.
        """
        # Build coding system prompt
        system_prompt = await self._build_coding_system_prompt(
            prompt, conversation_memory, goal,
        )

        # Start with conversation context + code generation trigger
        messages: list[ModelMessage] = list(conversation_messages)
        messages.append(
            ModelRequest(parts=[
                UserPromptPart(content="Code generation started. Write code in codeblock in your response:"),
            ])
        )

        no_code_failures = 0
        code_timeout = self.code_timeout_mins * 60 if self.code_timeout_mins > 0 else 300.0

        for attempt in range(MAX_ATTEMPTS):
            log.info("Code generation attempt {attempt}/{max_attempts}", attempt=attempt + 1, max_attempts=MAX_ATTEMPTS)

            # Call the coding LLM
            result = await self.coding_agent.run(
                prompt,
                message_history=messages,
                instructions=system_prompt,
            )
            response_text = result.output

            # Extract code from backticks
            code = _extract_code_block(response_text)
            if code is None:
                no_code_failures += 1
                if no_code_failures >= MAX_NO_CODE:
                    log.warn("Agent would not write code after {no_code_failures} attempts", no_code_failures=no_code_failures)
                    return "Action failed, agent would not write code."

                log.warn("No code block in response (attempt {attempt}), retrying", attempt=attempt + 1)
                messages.append(
                    ModelResponse(parts=[TextPart(content=response_text)])
                )
                messages.append(
                    ModelRequest(parts=[
                        UserPromptPart(
                            content="Error: no code provided. Write code in codeblock in your response. ``` // example ```"
                        ),
                    ])
                )
                continue

            code = _sanitize_code(code)

            # Send code to JS for staging, linting, and execution
            exec_result: CodeExecutionResult = await self.bridge.execute_code(
                self.agent_name, code, timeout=code_timeout,
            )

            if exec_result.lint_error:
                log.warn("Lint error:\n{lint_error}", lint_error=exec_result.lint_error)
                messages.append(
                    ModelResponse(parts=[TextPart(content=response_text)])
                )
                messages.append(
                    ModelRequest(parts=[
                        UserPromptPart(
                            content=f"Error: Code lint error:\n{exec_result.lint_error}\nPlease try again."
                        ),
                    ])
                )
                continue

            if exec_result.runtime_error:
                log.warn("Runtime error: {runtime_error}", runtime_error=exec_result.runtime_error)
                messages.append(
                    ModelResponse(parts=[TextPart(content=response_text)])
                )
                messages.append(
                    ModelRequest(parts=[
                        UserPromptPart(
                            content=(
                                f"Code Output:\n{exec_result.output}\n"
                                f"CODE EXECUTION THREW ERROR: {exec_result.runtime_error}\n"
                                f"Please try again:"
                            )
                        ),
                    ])
                )
                continue

            # Success!
            summary = (
                f"Agent wrote this code: \n```{code}```\n"
                f"Code Output:\n{exec_result.output}"
            )
            log.info("Code generation succeeded on attempt {attempt}", attempt=attempt + 1)
            return summary

        return f"Code generation failed after {MAX_ATTEMPTS} attempts."

    async def _build_coding_system_prompt(
        self,
        prompt: str,
        memory: str = "",
        goal: str | None = None,
    ) -> str:
        """Build the system prompt for the coding LLM."""
        state = self.bridge.agent_states.get(self.agent_name)
        if state is None:
            # Fallback: use template with empty placeholders
            return CODING_SYSTEM_TEMPLATE.replace("$NAME", self.agent_name)

        # Get relevant skill docs if skill library is available
        code_docs = ""
        if self.skill_library is not None:
            try:
                code_docs = await self.skill_library.get_relevant(
                    prompt, self.relevant_docs_count,
                )
            except Exception:
                log.warn("Failed to get relevant skill docs", _exc_info=True)

        return render_system_prompt(
            template=CODING_SYSTEM_TEMPLATE,
            state=state,
            agent_name=self.agent_name,
            memory=memory,
            goal=goal,
            code_docs=code_docs,
        )
