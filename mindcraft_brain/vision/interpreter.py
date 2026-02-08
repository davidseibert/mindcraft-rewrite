"""Vision analysis via PydanticAI — receives a screenshot and returns a text description.

Mirrors the JS ``VisionInterpreter.analyzeImage()`` behavior: sends the image
to a multimodal LLM with a vision-specific system prompt, then appends center
block info to the result.
"""

from __future__ import annotations

import base64
import logging
from typing import TYPE_CHECKING

from pydantic_ai import Agent
from pydantic_ai.messages import BinaryContent

from mindcraft_brain.prompt.renderer import format_stats

if TYPE_CHECKING:
    from mindcraft_brain.models.state import AgentFullState

logger = logging.getLogger(__name__)

# Ported from ``profiles/defaults/_default.json`` ``image_analysis`` field.
VISION_ANALYSIS_TEMPLATE = (
    "You are a Minecraft bot named $NAME that has been given a screenshot of "
    "your current view. Analyze and summarize the view; describe terrain, "
    "blocks, entities, structures, and notable features. Focus on details "
    "relevant to the conversation. Note: the sky is always blue regardless of "
    "weather or time, dropped items are small pink cubes, and blocks below y=0 "
    "do not render. Be extremely concise and correct, respond only with your "
    "analysis, not conversationally. $STATS"
)


class VisionInterpreter:
    """Analyzes Minecraft screenshots using a multimodal LLM."""

    def __init__(self, model: str, agent_name: str) -> None:
        self.model = model
        self.agent_name = agent_name
        self._agent = Agent(model)

    async def analyze(
        self,
        image_base64: str,
        center_block: str,
        agent_state: AgentFullState | None = None,
    ) -> str:
        """Analyze a screenshot and return a text description.

        Args:
            image_base64: JPEG image encoded as base64.
            center_block: Info about the block at screen center (from JS ``blockAtCursor``).
            agent_state: Current agent state for rendering the system prompt.

        Returns:
            Analysis text with center block info appended.
        """
        try:
            image_bytes = base64.b64decode(image_base64)
        except Exception as exc:
            error_msg = f"Error decoding image: {exc}"
            logger.warning(error_msg)
            return f"{error_msg}\n{center_block}" if center_block else error_msg

        # Build vision system prompt
        system_prompt = VISION_ANALYSIS_TEMPLATE.replace("$NAME", self.agent_name)
        if agent_state is not None:
            system_prompt = system_prompt.replace("$STATS", format_stats(agent_state))
        else:
            system_prompt = system_prompt.replace("$STATS", "")

        image_content = BinaryContent(data=image_bytes, media_type="image/jpeg")

        try:
            result = await self._agent.run(
                [  # type: ignore[arg-type]
                    "Describe what you see in this Minecraft screenshot.",
                    image_content,
                ],
                instructions=system_prompt,
            )
            analysis = result.output or ""
        except Exception as exc:
            logger.exception("Vision analysis failed")
            analysis = f"Error analyzing image: {exc}"

        if center_block:
            return f"{analysis}\n{center_block}"
        return analysis
