"""Abstract base class for brain implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod

from mindcraft_brain.models.protocol import BrainPromptRequest


class BaseBrain(ABC):
    """Base class for LLM brain implementations.

    Phase 1 will provide a PydanticAI implementation.
    """

    @abstractmethod
    async def generate_response(self, request: BrainPromptRequest) -> str:
        """Generate an LLM response for the given prompt request."""
        ...
