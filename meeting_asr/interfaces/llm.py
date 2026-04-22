from __future__ import annotations
from abc import ABC, abstractmethod
from typing import AsyncIterator


class LLMBackend(ABC):
    @abstractmethod
    def generate(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 512,
        temperature: float = 0.3,
        enable_thinking: bool = False,
    ) -> AsyncIterator[str]: ...
