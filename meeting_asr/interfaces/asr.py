from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class ASRHypothesis:
    text: str
    tokens: list[str]
    lang: Optional[str] = None
    extras: dict = field(default_factory=dict)
    conf: Optional[float] = None


class ASRBackend(ABC):
    @abstractmethod
    def transcribe(self, audio_f32_16k: np.ndarray, lang: str = "zh") -> ASRHypothesis: ...

    @abstractmethod
    def reset(self) -> None: ...

    @property
    @abstractmethod
    def max_input_sec(self) -> float: ...
