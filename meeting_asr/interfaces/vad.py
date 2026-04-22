from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass
class VADEvent:
    type: Literal["speech_start", "speech_end"]
    ts: float


class VADBackend(ABC):
    @abstractmethod
    def process_chunk(self, audio_f32_16k: np.ndarray) -> list[VADEvent]: ...

    @abstractmethod
    def reset(self) -> None: ...

    @property
    @abstractmethod
    def frame_size_samples(self) -> int: ...
