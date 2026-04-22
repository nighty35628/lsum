from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np


class SpeakerEmbedder(ABC):
    @abstractmethod
    def embed(self, audio_f32_16k: np.ndarray) -> np.ndarray: ...

    @property
    @abstractmethod
    def dim(self) -> int: ...
