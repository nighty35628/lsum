from __future__ import annotations
import hashlib
import numpy as np
from meeting_asr.interfaces.speaker import SpeakerEmbedder


class StubSpeakerEmbedder(SpeakerEmbedder):
    """Placeholder embedder — returns a single constant unit vector for all audio.

    The earlier version hashed audio energy into buckets, but that splits a
    single speaker into many "speakers" whenever their volume varies, which is
    useless. Until a real campplus.onnx is wired up, everything collapses to
    one speaker; a real embedder can replace this without config changes.
    """
    _DIM = 192

    def __init__(self) -> None:
        rng = np.random.default_rng(0)
        v = rng.standard_normal(self._DIM).astype(np.float32)
        v /= np.linalg.norm(v) + 1e-12
        self._vec = v

    def embed(self, audio_f32_16k: np.ndarray) -> np.ndarray:
        return self._vec.copy()

    @property
    def dim(self) -> int:
        return self._DIM
