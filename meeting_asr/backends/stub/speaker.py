from __future__ import annotations
import hashlib
import numpy as np
from meeting_asr.interfaces.speaker import SpeakerEmbedder


class StubSpeakerEmbedder(SpeakerEmbedder):
    """Hashes a coarse energy signature to deterministic 192-d unit vector.
    Different energy profiles → different embeddings → clustering will separate them."""
    _DIM = 192

    def embed(self, audio_f32_16k: np.ndarray) -> np.ndarray:
        energy = float(np.sqrt(np.mean(audio_f32_16k * audio_f32_16k) + 1e-12))
        bucket = int(energy * 1000) // 50
        seed = int(hashlib.md5(str(bucket).encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(self._DIM).astype(np.float32)
        v /= np.linalg.norm(v) + 1e-12
        return v

    @property
    def dim(self) -> int:
        return self._DIM
