from __future__ import annotations
import numpy as np

from meeting_asr.interfaces.vad import VADBackend, VADEvent


class StubVAD(VADBackend):
    """RMS-based VAD fallback used when the model VAD is unavailable or unstable."""

    def __init__(self, frame_ms: int = 20, threshold: float = 0.0025,
                 min_silence_ms: int = 500, min_speech_ms: int = 250):
        self._frame_size = int(16000 * frame_ms / 1000)
        self._threshold = threshold
        self._min_silence = min_silence_ms / 1000.0
        self._min_speech = min_speech_ms / 1000.0
        self._buf = np.zeros(0, dtype=np.float32)
        self._ts = 0.0
        self._in_speech = False
        self._since_toggle = 0.0
        self._pending_start: float | None = None

    def process_chunk(self, audio: np.ndarray) -> list[VADEvent]:
        self._buf = np.concatenate([self._buf, audio])
        out: list[VADEvent] = []
        while len(self._buf) >= self._frame_size:
            frame = self._buf[: self._frame_size]
            self._buf = self._buf[self._frame_size :]
            rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
            is_speech = rms > self._threshold
            frame_dur = self._frame_size / 16000.0
            self._ts += frame_dur
            if is_speech != self._in_speech:
                self._since_toggle += frame_dur
                required = self._min_speech if is_speech else self._min_silence
                if self._since_toggle >= required:
                    self._in_speech = is_speech
                    self._since_toggle = 0.0
                    if is_speech:
                        out.append(VADEvent("speech_start", self._ts - required))
                    else:
                        out.append(VADEvent("speech_end", self._ts))
            else:
                self._since_toggle = 0.0
        return out

    def reset(self) -> None:
        self.__init__()

    @property
    def frame_size_samples(self) -> int:
        return self._frame_size
