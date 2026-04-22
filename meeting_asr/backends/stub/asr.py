from __future__ import annotations
import hashlib

import numpy as np

from meeting_asr.interfaces.asr import ASRBackend, ASRHypothesis


STUB_PHRASES = [
    "今天我们开个短会讨论 Q2 预算分配",
    "研发这边想提一下把占比从百分之四十提到百分之四十五",
    "那市场这边的预算是不是要被挤压",
    "我提一个折中方案研发四十二市场二十八",
    "六月底前做一次中期复盘依据执行率调整",
]


class StubASR(ASRBackend):
    def __init__(self):
        self._rng = np.random.default_rng(0)

    def transcribe(self, audio_f32_16k: np.ndarray, lang: str = "zh") -> ASRHypothesis:
        dur = len(audio_f32_16k) / 16000.0
        key = int(hashlib.md5(audio_f32_16k.tobytes()[:4096]).hexdigest(), 16)
        phrase = STUB_PHRASES[key % len(STUB_PHRASES)]
        n_chars = max(1, min(len(phrase), int(dur / 0.15)))
        text = phrase[:n_chars]
        return ASRHypothesis(
            text=text, tokens=list(text), lang=lang,
            extras={"emotion": "NEUTRAL", "events": ["Speech"]},
        )

    def reset(self) -> None:
        self._rng = np.random.default_rng(0)

    @property
    def max_input_sec(self) -> float:
        return 30.0
