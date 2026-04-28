from __future__ import annotations
import logging
import re
import time
from pathlib import Path

import numpy as np

from meeting_asr.config.schema import ASRRknnConfig
from meeting_asr.interfaces.asr import ASRBackend, ASRHypothesis

log = logging.getLogger(__name__)


class SenseVoiceRKNN(ASRBackend):
    """SenseVoice Small (RKNN2) encoder on RK3588 NPU.

    Assumes the four SenseVoice assets live next to the .rknn file:
        am.mvn
        chn_jpn_yue_eng_ko_spectok.bpe.model
        embedding.npy
    The .rknn encoder accepts [1, 171, 256] float32; utterances longer than
    that are split into ~1.5s windows and the partial results concatenated.
    """

    # 4 control-query tokens prepend the speech frames inside the model input.
    _MAX_SPEECH_FRAMES = 167        # = RKNN_INPUT_LEN(171) - 4 queries
    _FRAME_MS_AFTER_LFR = 60        # LFR-6 stacks 6 × 10 ms → 60 ms hop
    _MAX_SPEECH_SEC = _MAX_SPEECH_FRAMES * _FRAME_MS_AFTER_LFR / 1000.0
    _CONTROL_TOKEN_RE = re.compile(r"<\|[^>]+?\|>")
    _MULTI_PUNCT_RE = re.compile(r"([,，.。!！?？；;：:、])(?:\s*[，,。.!！?？；;：:、])+")

    def __init__(self, cfg: ASRRknnConfig):
        # Deferred imports: these modules are aarch64-only wheels, absent on dev Mac.
        from meeting_asr.backends._vendor.sensevoice_rk import (
            WavFrontend,
            SenseVoiceInferenceSession,
            languages,
        )
        self._languages = languages

        model_path = Path(cfg.model_path)
        # Resolve symlinks so sibling assets (am.mvn, bpe, embedding.npy) are found
        # next to the real .rknn file rather than next to a symlink.
        assets_dir = model_path.resolve().parent
        am_mvn = assets_dir / "am.mvn"
        bpe = assets_dir / "chn_jpn_yue_eng_ko_spectok.bpe.model"
        embed = assets_dir / "embedding.npy"
        for p in (model_path, am_mvn, bpe, embed):
            if not p.exists():
                raise FileNotFoundError(f"SenseVoice asset missing: {p}")

        log.info("loading SenseVoice RKNN encoder from %s", model_path)
        t0 = time.time()
        self._frontend = WavFrontend(str(am_mvn))
        self._session = SenseVoiceInferenceSession(
            str(embed), str(model_path), str(bpe),
        )
        log.info("SenseVoice loaded in %.1fs", time.time() - t0)

    def transcribe(self, audio_f32_16k: np.ndarray, lang: str = "zh") -> ASRHypothesis:
        if audio_f32_16k.size == 0:
            return ASRHypothesis(text="", tokens=[], lang=lang)
        lang_id = self._languages.get(lang, self._languages["auto"])
        segments = self._chunk(audio_f32_16k)
        texts: list[str] = []
        for seg in segments:
            feats = self._frontend.get_features(seg)
            if feats.shape[0] < 1:
                continue
            text = self._session(feats[None, ...], language=lang_id, use_itn=True)
            if text:
                texts.append(text)
        joined = self._clean_text("".join(texts))
        return ASRHypothesis(text=joined, tokens=list(joined), lang=lang)

    def _chunk(self, audio: np.ndarray) -> list[np.ndarray]:
        max_samples = int(self._MAX_SPEECH_SEC * 16000)
        if len(audio) <= max_samples:
            return [audio]
        out = []
        for i in range(0, len(audio), max_samples):
            seg = audio[i : i + max_samples]
            if len(seg) >= 16000 * 0.1:   # drop <100ms tail
                out.append(seg)
        return out

    def reset(self) -> None:
        pass

    @classmethod
    def _clean_text(cls, text: str) -> str:
        cleaned = cls._CONTROL_TOKEN_RE.sub("", text)
        cleaned = re.sub(r"[，,]+\s*([。.!！?？；;])", r"\1", cleaned)
        cleaned = cls._MULTI_PUNCT_RE.sub(r"\1", cleaned)
        cleaned = re.sub(r"([。.!！?？；;])(?:\s*[。.!！?？；;])+", r"\1", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned)
        return cleaned.strip()

    @property
    def max_input_sec(self) -> float:
        return self._MAX_SPEECH_SEC
