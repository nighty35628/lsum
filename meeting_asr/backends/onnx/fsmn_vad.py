from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from meeting_asr.config.schema import VADOnnxConfig
from meeting_asr.interfaces.vad import VADEvent, VADBackend

log = logging.getLogger(__name__)


class FSMNVadONNX(VADBackend):
    """FSMN-VAD wrapper around the vendored SenseVoice reference implementation.

    The official reference bundle ships the ONNX model together with
    `fsmn-config.yaml` and `fsmn-am.mvn`. We infer the asset directory from the
    configured model path and then feed audio incrementally through
    `infer_online`, translating returned segment boundaries into the project's
    `speech_start` / `speech_end` events.
    """

    _FRAME_SIZE_SAMPLES = 160  # 10 ms at 16 kHz
    _FRAME_LEN_SAMPLES = 400   # 25 ms fbank window at 16 kHz
    # FSMN's LFR stacks 6 fbank frames (25ms window, 10ms stride). A 20ms audio
    # chunk yields ~2 fbank frames — not enough for a single LFR output, so
    # infer_online never sees features and no events fire. Accumulate at least
    # 100ms (~10 fbank frames) before invoking the model.
    _MIN_WAVE_SAMPLES = 1600   # 100 ms at 16 kHz

    def __init__(self, cfg: VADOnnxConfig):
        from meeting_asr.backends._vendor.sensevoice_rk import FSMNVad

        self._cfg = cfg
        model_path = Path(cfg.model_path)
        assets_dir = model_path.resolve().parent
        required = (
            model_path,
            assets_dir / "fsmn-config.yaml",
            assets_dir / "fsmn-am.mvn",
        )
        for path in required:
            if not path.exists():
                raise FileNotFoundError(f"FSMN-VAD asset missing: {path}")

        log.info("loading FSMN-VAD assets from %s", assets_dir)
        self._model = FSMNVad(assets_dir)
        self._in_cache: list[np.ndarray] | None = None
        self._pending_audio = np.zeros(0, dtype=np.float32)
        # Carry over the samples that belong to the next-frame boundary.
        # `extract_feature` recreates a fresh OnlineFbank per call, so without
        # a carry the first `frame_length - frame_shift` samples of every call
        # are wasted and VAD's frm_cnt accumulates ~80% of real audio time —
        # its reported speech_start / speech_end timestamps then point at
        # older audio in the ring.
        self._carry = np.zeros(0, dtype=np.float32)

    def process_chunk(self, audio_f32_16k: np.ndarray) -> list[VADEvent]:
        audio = np.asarray(audio_f32_16k, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return []
        self._pending_audio = np.concatenate([self._pending_audio, audio])
        if self._pending_audio.size < self._MIN_WAVE_SAMPLES:
            return []
        new_audio = self._pending_audio
        self._pending_audio = np.zeros(0, dtype=np.float32)

        # Prepend the carry so the fresh OnlineFbank produces frames that are
        # frame-shift-aligned with the previous call's output.
        block = np.concatenate([self._carry, new_audio]) if self._carry.size else new_audio

        feats, _ = self._model.extract_feature(block)
        if feats.size == 0:
            # Still save a carry so the next call can retry with more context.
            self._carry = block[-(self._FRAME_LEN_SAMPLES - self._FRAME_SIZE_SAMPLES):] \
                if block.size > (self._FRAME_LEN_SAMPLES - self._FRAME_SIZE_SAMPLES) else block.copy()
            return []

        # Keep samples that extend past the last emitted frame's start offset,
        # so the next block picks up exactly where this one stopped emitting.
        num_frames = int(feats.shape[0])
        consumed_samples = num_frames * self._FRAME_SIZE_SAMPLES
        if block.size > consumed_samples:
            self._carry = block[consumed_samples:].copy()
        else:
            self._carry = np.zeros(0, dtype=np.float32)

        segments, self._in_cache = self._model.vad.infer_online(
            feats[None, ...],
            block[None, ...],
            in_cache=self._in_cache,
            is_final=False,
            max_end_sil=self._cfg.min_silence_ms,
        )

        events: list[VADEvent] = []
        for start_ms, end_ms in segments:
            if start_ms >= 0:
                events.append(VADEvent("speech_start", start_ms / 1000.0))
            if end_ms >= 0:
                events.append(VADEvent("speech_end", end_ms / 1000.0))
        return events

    def reset(self) -> None:
        self._model.vad.all_reset_detection()
        self._in_cache = None
        self._pending_audio = np.zeros(0, dtype=np.float32)
        self._carry = np.zeros(0, dtype=np.float32)

    @property
    def frame_size_samples(self) -> int:
        return self._FRAME_SIZE_SAMPLES
