from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from meeting_asr.config.schema import SpeakerOnnxConfig
from meeting_asr.features.fbank import FbankConfig, FbankExtractor
from meeting_asr.interfaces.speaker import SpeakerEmbedder

log = logging.getLogger(__name__)


class CAMPPlusONNX(SpeakerEmbedder):
    """CAM++ speaker embedding model exported to ONNX.

    The expected export signature is documented in `docs/model_conversion.md`:
    `[batch, time, 80] -> [batch, 192]`.
    """

    def __init__(self, cfg: SpeakerOnnxConfig):
        import onnxruntime as ort

        model_path = Path(cfg.model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"CAM++ model missing: {model_path}")

        session_opts = ort.SessionOptions()
        session_opts.log_severity_level = 3
        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=session_opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name

        self._fbank = FbankExtractor(
            FbankConfig(
                sample_rate=16000,
                num_mel_bins=80,
                frame_length_ms=25.0,
                frame_shift_ms=10.0,
                dither=0.0,
                mean_normalize=True,
            )
        )

        probe = np.zeros((1, 200, 80), dtype=np.float32)
        out = self._session.run([self._output_name], {self._input_name: probe})[0]
        self._dim = int(np.asarray(out).reshape(1, -1).shape[-1])
        log.info("loaded CAM++ ONNX model=%s dim=%d", model_path, self._dim)

    def embed(self, audio_f32_16k: np.ndarray) -> np.ndarray:
        audio = np.asarray(audio_f32_16k, dtype=np.float32).reshape(-1)
        feats = self._fbank.compute(audio)
        if feats.ndim != 2 or feats.shape[0] == 0:
            return np.zeros(self._dim, dtype=np.float32)

        out = self._session.run(
            [self._output_name],
            {self._input_name: feats[None, ...].astype(np.float32, copy=False)},
        )[0]
        vec = np.asarray(out, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        return vec

    @property
    def dim(self) -> int:
        return self._dim
