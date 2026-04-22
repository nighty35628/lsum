from __future__ import annotations
from dataclasses import dataclass
import numpy as np

try:
    from kaldi_native_fbank import FbankOptions, OnlineFbank, FrameExtractionOptions, MelBanksOptions
    HAS_KNF = True
except Exception:  # allow Mac dev without aarch64 wheel
    HAS_KNF = False


@dataclass
class FbankConfig:
    sample_rate: int = 16000
    num_mel_bins: int = 80
    frame_length_ms: float = 25.0
    frame_shift_ms: float = 10.0
    dither: float = 0.0
    window_type: str = "hamming"
    mean_normalize: bool = False   # CAM++ uses True, SenseVoice uses False (model does its own CMVN)


class FbankExtractor:
    def __init__(self, cfg: FbankConfig):
        self.cfg = cfg
        if not HAS_KNF:
            return
        frame = FrameExtractionOptions()
        frame.samp_freq = cfg.sample_rate
        frame.frame_length_ms = cfg.frame_length_ms
        frame.frame_shift_ms = cfg.frame_shift_ms
        frame.dither = cfg.dither
        frame.window_type = cfg.window_type
        mel = MelBanksOptions()
        mel.num_bins = cfg.num_mel_bins
        opts = FbankOptions()
        opts.frame_opts = frame
        opts.mel_opts = mel
        self._opts = opts

    def compute(self, audio_f32_16k: np.ndarray) -> np.ndarray:
        if not HAS_KNF:
            return self._fallback(audio_f32_16k)
        fb = OnlineFbank(self._opts)
        fb.accept_waveform(self.cfg.sample_rate, audio_f32_16k)
        fb.input_finished()
        n = fb.num_frames_ready
        feats = np.stack([fb.get_frame(i) for i in range(n)]).astype(np.float32)
        if self.cfg.mean_normalize:
            feats = feats - feats.mean(axis=0, keepdims=True)
        return feats

    def _fallback(self, audio: np.ndarray) -> np.ndarray:
        n_fft = 512
        hop = int(self.cfg.sample_rate * self.cfg.frame_shift_ms / 1000)
        win = int(self.cfg.sample_rate * self.cfg.frame_length_ms / 1000)
        pad = (-len(audio)) % hop
        audio = np.pad(audio, (0, pad))
        frames = np.lib.stride_tricks.sliding_window_view(audio, win)[::hop]
        frames = frames * np.hamming(win)
        spec = np.fft.rfft(frames, n_fft)
        pwr = (np.abs(spec) ** 2).astype(np.float32)
        pooled = pwr[:, : pwr.shape[1] // self.cfg.num_mel_bins * self.cfg.num_mel_bins]
        pooled = pooled.reshape(pooled.shape[0], self.cfg.num_mel_bins, -1).mean(-1)
        feats = np.log(pooled + 1e-6)
        if self.cfg.mean_normalize:
            feats = feats - feats.mean(0, keepdims=True)
        return feats
