from __future__ import annotations
import asyncio
from dataclasses import dataclass
import numpy as np

from meeting_asr.interfaces.speaker import SpeakerEmbedder
from meeting_asr.pipeline.ring_buffer import RingBuffer


@dataclass
class SpeakerObservation:
    utt_id: str
    embedding: np.ndarray       # (dim,)
    ts_start: float
    ts_end: float


class SpeakerWorker:
    def __init__(self, embedder: SpeakerEmbedder, ring: RingBuffer,
                 dur_sec: float = 1.5, step_sec: float = 0.75):
        self._emb = embedder
        self._ring = ring
        self._dur = dur_sec
        self._step = step_sec

    async def embed_utterance(self, utt_id: str, ts_start: float, ts_end: float
                              ) -> list[SpeakerObservation]:
        dur = ts_end - ts_start
        if dur < self._step:
            return []
        # Extend 0.75-1.5s segments to 1.5s by borrowing neighbor audio.
        if dur < self._dur:
            need = self._dur - dur
            pad_left = min(need / 2, ts_start)
            pad_right = need - pad_left
            ts_start_ext = max(0.0, ts_start - pad_left)
            ts_end_ext = min(self._ring.end_ts, ts_end + pad_right)
        else:
            ts_start_ext = ts_start
            ts_end_ext = ts_end
        out: list[SpeakerObservation] = []
        t = ts_start_ext
        while t + self._dur <= ts_end_ext + 1e-6:
            audio = self._ring.slice(t, t + self._dur)
            emb = await asyncio.to_thread(self._emb.embed, audio)
            out.append(SpeakerObservation(utt_id, emb, t, t + self._dur))
            t += self._step
        if not out:
            audio = self._ring.slice(ts_start_ext, ts_end_ext)
            emb = await asyncio.to_thread(self._emb.embed, audio)
            out.append(SpeakerObservation(utt_id, emb, ts_start_ext, ts_end_ext))
        return out
