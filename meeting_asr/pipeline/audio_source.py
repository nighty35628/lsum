from __future__ import annotations
import asyncio
from pathlib import Path
from typing import AsyncIterator

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


TARGET_SR = 16000


class AudioSource:
    def __init__(self, stream_fn):
        self._stream_fn = stream_fn

    def __aiter__(self) -> AsyncIterator[np.ndarray]:
        return self._stream_fn()

    @classmethod
    def from_file(cls, path: str | Path, chunk_ms: int = 20) -> "AudioSource":
        async def _stream() -> AsyncIterator[np.ndarray]:
            data, sr = sf.read(str(path), dtype="float32", always_2d=False)
            if data.ndim > 1:
                data = data.mean(axis=1)
            if sr != TARGET_SR:
                data = resample_poly(data, TARGET_SR, sr).astype(np.float32)
            chunk = int(TARGET_SR * chunk_ms / 1000)
            for i in range(0, len(data), chunk):
                yield data[i : i + chunk].copy()
                await asyncio.sleep(chunk_ms / 1000 / 2)   # half-realtime feed for tests
        return cls(_stream)

    @classmethod
    def from_microphone(cls, device: str = "default",
                        input_sr: int = 48000, chunk_ms: int = 20) -> "AudioSource":
        import sounddevice as sd  # lazy import (optional on dev mac)

        q: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=128)
        block = int(input_sr * chunk_ms / 1000)

        def _cb(indata, frames, time_info, status):
            mono = indata.mean(axis=1) if indata.ndim > 1 else indata[:, 0] if indata.shape[-1] == 1 else indata
            if input_sr != TARGET_SR:
                mono = resample_poly(mono, TARGET_SR, input_sr).astype(np.float32)
            try:
                q.put_nowait(mono.copy())
            except asyncio.QueueFull:
                pass  # drop; backpressure warning logged by orchestrator

        async def _stream() -> AsyncIterator[np.ndarray]:
            stream = sd.InputStream(samplerate=input_sr, channels=1,
                                    dtype="float32", blocksize=block,
                                    device=None if device == "default" else device,
                                    callback=_cb)
            stream.start()
            try:
                while True:
                    yield await q.get()
            finally:
                stream.stop()
                stream.close()
        return cls(_stream)
