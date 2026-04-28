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
                        input_sr: int = 48000, chunk_ms: int = 20,
                        gain: float = 1.0) -> "AudioSource":
        import logging
        import sounddevice as sd  # lazy import (optional on dev mac)
        log = logging.getLogger(__name__)

        block = int(input_sr * chunk_ms / 1000)

        async def _stream() -> AsyncIterator[np.ndarray]:
            loop = asyncio.get_running_loop()
            q: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=128)

            def _on_chunk(mono: np.ndarray) -> None:
                try:
                    q.put_nowait(mono)
                except asyncio.QueueFull:
                    log.warning("mic queue full, dropping chunk")

            def _cb(indata, frames, time_info, status):
                if status:
                    log.warning("sounddevice status: %s", status)
                arr = np.asarray(indata)
                if arr.ndim > 1:
                    mono = arr.mean(axis=1).astype(np.float32, copy=False)
                else:
                    mono = arr.astype(np.float32, copy=False)
                if input_sr != TARGET_SR:
                    mono = resample_poly(mono, TARGET_SR, input_sr).astype(np.float32)
                if gain != 1.0:
                    mono = np.clip(mono * gain, -1.0, 1.0).astype(np.float32)
                # asyncio.Queue is NOT thread-safe; schedule put on the loop thread.
                loop.call_soon_threadsafe(_on_chunk, mono.copy())

            dev = None if device in ("default", "", None) else device
            try:
                dev_idx = int(dev) if isinstance(dev, str) and dev.isdigit() else dev
            except Exception:
                dev_idx = dev
            log.info("opening mic: device=%s sr=%d block=%d", dev_idx, input_sr, block)
            stream = sd.InputStream(samplerate=input_sr, channels=1,
                                    dtype="float32", blocksize=block,
                                    device=dev_idx, callback=_cb)
            stream.start()
            log.info("mic stream started")
            chunks_yielded = 0
            try:
                while True:
                    chunk = await q.get()
                    chunks_yielded += 1
                    if chunks_yielded == 1 or chunks_yielded % 500 == 0:
                        log.info("mic chunks yielded: %d", chunks_yielded)
                    yield chunk
            finally:
                stream.stop()
                stream.close()
                log.info("mic stream closed (total chunks: %d)", chunks_yielded)
        return cls(_stream)
