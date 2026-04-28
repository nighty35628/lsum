from __future__ import annotations

import threading

import numpy as np


class RingBuffer:
    def __init__(self, capacity_sec: float, sample_rate: int = 16000):
        self._cap = int(capacity_sec * sample_rate)
        self._sr = sample_rate
        self._buf = np.zeros(self._cap, dtype=np.float32)
        self._write = 0  # absolute sample index of next write
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._buf.fill(0.0)
            self._write = 0

    def append(self, audio: np.ndarray) -> None:
        with self._lock:
            n = len(audio)
            if n >= self._cap:
                self._buf[:] = audio[-self._cap :]
                self._write += n
                return
            start = self._write % self._cap
            end = start + n
            if end <= self._cap:
                self._buf[start:end] = audio
            else:
                a = self._cap - start
                self._buf[start:] = audio[:a]
                self._buf[: end - self._cap] = audio[a:]
            self._write += n

    @property
    def start_ts(self) -> float:
        with self._lock:
            return max(0, self._write - self._cap) / self._sr

    @property
    def end_ts(self) -> float:
        with self._lock:
            return self._write / self._sr

    def slice(self, ts_start: float, ts_end: float) -> np.ndarray:
        with self._lock:
            s = int(ts_start * self._sr)
            e = int(ts_end * self._sr)
            lo = max(0, self._write - self._cap)
            s = max(s, lo)
            e = min(e, self._write)
            if e <= s:
                return np.zeros(0, dtype=np.float32)
            start = s % self._cap
            n = e - s
            end = start + n
            if end <= self._cap:
                return self._buf[start:end].copy()
            a = self._cap - start
            out = np.empty(n, dtype=np.float32)
            out[:a] = self._buf[start:]
            out[a:] = self._buf[: end - self._cap]
            return out
