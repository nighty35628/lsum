from __future__ import annotations
import asyncio
from typing import AsyncIterator

import numpy as np

from meeting_asr.interfaces.vad import VADBackend, VADEvent


class VADWorker:
    def __init__(self, vad: VADBackend):
        self._vad = vad

    async def run(self, audio_in: AsyncIterator[np.ndarray]) -> AsyncIterator[tuple[VADEvent, float]]:
        async for chunk in audio_in:
            events = await asyncio.to_thread(self._vad.process_chunk, chunk)
            for ev in events:
                yield ev, ev.ts
