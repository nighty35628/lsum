from __future__ import annotations
import asyncio
from typing import Callable

from .types import Event


class EventBus:
    def __init__(self):
        self._subs: list[asyncio.Queue[Event]] = []
        self._lock = asyncio.Lock()

    async def publish(self, event: Event) -> None:
        async with self._lock:
            subs = list(self._subs)
        for q in subs:
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass  # slow subscriber drops

    async def subscribe(self, maxsize: int = 1024) -> tuple[asyncio.Queue[Event], Callable]:
        q: asyncio.Queue[Event] = asyncio.Queue(maxsize=maxsize)
        async with self._lock:
            self._subs.append(q)

        async def unsub():
            async with self._lock:
                if q in self._subs:
                    self._subs.remove(q)
        return q, unsub
