from __future__ import annotations
import json
import logging
from typing import Optional

import websockets
from websockets.server import WebSocketServerProtocol

from meeting_asr.events.bus import EventBus
from meeting_asr.server.auth import verify_token

log = logging.getLogger(__name__)


class WSServer:
    def __init__(self, bus: EventBus, host: str, port: int, token: Optional[str]):
        self._bus = bus
        self._host = host
        self._port = port
        self._token = token
        self._server: Optional[websockets.server.Serve] = None

    async def start(self) -> None:
        self._server = await websockets.serve(self._handler, self._host, self._port)
        log.info("WS server listening on ws://%s:%s", self._host, self._port)

    async def _handler(self, ws: WebSocketServerProtocol) -> None:
        if self._token is not None:
            q = ws.request.path.split("?", 1)[1] if "?" in ws.request.path else ""
            if not verify_token(q, self._token):
                await ws.close(code=4401, reason="unauthorized")
                return
        q, unsub = await self._bus.subscribe()
        try:
            while True:
                ev = await q.get()
                await ws.send(json.dumps(ev, ensure_ascii=False))
        except websockets.ConnectionClosed:
            pass
        finally:
            await unsub()

    async def stop(self) -> None:
        if self._server:
            self._server.close()
            await self._server.wait_closed()
