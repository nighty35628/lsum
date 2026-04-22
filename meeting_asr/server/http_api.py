from __future__ import annotations
import json
import secrets
from pathlib import Path
from typing import Optional
from collections.abc import Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse, JSONResponse


def build_app(session_ctl: dict[str, Callable], store_dir: Path, token: Optional[str]) -> FastAPI:
    app = FastAPI()

    def _auth(req: Request) -> None:
        if token is None:
            return
        h = req.headers.get("authorization", "")
        if not h.startswith("Bearer ") or not secrets.compare_digest(h[7:], token):
            raise HTTPException(401, "unauthorized")

    def _session_path(sid: str) -> Path:
        if "/" in sid or "\\" in sid or sid in ("", ".", "..") or "\x00" in sid:
            raise HTTPException(400, "invalid session id")
        return store_dir / sid

    @app.post("/sessions")
    async def start(req: Request):
        _auth(req)
        sid = await session_ctl["start"]()
        return {"session_id": sid}

    @app.post("/sessions/{sid}/stop")
    async def stop(sid: str, req: Request):
        _auth(req)
        summary = await session_ctl["stop"](sid)
        return summary or {}

    @app.post("/sessions/{sid}/mark")
    async def mark(sid: str, req: Request):
        _auth(req)
        body = await req.json()
        await session_ctl["mark"](sid, body.get("label", ""))
        return {"ok": True}

    @app.post("/sessions/{sid}/rename-speaker")
    async def rename(sid: str, req: Request):
        _auth(req)
        body = await req.json()
        await session_ctl["rename"](sid, body["from"], body["to"])
        return {"ok": True}

    @app.get("/sessions/{sid}/events")
    async def events(sid: str, req: Request):
        _auth(req)
        p = _session_path(sid) / "events.jsonl"
        if not p.exists():
            raise HTTPException(404)
        return PlainTextResponse(p.read_text(), media_type="application/x-ndjson")

    @app.get("/sessions/{sid}/summary")
    async def summary(sid: str, req: Request):
        _auth(req)
        p = _session_path(sid) / "summary.json"
        if not p.exists():
            raise HTTPException(404)
        return JSONResponse(content=json.loads(p.read_text()))

    @app.get("/health")
    async def health(req: Request):
        _auth(req)
        return await session_ctl["health"]()

    return app
