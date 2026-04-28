from __future__ import annotations
import json
import secrets
from pathlib import Path
from typing import Optional, Any
from collections.abc import Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

WEBUI_DIR = Path(__file__).resolve().parent.parent / "webui" / "static"


def build_app(session_ctl: dict[str, Callable], store_dir: Path,
              token: Optional[str], orch: Any = None) -> FastAPI:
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

    @app.get("/sessions/{sid}/audio")
    async def audio(sid: str, req: Request):
        _auth(req)
        p = _session_path(sid) / "audio.wav"
        if not p.exists():
            raise HTTPException(404)
        return FileResponse(
            p,
            media_type="audio/wav",
            filename=f"{sid}.wav",
        )

    @app.get("/sessions")
    async def list_sessions(req: Request):
        _auth(req)
        if not store_dir.exists():
            return {"sessions": []}
        items = []
        for d in sorted(store_dir.iterdir(), reverse=True):
            if not d.is_dir():
                continue
            has_summary = (d / "summary.json").exists()
            items.append({"id": d.name, "has_summary": has_summary,
                          "mtime": d.stat().st_mtime})
        return {"sessions": items[:50]}

    @app.get("/health")
    async def health(req: Request):
        _auth(req)
        return await session_ctl["health"]()

    if orch is not None:
        @app.get("/api/config")
        async def get_config(req: Request):
            _auth(req)
            return {
                "audio": {
                    "source": orch.cfg.audio.source,
                    "file_path": orch.cfg.audio.file.path,
                    "file_dir": orch.cfg.audio.file.dir,
                },
                "asr_backend": orch.cfg.asr.backend,
                "llm_backend": orch.cfg.llm.backend,
                "ws_port": orch.cfg.server.ws.port,
                "auth_required": token is not None,
            }

        @app.post("/api/config")
        async def set_config(req: Request):
            _auth(req)
            body = await req.json()
            audio = body.get("audio") or {}
            if "source" in audio:
                if audio["source"] not in ("mic", "file"):
                    raise HTTPException(400, "source must be mic or file")
                orch.cfg.audio.source = audio["source"]
            if "file_path" in audio:
                p = audio["file_path"]
                if p:
                    base = Path(orch.cfg.audio.file.dir).resolve()
                    resolved = (base / Path(p).name).resolve()
                    if not str(resolved).startswith(str(base)):
                        raise HTTPException(400, "invalid file path")
                    if not resolved.exists():
                        raise HTTPException(404, "audio file not found")
                    orch.cfg.audio.file.path = str(resolved)
                else:
                    orch.cfg.audio.file.path = None
            return {"ok": True, "audio": {"source": orch.cfg.audio.source,
                                          "file_path": orch.cfg.audio.file.path}}

        @app.get("/api/audio-files")
        async def list_audio_files(req: Request):
            _auth(req)
            base = Path(orch.cfg.audio.file.dir)
            if not base.exists():
                return {"files": [], "dir": str(base.resolve())}
            files = []
            for ext in ("*.wav", "*.flac", "*.mp3", "*.m4a", "*.ogg"):
                for f in base.glob(ext):
                    if f.is_file():
                        files.append({"name": f.name,
                                      "size": f.stat().st_size,
                                      "mtime": f.stat().st_mtime})
            files.sort(key=lambda x: -x["mtime"])
            return {"files": files, "dir": str(base.resolve())}

        @app.get("/api/status")
        async def status(req: Request):
            _auth(req)
            running = orch._recording_task is not None and not orch._recording_task.done()
            return {
                "running": running,
                "session_id": orch.store.session_id if running else None,
                "source": orch.cfg.audio.source,
                "file_path": orch.cfg.audio.file.path,
            }

    if WEBUI_DIR.exists():
        @app.get("/")
        async def root():
            idx = WEBUI_DIR / "index.html"
            if idx.exists():
                return FileResponse(idx)
            raise HTTPException(404)

        app.mount("/ui", StaticFiles(directory=str(WEBUI_DIR)), name="ui")

    return app
