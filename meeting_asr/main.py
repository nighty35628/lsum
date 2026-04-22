from __future__ import annotations
import argparse
import asyncio
import logging
import signal
from pathlib import Path

import uvicorn

from meeting_asr.config.schema import load_config
from meeting_asr.pipeline.orchestrator import Orchestrator
from meeting_asr.server.auth import ensure_token
from meeting_asr.server.http_api import build_app
from meeting_asr.server.ws_server import WSServer


def _is_loopback(bind: str) -> bool:
    return bind in ("127.0.0.1", "localhost", "::1")


async def _run(config_path: Path) -> None:
    cfg = load_config(config_path)
    orch = Orchestrator(cfg)

    if cfg.server.auth.required is None:
        needs_auth = not (_is_loopback(cfg.server.ws.bind) and _is_loopback(cfg.server.http.bind))
    else:
        needs_auth = cfg.server.auth.required
    token = ensure_token(Path(cfg.server.auth.token_file)) if needs_auth else None

    ws = WSServer(orch.bus, cfg.server.ws.bind, cfg.server.ws.port, token)
    await ws.start()

    sessions: dict[str, Orchestrator] = {}

    async def start_session():
        sid = await orch.start()
        sessions[sid] = orch
        return sid

    async def stop_session(sid: str):
        return await orch.stop()

    async def mark(sid: str, label: str):
        await orch.bus.publish({"type": "mark", "label": label})

    async def rename(sid: str, fr: str, to: str):
        await orch.bus.publish({"type": "speaker_remap", "from": fr, "to": to,
                                "affected_utts": [], "reason": "user_rename"})

    async def health():
        return {"ok": True, "backends": {"asr": cfg.asr.backend, "llm": cfg.llm.backend}}

    app = build_app({"start": start_session, "stop": stop_session, "mark": mark,
                     "rename": rename, "health": health},
                    Path(cfg.storage.sessions_dir), token, orch=orch)

    config = uvicorn.Config(app, host=cfg.server.http.bind, port=cfg.server.http.port, log_level="info")
    server = uvicorn.Server(config)

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    await asyncio.gather(server.serve(), stop.wait())
    await ws.stop()


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="meeting_asr/config/default.yaml")
    args = ap.parse_args()
    asyncio.run(_run(Path(args.config)))


if __name__ == "__main__":
    main()
