import asyncio
from pathlib import Path

from meeting_asr.config.schema import Config
from meeting_asr.pipeline.audio_source import AudioSource
from meeting_asr.pipeline.orchestrator import Orchestrator


async def test_stub_end_to_end(tmp_path):
    cfg = Config()
    cfg.storage.sessions_dir = str(tmp_path)
    cfg.speaker.cluster.observation_sec = 6.0
    cfg.summarizer.rolling.every_sec = 2
    cfg.summarizer.rolling.min_chars = 1
    wav = Path("tests/golden_audio/sample_3speakers.wav")
    cfg.audio.source = "file"
    cfg.audio.file.path = str(wav)
    orch = Orchestrator(cfg)
    # monkey-patch source builder to use faster chunk_ms for test
    orch._build_source = lambda: AudioSource.from_file(wav, chunk_ms=40)

    events: list[dict] = []
    q, unsub = await orch.bus.subscribe()

    async def drain():
        while True:
            events.append(await q.get())

    drain_task = asyncio.create_task(drain())
    sid = await orch.start()
    await orch._recording_task
    await orch.stop()
    await asyncio.sleep(0)
    drain_task.cancel()
    while not q.empty():
        events.append(q.get_nowait())
    await unsub()

    types = [e["type"] for e in events]
    assert "session_start" in types
    assert "final_summary" in types
    assert "session_end" in types
    assert any(t == "final" for t in types)
    assert any(e.get("type") == "speaker_remap" and e.get("reason") == "observation_end"
               for e in events)
    jsonl = Path(tmp_path) / sid / "events.jsonl"
    assert jsonl.exists() and jsonl.read_text().strip()
