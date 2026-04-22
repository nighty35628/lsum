from __future__ import annotations
import asyncio
import time
from pathlib import Path
from typing import Optional

import numpy as np

from meeting_asr.config.schema import Config
from meeting_asr.backends.factory import make_asr, make_vad, make_speaker, make_llm
from meeting_asr.events.bus import EventBus
from meeting_asr.pipeline.audio_source import AudioSource
from meeting_asr.pipeline.ring_buffer import RingBuffer
from meeting_asr.pipeline.streaming_asr import ASRScheduler
from meeting_asr.pipeline.speaker_worker import SpeakerWorker
from meeting_asr.pipeline.diarizer import OnlineDiarizer
from meeting_asr.storage.session_store import SessionStore
from meeting_asr.summarizer.rolling import RollingSummarizer
from meeting_asr.summarizer.final import FinalSummarizer


class Orchestrator:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.source: Optional[AudioSource] = None
        self.bus = EventBus()
        self.ring = RingBuffer(capacity_sec=120, sample_rate=16000)
        self.asr_be = make_asr(cfg)
        self.vad_be = make_vad(cfg)
        self.spk_be = make_speaker(cfg)
        self.llm_be = make_llm(cfg)
        self.asr = ASRScheduler(self.asr_be, self.ring,
                                step_sec=cfg.asr.streaming.step_sec,
                                window_sec=cfg.asr.streaming.window_sec)
        self.spk_worker = SpeakerWorker(self.spk_be, self.ring,
                                        dur_sec=cfg.speaker.subseg.dur_sec,
                                        step_sec=cfg.speaker.subseg.step_sec)
        self.diar = OnlineDiarizer(
            max_speakers=cfg.speaker.cluster.max_speakers,
            delta_new=cfg.speaker.cluster.delta_new,
            merge_cos_sim=cfg.speaker.cluster.merge_cos_sim,
            min_members=cfg.speaker.cluster.min_members,
            observation_sec=cfg.speaker.cluster.observation_sec,
            recluster_every_sec=cfg.speaker.cluster.recluster_every_sec,
        )
        self.store = SessionStore(Path(cfg.storage.sessions_dir), keep_wav=cfg.storage.keep_wav)
        self.rolling = RollingSummarizer(
            self.llm_be, Path(cfg.summarizer.rolling.prompt),
            cfg.summarizer.rolling.every_sec,
            cfg.summarizer.rolling.min_chars,
            cfg.summarizer.rolling.max_output_tokens,
        )
        self.final = FinalSummarizer(
            self.llm_be, Path(cfg.summarizer.final.prompt),
            cfg.summarizer.final.max_output_tokens,
            cfg.summarizer.final.map_chunk_chars,
        )
        self._session_started_at: Optional[float] = None
        self._recording_task: Optional[asyncio.Task] = None
        self._finals: list[dict] = []
        self._rolling_events: list[dict] = []
        self._stop_flag = asyncio.Event()

    async def _emit(self, ev: dict) -> None:
        self.store.write_event(ev)
        await self.bus.publish(ev)

    def _build_source(self) -> AudioSource:
        if self.cfg.audio.source == "file":
            path = self.cfg.audio.file.path
            if not path:
                raise ValueError("audio.source=file but audio.file.path is not set")
            return AudioSource.from_file(path)
        return AudioSource.from_microphone(self.cfg.audio.mic.device,
                                           self.cfg.audio.mic.sample_rate_in)

    async def start(self) -> str:
        if self._recording_task and not self._recording_task.done():
            raise RuntimeError("session already running")
        self.source = self._build_source()
        self._stop_flag = asyncio.Event()
        self._finals = []
        self._rolling_events = []
        sid = self.store.new_session()
        self._session_started_at = time.time()
        await self._emit({"type": "session_start", "session_id": sid, "ts": 0.0,
                          "config": {"asr": self.cfg.asr.backend, "lang": "zh",
                                     "max_speakers": self.cfg.speaker.cluster.max_speakers,
                                     "audio_source": self.cfg.audio.source,
                                     "audio_file": self.cfg.audio.file.path}})
        self._recording_task = asyncio.create_task(self._record_loop())
        return sid

    async def _record_loop(self) -> None:
        t0 = time.time()
        obs_ended = self.cfg.speaker.cluster.observation_sec <= 0
        last_step = 0.0
        try:
            async for chunk in self.source:
                if self._stop_flag.is_set():
                    break
                self.ring.append(chunk)
                self.store.write_audio(chunk)
                ts = time.time() - t0

                vad_events = self.vad_be.process_chunk(chunk)
                for ev in vad_events:
                    if ev.type == "speech_start":
                        out = await self.asr.on_speech_start(ev.ts)
                        out["speaker"] = "prov_?"
                        await self._emit(out)
                    else:
                        out = await self.asr.on_speech_end(ev.ts)
                        if out is None:
                            continue
                        obs = await self.spk_worker.embed_utterance(out["utt_id"],
                                                                    out["ts_start"], out["ts_end"])
                        if obs:
                            avg = np.mean(np.stack([o.embedding for o in obs]), axis=0)
                            spk_id = self.diar.assign(out["utt_id"], avg, ev.ts)
                        else:
                            spk_id = "unknown"
                        out["speaker"] = spk_id
                        self._finals.append(out)
                        await self._emit(out)

                if self.asr._active_utt is not None and ts - last_step >= self.cfg.asr.streaming.step_sec:
                    last_step = ts
                    partial = await self.asr.step(ts)
                    if partial:
                        u = self.asr._active_utt
                        partial["speaker"] = self.diar.utt_to_id.get(u["utt_id"], "prov_?")
                        await self._emit(partial)

                if not obs_ended and ts >= self.cfg.speaker.cluster.observation_sec:
                    obs_ended = True
                    for r in self.diar.end_observation(ts):
                        await self._emit(r)

                for r in self.diar.maybe_recluster(ts):
                    await self._emit(r)

                transcript = self._transcript_str()
                if self.rolling.should_trigger(ts, len(transcript)):
                    ts_start_range = self._rolling_events[-1]["range"][1] if self._rolling_events else 0.0
                    speakers = sorted({f["speaker"] for f in self._finals if f["ts_start"] >= ts_start_range})
                    summary_ev = await self.rolling.summarize(transcript, ts_start_range, ts, list(speakers))
                    self._rolling_events.append(summary_ev)
                    await self._emit(summary_ev)
        except Exception as e:
            await self._emit({"type": "error", "code": "RECORD_LOOP", "msg": str(e)})

    def _transcript_str(self) -> str:
        return "\n".join(f"[{f['speaker']}] {f['text']}" for f in self._finals)

    async def stop(self) -> dict:
        self._stop_flag.set()
        if self._recording_task:
            await self._recording_task
        await self._emit({"type": "status", "state": "stopping",
                          "ts": time.time() - (self._session_started_at or time.time())})
        transcript = self._transcript_str()
        rolling_texts = [e["text"] for e in self._rolling_events]
        meta = {
            "session_id": self.store.session_id,
            "duration_sec": (time.time() - (self._session_started_at or time.time())),
            "participants": self._participants(),
        }
        summary = await self.final.summarize(transcript, rolling_texts, meta)
        await self._emit(summary)
        artifacts = self.store.finalize(summary=summary)
        end_ev = {"type": "session_end", "session_id": self.store.session_id,
                  "ts": meta["duration_sec"], "artifacts": artifacts}
        await self._emit(end_ev)
        return summary

    def _participants(self) -> list[dict]:
        agg: dict[str, dict] = {}
        for f in self._finals:
            s = f["speaker"]
            a = agg.setdefault(s, {"speaker": s, "speak_time_sec": 0.0, "utt_count": 0})
            a["speak_time_sec"] += (f["ts_end"] - f["ts_start"])
            a["utt_count"] += 1
        return list(agg.values())
