from __future__ import annotations
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from meeting_asr.events.types import Event


class SessionStore:
    def __init__(self, base_dir: Path, keep_wav: bool = True):
        self._base = Path(base_dir)
        self._base.mkdir(parents=True, exist_ok=True)
        self._keep_wav = keep_wav
        self.session_id: Optional[str] = None
        self._jsonl: Optional[Path] = None
        self._wav: Optional[Path] = None
        self._wav_writer = None

    def new_session(self) -> str:
        sid = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
        self.session_id = sid
        d = self._base / sid
        d.mkdir()
        self._jsonl = d / "events.jsonl"
        if self._keep_wav:
            self._wav = d / "audio.wav"
            self._wav_writer = sf.SoundFile(str(self._wav), mode="w",
                                            samplerate=16000, channels=1, subtype="PCM_16")
        return sid

    def write_event(self, ev: Event) -> None:
        assert self._jsonl is not None
        with self._jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")

    def write_audio(self, audio_f32_16k: np.ndarray) -> None:
        if self._wav_writer is None:
            return
        self._wav_writer.write(audio_f32_16k)

    def finalize(self, summary: Optional[dict] = None) -> dict:
        paths = {"events_jsonl": str(self._jsonl)}
        if self._wav_writer is not None:
            self._wav_writer.close()
            self._wav_writer = None
            paths["audio_wav"] = str(self._wav)
        if summary is not None:
            sp = self._jsonl.parent / "summary.json"
            sp.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
            paths["summary_json"] = str(sp)
        return paths
