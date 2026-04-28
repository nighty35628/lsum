from __future__ import annotations
from pathlib import Path

from meeting_asr.interfaces.llm import LLMBackend


class RollingSummarizer:
    def __init__(self, llm: LLMBackend, prompt_path: Path,
                 every_sec: int, min_chars: int, max_output_tokens: int):
        self._llm = llm
        self._prompt_tpl = prompt_path.read_text(encoding="utf-8")
        self._every = every_sec
        self._min_chars = min_chars
        self._max_tok = max_output_tokens
        self._last_ts = 0.0
        self._last_char_offset = 0

    def should_trigger(self, now: float, transcript_len: int) -> bool:
        if transcript_len - self._last_char_offset < 200:
            return False
        return (
            (now - self._last_ts >= self._every)
            or (transcript_len - self._last_char_offset >= self._min_chars)
        )

    async def summarize(self, transcript: str, ts_start: float, ts_end: float,
                        speakers_in_range: list[str]) -> dict:
        # Only summarize the *delta* since the last rolling — feeding the
        # full growing transcript every 5 min overflows RKLLM's 4096-token
        # context on meetings longer than ~25 min and silently returns "".
        delta = transcript[self._last_char_offset:] if self._last_char_offset else transcript
        prompt = self._prompt_tpl.replace("{transcript}", delta)
        messages = [{"role": "user", "content": prompt}]
        chunks: list[str] = []
        async for tok in self._llm.generate(messages, max_tokens=self._max_tok):
            chunks.append(tok)
        raw = "".join(chunks).strip()
        text, key_points = self._split(raw)
        self._last_ts = ts_end
        self._last_char_offset = len(transcript)
        return {
            "type": "rolling_summary",
            "range": [ts_start, ts_end],
            "speakers_in_range": speakers_in_range,
            "text": text,
            "key_points": key_points,
        }

    def _split(self, raw: str) -> tuple[str, list[str]]:
        if "重点" in raw:
            head, tail = raw.split("重点", 1)
            text = head.strip().rstrip(":").strip()
            kps = [ln.lstrip("-•*0123456789. ").strip()
                   for ln in tail.splitlines() if ln.strip().startswith(("-", "•", "*"))]
            return text, kps[:5]
        return raw.strip(), []
