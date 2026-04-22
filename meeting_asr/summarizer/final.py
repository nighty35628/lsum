from __future__ import annotations
from pathlib import Path

from meeting_asr.interfaces.llm import LLMBackend
from .parser import parse_final


class FinalSummarizer:
    def __init__(self, llm: LLMBackend, prompt_path: Path,
                 max_output_tokens: int, map_chunk_chars: int):
        self._llm = llm
        self._tpl = prompt_path.read_text(encoding="utf-8")
        self._max_tok = max_output_tokens
        self._chunk = map_chunk_chars

    async def summarize(self, transcript: str, rolling_summaries: list[str],
                        session_meta: dict) -> dict:
        map_outs: list[str] = []
        if len(transcript) <= self._chunk:
            map_outs.append(transcript)
        else:
            for i in range(0, len(transcript), self._chunk):
                chunk = transcript[i : i + self._chunk]
                chunk_sum = await self._one_shot(chunk)
                map_outs.append(chunk_sum)

        reduce_input = (
            "\n\n=== 阶段摘要 ===\n" + "\n---\n".join(rolling_summaries)
            + "\n\n=== Map 摘要 ===\n" + "\n---\n".join(map_outs)
        )
        raw = await self._one_shot(reduce_input)
        parsed = parse_final(raw)
        return {"type": "final_summary", **session_meta, **parsed}

    async def _one_shot(self, content: str) -> str:
        prompt = self._tpl.replace("{content}", content)
        messages = [{"role": "user", "content": prompt}]
        chunks: list[str] = []
        async for tok in self._llm.generate(messages, max_tokens=self._max_tok):
            chunks.append(tok)
        return "".join(chunks).strip()
