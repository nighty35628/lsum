from __future__ import annotations
import re
from pathlib import Path

from meeting_asr.interfaces.llm import LLMBackend
from .parser import parse_final


# Strip speaker tags like "[spk_0] " and all punctuation/whitespace to judge
# whether we have any real content worth summarizing.
_NON_CONTENT_RE = re.compile(r"[\s\W_]+", re.UNICODE)


def _has_content(transcript: str) -> bool:
    core = re.sub(r"\[[^\]]+\]", " ", transcript)
    core = _NON_CONTENT_RE.sub("", core)
    return len(core) >= 4


class FinalSummarizer:
    # Soft budget for any single LLM prompt's *content* portion (Chinese
    # ~2 char/token, so 4000 chars ≈ 2000 tokens, leaving headroom under
    # the 4096-token RKLLM context for prompt template + max_new_tokens).
    _REDUCE_BUDGET_CHARS = 4000

    def __init__(self, llm: LLMBackend, prompt_path: Path,
                 max_output_tokens: int, map_chunk_chars: int):
        self._llm = llm
        self._tpl = prompt_path.read_text(encoding="utf-8")
        self._max_tok = max_output_tokens
        self._chunk = map_chunk_chars

    async def summarize(self, transcript: str, rolling_summaries: list[str],
                        session_meta: dict) -> dict:
        if not _has_content(transcript) and not any(s.strip() for s in rolling_summaries):
            return {
                "type": "final_summary",
                **session_meta,
                "topics": [],
                "decisions": [],
                "action_items": [],
                "open_questions": [],
                "narrative": "",
                "raw_markdown": "",
            }

        map_outs: list[str] = []
        if len(transcript) <= self._chunk:
            map_outs.append(transcript)
        else:
            for i in range(0, len(transcript), self._chunk):
                chunk = transcript[i : i + self._chunk]
                chunk_sum = await self._one_shot(chunk)
                map_outs.append(chunk_sum)

        # Recursively reduce until everything fits the per-call budget.
        # Without this, long meetings concatenate dozens of map outputs +
        # rolling summaries into one prompt, blow past RKLLM's 4096-token
        # context, and the runtime silently returns "".
        parts = [s for s in rolling_summaries if s.strip()] + [s for s in map_outs if s.strip()]
        raw = await self._budget_reduce(parts)
        parsed = parse_final(raw)
        return {"type": "final_summary", **session_meta, **parsed}

    async def _budget_reduce(self, parts: list[str]) -> str:
        joined = "\n---\n".join(parts)
        if len(joined) <= self._REDUCE_BUDGET_CHARS:
            return await self._one_shot(joined)
        # Split list in half, reduce each half, then reduce the two reduces.
        # Hierarchical fold keeps every prompt under budget regardless of
        # input size.
        mid = max(1, len(parts) // 2)
        left = await self._budget_reduce(parts[:mid])
        right = await self._budget_reduce(parts[mid:])
        return await self._one_shot(left + "\n---\n" + right)

    async def _one_shot(self, content: str) -> str:
        prompt = self._tpl.replace("{content}", content)
        messages = [{"role": "user", "content": prompt}]
        chunks: list[str] = []
        async for tok in self._llm.generate(messages, max_tokens=self._max_tok):
            chunks.append(tok)
        return "".join(chunks).strip()
