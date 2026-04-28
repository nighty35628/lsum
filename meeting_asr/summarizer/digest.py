from __future__ import annotations
import logging
import re
from pathlib import Path

from meeting_asr.interfaces.llm import LLMBackend

log = logging.getLogger(__name__)

_HDR = re.compile(r"^##\s+(一句话总结|执行摘要|关键要点)\s*$", re.M)


def _split_sections(md: str) -> dict[str, str]:
    out: dict[str, str] = {}
    matches = list(_HDR.finditer(md))
    for i, m in enumerate(matches):
        name = m.group(1)
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(md)
        out[name] = md[start:end].strip()
    return out


def parse_digest(raw: str) -> dict:
    sec = _split_sections(raw)
    bullets = [
        ln.lstrip("-•* ").strip()
        for ln in sec.get("关键要点", "").splitlines()
        if ln.strip().startswith(("-", "•", "*"))
    ]
    return {
        "digest_gist": sec.get("一句话总结", "").strip(),
        "digest_executive": sec.get("执行摘要", "").strip(),
        "digest_highlights": bullets,
        "digest_markdown": raw,
    }


class MeetingDigest:
    """Single-shot executive summary of the whole meeting.

    Designed to be the "one screen" view a reader sees first — competitors
    (DingTalk / iFlytek) typically lead with a prose paragraph rather than
    structured fields. Emits both the raw markdown and parsed sections so
    the frontend can render either form.
    """

    def __init__(self, llm: LLMBackend, prompt_path: Path,
                 max_output_tokens: int):
        self._llm = llm
        self._tpl = prompt_path.read_text(encoding="utf-8")
        self._max_tok = max_output_tokens

    async def run(self, summary_md: str, rolling_summaries: list[str]) -> dict:
        # Take the *already-compressed* outputs (final summary's markdown +
        # rolling summaries) instead of the raw transcript. A long meeting's
        # raw transcript is tens of thousands of chars and overflows
        # RKLLM's 4096-token context; the summary md is bounded by
        # final.max_output_tokens so it always fits.
        rolls = "\n---\n".join(s for s in rolling_summaries if s.strip())
        if not summary_md.strip() and not rolls:
            return {"digest_gist": "", "digest_executive": "",
                    "digest_highlights": [], "digest_markdown": ""}
        content = (
            "=== 阶段摘要 ===\n" + rolls
            + "\n\n=== 结构化摘要 ===\n" + summary_md
        )
        prompt = self._tpl.replace("{content}", content)
        chunks: list[str] = []
        async for tok in self._llm.generate(
            [{"role": "user", "content": prompt}],
            max_tokens=self._max_tok,
        ):
            chunks.append(tok)
        return parse_digest("".join(chunks).strip())
