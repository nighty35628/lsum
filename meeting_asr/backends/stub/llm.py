from __future__ import annotations
import asyncio
from typing import AsyncIterator

from meeting_asr.interfaces.llm import LLMBackend


class StubLLM(LLMBackend):
    """Echoes a canned summary token-by-token for pipeline testing."""

    async def generate(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 512,
        temperature: float = 0.3,
        enable_thinking: bool = False,
    ) -> AsyncIterator[str]:
        last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        canned = (
            "## 议题\n1. 测试议题 — 会议摘要模拟输出\n\n"
            "## 决议\n- 模型未就绪时仍可联调全链路\n\n"
            "## 待办\n- @spk_1: 提供真实模型 (截止: 今晚)\n\n"
            "## 未决问题\n- 无\n\n"
            "## 叙述\n这是 stub LLM 输出的占位摘要。输入长度 "
            f"{len(last_user)} 字符。"
        )
        for ch in canned:
            await asyncio.sleep(0)
            yield ch
