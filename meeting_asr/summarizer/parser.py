from __future__ import annotations
import re


_HDR = re.compile(r"^##\s+(议题|决议|待办|未决问题|叙述)\s*$", re.M)


def _split_sections(md: str) -> dict[str, str]:
    out: dict[str, str] = {}
    matches = list(_HDR.finditer(md))
    for i, m in enumerate(matches):
        name = m.group(1)
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(md)
        out[name] = md[start:end].strip()
    return out


def _parse_topics(block: str) -> list[dict]:
    out: list[dict] = []
    for ln in block.splitlines():
        m = re.match(r"^\d+\.\s+(.+?)\s*[—\-]\s*(.+)$", ln.strip())
        if m:
            out.append({"title": m.group(1).strip(), "summary": m.group(2).strip()})
    return out


def _parse_bullets(block: str) -> list[str]:
    return [ln.lstrip("-•*0123456789. ").strip()
            for ln in block.splitlines() if ln.strip().startswith(("-", "•", "*"))]


_ACTION_RE = re.compile(
    r"@(?P<owner>\S+)\s*[:：]\s*(?P<task>.+?)(?:\s*\(截止\s*[:：]\s*(?P<due>[^)]+)\))?\s*$"
)


def _parse_actions(block: str) -> list[dict]:
    out: list[dict] = []
    for ln in block.splitlines():
        s = ln.lstrip("-•* ").strip()
        m = _ACTION_RE.match(s)
        if m:
            out.append({"owner": m.group("owner").strip(),
                        "task": m.group("task").strip(),
                        "due": (m.group("due") or "未定").strip(),
                        "topic_idx": None})
    return out


def parse_final(raw_md: str) -> dict:
    sections = _split_sections(raw_md)
    return {
        "topics": _parse_topics(sections.get("议题", "")),
        "decisions": [{"text": t, "topic_idx": None} for t in _parse_bullets(sections.get("决议", ""))],
        "action_items": _parse_actions(sections.get("待办", "")),
        "open_questions": _parse_bullets(sections.get("未决问题", "")),
        "narrative": sections.get("叙述", "").strip(),
        "raw_markdown": raw_md,
    }
