from meeting_asr.summarizer.parser import parse_final


def test_parse_minimal():
    md = """## 议题
1. A — 讨论 A
2. B — 讨论 B

## 决议
- 决定 X

## 待办
- @spk_1: 做 Y (截止: 周五)

## 未决问题
- 问题 Z

## 叙述
段落一。

段落二。
"""
    res = parse_final(md)
    assert len(res["topics"]) == 2
    assert res["topics"][0]["title"] == "A"
    assert res["decisions"][0]["text"] == "决定 X"
    assert res["action_items"][0] == {"owner": "spk_1", "task": "做 Y", "due": "周五", "topic_idx": None}
    assert res["open_questions"] == ["问题 Z"]
    assert "段落一" in res["narrative"]


def test_parse_missing_sections_is_lenient():
    md = "## 议题\n1. A — B"
    res = parse_final(md)
    assert len(res["topics"]) == 1
    assert res["decisions"] == []
    assert res["action_items"] == []
