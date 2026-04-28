from __future__ import annotations
import asyncio
import itertools
import logging
import re
from dataclasses import dataclass, field
from typing import Optional

from meeting_asr.interfaces.asr import ASRBackend
from meeting_asr.pipeline.ring_buffer import RingBuffer

log = logging.getLogger(__name__)

# A "content" character is anything that isn't pure punctuation/whitespace.
_CONTENT_RE = re.compile(r"[^\s\W_]", re.UNICODE)


def _content_len(tokens: list[str]) -> int:
    return sum(1 for t in tokens if _CONTENT_RE.search(t))


def _lcp(a: list[str], b: list[str]) -> list[str]:
    out: list[str] = []
    for x, y in zip(a, b):
        if x == y:
            out.append(x)
        else:
            break
    return out


@dataclass
class HypothesisBuffer:
    """LocalAgreement-2 committed/provisional buffer.

    Port of the core idea from https://github.com/ufal/whisper_streaming
    (whisper_online.py :: HypothesisBuffer), adapted for tokenized ASR hypotheses.
    """
    stable: list[str] = field(default_factory=list)
    _last_hyp: Optional[list[str]] = None

    def commit(self, hyp: list[str]) -> list[str]:
        """Feed a new full hypothesis (over the growing buffer). Returns newly-stable tokens."""
        if len(hyp) < len(self.stable) or hyp[: len(self.stable)] != self.stable:
            # model disagreed with stuff we already committed; refuse to change history.
            # treat the portion *after* `stable` as the new hypothesis body.
            suffix = hyp[len(self.stable):] if hyp[: len(self.stable)] == self.stable else []
        else:
            suffix = hyp[len(self.stable):]

        if self._last_hyp is None:
            self._last_hyp = suffix
            return []

        agreed = _lcp(self._last_hyp, suffix)
        self._last_hyp = suffix
        if not agreed:
            return []
        self.stable += agreed
        # Rebase _last_hyp to drop what just got committed.
        self._last_hyp = suffix[len(agreed):]
        return agreed

    def finalize(self, final_hyp: list[str]) -> list[str]:
        """End of utterance — accept full hypothesis as authoritative, return delta."""
        delta = final_hyp[len(self.stable):] if final_hyp[: len(self.stable)] == self.stable else final_hyp
        self.stable = list(final_hyp)
        self._last_hyp = None
        return delta

    def reset(self) -> None:
        self.stable = []
        self._last_hyp = None


_utt_counter = itertools.count(1)


class ASRScheduler:
    def __init__(self, asr: ASRBackend, ring: RingBuffer,
                 step_sec: float = 1.0, window_sec: float = 10.0,
                 lang: str = "zh"):
        self._asr = asr
        self._ring = ring
        self._step = step_sec
        self._window = window_sec
        self._lang = lang
        self._active_utt: Optional[dict] = None
        # {utt_id, ts_start, buf, last_partial_ts, last_partial_text}

    async def on_speech_start(self, ts: float) -> dict:
        utt_id = f"u_{next(_utt_counter)}"
        self._active_utt = {"utt_id": utt_id, "ts_start": ts, "buf": HypothesisBuffer(),
                            "last_partial_ts": ts, "last_partial_text": ""}
        self._asr.reset()
        log.info("on_speech_start utt=%s ts=%.3f ring=[%.3f,%.3f]",
                 utt_id, ts, self._ring.start_ts, self._ring.end_ts)
        return {"type": "speech_start", "utt_id": utt_id, "ts": ts}

    async def step(self, ts_now: float) -> Optional[dict]:
        if self._active_utt is None:
            return None
        u = self._active_utt
        start = max(u["ts_start"], ts_now - self._window)
        audio = self._ring.slice(start, ts_now)
        if len(audio) < int(16000 * 0.3):    # need at least 300ms for first stab
            return None
        hyp = await asyncio.to_thread(self._asr.transcribe, audio, self._lang)
        u["buf"].commit(hyp.tokens)
        text = "".join(u["buf"].stable) + "".join(hyp.tokens[len(u["buf"].stable):])
        log.debug("step utt=%s slice=[%.3f,%.3f] dur=%.2fs ring_end=%.3f text=%r",
                  u["utt_id"], start, ts_now, (ts_now - start), self._ring.end_ts, text)
        u["last_partial_ts"] = ts_now
        u["last_partial_text"] = text
        return {"type": "partial", "utt_id": u["utt_id"],
                "text": text, "stable": "".join(u["buf"].stable), "ts": ts_now}

    # Pad the final audio with a little context on each side. SenseVoice
    # misrecognises short, tightly-trimmed utterances (returns "。" or the
    # first couple characters only); ~200ms of leading + ~400ms of trailing
    # silence fixes this empirically.
    _FINAL_PAD_PRE_SEC = 0.15
    _FINAL_PAD_POST_SEC = 0.20

    async def on_speech_end(self, ts: float) -> Optional[dict]:
        if self._active_utt is None:
            return None
        u = self._active_utt
        slice_start = max(0.0, u["ts_start"] - self._FINAL_PAD_PRE_SEC)
        slice_end = ts + self._FINAL_PAD_POST_SEC
        audio = self._ring.slice(slice_start, slice_end)
        dur = len(audio) / 16000.0
        hyp = await asyncio.to_thread(self._asr.transcribe, audio, self._lang)

        # What the user last saw on-screen (partial display text, which
        # includes the non-committed hypothesis tail — longer than stable).
        prior_display = u.get("last_partial_text", "") or ""
        prior_display_content = _content_len(list(prior_display))
        final_content = _content_len(hyp.tokens)

        if final_content >= max(1, prior_display_content - 1):
            # Final is at least as complete as what the user saw. Trust it.
            log.info("on_speech_end: accept final dur=%.2fs prior_display=%d final=%d text=%r",
                     dur, prior_display_content, final_content, "".join(hyp.tokens))
            u["buf"].finalize(hyp.tokens)
            text = "".join(u["buf"].stable)
        else:
            # Final regressed (short/empty). Preserve what was on screen.
            log.warning(
                "on_speech_end: rejecting degenerate final "
                "(dur=%.2fs prior_display=%d final=%d final=%r prior=%r)",
                dur, prior_display_content, final_content,
                "".join(hyp.tokens), prior_display,
            )
            text = prior_display
            u["buf"].stable = list(prior_display)
            u["buf"]._last_hyp = None

        out = {
            "type": "final", "utt_id": u["utt_id"],
            "text": text,
            "ts_start": u["ts_start"], "ts_end": ts,
            "extras": hyp.extras,
        }
        self._active_utt = None
        return out
