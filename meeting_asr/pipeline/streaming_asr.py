from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional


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
