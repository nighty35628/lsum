from meeting_asr.pipeline.streaming_asr import HypothesisBuffer


def test_empty_initial():
    hb = HypothesisBuffer()
    assert hb.commit(list("abc")) == []
    # second hypothesis: longest common prefix with first is "abc"... but the
    # previous hypothesis didn't commit; LocalAgreement-2 requires two *new* hypotheses.
    assert hb.commit(list("abcd")) == list("abc")


def test_prefix_extends():
    hb = HypothesisBuffer()
    hb.commit(list("abc"))
    committed = hb.commit(list("abcde"))
    assert committed == list("abc")
    # third pass agrees further
    committed = hb.commit(list("abcdef"))
    assert committed == list("de")     # only new delta


def test_divergence_does_not_roll_back():
    hb = HypothesisBuffer()
    hb.commit(list("abc"))
    hb.commit(list("abcd"))      # commits "abc"
    # now model changes tail
    committed = hb.commit(list("abcXY"))
    assert committed == []       # disagreement beyond already-committed → emit nothing new
    assert hb.stable == list("abc")
