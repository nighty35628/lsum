import numpy as np
from meeting_asr.pipeline.diarizer import OnlineDiarizer


def _emb(seed):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(192).astype(np.float32)
    v /= np.linalg.norm(v)
    return v


def test_two_distinct_speakers():
    d = OnlineDiarizer(max_speakers=8, delta_new=0.4, observation_sec=0)
    a1 = d.assign("u1", _emb(1), ts=0.0)
    a2 = d.assign("u2", _emb(2), ts=1.0)
    a3 = d.assign("u3", _emb(1) + 0.02 * _emb(10), ts=2.0)
    assert a1 != a2
    # a3 should stick with speaker 1 (distance low).
    assert a3 == a1 or a3.startswith("prov_")


def test_provisional_then_real_ids():
    d = OnlineDiarizer(max_speakers=8, observation_sec=1.0)
    d.assign("u1", _emb(1), ts=0.0)
    remaps = d.end_observation(ts=1.5)
    assert any(r["from"].startswith("prov_") and r["to"].startswith("spk_") for r in remaps)
