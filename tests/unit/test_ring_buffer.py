import numpy as np
from meeting_asr.pipeline.ring_buffer import RingBuffer


def test_append_and_slice():
    rb = RingBuffer(capacity_sec=10, sample_rate=16000)
    chunk = np.arange(16000, dtype=np.float32)
    rb.append(chunk)
    s = rb.slice(0.0, 1.0)
    assert s.shape == (16000,)
    assert s[0] == 0 and s[-1] == 15999


def test_capacity_eviction():
    rb = RingBuffer(capacity_sec=1, sample_rate=16000)
    for i in range(3):
        rb.append(np.full(16000, i, dtype=np.float32))
    # Only last 1s retained.
    s = rb.slice(rb.start_ts, rb.end_ts)
    assert s.shape == (16000,)
    assert s[0] == 2 and s[-1] == 2
