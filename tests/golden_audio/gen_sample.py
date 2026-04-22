import numpy as np
import soundfile as sf
from pathlib import Path


def gen():
    sr = 16000
    segs = [
        (0.0, 4.0, 0.10, 200),
        (4.5, 8.5, 0.25, 350),
        (9.0, 13.0, 0.05, 100),
        (13.5, 17.5, 0.25, 350),
    ]
    total = np.zeros(int(20 * sr), dtype=np.float32)
    for (s, e, amp, f) in segs:
        t = np.arange(0, (e - s) * sr) / sr
        wave = amp * np.sin(2 * np.pi * f * t) * (1 + 0.3 * np.random.default_rng(int(f)).standard_normal(len(t)))
        total[int(s * sr): int(s * sr) + len(wave)] += wave.astype(np.float32)
    sf.write(Path(__file__).with_name("sample_3speakers.wav"), total, sr)


if __name__ == "__main__":
    gen()
