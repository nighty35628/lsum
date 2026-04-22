from __future__ import annotations
import argparse
import sounddevice as sd
import soundfile as sf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="mic_test.wav")
    ap.add_argument("--seconds", type=int, default=5)
    ap.add_argument("--sr", type=int, default=48000)
    args = ap.parse_args()
    print(f"Recording {args.seconds}s at {args.sr}Hz...")
    data = sd.rec(int(args.seconds * args.sr), samplerate=args.sr, channels=1, dtype="float32")
    sd.wait()
    sf.write(args.out, data, args.sr)
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
