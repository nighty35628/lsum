"""Benchmark three streaming/offline ASR models on the same Chinese meeting
audio set, on Mac CPU.

Models compared:
  1. Streaming Paraformer (zh-en bilingual, fp32)        — chunk-based stream
  2. Streaming Zipformer small (zh-en bilingual, fp32)   — RNN-T stream
  3. SenseVoice Small (zh-en-ja-ko-yue, fp32)            — offline whole-utterance

For the streaming models we feed audio in 0.1s chunks to mimic real-time use
and measure end-to-end CPU time. For SenseVoice we measure single-shot
inference time. RTF = inference_time / audio_duration; lower is better.

Outputs:
  - bench_results.json (per-clip-per-model rows)
  - bench_results.md   (human-readable table per clip + summary)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
AUDIO = ROOT / "audio"

PARAFORMER_DIR = MODELS / "sherpa-onnx-streaming-paraformer-bilingual-zh-en"
ZIPFORMER_DIR = MODELS / "sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16"
SENSEVOICE_DIR = MODELS / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"

NUM_THREADS = 4   # match RK3588 big-core count for a fair-ish reference
CHUNK_SEC = 0.1   # streaming chunk size


def load_audio_16k(path: Path) -> tuple[np.ndarray, float]:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio[:, 0]
    if sr != 16000:
        raise SystemExit(f"{path.name}: expected 16k wav, got {sr}")
    return audio, len(audio) / 16000.0


# Use INT8 ONNX files where available — that's what gets quantized further
# down to RKNN, so the size/speed profile is more representative than fp32.
def build_streaming_paraformer():
    return sherpa_onnx.OnlineRecognizer.from_paraformer(
        tokens=str(PARAFORMER_DIR / "tokens.txt"),
        encoder=str(PARAFORMER_DIR / "encoder.int8.onnx"),
        decoder=str(PARAFORMER_DIR / "decoder.int8.onnx"),
        num_threads=NUM_THREADS,
        provider="cpu",
        sample_rate=16000,
        feature_dim=80,
        decoding_method="greedy_search",
    )


def build_streaming_zipformer():
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(ZIPFORMER_DIR / "tokens.txt"),
        encoder=str(ZIPFORMER_DIR / "encoder-epoch-99-avg-1.int8.onnx"),
        decoder=str(ZIPFORMER_DIR / "decoder-epoch-99-avg-1.int8.onnx"),
        joiner=str(ZIPFORMER_DIR / "joiner-epoch-99-avg-1.int8.onnx"),
        num_threads=NUM_THREADS,
        provider="cpu",
        sample_rate=16000,
        feature_dim=80,
        decoding_method="greedy_search",
    )


def build_sensevoice():
    return sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(SENSEVOICE_DIR / "model.int8.onnx"),
        tokens=str(SENSEVOICE_DIR / "tokens.txt"),
        num_threads=NUM_THREADS,
        provider="cpu",
        language="zh",
        use_itn=True,
    )


def stream_one(rec, audio: np.ndarray) -> tuple[str, float]:
    stream = rec.create_stream()
    chunk = int(CHUNK_SEC * 16000)
    t0 = time.perf_counter()
    for i in range(0, len(audio), chunk):
        stream.accept_waveform(16000, audio[i : i + chunk].tolist())
        while rec.is_ready(stream):
            rec.decode_stream(stream)
    tail = np.zeros(int(16000 * 0.5), dtype=np.float32)
    stream.accept_waveform(16000, tail.tolist())
    stream.input_finished()
    while rec.is_ready(stream):
        rec.decode_stream(stream)
    dt = time.perf_counter() - t0
    return rec.get_result(stream).strip(), dt


def offline_one(rec, audio: np.ndarray) -> tuple[str, float]:
    stream = rec.create_stream()
    t0 = time.perf_counter()
    stream.accept_waveform(16000, audio.tolist())
    rec.decode_stream(stream)
    dt = time.perf_counter() - t0
    # OfflineRecognizer attaches the result to the stream itself.
    return (stream.result.text or "").strip(), dt


def warm(rec, run_fn) -> None:
    # 1s of silence — first call triggers ORT graph specialization, which we
    # don't want to count toward the audio-cost timing.
    silence = np.zeros(16000, dtype=np.float32)
    run_fn(rec, silence)


def main() -> None:
    import sys
    # Force line-buffered stdout so progress is visible when redirected.
    sys.stdout.reconfigure(line_buffering=True)

    rows: list[dict] = []
    clips = sorted(AUDIO.glob("*.wav"))
    if not clips:
        raise SystemExit("no wavs in audio/")

    print("loading models...")
    builders = [
        ("paraformer-online", build_streaming_paraformer, stream_one),
        ("zipformer-stream-small", build_streaming_zipformer, stream_one),
        ("sensevoice-small", build_sensevoice, offline_one),
    ]
    recs: list[tuple[str, object, callable]] = []
    for name, build, run_fn in builders:
        t0 = time.perf_counter()
        rec = build()
        load_dt = time.perf_counter() - t0
        warm(rec, run_fn)
        print(f"  {name}: load+warm {load_dt:.2f}s")
        recs.append((name, rec, run_fn))

    for clip in clips:
        audio, dur = load_audio_16k(clip)
        print(f"\n=== {clip.name}  ({dur:.1f}s) ===")
        for name, rec, run_fn in recs:
            text, dt = run_fn(rec, audio)
            rtf = dt / dur if dur > 0 else float("inf")
            rows.append({
                "clip": clip.name,
                "duration_sec": round(dur, 2),
                "model": name,
                "infer_sec": round(dt, 3),
                "rtf": round(rtf, 3),
                "text": text,
            })
            print(f"  {name:24s} infer={dt:6.2f}s  rtf={rtf:.3f}  text={text[:50]}{'…' if len(text)>50 else ''}")

    (ROOT / "bench_results.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Markdown report
    lines = ["# ASR Benchmark — Mac CPU (4 threads)\n",
             f"Models loaded with `num_threads={NUM_THREADS}`, fp32 ONNX, "
             f"streaming chunk = {int(CHUNK_SEC*1000)}ms.\n",
             "**RTF** (real-time factor) = inference_time / audio_duration. "
             "Lower is better; <1.0 means faster than real time.\n"]

    by_model: dict[str, list[float]] = {}
    for r in rows:
        by_model.setdefault(r["model"], []).append(r["rtf"])
    lines.append("## Summary\n")
    lines.append("| 模型 | 平均 RTF | 中位 RTF | 最大 RTF | 备注 |")
    lines.append("|---|---:|---:|---:|---|")
    notes = {
        "paraformer-online": "原生流式，chunk-based",
        "zipformer-stream-small": "原生流式，~50MB int8 / ~140MB fp32",
        "sensevoice-small": "**离线**，整段一次性推理",
    }
    for m, rtfs in by_model.items():
        a = float(np.mean(rtfs))
        med = float(np.median(rtfs))
        mx = float(np.max(rtfs))
        lines.append(f"| `{m}` | {a:.3f} | {med:.3f} | {mx:.3f} | {notes.get(m,'')} |")

    lines.append("\n## Per-clip results\n")
    clips_seen: list[str] = []
    for r in rows:
        if r["clip"] not in clips_seen:
            clips_seen.append(r["clip"])
    for clip in clips_seen:
        clip_rows = [r for r in rows if r["clip"] == clip]
        dur = clip_rows[0]["duration_sec"]
        lines.append(f"### `{clip}` — {dur}s\n")
        lines.append("| 模型 | 推理 (s) | RTF | 文本 |")
        lines.append("|---|---:|---:|---|")
        for r in clip_rows:
            txt = r["text"].replace("|", "\\|").replace("\n", " ⏎ ")
            if len(txt) > 220:
                txt = txt[:220] + "…"
            lines.append(f"| `{r['model']}` | {r['infer_sec']} | {r['rtf']} | {txt} |")
        lines.append("")

    (ROOT / "bench_results.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nwrote bench_results.json and bench_results.md")


if __name__ == "__main__":
    main()
