"""Phase-2 benchmark: Whisper-large-v3-turbo + Qwen3-ASR-1.7B on Mac CPU.

Compared against the SenseVoice baseline already measured in run_bench.py.
Audio inputs are the same 6 wav files in audio/.

Outputs bench2_results.json + bench2_results.md.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
AUDIO = ROOT / "audio"


def load_audio_16k(path: Path) -> tuple[np.ndarray, float]:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio[:, 0]
    if sr != 16000:
        raise SystemExit(f"{path.name}: expected 16k wav, got {sr}")
    return audio, len(audio) / 16000.0


def bench_whisper_turbo(clips: list[Path]) -> list[dict]:
    """faster-whisper int8 on CPU."""
    from faster_whisper import WhisperModel
    import sys
    sys.stdout.write("loading whisper-large-v3-turbo (int8 cpu)...\n")
    sys.stdout.flush()
    t0 = time.perf_counter()
    model = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8",
                         cpu_threads=4)
    print(f"  loaded in {time.perf_counter()-t0:.1f}s")
    rows: list[dict] = []
    for clip in clips:
        audio, dur = load_audio_16k(clip)
        t = time.perf_counter()
        segments, info = model.transcribe(audio, language="zh", beam_size=1,
                                          vad_filter=False, condition_on_previous_text=False)
        text = "".join(s.text for s in segments).strip()
        dt = time.perf_counter() - t
        rtf = dt / dur
        print(f"  {clip.name[:40]:40s} infer={dt:6.2f}s rtf={rtf:.3f} text={text[:50]}{'…' if len(text)>50 else ''}")
        rows.append({"clip": clip.name, "duration_sec": round(dur, 2),
                     "model": "whisper-large-v3-turbo-int8",
                     "infer_sec": round(dt, 3), "rtf": round(rtf, 3),
                     "text": text})
    return rows


def bench_qwen3_asr(clips: list[Path]) -> list[dict]:
    """Qwen3-ASR-1.7B via qwen-asr (transformers backend, CPU bf16)."""
    from qwen_asr import Qwen3ASRModel
    import torch
    import sys
    sys.stdout.write("loading qwen3-asr-1.7b (cpu bf16)...\n")
    sys.stdout.flush()
    t0 = time.perf_counter()
    model = Qwen3ASRModel.from_pretrained(
        "Qwen/Qwen3-ASR-1.7B",
        dtype=torch.bfloat16,
        device_map="cpu",
        max_inference_batch_size=1,
        max_new_tokens=256,
    )
    print(f"  loaded in {time.perf_counter()-t0:.1f}s")
    rows: list[dict] = []
    for clip in clips:
        audio, dur = load_audio_16k(clip)
        t = time.perf_counter()
        try:
            results = model.transcribe(audio=(audio, 16000), language=None)
            text = (results[0].text if results else "").strip()
        except Exception as e:
            print(f"  ERROR on {clip.name}: {e}")
            text = f"<error: {e}>"
        dt = time.perf_counter() - t
        rtf = dt / dur if dur > 0 else float("inf")
        print(f"  {clip.name[:40]:40s} infer={dt:6.2f}s rtf={rtf:.3f} text={text[:50]}{'…' if len(text)>50 else ''}")
        rows.append({"clip": clip.name, "duration_sec": round(dur, 2),
                     "model": "qwen3-asr-1.7b-bf16",
                     "infer_sec": round(dt, 3), "rtf": round(rtf, 3),
                     "text": text})
    return rows


def main() -> None:
    import sys
    sys.stdout.reconfigure(line_buffering=True)
    clips = sorted(AUDIO.glob("*.wav"))
    if not clips:
        raise SystemExit("no wavs in audio/")

    rows: list[dict] = []
    rows += bench_whisper_turbo(clips)
    rows += bench_qwen3_asr(clips)

    (ROOT / "bench2_results.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    by_model: dict[str, list[float]] = {}
    for r in rows:
        by_model.setdefault(r["model"], []).append(r["rtf"])
    lines = ["# Phase-2 ASR Benchmark — Mac CPU (4 threads)\n"]
    lines.append("| 模型 | 平均 RTF | 中位 RTF | 最大 RTF |")
    lines.append("|---|---:|---:|---:|")
    for m, rtfs in by_model.items():
        rtfs = [r for r in rtfs if r != float("inf")]
        if not rtfs:
            continue
        lines.append(f"| `{m}` | {np.mean(rtfs):.3f} | {np.median(rtfs):.3f} | {np.max(rtfs):.3f} |")

    lines.append("\n## Per-clip\n")
    for clip in sorted({r["clip"] for r in rows}):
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

    (ROOT / "bench2_results.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nwrote bench2_results.json and bench2_results.md")


if __name__ == "__main__":
    main()
