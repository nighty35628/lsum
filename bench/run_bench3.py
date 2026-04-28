"""Phase-3 benchmark: Fun-ASR-MLT-Nano-2512 (Alibaba Tongyi Lab, Dec 2025).

The MLT variant covers 31 languages including zh / en / ja / ko. Same audio
inputs as phase 1/2; outputs bench3_results.{json,md}.

Measures load time + per-clip inference time (cold + warm) so the final
report can rank by both throughput and startup cost.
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


def main() -> None:
    import sys
    sys.stdout.reconfigure(line_buffering=True)
    from funasr import AutoModel

    clips = sorted(AUDIO.glob("*.wav"))
    if not clips:
        raise SystemExit("no wavs in audio/")

    print("loading Fun-ASR-MLT-Nano-2512 (cpu)...")
    t0 = time.perf_counter()
    # remote_code expects a path to model.py, fetched from the FunAudioLLM/
    # Fun-ASR GitHub repo and dropped next to this script.
    model = AutoModel(
        model="FunAudioLLM/Fun-ASR-MLT-Nano-2512",
        trust_remote_code=True,
        remote_code=str(ROOT / "model.py"),
        device="cpu",
        hub="ms",
    )
    load_dt = time.perf_counter() - t0
    print(f"  loaded in {load_dt:.1f}s")

    # Warmup with 1s silence so the first real clip's timing isn't polluted.
    silence = (ROOT / "audio" / "_silence.wav")
    if not silence.exists():
        sf.write(str(silence), np.zeros(16000, dtype=np.float32), 16000)
    print("warming up...")
    t = time.perf_counter()
    _ = model.generate(input=[str(silence)], cache={}, batch_size=1, language="中文", itn=True)
    print(f"  warm in {time.perf_counter()-t:.2f}s")

    rows: list[dict] = []
    json_path = ROOT / "bench3_results.json"
    # Run shortest clips first so a time-budgeted run gets the most clips done.
    clip_with_dur = []
    for clip in clips:
        if clip.name.startswith("_"):
            continue
        _, dur = load_audio_16k(clip)
        clip_with_dur.append((clip, dur))
    clip_with_dur.sort(key=lambda x: x[1])

    for clip, dur in clip_with_dur:
        # All 6 test clips are Chinese — no "auto" language option in this
        # model, must pick from the explicit list.
        t = time.perf_counter()
        try:
            res = model.generate(input=[str(clip)], cache={}, batch_size=1,
                                 language="中文", itn=True)
            text = (res[0].get("text", "") if res else "").strip()
        except Exception as e:
            print(f"  ERROR on {clip.name}: {e}")
            text = f"<error: {e}>"
        dt = time.perf_counter() - t
        rtf = dt / dur if dur > 0 else float("inf")
        print(f"  {clip.name[:40]:40s} infer={dt:7.2f}s rtf={rtf:.3f} text={text[:60]}{'…' if len(text)>60 else ''}")
        rows.append({
            "clip": clip.name, "duration_sec": round(dur, 2),
            "model": "fun-asr-mlt-nano-2512",
            "infer_sec": round(dt, 3), "rtf": round(rtf, 3),
            "text": text,
        })
        # Flush after each clip so a kill mid-run still leaves a usable JSON.
        json_path.write_text(
            json.dumps({"load_sec": round(load_dt, 2), "rows": rows},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    out = {"load_sec": round(load_dt, 2), "rows": rows}
    (ROOT / "bench3_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    rtfs = [r["rtf"] for r in rows if r["rtf"] != float("inf")]
    lines = ["# Phase-3 Benchmark — Fun-ASR-MLT-Nano-2512 (Mac CPU)\n"]
    lines.append(f"- 加载耗时: **{load_dt:.1f}s**")
    if rtfs:
        lines.append(f"- 平均 RTF: **{np.mean(rtfs):.3f}**")
        lines.append(f"- 中位 RTF: **{np.median(rtfs):.3f}**")
        lines.append(f"- 最大 RTF: **{np.max(rtfs):.3f}**\n")
    lines.append("## Per-clip\n")
    lines.append("| clip | 时长(s) | 推理(s) | RTF | 文本 |")
    lines.append("|---|---:|---:|---:|---|")
    for r in rows:
        txt = r["text"].replace("|", "\\|").replace("\n", " ⏎ ")
        if len(txt) > 220:
            txt = txt[:220] + "…"
        lines.append(f"| `{r['clip']}` | {r['duration_sec']} | {r['infer_sec']} | {r['rtf']} | {txt} |")
    (ROOT / "bench3_results.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nwrote bench3_results.json and bench3_results.md")


if __name__ == "__main__":
    main()
