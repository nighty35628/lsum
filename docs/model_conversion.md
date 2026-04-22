# Model Conversion — Phase 2

This document describes the model conversion steps required to move from stub
mode to full inference on the Orange Pi 5 Max (RK3588). All conversion work
is deferred to Phase 2 because the source model checkpoints must arrive first,
and the conversion toolkits are platform-specific in non-obvious ways: some
steps require x86 Linux, others require the aarch64 target board itself.

## Overview

| Model | Source format | Target format | Conversion host |
|-------|--------------|---------------|-----------------|
| SenseVoice-Small (ASR) | PyTorch checkpoint | `.rknn` | x86 Linux |
| FSMN-VAD (voice activity) | PyTorch checkpoint | `.onnx` | x86 or aarch64 |
| CAM++ speaker (diarization) | PyTorch checkpoint | `.onnx` | x86 or aarch64 |
| Qwen3-0.6B (LLM summarizer) | HuggingFace safetensors | `.rkllm` | x86 Linux |

The RKNN and RKLLM conversion toolkits (`rknn-toolkit2`, `rkllm-toolkit`) run
only on x86 Linux. ONNX export can be done on any platform that can load
PyTorch. Plan accordingly: conversion is a laptop/workstation job; the board
only receives the finished binary files.

---

## SenseVoice → RKNN

Coming in Phase 2.

Starting point: `happyme531/SenseVoice-RKNN2` on GitHub. This repository
contains an export script and pre-quantized `.rknn` files for several
SenseVoice variants. For a custom export:

- **Tools needed:** `rknn-toolkit2` (x86 Linux only; install from the
  Rockchip releases page), the SenseVoice PyTorch checkpoint from the
  FunASR model zoo, and a small calibration dataset (audio samples covering
  the target domain) for INT8 quantization.
- **Export script:** `export_rknn.py` in the SenseVoice-RKNN2 repo drives
  the full pipeline: PyTorch → ONNX → RKNN with quantization.
- **Output files:** place `sensevoice-small.rknn` and
  `sensevoice-small.fbank.json` in `models/` on the board.
- **Config key:** `asr.rknn.model_path`, `asr.rknn.feature_config`.

---

## FSMN-VAD → ONNX

Coming in Phase 2.

Source: FunASR model zoo, model ID `damo/speech_fsmn_vad_zh-cn-16k-common-pytorch`.

Export with `torch.onnx.export`. The critical detail is dynamic axes for
variable-length audio input:

```python
import torch
from funasr import AutoModel

model = AutoModel(model="damo/speech_fsmn_vad_zh-cn-16k-common-pytorch")
dummy_input = torch.randn(1, 1, 400)   # [batch, channel, time]
torch.onnx.export(
    model.model,
    dummy_input,
    "fsmn-vad.onnx",
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {2: "time"}, "output": {1: "time"}},
    opset_version=17,
)
```

Place `fsmn-vad.onnx` in `models/` on the board. Config key:
`vad.onnx.model_path`.

---

## CAM++ Speaker → ONNX

Coming in Phase 2.

Source: ModelScope, model ID
`damo/speech_campplus_sv_zh-cn_16k-common`. CAM++ produces a fixed-length
speaker embedding from variable-length audio.

Export signature: `[batch, time, 80]` (80-dim log-Mel filterbank features)
→ `[batch, 192]` (L2-normalized embedding). Use dynamic axes on the time
dimension:

```python
import torch
from modelscope.pipelines import pipeline

p = pipeline("speaker-verification",
             model="damo/speech_campplus_sv_zh-cn_16k-common")
dummy = torch.randn(1, 200, 80)   # 2-second chunk at 10ms frame shift
torch.onnx.export(
    p.model,
    dummy,
    "campplus.onnx",
    input_names=["fbank"],
    output_names=["embedding"],
    dynamic_axes={"fbank": {1: "time"}},
    opset_version=17,
)
```

Place `campplus.onnx` in `models/` on the board. Config key:
`speaker.onnx.model_path`.

---

## Qwen3-0.6B → RKLLM

Coming in Phase 2.

Source: `airockchip/rknn-llm` on GitHub contains `rkllm-toolkit` and
conversion examples for Qwen-series models.

- **Convert on x86 Linux** using `rkllm-toolkit`. The toolkit is not
  available on aarch64.
- **Quantization:** use `w8a8` (8-bit weights, 8-bit activations). On the
  16 GB board, `w8a8` for a 0.6B model consumes roughly 700–900 MB, leaving
  ample headroom for audio buffers and the OS.
- **Steps:** download the HuggingFace checkpoint
  (`Qwen/Qwen3-0.6B-Instruct`), run the rkllm-toolkit export script
  targeting `rk3588`, specify `quantization=w8a8`, and write the output to
  `qwen3-0_6b.rkllm`.
- **Output file:** place `qwen3-0_6b.rkllm` in `models/` on the board.
  Config key: `llm.rkllm.model_path`.

---

## Delivery checklist (Phase 2 gate)

When conversion is complete, verify the following before switching the config
away from stub:

- [ ] `models/sensevoice-small.rknn` present and non-zero
- [ ] `models/sensevoice-small.fbank.json` present
- [ ] `models/fsmn-vad.onnx` present
- [ ] `models/campplus.onnx` present
- [ ] `models/qwen3-0_6b.rkllm` present
- [ ] `rknn-toolkit-lite2` wheel installed in `.venv`
- [ ] `rkllm-runtime` wheel installed in `.venv`
- [ ] `onnxruntime==1.16` installed in `.venv`
- [ ] `bash scripts/check_npu.sh` reports driver ≥ 0.9.8
- [ ] `pytest tests/ -x` still passes after wheel install
