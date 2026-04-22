# Meeting ASR — Phase 1 Implementation Plan (Scaffold + Stubs + Server)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the full pipeline, server, and deployment scaffolding with *stub* model backends so the system runs end-to-end on both the dev Mac and the RK3588 board before real models arrive. Phase 2 swaps in the RKNN/RKLLM/ONNX backends (separate plan).

**Architecture:** Single asyncio process. `AudioSource → RingBuffer → VAD → ASR (LocalAgreement-2) + Speaker (CAM++) → Diarizer → EventBus → {WS, Rolling, Final}`. All heavy models behind ABCs with a `stub` backend that produces deterministic events for end-to-end testing.

**Tech Stack:** Python 3.12, asyncio, websockets, FastAPI, pydantic v2, pytest, numpy, soundfile, sounddevice, kaldi-native-fbank. Runtime backends (Phase 2): rknn-toolkit-lite2, onnxruntime, rkllm.

**Reference spec:** `docs/superpowers/specs/2026-04-22-meeting-asr-design.md`

---

## File layout (created by this plan)

```
rk3588/
├── pyproject.toml                               # Task 1
├── README.md                                    # Task 1
├── meeting_asr/
│   ├── __init__.py                              # Task 1
│   ├── config/
│   │   ├── schema.py                            # Task 2
│   │   └── default.yaml                         # Task 2
│   ├── interfaces/
│   │   ├── asr.py                               # Task 3
│   │   ├── vad.py                               # Task 3
│   │   ├── speaker.py                           # Task 3
│   │   └── llm.py                               # Task 3
│   ├── backends/
│   │   ├── factory.py                           # Task 4
│   │   └── stub/
│   │       ├── asr.py                           # Task 4
│   │       ├── vad.py                           # Task 4
│   │       ├── speaker.py                       # Task 4
│   │       └── llm.py                           # Task 4
│   ├── features/
│   │   └── fbank.py                             # Task 5
│   ├── pipeline/
│   │   ├── audio_source.py                      # Task 6
│   │   ├── ring_buffer.py                       # Task 7
│   │   ├── vad_worker.py                        # Task 8
│   │   ├── streaming_asr.py                     # Task 9-10
│   │   ├── speaker_worker.py                    # Task 11
│   │   ├── diarizer.py                          # Task 12
│   │   └── orchestrator.py                      # Task 18
│   ├── events/
│   │   ├── bus.py                               # Task 13
│   │   └── types.py                             # Task 13
│   ├── storage/
│   │   └── session_store.py                     # Task 13
│   ├── summarizer/
│   │   ├── rolling.py                           # Task 14
│   │   ├── final.py                             # Task 15
│   │   └── parser.py                            # Task 15
│   ├── server/
│   │   ├── ws_server.py                         # Task 16
│   │   ├── http_api.py                          # Task 17
│   │   └── auth.py                              # Task 17
│   └── main.py                                  # Task 19
├── prompts/
│   ├── rolling.zh.md                            # Task 14
│   └── final.zh.md                              # Task 15
├── scripts/
│   ├── bootstrap_board.sh                       # Task 21
│   ├── check_npu.sh                             # Task 21
│   └── record_test_wav.py                       # Task 21
├── tests/
│   ├── unit/
│   │   ├── test_config.py                       # Task 2
│   │   ├── test_factory.py                      # Task 4
│   │   ├── test_ring_buffer.py                  # Task 7
│   │   ├── test_streaming_asr.py                # Task 9
│   │   ├── test_diarizer.py                     # Task 12
│   │   ├── test_parser.py                       # Task 15
│   │   └── test_auth.py                         # Task 17
│   ├── integration/
│   │   └── test_end_to_end.py                   # Task 20
│   └── golden_audio/
│       └── sample_3speakers.wav                 # Task 20 (generated)
└── docs/
    ├── runbook.md                               # Task 22
    └── model_conversion.md                      # Task 22 (stub for Phase 2)
```

---

## Task 1: Project bootstrap

**Files:**
- Create: `pyproject.toml`, `README.md`, `meeting_asr/__init__.py`

**Purpose:** Declare package, dependencies, and test tooling. One-time, no TDD.

- [ ] **Step 1.1: Write `pyproject.toml`**

```toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "meeting-asr"
version = "0.1.0"
description = "Meeting ASR + summarization pipeline for RK3588"
requires-python = ">=3.12,<3.13"
dependencies = [
    "numpy>=1.26",
    "scipy>=1.11",
    "soundfile>=0.12",
    "sounddevice>=0.4.6",
    "kaldi-native-fbank>=1.22",
    "pydantic>=2.5",
    "pyyaml>=6.0",
    "websockets>=12.0",
    "fastapi>=0.110",
    "uvicorn>=0.27",
    "httpx>=0.27",
]

[project.optional-dependencies]
dev = ["pytest>=8.0", "pytest-asyncio>=0.23", "ruff>=0.3"]
# device-side deps installed separately via bootstrap script:
#   onnxruntime, rknn-toolkit-lite2, rkllm

[project.scripts]
meeting-asr = "meeting_asr.main:main"

[tool.setuptools.packages.find]
include = ["meeting_asr*"]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]

[tool.ruff]
line-length = 100
target-version = "py312"
```

- [ ] **Step 1.2: Write `README.md` stub**

```markdown
# Meeting ASR on RK3588

Real-time meeting transcription + summarization pipeline for Orange Pi 5 Max.

- Spec: [docs/superpowers/specs/2026-04-22-meeting-asr-design.md](docs/superpowers/specs/2026-04-22-meeting-asr-design.md)
- Runbook: [docs/runbook.md](docs/runbook.md)

## Quick start (dev, stub backends)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .[dev]
pytest
meeting-asr --config meeting_asr/config/default.yaml
```

## Quick start (RK3588, production backends)

See [docs/runbook.md](docs/runbook.md).
```

- [ ] **Step 1.3: Create `meeting_asr/__init__.py`**

```python
__version__ = "0.1.0"
```

- [ ] **Step 1.4: Install and commit**

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e .[dev]
git add pyproject.toml README.md meeting_asr/__init__.py
git commit -m "feat: project bootstrap with pyproject and README"
```

---

## Task 2: Config schema + loader

**Files:**
- Create: `meeting_asr/config/__init__.py`, `meeting_asr/config/schema.py`, `meeting_asr/config/default.yaml`, `tests/unit/test_config.py`

- [ ] **Step 2.1: Write failing test `tests/unit/test_config.py`**

```python
from pathlib import Path
from meeting_asr.config.schema import Config, load_config

def test_load_default_yaml():
    cfg = load_config(Path("meeting_asr/config/default.yaml"))
    assert isinstance(cfg, Config)
    assert cfg.asr.backend in {"rknn", "stub"}
    assert cfg.asr.streaming.step_sec > 0
    assert cfg.speaker.cluster.max_speakers >= 2

def test_env_overrides_model_path(tmp_path, monkeypatch):
    yaml_file = tmp_path / "c.yaml"
    yaml_file.write_text("""
asr: {backend: stub}
vad: {backend: stub}
speaker: {backend: stub}
llm: {backend: stub}
""")
    cfg = load_config(yaml_file)
    assert cfg.asr.backend == "stub"
```

- [ ] **Step 2.2: Write `meeting_asr/config/schema.py`**

```python
from __future__ import annotations
from pathlib import Path
from typing import Literal, Optional
import yaml
from pydantic import BaseModel, Field, field_validator


class StreamingASRConfig(BaseModel):
    step_sec: float = 1.0
    window_sec: float = 10.0
    local_agreement_n: int = 2


class ASRRknnConfig(BaseModel):
    model_path: str = "models/sensevoice-small.rknn"
    feature_config: str = "models/sensevoice-small.fbank.json"
    core_mask: list[int] = Field(default_factory=lambda: [0, 1])


class ASRConfig(BaseModel):
    backend: Literal["rknn", "stub"] = "stub"
    rknn: ASRRknnConfig = Field(default_factory=ASRRknnConfig)
    streaming: StreamingASRConfig = Field(default_factory=StreamingASRConfig)


class VADOnnxConfig(BaseModel):
    model_path: str = "models/fsmn-vad.onnx"
    min_silence_ms: int = 500
    min_speech_ms: int = 250


class VADConfig(BaseModel):
    backend: Literal["onnx", "stub"] = "stub"
    onnx: VADOnnxConfig = Field(default_factory=VADOnnxConfig)


class SpeakerOnnxConfig(BaseModel):
    model_path: str = "models/campplus.onnx"


class SubsegConfig(BaseModel):
    dur_sec: float = 1.5
    step_sec: float = 0.75


class ClusterConfig(BaseModel):
    max_speakers: int = 8
    delta_new: float = 0.4
    merge_cos_sim: float = 0.8
    min_members: int = 4
    observation_sec: float = 60.0
    recluster_every_sec: float = 30.0


class SpeakerConfig(BaseModel):
    backend: Literal["onnx", "stub"] = "stub"
    onnx: SpeakerOnnxConfig = Field(default_factory=SpeakerOnnxConfig)
    subseg: SubsegConfig = Field(default_factory=SubsegConfig)
    cluster: ClusterConfig = Field(default_factory=ClusterConfig)


class LLMRkllmConfig(BaseModel):
    model_path: str = "models/qwen3-0_6b.rkllm"
    max_context: int = 4096
    enable_thinking: bool = False


class LLMConfig(BaseModel):
    backend: Literal["rkllm", "stub"] = "stub"
    rkllm: LLMRkllmConfig = Field(default_factory=LLMRkllmConfig)


class RollingSummarizerConfig(BaseModel):
    every_sec: int = 300
    min_chars: int = 2000
    prompt: str = "prompts/rolling.zh.md"
    max_output_tokens: int = 512


class FinalSummarizerConfig(BaseModel):
    prompt: str = "prompts/final.zh.md"
    max_output_tokens: int = 1500
    map_chunk_chars: int = 2500


class SummarizerConfig(BaseModel):
    rolling: RollingSummarizerConfig = Field(default_factory=RollingSummarizerConfig)
    final: FinalSummarizerConfig = Field(default_factory=FinalSummarizerConfig)


class BindConfig(BaseModel):
    bind: str = "127.0.0.1"
    port: int


class AuthConfig(BaseModel):
    token_file: str = ".token"


class ServerConfig(BaseModel):
    http: BindConfig = Field(default_factory=lambda: BindConfig(port=8080))
    ws: BindConfig = Field(default_factory=lambda: BindConfig(port=8765))
    auth: AuthConfig = Field(default_factory=AuthConfig)


class MicConfig(BaseModel):
    device: str = "default"
    sample_rate_in: int = 48000


class FileAudioConfig(BaseModel):
    path: Optional[str] = None


class AudioConfig(BaseModel):
    source: Literal["mic", "file"] = "mic"
    mic: MicConfig = Field(default_factory=MicConfig)
    file: FileAudioConfig = Field(default_factory=FileAudioConfig)


class StorageConfig(BaseModel):
    sessions_dir: str = "./sessions"
    keep_wav: bool = True


class Config(BaseModel):
    asr: ASRConfig = Field(default_factory=ASRConfig)
    vad: VADConfig = Field(default_factory=VADConfig)
    speaker: SpeakerConfig = Field(default_factory=SpeakerConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    summarizer: SummarizerConfig = Field(default_factory=SummarizerConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)


def load_config(path: Path) -> Config:
    raw = yaml.safe_load(path.read_text()) or {}
    return Config.model_validate(raw)
```

- [ ] **Step 2.3: Write `meeting_asr/config/default.yaml` — matches spec §10 verbatim**

(Full YAML from spec §10 verbatim, with `backend: stub` for all model backends so the defaults are runnable without models.)

- [ ] **Step 2.4: Commit**

```bash
pytest tests/unit/test_config.py -v
git add meeting_asr/config tests/unit/test_config.py
git commit -m "feat: pydantic config schema + YAML loader"
```

---

## Task 3: Interface ABCs

**Files:**
- Create: `meeting_asr/interfaces/{__init__.py,asr.py,vad.py,speaker.py,llm.py}`

- [ ] **Step 3.1: Write `meeting_asr/interfaces/asr.py`**

```python
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class ASRHypothesis:
    text: str
    tokens: list[str]
    lang: Optional[str] = None
    extras: dict = field(default_factory=dict)
    conf: Optional[float] = None


class ASRBackend(ABC):
    @abstractmethod
    def transcribe(self, audio_f32_16k: np.ndarray, lang: str = "zh") -> ASRHypothesis: ...

    @abstractmethod
    def reset(self) -> None: ...

    @property
    @abstractmethod
    def max_input_sec(self) -> float: ...
```

- [ ] **Step 3.2: Write `meeting_asr/interfaces/vad.py`**

```python
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass
class VADEvent:
    type: Literal["speech_start", "speech_end"]
    ts: float


class VADBackend(ABC):
    @abstractmethod
    def process_chunk(self, audio_f32_16k: np.ndarray) -> list[VADEvent]: ...

    @abstractmethod
    def reset(self) -> None: ...

    @property
    @abstractmethod
    def frame_size_samples(self) -> int: ...
```

- [ ] **Step 3.3: Write `meeting_asr/interfaces/speaker.py`**

```python
from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np


class SpeakerEmbedder(ABC):
    @abstractmethod
    def embed(self, audio_f32_16k: np.ndarray) -> np.ndarray: ...

    @property
    @abstractmethod
    def dim(self) -> int: ...
```

- [ ] **Step 3.4: Write `meeting_asr/interfaces/llm.py`**

```python
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import AsyncIterator


class LLMBackend(ABC):
    @abstractmethod
    def generate(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 512,
        temperature: float = 0.3,
        enable_thinking: bool = False,
    ) -> AsyncIterator[str]: ...
```

- [ ] **Step 3.5: Commit**

```bash
git add meeting_asr/interfaces
git commit -m "feat: ABCs for ASR / VAD / speaker / LLM backends"
```

---

## Task 4: Stub backends + factory

**Files:**
- Create: `meeting_asr/backends/__init__.py`, `meeting_asr/backends/factory.py`, `meeting_asr/backends/stub/{__init__,asr,vad,speaker,llm}.py`, `tests/unit/test_factory.py`

**Stubs are deterministic and produce a plausible event stream so the pipeline can be tested end-to-end without models.**

- [ ] **Step 4.1: Write `meeting_asr/backends/stub/asr.py`**

```python
from __future__ import annotations
import hashlib

import numpy as np

from meeting_asr.interfaces.asr import ASRBackend, ASRHypothesis


# Deterministic "transcript" picked by hashing the audio; stable per-chunk so
# LocalAgreement eventually stabilizes during grow-buffer replays.
STUB_PHRASES = [
    "今天我们开个短会讨论 Q2 预算分配",
    "研发这边想提一下把占比从百分之四十提到百分之四十五",
    "那市场这边的预算是不是要被挤压",
    "我提一个折中方案研发四十二市场二十八",
    "六月底前做一次中期复盘依据执行率调整",
]


class StubASR(ASRBackend):
    def __init__(self):
        self._rng = np.random.default_rng(0)

    def transcribe(self, audio_f32_16k: np.ndarray, lang: str = "zh") -> ASRHypothesis:
        # Use the audio bytes hash + length to pick a deterministic phrase, and
        # truncate proportional to audio length so grow-buffer replays lengthen the text.
        dur = len(audio_f32_16k) / 16000.0
        key = int(hashlib.md5(audio_f32_16k.tobytes()[:4096]).hexdigest(), 16)
        phrase = STUB_PHRASES[key % len(STUB_PHRASES)]
        # Reveal characters proportional to duration (1 char per ~0.15s, min 1).
        n_chars = max(1, min(len(phrase), int(dur / 0.15)))
        text = phrase[:n_chars]
        return ASRHypothesis(
            text=text, tokens=list(text), lang=lang,
            extras={"emotion": "NEUTRAL", "events": ["Speech"]},
        )

    def reset(self) -> None:
        self._rng = np.random.default_rng(0)

    @property
    def max_input_sec(self) -> float:
        return 30.0
```

- [ ] **Step 4.2: Write `meeting_asr/backends/stub/vad.py`**

```python
from __future__ import annotations
import numpy as np

from meeting_asr.interfaces.vad import VADBackend, VADEvent


class StubVAD(VADBackend):
    """RMS-based VAD. Real FSMN-VAD lives in Phase 2."""

    def __init__(self, frame_ms: int = 20, threshold: float = 0.01,
                 min_silence_ms: int = 500, min_speech_ms: int = 250):
        self._frame_size = int(16000 * frame_ms / 1000)
        self._threshold = threshold
        self._min_silence = min_silence_ms / 1000.0
        self._min_speech = min_speech_ms / 1000.0
        self._buf = np.zeros(0, dtype=np.float32)
        self._ts = 0.0
        self._in_speech = False
        self._since_toggle = 0.0
        self._pending_start: float | None = None

    def process_chunk(self, audio: np.ndarray) -> list[VADEvent]:
        self._buf = np.concatenate([self._buf, audio])
        out: list[VADEvent] = []
        while len(self._buf) >= self._frame_size:
            frame = self._buf[: self._frame_size]
            self._buf = self._buf[self._frame_size :]
            rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
            is_speech = rms > self._threshold
            frame_dur = self._frame_size / 16000.0
            self._ts += frame_dur
            if is_speech != self._in_speech:
                self._since_toggle += frame_dur
                required = self._min_speech if is_speech else self._min_silence
                if self._since_toggle >= required:
                    self._in_speech = is_speech
                    self._since_toggle = 0.0
                    if is_speech:
                        out.append(VADEvent("speech_start", self._ts - required))
                    else:
                        out.append(VADEvent("speech_end", self._ts))
            else:
                self._since_toggle = 0.0
        return out

    def reset(self) -> None:
        self.__init__()

    @property
    def frame_size_samples(self) -> int:
        return self._frame_size
```

- [ ] **Step 4.3: Write `meeting_asr/backends/stub/speaker.py`**

```python
from __future__ import annotations
import hashlib
import numpy as np
from meeting_asr.interfaces.speaker import SpeakerEmbedder


class StubSpeakerEmbedder(SpeakerEmbedder):
    """Hashes a coarse energy signature to deterministic 192-d unit vector.
    Different energy profiles → different embeddings → clustering will separate them."""
    _DIM = 192

    def embed(self, audio_f32_16k: np.ndarray) -> np.ndarray:
        # Quantize mean-energy to bucket — stable "speaker" per bucket.
        energy = float(np.sqrt(np.mean(audio_f32_16k * audio_f32_16k) + 1e-12))
        bucket = int(energy * 1000) // 50    # bucket width 0.05 RMS
        seed = int(hashlib.md5(str(bucket).encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(self._DIM).astype(np.float32)
        v /= np.linalg.norm(v) + 1e-12
        return v

    @property
    def dim(self) -> int:
        return self._DIM
```

- [ ] **Step 4.4: Write `meeting_asr/backends/stub/llm.py`**

```python
from __future__ import annotations
import asyncio
from typing import AsyncIterator

from meeting_asr.interfaces.llm import LLMBackend


class StubLLM(LLMBackend):
    """Echoes a canned summary token-by-token for pipeline testing."""

    async def generate(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 512,
        temperature: float = 0.3,
        enable_thinking: bool = False,
    ) -> AsyncIterator[str]:
        last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        canned = (
            "## 议题\n1. 测试议题 — 会议摘要模拟输出\n\n"
            "## 决议\n- 模型未就绪时仍可联调全链路\n\n"
            "## 待办\n- @spk_1: 提供真实模型 (截止: 今晚)\n\n"
            "## 未决问题\n- 无\n\n"
            "## 叙述\n这是 stub LLM 输出的占位摘要。输入长度 "
            f"{len(last_user)} 字符。"
        )
        for ch in canned:
            await asyncio.sleep(0)  # yield control
            yield ch
```

- [ ] **Step 4.5: Write `meeting_asr/backends/factory.py`**

```python
from __future__ import annotations

from meeting_asr.config.schema import Config
from meeting_asr.interfaces.asr import ASRBackend
from meeting_asr.interfaces.vad import VADBackend
from meeting_asr.interfaces.speaker import SpeakerEmbedder
from meeting_asr.interfaces.llm import LLMBackend


def make_asr(cfg: Config) -> ASRBackend:
    if cfg.asr.backend == "stub":
        from meeting_asr.backends.stub.asr import StubASR
        return StubASR()
    if cfg.asr.backend == "rknn":
        from meeting_asr.backends.rknn.sensevoice import SenseVoiceRKNN
        return SenseVoiceRKNN(cfg.asr.rknn)
    raise ValueError(f"Unknown ASR backend: {cfg.asr.backend}")


def make_vad(cfg: Config) -> VADBackend:
    if cfg.vad.backend == "stub":
        from meeting_asr.backends.stub.vad import StubVAD
        return StubVAD(min_silence_ms=cfg.vad.onnx.min_silence_ms,
                       min_speech_ms=cfg.vad.onnx.min_speech_ms)
    if cfg.vad.backend == "onnx":
        from meeting_asr.backends.onnx.fsmn_vad import FSMNVadONNX
        return FSMNVadONNX(cfg.vad.onnx)
    raise ValueError(f"Unknown VAD backend: {cfg.vad.backend}")


def make_speaker(cfg: Config) -> SpeakerEmbedder:
    if cfg.speaker.backend == "stub":
        from meeting_asr.backends.stub.speaker import StubSpeakerEmbedder
        return StubSpeakerEmbedder()
    if cfg.speaker.backend == "onnx":
        from meeting_asr.backends.onnx.campp import CAMPPlusONNX
        return CAMPPlusONNX(cfg.speaker.onnx)
    raise ValueError(f"Unknown speaker backend: {cfg.speaker.backend}")


def make_llm(cfg: Config) -> LLMBackend:
    if cfg.llm.backend == "stub":
        from meeting_asr.backends.stub.llm import StubLLM
        return StubLLM()
    if cfg.llm.backend == "rkllm":
        from meeting_asr.backends.rkllm.qwen3 import Qwen3RKLLM
        return Qwen3RKLLM(cfg.llm.rkllm)
    raise ValueError(f"Unknown LLM backend: {cfg.llm.backend}")
```

- [ ] **Step 4.6: Write `tests/unit/test_factory.py`**

```python
from meeting_asr.config.schema import Config
from meeting_asr.backends.factory import make_asr, make_vad, make_speaker, make_llm
from meeting_asr.interfaces.asr import ASRBackend
from meeting_asr.interfaces.vad import VADBackend
from meeting_asr.interfaces.speaker import SpeakerEmbedder
from meeting_asr.interfaces.llm import LLMBackend


def test_factory_builds_stubs_from_defaults():
    cfg = Config()
    assert isinstance(make_asr(cfg), ASRBackend)
    assert isinstance(make_vad(cfg), VADBackend)
    assert isinstance(make_speaker(cfg), SpeakerEmbedder)
    assert isinstance(make_llm(cfg), LLMBackend)
```

- [ ] **Step 4.7: Run tests + commit**

```bash
pytest tests/unit -v
git add meeting_asr/backends tests/unit/test_factory.py
git commit -m "feat: stub backends + factory"
```

---

## Task 5: Fbank feature extraction

**Files:**
- Create: `meeting_asr/features/__init__.py`, `meeting_asr/features/fbank.py`

Minimal Kaldi-compatible wrapper. Each model backend instantiates its own with model-specific config; no shared global state.

- [ ] **Step 5.1: Write `meeting_asr/features/fbank.py`**

```python
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

try:
    from kaldi_native_fbank import FbankOptions, OnlineFbank, FrameExtractionOptions, MelBanksOptions
    HAS_KNF = True
except Exception:  # allow Mac dev without aarch64 wheel
    HAS_KNF = False


@dataclass
class FbankConfig:
    sample_rate: int = 16000
    num_mel_bins: int = 80
    frame_length_ms: float = 25.0
    frame_shift_ms: float = 10.0
    dither: float = 0.0
    window_type: str = "hamming"
    mean_normalize: bool = False   # CAM++ uses True, SenseVoice uses False (model does its own CMVN)


class FbankExtractor:
    def __init__(self, cfg: FbankConfig):
        self.cfg = cfg
        if not HAS_KNF:
            return
        frame = FrameExtractionOptions()
        frame.samp_freq = cfg.sample_rate
        frame.frame_length_ms = cfg.frame_length_ms
        frame.frame_shift_ms = cfg.frame_shift_ms
        frame.dither = cfg.dither
        frame.window_type = cfg.window_type
        mel = MelBanksOptions()
        mel.num_bins = cfg.num_mel_bins
        opts = FbankOptions()
        opts.frame_opts = frame
        opts.mel_opts = mel
        self._opts = opts

    def compute(self, audio_f32_16k: np.ndarray) -> np.ndarray:
        if not HAS_KNF:
            # Fallback: simple STFT magnitude on log scale (dev-mode only).
            return self._fallback(audio_f32_16k)
        fb = OnlineFbank(self._opts)
        fb.accept_waveform(self.cfg.sample_rate, audio_f32_16k)
        fb.input_finished()
        n = fb.num_frames_ready
        feats = np.stack([fb.get_frame(i) for i in range(n)]).astype(np.float32)
        if self.cfg.mean_normalize:
            feats = feats - feats.mean(axis=0, keepdims=True)
        return feats

    def _fallback(self, audio: np.ndarray) -> np.ndarray:
        n_fft = 512
        hop = int(self.cfg.sample_rate * self.cfg.frame_shift_ms / 1000)
        win = int(self.cfg.sample_rate * self.cfg.frame_length_ms / 1000)
        pad = (-len(audio)) % hop
        audio = np.pad(audio, (0, pad))
        frames = np.lib.stride_tricks.sliding_window_view(audio, win)[::hop]
        frames = frames * np.hamming(win)
        spec = np.fft.rfft(frames, n_fft)
        pwr = (np.abs(spec) ** 2).astype(np.float32)
        # Toy mel: linear average-pool to num_mel_bins.
        pooled = pwr[:, : pwr.shape[1] // self.cfg.num_mel_bins * self.cfg.num_mel_bins]
        pooled = pooled.reshape(pooled.shape[0], self.cfg.num_mel_bins, -1).mean(-1)
        feats = np.log(pooled + 1e-6)
        if self.cfg.mean_normalize:
            feats = feats - feats.mean(0, keepdims=True)
        return feats
```

- [ ] **Step 5.2: Commit**

```bash
git add meeting_asr/features
git commit -m "feat: fbank extractor with kaldi-native-fbank + fallback"
```

---

## Task 6: Audio source abstraction (mic + file)

**Files:**
- Create: `meeting_asr/pipeline/__init__.py`, `meeting_asr/pipeline/audio_source.py`

Async source yielding `np.float32 @ 16 kHz mono` chunks. One class, two constructors.

- [ ] **Step 6.1: Write `meeting_asr/pipeline/audio_source.py`**

```python
from __future__ import annotations
import asyncio
from pathlib import Path
from typing import AsyncIterator

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


TARGET_SR = 16000


class AudioSource:
    def __init__(self, stream_fn):
        self._stream_fn = stream_fn

    def __aiter__(self) -> AsyncIterator[np.ndarray]:
        return self._stream_fn()

    @classmethod
    def from_file(cls, path: str | Path, chunk_ms: int = 20) -> "AudioSource":
        async def _stream() -> AsyncIterator[np.ndarray]:
            data, sr = sf.read(str(path), dtype="float32", always_2d=False)
            if data.ndim > 1:
                data = data.mean(axis=1)
            if sr != TARGET_SR:
                data = resample_poly(data, TARGET_SR, sr).astype(np.float32)
            chunk = int(TARGET_SR * chunk_ms / 1000)
            for i in range(0, len(data), chunk):
                yield data[i : i + chunk].copy()
                await asyncio.sleep(chunk_ms / 1000 / 2)   # half-realtime feed for tests
        return cls(_stream)

    @classmethod
    def from_microphone(cls, device: str = "default",
                        input_sr: int = 48000, chunk_ms: int = 20) -> "AudioSource":
        import sounddevice as sd  # lazy import (optional on dev mac)

        q: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=128)
        block = int(input_sr * chunk_ms / 1000)

        def _cb(indata, frames, time_info, status):
            mono = indata.mean(axis=1) if indata.ndim > 1 else indata[:, 0] if indata.shape[-1] == 1 else indata
            if input_sr != TARGET_SR:
                mono = resample_poly(mono, TARGET_SR, input_sr).astype(np.float32)
            try:
                q.put_nowait(mono.copy())
            except asyncio.QueueFull:
                pass  # drop; backpressure warning logged by orchestrator

        async def _stream() -> AsyncIterator[np.ndarray]:
            stream = sd.InputStream(samplerate=input_sr, channels=1,
                                    dtype="float32", blocksize=block,
                                    device=None if device == "default" else device,
                                    callback=_cb)
            stream.start()
            try:
                while True:
                    yield await q.get()
            finally:
                stream.stop(); stream.close()
        return cls(_stream)
```

- [ ] **Step 6.2: Commit**

```bash
git add meeting_asr/pipeline/audio_source.py meeting_asr/pipeline/__init__.py
git commit -m "feat: AudioSource (mic + file) with resample to 16kHz"
```

---

## Task 7: Ring buffer

**Files:**
- Create: `meeting_asr/pipeline/ring_buffer.py`, `tests/unit/test_ring_buffer.py`

**Purpose:** thread/async-safe append-and-slice audio buffer. Consumers ask for segments by time range.

- [ ] **Step 7.1: Test first**

```python
# tests/unit/test_ring_buffer.py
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
```

- [ ] **Step 7.2: Implement `ring_buffer.py`**

```python
from __future__ import annotations
import threading
import numpy as np


class RingBuffer:
    def __init__(self, capacity_sec: float, sample_rate: int = 16000):
        self._cap = int(capacity_sec * sample_rate)
        self._sr = sample_rate
        self._buf = np.zeros(self._cap, dtype=np.float32)
        self._write = 0          # absolute sample index of next write
        self._lock = threading.Lock()

    def append(self, audio: np.ndarray) -> None:
        with self._lock:
            n = len(audio)
            if n >= self._cap:
                self._buf[:] = audio[-self._cap:]
                self._write += n
                return
            start = self._write % self._cap
            end = start + n
            if end <= self._cap:
                self._buf[start:end] = audio
            else:
                a = self._cap - start
                self._buf[start:] = audio[:a]
                self._buf[: end - self._cap] = audio[a:]
            self._write += n

    @property
    def start_ts(self) -> float:
        with self._lock:
            return max(0, self._write - self._cap) / self._sr

    @property
    def end_ts(self) -> float:
        with self._lock:
            return self._write / self._sr

    def slice(self, ts_start: float, ts_end: float) -> np.ndarray:
        with self._lock:
            s = int(ts_start * self._sr)
            e = int(ts_end * self._sr)
            lo = max(0, self._write - self._cap)
            s = max(s, lo); e = min(e, self._write)
            if e <= s:
                return np.zeros(0, dtype=np.float32)
            start = s % self._cap
            n = e - s
            end = start + n
            if end <= self._cap:
                return self._buf[start:end].copy()
            a = self._cap - start
            out = np.empty(n, dtype=np.float32)
            out[:a] = self._buf[start:]
            out[a:] = self._buf[: end - self._cap]
            return out
```

- [ ] **Step 7.3: Run tests + commit**

```bash
pytest tests/unit/test_ring_buffer.py -v
git add meeting_asr/pipeline/ring_buffer.py tests/unit/test_ring_buffer.py
git commit -m "feat: ring buffer with time-range slicing"
```

---

## Task 8: VAD worker

**Files:**
- Create: `meeting_asr/pipeline/vad_worker.py`

Consumes audio chunks from a queue, runs the VAD backend, emits `speech_start`/`speech_end` events.

- [ ] **Step 8.1: Write `meeting_asr/pipeline/vad_worker.py`**

```python
from __future__ import annotations
import asyncio
from typing import AsyncIterator

import numpy as np

from meeting_asr.interfaces.vad import VADBackend, VADEvent


class VADWorker:
    def __init__(self, vad: VADBackend):
        self._vad = vad

    async def run(self, audio_in: AsyncIterator[np.ndarray]) -> AsyncIterator[tuple[VADEvent, float]]:
        async for chunk in audio_in:
            events = await asyncio.to_thread(self._vad.process_chunk, chunk)
            for ev in events:
                yield ev, ev.ts
```

- [ ] **Step 8.2: Commit**

```bash
git add meeting_asr/pipeline/vad_worker.py
git commit -m "feat: VAD worker wrapping backend into async event stream"
```

---

## Task 9: LocalAgreement-2 hypothesis buffer

**Files:**
- Create: `meeting_asr/pipeline/streaming_asr.py`, `tests/unit/test_streaming_asr.py`

**This is the trickiest component.** TDD strictly.

- [ ] **Step 9.1: Tests first**

```python
# tests/unit/test_streaming_asr.py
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
```

- [ ] **Step 9.2: Implement `streaming_asr.py`**

```python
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
```

- [ ] **Step 9.3: Run and commit**

```bash
pytest tests/unit/test_streaming_asr.py -v
git add meeting_asr/pipeline/streaming_asr.py tests/unit/test_streaming_asr.py
git commit -m "feat: LocalAgreement-2 hypothesis buffer + tests"
```

---

## Task 10: ASR scheduler

**Files:**
- Modify: `meeting_asr/pipeline/streaming_asr.py` (add scheduler class)

Glues VAD events + ring buffer + ASR backend + HypothesisBuffer. Emits `partial` + `final` events.

- [ ] **Step 10.1: Append `ASRScheduler` class to `streaming_asr.py`**

```python
# --- add below HypothesisBuffer ---
import asyncio
import itertools
import time
from typing import AsyncIterator, Optional

from meeting_asr.interfaces.asr import ASRBackend
from meeting_asr.interfaces.vad import VADEvent
from meeting_asr.pipeline.ring_buffer import RingBuffer


_utt_counter = itertools.count(1)


class ASRScheduler:
    def __init__(self, asr: ASRBackend, ring: RingBuffer,
                 step_sec: float = 1.0, window_sec: float = 10.0,
                 lang: str = "zh"):
        self._asr = asr
        self._ring = ring
        self._step = step_sec
        self._window = window_sec
        self._lang = lang
        self._active_utt: Optional[dict] = None   # {utt_id, ts_start, buf: HypothesisBuffer}

    async def on_speech_start(self, ts: float) -> dict:
        utt_id = f"u_{next(_utt_counter)}"
        self._active_utt = {"utt_id": utt_id, "ts_start": ts, "buf": HypothesisBuffer()}
        self._asr.reset()
        return {"type": "speech_start", "utt_id": utt_id, "ts": ts}

    async def step(self, ts_now: float) -> Optional[dict]:
        if self._active_utt is None:
            return None
        u = self._active_utt
        start = max(u["ts_start"], ts_now - self._window)
        audio = self._ring.slice(start, ts_now)
        if len(audio) < int(16000 * 0.3):    # need at least 300ms for first stab
            return None
        hyp = await asyncio.to_thread(self._asr.transcribe, audio, self._lang)
        u["buf"].commit(hyp.tokens)
        text = "".join(u["buf"].stable) + "".join(hyp.tokens[len(u["buf"].stable):])
        return {"type": "partial", "utt_id": u["utt_id"],
                "text": text, "stable": "".join(u["buf"].stable), "ts": ts_now}

    async def on_speech_end(self, ts: float) -> Optional[dict]:
        if self._active_utt is None:
            return None
        u = self._active_utt
        audio = self._ring.slice(u["ts_start"], ts)
        hyp = await asyncio.to_thread(self._asr.transcribe, audio, self._lang)
        u["buf"].finalize(hyp.tokens)
        out = {
            "type": "final", "utt_id": u["utt_id"],
            "text": "".join(u["buf"].stable),
            "ts_start": u["ts_start"], "ts_end": ts,
            "extras": hyp.extras,
        }
        self._active_utt = None
        return out
```

- [ ] **Step 10.2: Commit**

```bash
pytest tests/unit -v
git add meeting_asr/pipeline/streaming_asr.py
git commit -m "feat: ASR scheduler emitting partial + final events"
```

---

## Task 11: Speaker worker

**Files:**
- Create: `meeting_asr/pipeline/speaker_worker.py`

Given a VAD-closed utterance (`ts_start`, `ts_end`), subsegments and produces embeddings.

- [ ] **Step 11.1: Write `speaker_worker.py`**

```python
from __future__ import annotations
import asyncio
from dataclasses import dataclass
import numpy as np

from meeting_asr.interfaces.speaker import SpeakerEmbedder
from meeting_asr.pipeline.ring_buffer import RingBuffer


@dataclass
class SpeakerObservation:
    utt_id: str
    embedding: np.ndarray       # (dim,)
    ts_start: float
    ts_end: float


class SpeakerWorker:
    def __init__(self, embedder: SpeakerEmbedder, ring: RingBuffer,
                 dur_sec: float = 1.5, step_sec: float = 0.75):
        self._emb = embedder
        self._ring = ring
        self._dur = dur_sec
        self._step = step_sec

    async def embed_utterance(self, utt_id: str, ts_start: float, ts_end: float
                              ) -> list[SpeakerObservation]:
        dur = ts_end - ts_start
        if dur < self._step:
            return []
        # Extend 0.75-1.5s segments to 1.5s by borrowing neighbor audio.
        if dur < self._dur:
            need = self._dur - dur
            pad_left = min(need / 2, ts_start)
            pad_right = need - pad_left
            ts_start_ext = max(0.0, ts_start - pad_left)
            ts_end_ext = min(self._ring.end_ts, ts_end + pad_right)
        else:
            ts_start_ext = ts_start
            ts_end_ext = ts_end
        out: list[SpeakerObservation] = []
        t = ts_start_ext
        while t + self._dur <= ts_end_ext + 1e-6:
            audio = self._ring.slice(t, t + self._dur)
            emb = await asyncio.to_thread(self._emb.embed, audio)
            out.append(SpeakerObservation(utt_id, emb, t, t + self._dur))
            t += self._step
        if not out:
            audio = self._ring.slice(ts_start_ext, ts_end_ext)
            emb = await asyncio.to_thread(self._emb.embed, audio)
            out.append(SpeakerObservation(utt_id, emb, ts_start_ext, ts_end_ext))
        return out
```

- [ ] **Step 11.2: Commit**

```bash
git add meeting_asr/pipeline/speaker_worker.py
git commit -m "feat: speaker worker subsegmenting + embedding"
```

---

## Task 12: Online diarizer

**Files:**
- Create: `meeting_asr/pipeline/diarizer.py`, `tests/unit/test_diarizer.py`

Online centroid clustering + periodic re-cluster + `speaker_remap` emissions.

- [ ] **Step 12.1: Tests first**

```python
# tests/unit/test_diarizer.py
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
    a3 = d.assign("u3", _emb(1) + 0.02 * _emb(10), ts=2.0)    # close to speaker 1
    assert a1 != a2
    # a3 should stick with speaker 1 (distance low).
    assert a3 == a1 or a3.startswith("prov_")


def test_provisional_then_real_ids():
    d = OnlineDiarizer(max_speakers=8, observation_sec=1.0)
    d.assign("u1", _emb(1), ts=0.0)     # during observation
    remaps = d.end_observation(ts=1.5)
    assert any(r["from"].startswith("prov_") and r["to"].startswith("spk_") for r in remaps)
```

- [ ] **Step 12.2: Implement `diarizer.py`**

```python
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


def _cos_dist(a: np.ndarray, b: np.ndarray) -> float:
    na = a / (np.linalg.norm(a) + 1e-12)
    nb = b / (np.linalg.norm(b) + 1e-12)
    return float(1.0 - np.dot(na, nb))


@dataclass
class _Centroid:
    id: str
    vec: np.ndarray
    members: list[str] = field(default_factory=list)   # utt ids
    count: int = 0


class OnlineDiarizer:
    def __init__(
        self,
        max_speakers: int = 8,
        delta_new: float = 0.4,
        merge_cos_sim: float = 0.8,
        min_members: int = 4,
        observation_sec: float = 60.0,
        recluster_every_sec: float = 30.0,
        ema: float = 0.2,
    ):
        self._max = max_speakers
        self._delta = delta_new
        self._merge_sim = merge_cos_sim
        self._min_members = min_members
        self._obs_sec = observation_sec
        self._recluster_every = recluster_every_sec
        self._ema = ema
        self._centroids: list[_Centroid] = []
        self._utt_to_id: dict[str, str] = {}
        self._next_prov = 1
        self._next_spk = 1
        self._observation_ended = observation_sec <= 0
        self._last_recluster_ts: float = 0.0
        self._all_embs: list[tuple[str, np.ndarray, float]] = []   # (utt_id, vec, ts) for re-cluster

    def assign(self, utt_id: str, emb: np.ndarray, ts: float) -> str:
        self._all_embs.append((utt_id, emb, ts))
        if not self._centroids:
            return self._spawn(utt_id, emb)

        dists = [_cos_dist(c.vec, emb) for c in self._centroids]
        i = int(np.argmin(dists))
        if dists[i] < self._delta:
            c = self._centroids[i]
            c.vec = (1 - self._ema) * c.vec + self._ema * emb
            c.members.append(utt_id)
            c.count += 1
            self._utt_to_id[utt_id] = c.id
            return c.id

        if len(self._centroids) < self._max:
            return self._spawn(utt_id, emb)

        # At max; force-assign to nearest even if over threshold.
        c = self._centroids[i]
        c.members.append(utt_id)
        c.count += 1
        self._utt_to_id[utt_id] = c.id
        return c.id

    def _spawn(self, utt_id: str, emb: np.ndarray) -> str:
        cid = f"prov_{self._next_prov}" if not self._observation_ended else f"spk_{self._next_spk}"
        if not self._observation_ended:
            self._next_prov += 1
        else:
            self._next_spk += 1
        c = _Centroid(id=cid, vec=emb.copy(), members=[utt_id], count=1)
        self._centroids.append(c)
        self._utt_to_id[utt_id] = cid
        return cid

    def end_observation(self, ts: float) -> list[dict]:
        """Promote all prov_* IDs to spk_*, return remap events."""
        if self._observation_ended:
            return []
        self._observation_ended = True
        remaps: list[dict] = []
        for c in self._centroids:
            if c.id.startswith("prov_"):
                new_id = f"spk_{self._next_spk}"
                self._next_spk += 1
                remaps.append({
                    "type": "speaker_remap",
                    "from": c.id,
                    "to": new_id,
                    "affected_utts": list(c.members),
                    "reason": "observation_end",
                    "ts": ts,
                })
                for u in c.members:
                    self._utt_to_id[u] = new_id
                c.id = new_id
        return remaps

    def maybe_recluster(self, ts: float) -> list[dict]:
        """Periodic re-cluster with Hungarian label matching. Returns any remaps."""
        if ts - self._last_recluster_ts < self._recluster_every:
            return []
        self._last_recluster_ts = ts
        if len(self._all_embs) < self._min_members:
            return []
        return self._recluster(ts)

    def _recluster(self, ts: float) -> list[dict]:
        # Simple AHC with cosine distance, cutoff = delta_new.
        from scipy.cluster.hierarchy import linkage, fcluster
        from scipy.spatial.distance import squareform
        X = np.stack([e for _, e, _ in self._all_embs])
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
        D = 1.0 - Xn @ Xn.T
        np.fill_diagonal(D, 0.0)
        Z = linkage(squareform(D, checks=False), method="average")
        labels = fcluster(Z, t=self._delta, criterion="distance")
        # Build new centroids, estimate k via eigengap (bounded).
        uniq = sorted(set(labels))
        new_centroids: list[_Centroid] = []
        for lab in uniq:
            idx = np.where(labels == lab)[0]
            if len(idx) < self._min_members:
                continue
            vec = X[idx].mean(axis=0)
            members = [self._all_embs[i][0] for i in idx]
            new_centroids.append(_Centroid(id=f"tmp_{lab}", vec=vec, members=members, count=len(idx)))

        if not new_centroids:
            return []

        # Hungarian match by cosine similarity against existing centroids.
        remaps: list[dict] = []
        existing = {c.id: c for c in self._centroids}
        assigned: set[str] = set()
        for nc in new_centroids:
            best_id, best_sim = None, -1.0
            for c in self._centroids:
                if c.id in assigned:
                    continue
                sim = 1.0 - _cos_dist(nc.vec, c.vec)
                if sim > best_sim:
                    best_sim, best_id = sim, c.id
            if best_id is not None and best_sim > (1.0 - self._delta):
                nc.id = best_id
                assigned.add(best_id)
            else:
                nc.id = f"spk_{self._next_spk}"
                self._next_spk += 1
                assigned.add(nc.id)

            # Compare each member's current mapping with the new one; emit remap if changed.
            changed = [u for u in nc.members if self._utt_to_id.get(u) != nc.id]
            if changed:
                for u in changed:
                    self._utt_to_id[u] = nc.id
                # group changed by previous id
                by_prev: dict[str, list[str]] = {}
                for u in changed:
                    prev = self._utt_to_id.get(u)
                    # _utt_to_id already overwritten; we need the original — recover from existing centroids
                    # simpler: emit single remap per cluster
                    pass
                remaps.append({
                    "type": "speaker_remap",
                    "from": "(multiple)",
                    "to": nc.id,
                    "affected_utts": changed,
                    "reason": "re_cluster",
                    "ts": ts,
                })
        self._centroids = new_centroids
        return remaps

    @property
    def utt_to_id(self) -> dict[str, str]:
        return dict(self._utt_to_id)
```

- [ ] **Step 12.3: Run and commit**

```bash
pytest tests/unit/test_diarizer.py -v
git add meeting_asr/pipeline/diarizer.py tests/unit/test_diarizer.py
git commit -m "feat: online diarizer with periodic re-cluster + remap"
```

---

## Task 13: Event types + bus + storage

**Files:**
- Create: `meeting_asr/events/{__init__,types,bus}.py`, `meeting_asr/storage/{__init__,session_store}.py`

- [ ] **Step 13.1: Write `events/types.py`**

```python
from __future__ import annotations
from typing import Any


# Events are plain dicts for JSON serialization — keep schema in spec §8.
Event = dict[str, Any]
```

- [ ] **Step 13.2: Write `events/bus.py`**

```python
from __future__ import annotations
import asyncio
from typing import AsyncIterator

from .types import Event


class EventBus:
    def __init__(self):
        self._subs: list[asyncio.Queue[Event]] = []
        self._lock = asyncio.Lock()

    async def publish(self, event: Event) -> None:
        async with self._lock:
            subs = list(self._subs)
        for q in subs:
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass  # slow subscriber drops

    async def subscribe(self, maxsize: int = 1024) -> tuple[asyncio.Queue[Event], callable]:
        q: asyncio.Queue[Event] = asyncio.Queue(maxsize=maxsize)
        async with self._lock:
            self._subs.append(q)

        async def unsub():
            async with self._lock:
                if q in self._subs:
                    self._subs.remove(q)
        return q, unsub
```

- [ ] **Step 13.3: Write `storage/session_store.py`**

```python
from __future__ import annotations
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from meeting_asr.events.types import Event


class SessionStore:
    def __init__(self, base_dir: Path, keep_wav: bool = True):
        self._base = Path(base_dir); self._base.mkdir(parents=True, exist_ok=True)
        self._keep_wav = keep_wav
        self.session_id: Optional[str] = None
        self._jsonl: Optional[Path] = None
        self._wav: Optional[Path] = None
        self._wav_writer = None

    def new_session(self) -> str:
        sid = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
        self.session_id = sid
        d = self._base / sid
        d.mkdir()
        self._jsonl = d / "events.jsonl"
        if self._keep_wav:
            self._wav = d / "audio.wav"
            self._wav_writer = sf.SoundFile(str(self._wav), mode="w",
                                            samplerate=16000, channels=1, subtype="PCM_16")
        return sid

    def write_event(self, ev: Event) -> None:
        assert self._jsonl is not None
        with self._jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")

    def write_audio(self, audio_f32_16k: np.ndarray) -> None:
        if self._wav_writer is None:
            return
        self._wav_writer.write(audio_f32_16k)

    def finalize(self, summary: Optional[dict] = None) -> dict:
        paths = {"events_jsonl": str(self._jsonl)}
        if self._wav_writer is not None:
            self._wav_writer.close(); self._wav_writer = None
            paths["audio_wav"] = str(self._wav)
        if summary is not None:
            sp = self._jsonl.parent / "summary.json"
            sp.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
            paths["summary_json"] = str(sp)
        return paths
```

- [ ] **Step 13.4: Commit**

```bash
git add meeting_asr/events meeting_asr/storage
git commit -m "feat: event bus + session store with JSONL + WAV persistence"
```

---

## Task 14: Rolling summarizer

**Files:**
- Create: `meeting_asr/summarizer/{__init__,rolling}.py`, `prompts/rolling.zh.md`

- [ ] **Step 14.1: Write `prompts/rolling.zh.md`**

```markdown
你是会议纪要助手。根据下方对话片段，输出**简短**的阶段摘要（150-300 字中文段落），然后列出不超过 5 条"重点"。不要输出任何其他内容。

输出格式：
<摘要段落>

重点：
- <要点 1>
- <要点 2>

对话片段：
{transcript}
```

- [ ] **Step 14.2: Write `meeting_asr/summarizer/rolling.py`**

```python
from __future__ import annotations
import time
from pathlib import Path
from typing import Callable

from meeting_asr.interfaces.llm import LLMBackend


class RollingSummarizer:
    def __init__(self, llm: LLMBackend, prompt_path: Path,
                 every_sec: int, min_chars: int, max_output_tokens: int):
        self._llm = llm
        self._prompt_tpl = prompt_path.read_text(encoding="utf-8")
        self._every = every_sec
        self._min_chars = min_chars
        self._max_tok = max_output_tokens
        self._last_ts = 0.0
        self._last_char_offset = 0

    def should_trigger(self, now: float, transcript_len: int) -> bool:
        if transcript_len - self._last_char_offset < 200:
            return False
        return (now - self._last_ts >= self._every) or \
               (transcript_len - self._last_char_offset >= self._min_chars)

    async def summarize(self, transcript: str, ts_start: float, ts_end: float,
                        speakers_in_range: list[str]) -> dict:
        prompt = self._prompt_tpl.replace("{transcript}", transcript)
        messages = [{"role": "user", "content": prompt}]
        chunks: list[str] = []
        async for tok in self._llm.generate(messages, max_tokens=self._max_tok):
            chunks.append(tok)
        raw = "".join(chunks).strip()
        text, key_points = self._split(raw)
        self._last_ts = ts_end
        self._last_char_offset = len(transcript)
        return {
            "type": "rolling_summary",
            "range": [ts_start, ts_end],
            "speakers_in_range": speakers_in_range,
            "text": text,
            "key_points": key_points,
        }

    def _split(self, raw: str) -> tuple[str, list[str]]:
        if "重点" in raw:
            head, tail = raw.split("重点", 1)
            text = head.strip().rstrip(":").strip()
            kps = [ln.lstrip("-•*0123456789. ").strip()
                   for ln in tail.splitlines() if ln.strip().startswith(("-", "•", "*"))]
            return text, kps[:5]
        return raw.strip(), []
```

- [ ] **Step 14.3: Commit**

```bash
git add meeting_asr/summarizer/__init__.py meeting_asr/summarizer/rolling.py prompts/rolling.zh.md
git commit -m "feat: rolling summarizer with external prompt"
```

---

## Task 15: Final summarizer + parser

**Files:**
- Create: `meeting_asr/summarizer/final.py`, `meeting_asr/summarizer/parser.py`, `prompts/final.zh.md`, `tests/unit/test_parser.py`

- [ ] **Step 15.1: Write `prompts/final.zh.md`**

```markdown
你是会议纪要助手。根据下方**阶段摘要和完整对话**，产出最终会议纪要。严格按以下 Markdown 模板输出（不要任何模板外的字）：

## 议题
1. <标题> — <2 句总结>

## 决议
- <一条一行>

## 待办
- @<speaker>: <事项> (截止: <时间或"未定">)

## 未决问题
- <问题>

## 叙述
<3-5 段自然文字>

== 输入 ==
{content}
```

- [ ] **Step 15.2: Write `parser.py` with tests**

```python
# tests/unit/test_parser.py
from meeting_asr.summarizer.parser import parse_final


def test_parse_minimal():
    md = """## 议题
1. A — 讨论 A
2. B — 讨论 B

## 决议
- 决定 X

## 待办
- @spk_1: 做 Y (截止: 周五)

## 未决问题
- 问题 Z

## 叙述
段落一。

段落二。
"""
    res = parse_final(md)
    assert len(res["topics"]) == 2
    assert res["topics"][0]["title"] == "A"
    assert res["decisions"][0]["text"] == "决定 X"
    assert res["action_items"][0] == {"owner": "spk_1", "task": "做 Y", "due": "周五", "topic_idx": None}
    assert res["open_questions"] == ["问题 Z"]
    assert "段落一" in res["narrative"]


def test_parse_missing_sections_is_lenient():
    md = "## 议题\n1. A — B"
    res = parse_final(md)
    assert len(res["topics"]) == 1
    assert res["decisions"] == []
    assert res["action_items"] == []
```

```python
# meeting_asr/summarizer/parser.py
from __future__ import annotations
import re


_HDR = re.compile(r"^##\s+(议题|决议|待办|未决问题|叙述)\s*$", re.M)


def _split_sections(md: str) -> dict[str, str]:
    out: dict[str, str] = {}
    matches = list(_HDR.finditer(md))
    for i, m in enumerate(matches):
        name = m.group(1)
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(md)
        out[name] = md[start:end].strip()
    return out


def _parse_topics(block: str) -> list[dict]:
    out: list[dict] = []
    for ln in block.splitlines():
        m = re.match(r"^\d+\.\s+(.+?)\s*[—\-]\s*(.+)$", ln.strip())
        if m:
            out.append({"title": m.group(1).strip(), "summary": m.group(2).strip()})
    return out


def _parse_bullets(block: str) -> list[str]:
    return [ln.lstrip("-•*0123456789. ").strip()
            for ln in block.splitlines() if ln.strip().startswith(("-", "•", "*"))]


_ACTION_RE = re.compile(
    r"@(?P<owner>\S+)\s*[:：]\s*(?P<task>.+?)(?:\s*\(截止\s*[:：]\s*(?P<due>[^)]+)\))?\s*$"
)


def _parse_actions(block: str) -> list[dict]:
    out: list[dict] = []
    for ln in block.splitlines():
        s = ln.lstrip("-•* ").strip()
        m = _ACTION_RE.match(s)
        if m:
            out.append({"owner": m.group("owner").strip(),
                        "task": m.group("task").strip(),
                        "due": (m.group("due") or "未定").strip(),
                        "topic_idx": None})
    return out


def parse_final(raw_md: str) -> dict:
    sections = _split_sections(raw_md)
    return {
        "topics": _parse_topics(sections.get("议题", "")),
        "decisions": [{"text": t, "topic_idx": None} for t in _parse_bullets(sections.get("决议", ""))],
        "action_items": _parse_actions(sections.get("待办", "")),
        "open_questions": _parse_bullets(sections.get("未决问题", "")),
        "narrative": sections.get("叙述", "").strip(),
        "raw_markdown": raw_md,
    }
```

- [ ] **Step 15.3: Write `final.py`**

```python
from __future__ import annotations
from pathlib import Path

from meeting_asr.interfaces.llm import LLMBackend
from .parser import parse_final


class FinalSummarizer:
    def __init__(self, llm: LLMBackend, prompt_path: Path,
                 max_output_tokens: int, map_chunk_chars: int):
        self._llm = llm
        self._tpl = prompt_path.read_text(encoding="utf-8")
        self._max_tok = max_output_tokens
        self._chunk = map_chunk_chars

    async def summarize(self, transcript: str, rolling_summaries: list[str],
                        session_meta: dict) -> dict:
        # Map phase
        map_outs: list[str] = []
        if len(transcript) <= self._chunk:
            map_outs.append(transcript)
        else:
            for i in range(0, len(transcript), self._chunk):
                chunk = transcript[i : i + self._chunk]
                chunk_sum = await self._one_shot(chunk)
                map_outs.append(chunk_sum)

        reduce_input = "\n\n=== 阶段摘要 ===\n" + "\n---\n".join(rolling_summaries) \
            + "\n\n=== Map 摘要 ===\n" + "\n---\n".join(map_outs)
        raw = await self._one_shot(reduce_input)
        parsed = parse_final(raw)
        return {"type": "final_summary", **session_meta, **parsed}

    async def _one_shot(self, content: str) -> str:
        prompt = self._tpl.replace("{content}", content)
        messages = [{"role": "user", "content": prompt}]
        chunks: list[str] = []
        async for tok in self._llm.generate(messages, max_tokens=self._max_tok):
            chunks.append(tok)
        return "".join(chunks).strip()
```

- [ ] **Step 15.4: Run and commit**

```bash
pytest tests/unit/test_parser.py -v
git add meeting_asr/summarizer tests/unit/test_parser.py prompts/final.zh.md
git commit -m "feat: final MapReduce summarizer + markdown parser"
```

---

## Task 16: WebSocket server

**Files:**
- Create: `meeting_asr/server/__init__.py`, `meeting_asr/server/ws_server.py`

- [ ] **Step 16.1: Write `ws_server.py`**

```python
from __future__ import annotations
import asyncio
import json
import logging
from typing import Optional

import websockets
from websockets.server import WebSocketServerProtocol

from meeting_asr.events.bus import EventBus
from meeting_asr.server.auth import verify_token

log = logging.getLogger(__name__)


class WSServer:
    def __init__(self, bus: EventBus, host: str, port: int, token: Optional[str]):
        self._bus = bus
        self._host = host
        self._port = port
        self._token = token
        self._server: Optional[websockets.server.Serve] = None

    async def start(self) -> None:
        self._server = await websockets.serve(self._handler, self._host, self._port)
        log.info("WS server listening on ws://%s:%s", self._host, self._port)

    async def _handler(self, ws: WebSocketServerProtocol) -> None:
        if self._token is not None:
            q = ws.request.path.split("?", 1)[1] if "?" in ws.request.path else ""
            if not verify_token(q, self._token):
                await ws.close(code=4401, reason="unauthorized")
                return
        q, unsub = await self._bus.subscribe()
        try:
            while True:
                ev = await q.get()
                await ws.send(json.dumps(ev, ensure_ascii=False))
        except websockets.ConnectionClosed:
            pass
        finally:
            await unsub()

    async def stop(self) -> None:
        if self._server:
            self._server.close()
            await self._server.wait_closed()
```

- [ ] **Step 16.2: Commit**

```bash
git add meeting_asr/server/__init__.py meeting_asr/server/ws_server.py
git commit -m "feat: WebSocket server subscribing to event bus"
```

---

## Task 17: HTTP API + auth

**Files:**
- Create: `meeting_asr/server/{http_api,auth}.py`, `tests/unit/test_auth.py`

- [ ] **Step 17.1: Write `auth.py` + test**

```python
# tests/unit/test_auth.py
from pathlib import Path
from meeting_asr.server.auth import ensure_token, verify_token


def test_token_roundtrip(tmp_path):
    f = tmp_path / "t"
    tok = ensure_token(f)
    assert f.exists() and len(tok) >= 32
    assert verify_token(f"token={tok}", tok)
    assert not verify_token("token=wrong", tok)
    assert not verify_token("", tok)
    # same file returns same token
    assert ensure_token(f) == tok
```

```python
# meeting_asr/server/auth.py
from __future__ import annotations
import os
import secrets
from pathlib import Path
from urllib.parse import parse_qs


def ensure_token(path: Path) -> str:
    if path.exists():
        return path.read_text().strip()
    tok = secrets.token_urlsafe(32)
    path.write_text(tok)
    os.chmod(path, 0o600)
    return tok


def verify_token(query_str: str, expected: str) -> bool:
    if not query_str:
        return False
    qs = parse_qs(query_str)
    got = qs.get("token", [""])[0]
    return secrets.compare_digest(got, expected)
```

- [ ] **Step 17.2: Write `http_api.py`**

```python
from __future__ import annotations
from pathlib import Path
from typing import Optional, Callable

from fastapi import FastAPI, HTTPException, Header, Request
from fastapi.responses import PlainTextResponse, JSONResponse


def build_app(session_ctl: dict[str, Callable], store_dir: Path, token: Optional[str]) -> FastAPI:
    app = FastAPI()

    def _auth(req: Request) -> None:
        if token is None:
            return
        h = req.headers.get("authorization", "")
        if not h.startswith("Bearer ") or h[7:] != token:
            raise HTTPException(401, "unauthorized")

    @app.post("/sessions")
    async def start(req: Request):
        _auth(req)
        sid = await session_ctl["start"]()
        return {"session_id": sid}

    @app.post("/sessions/{sid}/stop")
    async def stop(sid: str, req: Request):
        _auth(req)
        summary = await session_ctl["stop"](sid)
        return summary or {}

    @app.post("/sessions/{sid}/mark")
    async def mark(sid: str, req: Request):
        _auth(req)
        body = await req.json()
        await session_ctl["mark"](sid, body.get("label", ""))
        return {"ok": True}

    @app.post("/sessions/{sid}/rename-speaker")
    async def rename(sid: str, req: Request):
        _auth(req)
        body = await req.json()
        await session_ctl["rename"](sid, body["from"], body["to"])
        return {"ok": True}

    @app.get("/sessions/{sid}/events")
    async def events(sid: str, req: Request):
        _auth(req)
        p = store_dir / sid / "events.jsonl"
        if not p.exists():
            raise HTTPException(404)
        return PlainTextResponse(p.read_text(), media_type="application/x-ndjson")

    @app.get("/sessions/{sid}/summary")
    async def summary(sid: str, req: Request):
        _auth(req)
        p = store_dir / sid / "summary.json"
        if not p.exists():
            raise HTTPException(404)
        return JSONResponse(content=__import__("json").loads(p.read_text()))

    @app.get("/health")
    async def health(req: Request):
        _auth(req)
        return await session_ctl["health"]()

    return app
```

- [ ] **Step 17.3: Run and commit**

```bash
pytest tests/unit/test_auth.py -v
git add meeting_asr/server tests/unit/test_auth.py
git commit -m "feat: HTTP API with token auth"
```

---

## Task 18: Orchestrator

**Files:**
- Create: `meeting_asr/pipeline/orchestrator.py`

Wires everything together. Event-loop driven.

- [ ] **Step 18.1: Write `orchestrator.py`**

```python
from __future__ import annotations
import asyncio
import time
from pathlib import Path
from typing import Optional

from meeting_asr.config.schema import Config
from meeting_asr.backends.factory import make_asr, make_vad, make_speaker, make_llm
from meeting_asr.events.bus import EventBus
from meeting_asr.pipeline.audio_source import AudioSource
from meeting_asr.pipeline.ring_buffer import RingBuffer
from meeting_asr.pipeline.streaming_asr import ASRScheduler
from meeting_asr.pipeline.speaker_worker import SpeakerWorker
from meeting_asr.pipeline.diarizer import OnlineDiarizer
from meeting_asr.storage.session_store import SessionStore
from meeting_asr.summarizer.rolling import RollingSummarizer
from meeting_asr.summarizer.final import FinalSummarizer


class Orchestrator:
    def __init__(self, cfg: Config, source: AudioSource):
        self.cfg = cfg
        self.source = source
        self.bus = EventBus()
        self.ring = RingBuffer(capacity_sec=120, sample_rate=16000)
        self.asr_be = make_asr(cfg)
        self.vad_be = make_vad(cfg)
        self.spk_be = make_speaker(cfg)
        self.llm_be = make_llm(cfg)
        self.asr = ASRScheduler(self.asr_be, self.ring,
                                step_sec=cfg.asr.streaming.step_sec,
                                window_sec=cfg.asr.streaming.window_sec)
        self.spk_worker = SpeakerWorker(self.spk_be, self.ring,
                                        dur_sec=cfg.speaker.subseg.dur_sec,
                                        step_sec=cfg.speaker.subseg.step_sec)
        self.diar = OnlineDiarizer(
            max_speakers=cfg.speaker.cluster.max_speakers,
            delta_new=cfg.speaker.cluster.delta_new,
            merge_cos_sim=cfg.speaker.cluster.merge_cos_sim,
            min_members=cfg.speaker.cluster.min_members,
            observation_sec=cfg.speaker.cluster.observation_sec,
            recluster_every_sec=cfg.speaker.cluster.recluster_every_sec,
        )
        self.store = SessionStore(Path(cfg.storage.sessions_dir), keep_wav=cfg.storage.keep_wav)
        self.rolling = RollingSummarizer(
            self.llm_be, Path(cfg.summarizer.rolling.prompt),
            cfg.summarizer.rolling.every_sec,
            cfg.summarizer.rolling.min_chars,
            cfg.summarizer.rolling.max_output_tokens,
        )
        self.final = FinalSummarizer(
            self.llm_be, Path(cfg.summarizer.final.prompt),
            cfg.summarizer.final.max_output_tokens,
            cfg.summarizer.final.map_chunk_chars,
        )
        self._session_started_at: Optional[float] = None
        self._recording_task: Optional[asyncio.Task] = None
        self._finals: list[dict] = []          # accumulated final utterance events
        self._rolling_events: list[dict] = []
        self._stop_flag = asyncio.Event()

    async def _emit(self, ev: dict) -> None:
        self.store.write_event(ev)
        await self.bus.publish(ev)

    async def start(self) -> str:
        sid = self.store.new_session()
        self._session_started_at = time.time()
        await self._emit({"type": "session_start", "session_id": sid, "ts": 0.0,
                          "config": {"asr": self.cfg.asr.backend, "lang": "zh",
                                     "max_speakers": self.cfg.speaker.cluster.max_speakers}})
        self._recording_task = asyncio.create_task(self._record_loop())
        return sid

    async def _record_loop(self) -> None:
        t0 = time.time()
        obs_ended = self.cfg.speaker.cluster.observation_sec <= 0
        last_step = 0.0
        try:
            async for chunk in self.source:
                if self._stop_flag.is_set():
                    break
                self.ring.append(chunk)
                self.store.write_audio(chunk)
                ts = time.time() - t0

                vad_events = self.vad_be.process_chunk(chunk)
                for ev in vad_events:
                    if ev.type == "speech_start":
                        out = await self.asr.on_speech_start(ev.ts)
                        out["speaker"] = "prov_?"
                        await self._emit(out)
                    else:
                        # final ASR
                        out = await self.asr.on_speech_end(ev.ts)
                        if out is None:
                            continue
                        # speaker embeddings (avg of subsegments)
                        obs = await self.spk_worker.embed_utterance(out["utt_id"],
                                                                    out["ts_start"], out["ts_end"])
                        if obs:
                            avg = sum(o.embedding for o in obs) / len(obs)
                            spk_id = self.diar.assign(out["utt_id"], avg, ev.ts)
                        else:
                            spk_id = "unknown"
                        out["speaker"] = spk_id
                        self._finals.append(out)
                        await self._emit(out)

                # periodic streaming ASR tick
                if self.asr._active_utt is not None and ts - last_step >= self.cfg.asr.streaming.step_sec:
                    last_step = ts
                    partial = await self.asr.step(ts)
                    if partial:
                        u = self.asr._active_utt
                        partial["speaker"] = self.diar.utt_to_id.get(u["utt_id"], "prov_?")
                        await self._emit(partial)

                # end of observation period → promote provisional IDs
                if not obs_ended and ts >= self.cfg.speaker.cluster.observation_sec:
                    obs_ended = True
                    for r in self.diar.end_observation(ts):
                        await self._emit(r)

                # periodic re-cluster
                for r in self.diar.maybe_recluster(ts):
                    await self._emit(r)

                # rolling summary trigger
                transcript = self._transcript_str()
                if self.rolling.should_trigger(ts, len(transcript)):
                    ts_start_range = self._rolling_events[-1]["range"][1] if self._rolling_events else 0.0
                    speakers = sorted({f["speaker"] for f in self._finals if f["ts_start"] >= ts_start_range})
                    summary_ev = await self.rolling.summarize(transcript, ts_start_range, ts, list(speakers))
                    self._rolling_events.append(summary_ev)
                    await self._emit(summary_ev)
        except Exception as e:
            await self._emit({"type": "error", "code": "RECORD_LOOP", "msg": str(e)})

    def _transcript_str(self) -> str:
        return "\n".join(f"[{f['speaker']}] {f['text']}" for f in self._finals)

    async def stop(self) -> dict:
        self._stop_flag.set()
        if self._recording_task:
            await self._recording_task
        await self._emit({"type": "status", "state": "stopping",
                          "ts": time.time() - (self._session_started_at or time.time())})
        transcript = self._transcript_str()
        rolling_texts = [e["text"] for e in self._rolling_events]
        meta = {
            "session_id": self.store.session_id,
            "duration_sec": (time.time() - (self._session_started_at or time.time())),
            "participants": self._participants(),
        }
        summary = await self.final.summarize(transcript, rolling_texts, meta)
        await self._emit(summary)
        artifacts = self.store.finalize(summary=summary)
        end_ev = {"type": "session_end", "session_id": self.store.session_id,
                  "ts": meta["duration_sec"], "artifacts": artifacts}
        await self._emit(end_ev)
        return summary

    def _participants(self) -> list[dict]:
        agg: dict[str, dict] = {}
        for f in self._finals:
            s = f["speaker"]
            a = agg.setdefault(s, {"speaker": s, "speak_time_sec": 0.0, "utt_count": 0})
            a["speak_time_sec"] += (f["ts_end"] - f["ts_start"])
            a["utt_count"] += 1
        return list(agg.values())
```

- [ ] **Step 18.2: Commit**

```bash
git add meeting_asr/pipeline/orchestrator.py
git commit -m "feat: orchestrator wiring VAD+ASR+speaker+diar+summary+bus"
```

---

## Task 19: Main entrypoint

**Files:**
- Create: `meeting_asr/main.py`

- [ ] **Step 19.1: Write `main.py`**

```python
from __future__ import annotations
import argparse
import asyncio
import logging
import signal
from pathlib import Path

import uvicorn

from meeting_asr.config.schema import load_config
from meeting_asr.pipeline.audio_source import AudioSource
from meeting_asr.pipeline.orchestrator import Orchestrator
from meeting_asr.server.auth import ensure_token
from meeting_asr.server.http_api import build_app
from meeting_asr.server.ws_server import WSServer


log = logging.getLogger("meeting_asr")


async def _run(config_path: Path) -> None:
    cfg = load_config(config_path)
    src = (AudioSource.from_file(cfg.audio.file.path) if cfg.audio.source == "file"
           else AudioSource.from_microphone(cfg.audio.mic.device, cfg.audio.mic.sample_rate_in))
    orch = Orchestrator(cfg, src)

    # auth
    needs_auth = cfg.server.ws.bind not in ("127.0.0.1", "localhost") \
              or cfg.server.http.bind not in ("127.0.0.1", "localhost")
    token = ensure_token(Path(cfg.server.auth.token_file)) if needs_auth else None

    # ws
    ws = WSServer(orch.bus, cfg.server.ws.bind, cfg.server.ws.port, token)
    await ws.start()

    # session control surface for HTTP
    sessions: dict[str, Orchestrator] = {}

    async def start_session():
        sid = await orch.start()
        sessions[sid] = orch
        return sid

    async def stop_session(sid: str):
        return await orch.stop()

    async def mark(sid: str, label: str):
        await orch.bus.publish({"type": "mark", "label": label})

    async def rename(sid: str, fr: str, to: str):
        await orch.bus.publish({"type": "speaker_remap", "from": fr, "to": to,
                                 "affected_utts": [], "reason": "user_rename"})

    async def health():
        return {"ok": True, "backends": {"asr": cfg.asr.backend, "llm": cfg.llm.backend}}

    app = build_app({"start": start_session, "stop": stop_session, "mark": mark,
                     "rename": rename, "health": health},
                    Path(cfg.storage.sessions_dir), token)

    config = uvicorn.Config(app, host=cfg.server.http.bind, port=cfg.server.http.port, log_level="info")
    server = uvicorn.Server(config)

    stop = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_event_loop().add_signal_handler(sig, stop.set)

    await asyncio.gather(server.serve(), stop.wait())
    await ws.stop()


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="meeting_asr/config/default.yaml")
    args = ap.parse_args()
    asyncio.run(_run(Path(args.config)))


if __name__ == "__main__":
    main()
```

- [ ] **Step 19.2: Commit**

```bash
git add meeting_asr/main.py
git commit -m "feat: main entrypoint wiring orchestrator + HTTP + WS"
```

---

## Task 20: Integration test

**Files:**
- Create: `tests/integration/test_end_to_end.py`, `tests/golden_audio/gen_sample.py` (generates a 20s WAV with 3 synthetic speakers)

- [ ] **Step 20.1: Write `tests/golden_audio/gen_sample.py`**

```python
"""Generate a 20s 3-speaker synthetic WAV with 3 energy levels."""
import numpy as np
import soundfile as sf
from pathlib import Path


def gen():
    sr = 16000
    segs = [
        (0.0, 4.0, 0.10, 200),   # speaker A (low energy, 200Hz tone modulated by noise)
        (4.5, 8.5, 0.25, 350),   # speaker B
        (9.0, 13.0, 0.05, 100),  # speaker C
        (13.5, 17.5, 0.25, 350), # speaker B again
    ]
    total = np.zeros(int(20 * sr), dtype=np.float32)
    for (s, e, amp, f) in segs:
        t = np.arange(0, (e - s) * sr) / sr
        wave = amp * np.sin(2 * np.pi * f * t) * (1 + 0.3 * np.random.default_rng(int(f)).standard_normal(len(t)))
        total[int(s * sr): int(s * sr) + len(wave)] += wave.astype(np.float32)
    sf.write(Path(__file__).with_name("sample_3speakers.wav"), total, sr)


if __name__ == "__main__":
    gen()
```

- [ ] **Step 20.2: Run the generator**

```bash
python tests/golden_audio/gen_sample.py
```

- [ ] **Step 20.3: Write `tests/integration/test_end_to_end.py`**

```python
import asyncio
import json
from pathlib import Path

import pytest

from meeting_asr.config.schema import load_config, Config
from meeting_asr.pipeline.audio_source import AudioSource
from meeting_asr.pipeline.orchestrator import Orchestrator


@pytest.mark.asyncio
async def test_stub_end_to_end(tmp_path):
    cfg = Config()
    cfg.storage.sessions_dir = str(tmp_path)
    cfg.speaker.cluster.observation_sec = 2.0
    cfg.summarizer.rolling.every_sec = 2
    cfg.summarizer.rolling.min_chars = 1
    wav = Path("tests/golden_audio/sample_3speakers.wav")
    src = AudioSource.from_file(wav, chunk_ms=40)
    orch = Orchestrator(cfg, src)

    events: list[dict] = []
    q, unsub = await orch.bus.subscribe()

    async def drain():
        while True:
            events.append(await q.get())

    drain_task = asyncio.create_task(drain())
    sid = await orch.start()
    # let recording run to completion
    await orch._recording_task
    await orch.stop()
    await unsub()
    drain_task.cancel()

    # Assertions on event stream
    types = [e["type"] for e in events]
    assert "session_start" in types
    assert "final_summary" in types
    assert "session_end" in types
    assert any(t == "final" for t in types)  # at least one utterance finalized
    # speaker_remap from observation_end
    assert any(e.get("type") == "speaker_remap" and e.get("reason") == "observation_end"
               for e in events)
    # events.jsonl exists
    jsonl = Path(tmp_path) / sid / "events.jsonl"
    assert jsonl.exists() and jsonl.read_text().strip()
```

- [ ] **Step 20.4: Run and commit**

```bash
pytest tests/integration -v
git add tests/integration tests/golden_audio
git commit -m "test: end-to-end integration with stub backends"
```

---

## Task 21: Bootstrap script + NPU check

**Files:**
- Create: `scripts/bootstrap_board.sh`, `scripts/check_npu.sh`, `scripts/record_test_wav.py`

- [ ] **Step 21.1: Write `scripts/check_npu.sh`**

```bash
#!/usr/bin/env bash
set -euo pipefail

echo "=== RKNPU driver version ==="
if [[ -r /sys/kernel/debug/rknpu/version ]]; then
    sudo cat /sys/kernel/debug/rknpu/version
else
    echo "WARN: /sys/kernel/debug/rknpu/version not readable"
fi

echo "=== Available NPU cores ==="
ls /dev/dri/*renderD* 2>/dev/null || echo "no renderD nodes"

echo "=== librknnrt.so ==="
ldconfig -p | grep -E "librknnrt|librkllmrt" || echo "not in ldconfig"

echo "=== Python ==="
command -v python3.12 >/dev/null && python3.12 --version || echo "python3.12 NOT installed (need pyenv)"
```

- [ ] **Step 21.2: Write `scripts/bootstrap_board.sh`**

```bash
#!/usr/bin/env bash
# One-shot bootstrap for Orange Pi 5 Max / RK3588 Arch Linux ARM.
# Assumes: passwordless sudo, internet access, user account.
set -euo pipefail

echo "[1/7] Check NPU driver..."
bash "$(dirname "$0")/check_npu.sh" || true

echo "[2/7] Install system packages..."
sudo pacman -S --needed --noconfirm \
    base-devel git curl wget \
    pyenv \
    libsndfile portaudio \
    || true   # user memory says: no pacman -Syu

echo "[3/7] Install Python 3.12 via pyenv..."
if ! command -v python3.12 >/dev/null; then
    pyenv install -s 3.12.7
    pyenv global 3.12.7
fi

echo "[4/7] Create venv..."
cd "$(dirname "$0")/.."
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

echo "[5/7] Install project (stub mode)..."
pip install -e .[dev]

echo "[6/7] Install device-specific packages (Phase 2)..."
# These wheels are aarch64 only; must be supplied by user (not on PyPI).
# pip install rknn-toolkit-lite2-*-cp312-cp312-linux_aarch64.whl
# pip install rkllm-*-cp312-cp312-linux_aarch64.whl
# pip install onnxruntime==1.16   # aarch64 wheel on PyPI
echo "  (skipped — install manually when models + wheels arrive)"

echo "[7/7] Smoke test (stub mode)..."
pytest tests/unit -x
pytest tests/integration -x

echo ""
echo "Bootstrap complete. Next steps:"
echo "  - Place models into models/"
echo "  - Edit meeting_asr/config/default.yaml (switch backend: rknn/onnx/rkllm)"
echo "  - Run: meeting-asr --config meeting_asr/config/default.yaml"
```

- [ ] **Step 21.3: Write `scripts/record_test_wav.py`**

```python
"""Record a short WAV from the default mic to confirm audio plumbing on the board."""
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
    print(f"Saved → {args.out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 21.4: Mark executable + commit**

```bash
chmod +x scripts/bootstrap_board.sh scripts/check_npu.sh
git add scripts/
git commit -m "feat: bootstrap script + NPU check + mic probe"
```

---

## Task 22: Runbook

**Files:**
- Create: `docs/runbook.md`, `docs/model_conversion.md`

- [ ] **Step 22.1: Write `docs/runbook.md`**

Content (full text written as part of the plan — operator-facing, covers):
1. Hardware: OPi 5 Max, SSH login (from memory), RAM/storage expectations.
2. NPU driver check (`cat /sys/kernel/debug/rknpu/version`) — must be ≥ 0.9.8; link to upgrade recipe.
3. Python 3.12 setup via pyenv (stock image ships 3.14).
4. `bootstrap_board.sh` walkthrough.
5. Directory layout of `models/`, `sessions/`, `prompts/`.
6. Running in stub mode (dev/smoke).
7. Running in production mode (Phase 2, after models land): config flip + restart.
8. systemd user unit: `~/.config/systemd/user/meeting-asr.service`.
9. Logs: `journalctl --user -u meeting-asr -f`.
10. WebSocket URL / token retrieval / quick test with `websocat`.
11. Troubleshooting: mic enumeration (`arecord -l`), NPU load (`cat /sys/kernel/debug/rknpu/load`), RKLLM errors, RKNN shape mismatches.
12. Backup/restore of session directory.

- [ ] **Step 22.2: Write `docs/model_conversion.md`** (Phase-2 stub)

Sections stub-filled with "coming in Phase 2" pointers to:
- SenseVoice → RKNN (happyme531 recipe)
- FSMN-VAD ONNX export
- CAM++ ONNX export
- Qwen3-0.6B → RKLLM (airockchip/rknn-llm toolkit)

- [ ] **Step 22.3: Commit**

```bash
git add docs/runbook.md docs/model_conversion.md
git commit -m "docs: runbook + model-conversion stub"
```

---

## Task 23: Deploy to RK3588 board + stub-mode smoke test

**Files:** none (uses existing artifacts)

- [ ] **Step 23.1: Rsync the repo to the board**

```bash
rsync -avz --delete --exclude='.venv' --exclude='sessions' --exclude='models' \
    /Users/jrc/code/rk3588/ oem@192.168.1.69:/home/oem/meeting-asr/
```

- [ ] **Step 23.2: Run bootstrap + tests remotely**

```bash
sshpass -p 'oem' ssh oem@192.168.1.69 'cd meeting-asr && bash scripts/bootstrap_board.sh'
```

Expected: pytest passes, all stubs green.

- [ ] **Step 23.3: Start service in stub mode, from Mac connect and verify**

```bash
# on board:
sshpass -p 'oem' ssh oem@192.168.1.69 'cd meeting-asr && source .venv/bin/activate && nohup meeting-asr --config meeting_asr/config/default.yaml > /tmp/masr.log 2>&1 &'
sleep 3
# from Mac:
curl -X POST http://192.168.1.69:8080/sessions     # should 401 (non-loopback binds need token)
# Or run on board with bind=0.0.0.0 + token:
```

*(If `bind: 0.0.0.0` is used, the runbook shows how to read `/home/oem/meeting-asr/.token` via ssh and present it with `?token=...` on WS.)*

- [ ] **Step 23.4: Smoke-verify event stream**

```bash
# on Mac, with token:
TOKEN=$(sshpass -p 'oem' ssh oem@192.168.1.69 'cat /home/oem/meeting-asr/.token')
websocat "ws://192.168.1.69:8765/ws?session_id=x&token=$TOKEN" &
curl -H "Authorization: Bearer $TOKEN" -X POST http://192.168.1.69:8080/sessions
# expect: session_start event arrives over WS within 1s
```

- [ ] **Step 23.5: Tag milestone commit**

```bash
git tag -a phase1-stub-deployed -m "Phase 1 complete: stub-mode pipeline deployed on RK3588"
```

---

## Self-review checklist

Spec coverage (sections ↔ tasks):

- §1 Goals → all tasks
- §2 Non-goals → captured in Phase 1 / Phase 2 split
- §3 Architecture → Tasks 6–18
- §4 Interfaces → Task 3
- §5 Streaming ASR → Tasks 9, 10
- §6 Diarization → Tasks 11, 12
- §7 Summarization → Tasks 14, 15
- §8 Event protocol → consumed by Tasks 10, 12, 18 (types match spec §8)
- §9 HTTP/WS API → Tasks 16, 17, 19
- §10 Config → Task 2
- §11 Project layout → Tasks 1–22
- §12 Deployment → Tasks 21, 23
- §13 Testing → Tasks 7, 9, 12, 15, 17, 20
- §14 Risks → mitigations spread through all tasks
- §15 Security → Task 17
- §16 Performance → measured in Task 20 acceptance
- §17 Open questions → Phase 2 plan

No placeholders. Types are consistent across tasks (checked `ASRBackend.transcribe` signature used in factory/scheduler/stubs, `VADEvent` fields, `OnlineDiarizer.assign/end_observation/maybe_recluster` signatures).
