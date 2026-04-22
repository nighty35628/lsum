# Meeting ASR + Summary on RK3588 — Design Spec

Date: 2026-04-22
Status: Approved, pre-implementation
Target: Orange Pi 5 Max (RK3588, 16GB RAM, Arch Linux ARM)

## 1. Goals

Build a meeting transcription + summarization system running entirely on a RK3588 dev board. Requirements:

1. **Real-time ASR** with streaming UX — characters stream out as they become stable, not sentence-by-sentence.
2. **Model-decoupled architecture** — model backends sit behind ABCs; swapping a model is a config change + restart, not a code change.
3. **Specific models for v1**: SenseVoice-Small (ASR), FSMN-VAD (VAD), CAM++ (speaker embedding), Qwen3-0.6B (summary). User will later replace some with self-trained models.
4. **Deploy on RK3588** using RKNN (vision/audio) and RKLLM (LLM) runtimes.
5. **Generic data interface** — WebSocket/HTTP event stream, consumable by future mobile app, small screen over GPIO, or web dashboard.
6. **USB microphone + audio file input** with same pipeline.
7. **Language**: Chinese first. Interface reserves `lang` parameter for future zh/en/ja/ko.
8. **Up to 8 speakers** in a meeting (configurable).
9. **Rolling segment summaries + final full summary** at meeting end.

## 2. Non-goals (v1)

- FSMN-VAD / CAM++ as RKNN (nobody has published a working port; run as CPU ONNX for v1).
- Runtime hot-swap of models (restart-based swap is sufficient).
- Multi-session concurrency (single meeting at a time).
- Dedicated punctuation restoration model (SenseVoice-Small produces basic punctuation).
- Production UI (we ship the event stream; UI is a consumer concern).

## 3. Architecture

```
┌──────────────┐
│ AudioSource  │  16kHz mono float32; unified abstraction over USB mic / WAV file
└──────┬───────┘
       ▼
┌──────────────┐
│ RingBuffer   │  asyncio-safe, multi-consumer
└──────┬───────┘
       ├───────────────────────┐
       ▼                       ▼
┌──────────────┐         ┌──────────────┐
│ VAD (CPU)    │ on_speech│ ASR Scheduler│  LocalAgreement-2, 10s window
│ FSMN or      ├────────▶│ SenseVoice   │  step 1.0s, NPU core 0+1
│ Silero ONNX  │         │ RKNN         │
└──────┬───────┘         └──────┬───────┘
       │on_speech_end           │ partial / final events
       ▼                        │
┌──────────────┐                │
│ CAM++ (CPU)  │ 1.5s×0.75s     │
│ ONNX         │ subsegment     │
└──────┬───────┘                │
       ▼                        │
┌──────────────┐                │
│ Online       │ diart-style    │
│ Clustering   │ + periodic     │
│ +Hungarian   │ re-cluster     │
└──────┬───────┘                │
       │ speaker_id, remap      │
       └──────────┬─────────────┘
                  ▼
         ┌──────────────────┐
         │ EventBus         │  asyncio pub/sub + JSONL persistence
         └──┬─────┬─────┬───┘
            │     │     │
    ┌───────▼──┐ ┌▼──────────┐ ┌▼──────────────┐
    │ WS / SSE │ │ Rolling   │ │ Final         │
    │ Server   │ │ Summarizer│ │ Summarizer    │
    │ +HTTP ctl│ │ Qwen3     │ │ MapReduce     │
    └──────────┘ │ RKLLM     │ │ on /stop      │
                 └───────────┘ └───────────────┘
```

### 3.1 NPU / CPU partitioning

| Module | Device | Core pin | Rationale |
|---|---|---|---|
| SenseVoice-Small | NPU | core 0+1 | Heaviest; needs parallelism |
| Qwen3-0.6B | NPU | RKLLM-managed | Runtime controls |
| FSMN-VAD | CPU | — | 1.7 MB ONNX, streaming, cheap |
| CAM++ | CPU | — | 7 M params, intermittent |
| Online clustering / eigengap / Hungarian | CPU | — | ms scale |
| kaldi-native-fbank | CPU | — | Pre-built aarch64 wheel |

### 3.2 Process model

Single Python process, asyncio event loop. Blocking NPU calls run in `asyncio.to_thread` (`concurrent.futures.ThreadPoolExecutor`). This is sufficient because:
- RKNN/RKLLM calls release the GIL for the duration of NPU work.
- WebSocket server is naturally async.
- Splitting into multiple processes later is possible if hot spots emerge.

## 4. Model abstraction layer

All backends implement small ABCs; a factory reads `config.yaml` and instantiates the chosen backend.

```python
# interfaces/asr.py
@dataclass
class ASRHypothesis:
    text: str
    tokens: list[str]              # stable-prefix comparison unit for LocalAgreement
    lang: str | None
    extras: dict                   # SenseVoice emotion/event labels land here
    conf: float | None

class ASRBackend(ABC):
    @abstractmethod
    def transcribe(self, audio_f32_16k: np.ndarray, lang: str = "zh") -> ASRHypothesis: ...
    @abstractmethod
    def reset(self) -> None: ...
    @property
    @abstractmethod
    def max_input_sec(self) -> float: ...

# interfaces/vad.py
@dataclass
class VADEvent:
    type: Literal["speech_start", "speech_end"]
    ts: float                       # seconds since session start

class VADBackend(ABC):
    @abstractmethod
    def process_chunk(self, audio_f32_16k: np.ndarray) -> list[VADEvent]: ...
    @abstractmethod
    def reset(self) -> None: ...

# interfaces/speaker.py
class SpeakerEmbedder(ABC):
    @abstractmethod
    def embed(self, audio_f32_16k: np.ndarray) -> np.ndarray: ...   # (dim,)
    @property
    @abstractmethod
    def dim(self) -> int: ...

# interfaces/llm.py
class LLMBackend(ABC):
    @abstractmethod
    async def generate(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 512,
        temperature: float = 0.3,
        enable_thinking: bool = False,
    ) -> AsyncIterator[str]: ...
```

**Swap rule**: pick a different `backend` value in `config.yaml`, point `model_path` at the new file, restart the service. No code change. If the replacement model has different feature requirements, ship its own `feature_config.json` alongside.

## 5. Streaming ASR strategy — LocalAgreement-2

SenseVoice-Small is a non-streaming encoder+CTC model. We apply **LocalAgreement-n** (Macháček et al., IJCNLP-AACL 2023, [arXiv:2307.14743](https://arxiv.org/abs/2307.14743)):

1. During speech, every `step_sec` (default 1.0 s) run ASR over the **current buffer after last commit** (bounded by `window_sec`, default 10 s).
2. Tokenize result → hypothesis `H_n`.
3. Emit longest-common-prefix of `H_{n-1}` and `H_n` as **stable**; the tail is **provisional**.
4. On VAD `speech_end`, run one more pass on the complete segment and emit `final` (overrides any residual LocalAgreement error). This addresses Mandarin homophone "freeze" issues.

Reference implementation to port: the `HypothesisBuffer` class in [ufal/whisper_streaming](https://github.com/ufal/whisper_streaming) (~100 LOC, portable).

**Chinese-specific notes**: tokens are SentencePiece / character-level, so longest-common-prefix operates naturally without word boundaries.

### 5.1 SenseVoice RKNN specifics

- Input shape: fixed `[1, 171, 560]` (LFR-stacked 80-mel + 7 stack) + `pad_mask`. Max audio ~30 s.
- Conversion: use the happyme531 recipe ([happyme531/SenseVoiceSmall-RKNN2](https://huggingface.co/happyme531/SenseVoiceSmall-RKNN2)) with `SPEECH_SCALE` patch for FP16 layer-48 overflow.
- Requires RKNN-Toolkit2 **2.3.3a25** (pre-release).
- FP16 only (no int8 quantization for v1).
- Fbank config: 16 kHz, 80 mel, 25 ms window (hamming), 10 ms hop, dither 0.0.

### 5.2 Backpressure

Bounded queue between VAD and ASR scheduler (default 4 slots). If ASR falls > 2 s behind real-time, drop the oldest *partial* (never drop finals). Emit `status` event with `latency_ms` so clients can show a lag indicator.

## 6. Speaker diarization

### 6.1 Embedding

CAM++ ONNX on CPU (v1), 80-dim Kaldi fbank with per-utterance mean normalization (`mean_nor=True` — from 3D-Speaker's `FBank` processor). Subsegment each VAD segment into **1.5 s windows, 0.75 s step** (3D-Speaker's `infer_diarization.py` defaults).

Short-segment policy:
- < 0.75 s → drop (no embedding produced).
- 0.75–1.5 s → extend to 1.5 s by borrowing neighboring audio from the ring buffer.
- ≥ 1.5 s → normal sub-segmenting.

Embedding dim: **192** for `iic/speech_campplus_sv_zh-cn_16k-common`. Some CAM++ exports are 512-dim — verify at load time and store `embedder.dim` in session metadata.

### 6.2 Online clustering

Algorithm: centroid-based incremental clustering (diart pattern — [diart `OnlineSpeakerClustering`](https://github.com/juanmc2005/diart/blob/main/src/diart/blocks/clustering.py)):

- Keep up to `max_speakers=8` centroids.
- For each new embedding: compute cosine distance to all centroids. If min distance < `delta_new` (default 0.4), assign to that centroid and update it (exponential moving average). Otherwise spawn a new speaker.
- Initial 60 s is an **observation window** — assign provisional IDs (`prov_1`, `prov_2`, …). After that, provisional IDs are promoted to final IDs (`spk_1`, …) via a `speaker_remap` event.

### 6.3 Periodic re-clustering

Every 30 s (configurable):
1. Run full agglomerative clustering (cosine distance, threshold 0.4) over all embeddings in the session.
2. Estimate k via eigengap heuristic on the normalized Laplacian (Park et al. 2019 NME-SC), bounded `1 ≤ k ≤ max_speakers`.
3. Merge centroids whose cosine similarity > 0.8.
4. Drop clusters with < 4 members (reassign to nearest).
5. Match new cluster IDs to existing speaker IDs via Hungarian algorithm on centroid similarity.
6. For utterances whose ID changed, emit `speaker_remap` with the affected utt_ids.

## 7. Summarization

### 7.1 Rolling (segment) summary

Triggers: every 300 s OR when new transcript ≥ 2000 characters since last summary (whichever first).

Input: recent transcript (since last rolling summary), formatted with speaker labels.
Model: Qwen3-0.6B via RKLLM.
`enable_thinking=False` to keep output clean and short.
Max tokens: 512.

Prompt file: `prompts/rolling.zh.md` (externalized, hot-swappable without redeploy).

Output: narrative (150–300 chars) + up to 5 key points.

### 7.2 Final summary — MapReduce

Triggers: on `/sessions/{id}/stop`.

1. **Map phase**: if total transcript exceeds model context (budget = `summarizer.final.map_chunk_chars`, default 2500), chunk by topic boundaries or time windows and summarize each chunk individually.
2. **Reduce phase**: concatenate all rolling summaries + map-chunk summaries + any critical raw utterances (decisions, numbers) → feed into the final prompt → structured output.

Prompt asks for **fixed-header Markdown** (not strict JSON — Qwen3-0.6B is too small to reliably emit JSON):

```
## 议题
1. <标题> — <2-句总结>

## 决议
- <一条一行>

## 待办
- @<speaker>: <事项> (截止: <时间>)

## 未决问题
- <…>

## 叙述
<3-5 段>
```

A regex-based parser (`summarizer/parser.py`) extracts structured fields. On parser failure, emit `final_summary` with only `raw_markdown` populated + a `warning` event. No data loss.

### 7.3 Output schema

See §8 event protocol for `rolling_summary` and `final_summary` event shapes.

## 8. Event protocol (WebSocket / JSONL)

All events are JSON objects on a single line. Timestamps `ts`, `ts_start`, `ts_end` are **seconds since session_start**.

### Lifecycle
```jsonc
{"type":"session_start","session_id":"uuid","ts":0.0,"config":{...}}
{"type":"session_end","session_id":"uuid","ts":234.2,"artifacts":{"events_jsonl":"…","audio_wav":"…","summary_json":"…"}}
{"type":"status","state":"recording|paused|stopping","latency_ms":230}
{"type":"error","code":"NPU_TIMEOUT","msg":"…"}
{"type":"warning","code":"SUMMARY_PARSE_FAIL","msg":"…"}
```

### Transcript
```jsonc
{"type":"speech_start","utt_id":"u_42","speaker":"prov_1","ts":12.3}

{"type":"partial","utt_id":"u_42","speaker":"prov_1",
 "text":"今天我们讨论预算","stable":"今天我们讨论","ts":14.3}

{"type":"final","utt_id":"u_42","speaker":"prov_1",
 "text":"今天我们讨论预算问题。",
 "ts_start":12.3,"ts_end":16.8,
 "extras":{"lang":"zh","emotion":"NEUTRAL","events":["Speech"]}}
```

### Speaker management
```jsonc
{"type":"speaker_remap","from":"prov_2","to":"spk_2",
 "affected_utts":["u_3","u_7"],"reason":"observation_end|re_cluster","ts":60.1}
```

### Summaries
```jsonc
{"type":"rolling_summary","range":[0.0,300.0],
 "speakers_in_range":["spk_1","spk_2"],
 "text":"…","key_points":["…","…"]}

{"type":"final_summary","session_id":"uuid","duration_sec":3642,
 "participants":[{"speaker":"spk_1","speak_time_sec":892,"utt_count":47,"role_guess":"主持"}],
 "topics":[{"title":"…","summary":"…","time_range":[120,980]}],
 "decisions":[{"text":"…","topic_idx":0}],
 "action_items":[{"owner":"spk_2","task":"…","due":"下周五","topic_idx":0}],
 "open_questions":["…"],
 "narrative":"…",
 "raw_markdown":"…"}
```

## 9. HTTP + WebSocket API

| Endpoint | Method | Purpose |
|---|---|---|
| `/sessions` | POST | Start a new session, returns `session_id` |
| `/sessions/{id}/stop` | POST | Stop session → triggers final summary |
| `/sessions/{id}/mark` | POST | User-marked timestamp (bookmark) |
| `/sessions/{id}/events` | GET | Download full events JSONL |
| `/sessions/{id}/summary` | GET | Download final summary JSON |
| `/sessions/{id}/rename-speaker` | POST | Remap a speaker label (e.g., `spk_1 → "张总"`) |
| `/health` | GET | NPU availability, memory, latency, session state |
| `/ws?session_id=X&token=Y` | WS | Real-time event subscription |

### 9.1 Auth

- Default bind: `127.0.0.1`, no auth required.
- If `server.http.bind` or `server.ws.bind` is non-loopback, a `server.auth.token_file` MUST be configured; clients must present `?token=…` on the WS upgrade and `Authorization: Bearer …` on HTTP. Missing/wrong token → 401.
- Server generates a 32-byte token into the token file on first run if not present.

## 10. Config schema (YAML)

```yaml
asr:
  backend: rknn                              # rknn | stub | future backends
  rknn:
    model_path: models/sensevoice-small.rknn
    feature_config: models/sensevoice-small.fbank.json
    core_mask: [0, 1]
  streaming:
    step_sec: 1.0
    window_sec: 10.0
    local_agreement_n: 2

vad:
  backend: onnx                              # onnx | rknn(future) | stub
  onnx:
    model_path: models/fsmn-vad.onnx
    min_silence_ms: 500
    min_speech_ms: 250

speaker:
  backend: onnx                              # onnx | rknn(future) | stub
  onnx:
    model_path: models/campplus.onnx
  subseg:
    dur_sec: 1.5
    step_sec: 0.75
  cluster:
    max_speakers: 8
    delta_new: 0.4
    merge_cos_sim: 0.8
    min_members: 4
    observation_sec: 60.0
    recluster_every_sec: 30.0

llm:
  backend: rkllm                             # rkllm | stub | future backends
  rkllm:
    model_path: models/qwen3-0_6b.rkllm
    max_context: 4096
    enable_thinking: false
  quant_hint: w8a8                           # informational only, set at conversion

summarizer:
  rolling:
    every_sec: 300
    min_chars: 2000
    prompt: prompts/rolling.zh.md
    max_output_tokens: 512
  final:
    prompt: prompts/final.zh.md
    max_output_tokens: 1500
    map_chunk_chars: 2500

server:
  http:
    bind: 127.0.0.1
    port: 8080
  ws:
    bind: 127.0.0.1
    port: 8765
  auth:
    token_file: .token

audio:
  source: mic                                # mic | file
  mic:
    device: default
    sample_rate_in: 48000                    # resampled to 16k internally
  file:
    path: null

storage:
  sessions_dir: ./sessions
  keep_wav: true
```

## 11. Project layout

```
rk3588/
├── docs/
│   ├── superpowers/specs/2026-04-22-meeting-asr-design.md    (this file)
│   ├── runbook.md                                            (operator doc)
│   └── model_conversion.md                                   (how to convert models)
├── meeting_asr/
│   ├── __init__.py
│   ├── interfaces/
│   │   ├── asr.py
│   │   ├── vad.py
│   │   ├── speaker.py
│   │   └── llm.py
│   ├── backends/
│   │   ├── factory.py
│   │   ├── rknn/
│   │   │   └── sensevoice.py
│   │   ├── rkllm/
│   │   │   └── qwen3.py
│   │   ├── onnx/
│   │   │   ├── fsmn_vad.py
│   │   │   └── campp.py
│   │   └── stub/
│   │       ├── asr.py
│   │       ├── vad.py
│   │       ├── speaker.py
│   │       └── llm.py
│   ├── features/
│   │   └── fbank.py                                          (kaldi-native-fbank wrapper)
│   ├── pipeline/
│   │   ├── audio_source.py
│   │   ├── ring_buffer.py
│   │   ├── vad_worker.py
│   │   ├── streaming_asr.py                                  (LocalAgreement core)
│   │   ├── speaker_worker.py
│   │   ├── diarizer.py                                       (online + re-cluster)
│   │   └── orchestrator.py
│   ├── summarizer/
│   │   ├── rolling.py
│   │   ├── final.py
│   │   └── parser.py
│   ├── server/
│   │   ├── ws_server.py
│   │   ├── http_api.py
│   │   └── auth.py
│   ├── storage/
│   │   └── session_store.py
│   ├── config/
│   │   ├── schema.py
│   │   └── default.yaml
│   └── main.py
├── prompts/
│   ├── rolling.zh.md
│   └── final.zh.md
├── models/                                                   (runtime artifacts; gitignored)
├── scripts/
│   ├── bootstrap_board.sh                                    (one-shot board setup)
│   ├── convert_sensevoice.py
│   ├── convert_qwen3.sh                                      (rkllm-toolkit wrapper)
│   ├── check_npu.sh
│   └── record_test_wav.py
├── tests/
│   ├── unit/
│   ├── integration/                                          (uses stub backends)
│   └── golden_audio/
├── sessions/                                                 (runtime; gitignored)
├── pyproject.toml
└── README.md
```

## 12. Deployment (RK3588)

### 12.1 Prerequisites

- Orange Pi 5 Max, Arch Linux ARM, kernel 5.10.160+.
- NPU driver **≥ 0.9.8** (check: `cat /sys/kernel/debug/rknpu/version`).
- Python **3.12** (stock image ships 3.14; install 3.12 via pyenv).
- `librknnrt.so` + `librkllmrt.so` present on-device (from rknn-toolkit2 release).

### 12.2 Install steps

Details in `docs/runbook.md`. One-shot script: `scripts/bootstrap_board.sh`.

Broad strokes:
1. Verify/install NPU driver via Rockchip DKMS.
2. `pyenv install 3.12.7 && pyenv virtualenv 3.12.7 meeting-asr`.
3. `pip install -e .` (pulls kaldi-native-fbank, onnxruntime, rknn-toolkit-lite2, rkllm, websockets, fastapi, sounddevice, soundfile, numpy, scipy).
4. Drop RKNN/RKLLM model files into `models/`.
5. `systemctl --user enable meeting-asr.service`.

### 12.3 Model artifacts (user-supplied)

| File | Source | Notes |
|---|---|---|
| `sensevoice-small.rknn` | convert from HF `iic/SenseVoiceSmall` via happyme531 recipe | FP16, shape [1,171,560]+mask |
| `sensevoice-small.fbank.json` | authored by us (mirrors FunASR WavFrontend params) | feature config used by `features/fbank.py` to match training |
| `fsmn-vad.onnx` | FunASR `iic/speech_fsmn_vad_zh-cn-16k-common-onnx` | runs on CPU |
| `campplus.onnx` | `iic/speech_campplus_sv_zh-cn_16k-common` exported | inspect dim (192 or 512) |
| `qwen3-0_6b.rkllm` | pre-converted or convert via rkllm-toolkit | w8a8 or w4a16_g128 |

## 13. Testing strategy

- **Unit tests** (x86/arm, no NPU): interface contracts, LocalAgreement buffer math, parser regex, clustering math, feature extraction parity, config loading.
- **Integration tests** (x86 Mac / CI, no NPU): full pipeline with stub backends over golden WAV files, asserting event stream shape and ordering.
- **Device smoke test** (on RK3588): `scripts/check_npu.sh` + a 30 s pre-recorded WAV fed through real backends, asserting final transcript similarity to a reference string.
- **Latency bench**: measured at orchestrator boundary — target p50 commit latency < 1.5 s on 5-min recording.

## 14. Risk matrix

| Risk | Impact | Mitigation |
|---|---|---|
| CAM++ ONNX dim differs from expected | Speaker module fails | Verify at load, `embedder.dim` is part of session metadata; stub fallback keeps pipeline alive |
| SenseVoice FP16 layer-48 overflow | ASR garbled | Apply `SPEECH_SCALE` patch per happyme531; golden-WAV test fails if regressed |
| LocalAgreement "freezes" wrong Mandarin char | Minor char errors | Re-run full segment on VAD end as authoritative final |
| Qwen3 summarization too slow | UX lag | Rolling triggers are chars-or-time (whichever first); user can stream-read the rolling event as it arrives |
| NPU driver < 0.9.8 | RKLLM init fails | `check_npu.sh` runs first; clear upgrade instructions in runbook |
| Python 3.14 on stock image lacks rknn-toolkit-lite2 wheel | Import fail | Pyenv-pinned 3.12 venv; runbook step |
| Online clustering early mis-split | Flickering speaker labels | 60 s observation period + `speaker_remap` protocol; clients re-label history |
| Audio driver device enumeration on USB hotplug | Mic capture fails | `scripts/record_test_wav.py` probes before first run; runbook includes `pipewire`/`pulseaudio` notes |

## 15. Security

- Default bind = loopback, no auth.
- Non-loopback bind forces token auth.
- Token file is mode 0600 in repo root.
- No secrets in logs (we log event types + sizes, not content).

## 16. Performance targets (v1)

- Commit latency (first stable-prefix extend after token first speaks): p50 < 2.5 s, p95 < 4 s.
  - Floor is `2 × step_sec = 2.0 s` by LocalAgreement-2 design (need two overlapping passes to agree). Target is this floor + NPU queue + tokenization.
- Rolling summary latency (from trigger to event emit): p50 < 15 s.
- Final summary latency (on `/stop` for ≤ 60 min meeting): < 90 s.
- CPU utilization during normal recording: < 60 % total across all 8 cores.
- Peak RAM: < 4 GB.

## 17. Open questions / future

- Punctuation enhancement via a dedicated model (not v1 — SenseVoice output acceptable).
- Multi-session concurrency (v1 uses a session lock).
- CAM++ on NPU (blocked on conversion work).
- FSMN-VAD on NPU (blocked on conversion work and state-tensor handling).
- Self-trained ASR/summary model integration (interface is ready; user will drop new model + config).
- English/Japanese/Korean language tiers (SenseVoice supports them; `lang` param is already in the interface).

## 18. References

- SenseVoice paper: [arXiv:2407.04051](https://arxiv.org/abs/2407.04051)
- LocalAgreement / Whisper-streaming: [arXiv:2307.14743](https://arxiv.org/abs/2307.14743), [ufal/whisper_streaming](https://github.com/ufal/whisper_streaming)
- CAM++ paper: [arXiv:2303.00332](https://arxiv.org/abs/2303.00332)
- 3D-Speaker diarization pipeline: [3D-Speaker/egs/3dspeaker/speaker-diarization](https://github.com/modelscope/3D-Speaker/tree/main/egs/3dspeaker/speaker-diarization)
- diart streaming clustering: [juanmc2005/diart](https://github.com/juanmc2005/diart)
- NME-SC / eigengap k estimation: [arXiv:1911.10006](https://arxiv.org/abs/1911.10006)
- RKNN toolkit: [airockchip/rknn-toolkit2](https://github.com/airockchip/rknn-toolkit2)
- RKLLM toolkit: [airockchip/rknn-llm](https://github.com/airockchip/rknn-llm)
- SenseVoice-Small RKNN port: [happyme531/SenseVoiceSmall-RKNN2](https://huggingface.co/happyme531/SenseVoiceSmall-RKNN2)
- Pre-converted Qwen3-0.6B RKLLM: [ThomasTheMaker/Qwen3-0.6B-RKLLM-1.2.1B](https://huggingface.co/ThomasTheMaker/Qwen3-0.6B-RKLLM-1.2.1B)
