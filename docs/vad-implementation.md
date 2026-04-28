# VAD 实现思路与数据通路

本文档说明会议 ASR 里 VAD（Voice Activity Detection，语音活动检测）是怎么做的：**为什么** 需要它、**用的什么模型**、**音频是怎么一步步变成 `speech_start` / `speech_end` 事件** 的，以及 **上层拿到这些事件后做什么**。

> 源码入口：
> - 接口：`meeting_asr/interfaces/vad.py`
> - 生产实现：`meeting_asr/backends/onnx/fsmn_vad.py`
> - 模型 & 后处理：`meeting_asr/backends/_vendor/sensevoice_rk.py`（来自 SenseVoice 参考实现）
> - 调用方：`meeting_asr/pipeline/orchestrator.py::_record_loop()`

---

## 一、为什么需要 VAD

会议 ASR 的核心链路是：

```
mic → AudioSource → RingBuffer → VAD → ASR → Speaker → Summary
```

ASR（SenseVoice）是 **离线式** 的：一次推理吃一段音频、吐一段文字。它不自己判断"这个人什么时候开始说话、什么时候停下来"。如果把麦克风流直接喂进去，会有两个问题：

1. **无法分句**：整个会议只会得到一坨连起来的转写，后续做说话人分离和摘要都缺少天然的切分点。
2. **计算浪费**：静音段也被推理一遍，NPU / CPU 算力全花在空白上。

VAD 的职责就是：**盯着实时音频流，告诉上层"现在有人在说话""现在说完了"**，这两个时刻一旦确定，上层就能围绕它们组织一次完整的话轮（utterance）。

---

## 二、用的什么模型：FSMN-VAD

我们用的是阿里 FunASR 系的 **FSMN-VAD**，随 SenseVoice 参考包一起提供：

- 模型文件：`models/sensevoice-rknn2/fsmnvad-offline.onnx`
- 配套资产：`fsmn-config.yaml`（前端 + 模型 + 后处理三段配置）、`fsmn-am.mvn`（CMVN 均值方差）
- 运行方式：CPU 上的 ONNX Runtime

**为什么选它（而不是 Silero、WebRTC VAD 这些）**：

- **和 SenseVoice 同源**：前端 fbank + LFR + CMVN 的参数和 ASR 完全一致，方便后续如果要把 VAD 和 ASR 做特征共享不会打架。
- **对中文语音鲁棒**：训练数据覆盖中文语音更好，对我们的场景（中文会议）比 WebRTC 的能量阈值靠谱得多。
- **能给出帧级概率 + 自带状态机**：不是简单的二分类，它内部是"帧级语音/噪声概率 → 滑窗判决 → 状态机"的三段设计，能稳定区分"短暂停顿" vs "说完了"。

**模型结构要点**（见 `fsmn-config.yaml`）：

```
WavFrontend:  fs=16000, n_mels=80, frame_length=25ms, frame_shift=10ms, lfr_m=5, lfr_n=1
FSMN encoder: input_dim=400 (80*5 LFR后), 4层 FSMN, output_dim=248
后处理:      window_size_ms=200, max_end_silence_time=800, max_start_silence_time=3000
```

核心参数的直观含义：
- **LFR（Low Frame Rate）`lfr_m=5 lfr_n=1`**：把每 5 个 fbank 帧拼成一个 LFR 帧喂给 FSMN。10ms * 5 = **50ms 的 LFR 步长**，这是 VAD 的"时间分辨率"。
- **max_end_silence_time=800**：连续 800ms 静音才判"说完"。我们实际上通过 `infer_online(..., max_end_sil=...)` 把它覆盖成了 **1000ms**（`config/default.yaml` 里 `vad.min_silence_ms: 1000`），避免句中短停被切断。
- **max_start_silence_time=3000**：最多等 3s 静音，若一直没人说话，状态机会自动 reset。

---

## 三、数据通路：音频怎么变成事件

这是最核心的一段。按从下到上的调用顺序展开：

### 3.1 麦克风输入 → 固定大小的 chunk

`AudioSource.from_microphone()` 基于 sounddevice 回调拿到 48kHz 音频，在回调线程里做：
1. **重采样到 16kHz**（VAD / ASR 全链路都用 16k）；
2. **应用软件增益** `audio.mic.gain`（BT/USB 耳机通常需要 5-10x）；
3. 把 chunk 丢进 `asyncio.Queue`。

默认 blocksize 960 → 16kHz 重采样后约 320 samples（**20ms**）。这正是 FSMN 前端 fbank 的两个 frame_shift（10ms * 2），方便对齐。

### 3.2 RingBuffer：所有后续切片的时间基准

`pipeline/ring_buffer.py` 维护一个 120s 容量的 float32 环形缓冲。核心是 `_write: int`（下一个写入样本的**绝对**索引）和两个属性：

```python
start_ts = max(0, write - cap) / 16000   # 缓冲里最早的时间戳
end_ts   = write / 16000                 # 缓冲里最新的时间戳
slice(ts_start, ts_end)                  # 切出时间窗口对应的音频
```

RingBuffer 是 **全局时间基准**——VAD 给的时间戳、`on_speech_start / on_speech_end` 的参数、ASR 切片时的 `ts_start / ts_end` 全部对照它。这一点很重要：当时我们因为 VAD 内部时间和 RingBuffer 脱钩，出过"沾粘" bug（见 `troubleshooting-segmentation-and-speakers.md` 第 3 条）。

### 3.3 FSMNVadONNX.process_chunk：从 wave 到事件

每拿到一块 chunk，orchestrator 调 `self.vad_be.process_chunk(chunk)`。这个方法的骨架：

```python
def process_chunk(self, audio_f32_16k):
    self._pending_audio = concat(self._pending_audio, audio)
    if pending < MIN_WAVE (1600 samples = 100ms):
        return []                      # 积累到至少 100ms 再喂模型

    block = concat(self._carry, pending_audio)   # 关键：带上上一次的残留尾部
    feats, _ = self._model.extract_feature(block)  # fbank → LFR → CMVN → LFR帧
    if feats.size == 0:
        self._carry = block[-(frame_len - frame_shift):]  # 保留给下次
        return []

    # 精确记录这一次"消费"了多少样本，剩余的样本带到下次调用
    consumed_samples = num_frames * FRAME_SIZE_SAMPLES   # 160
    self._carry = block[consumed_samples:] if 有剩余 else 空

    # 真正的 VAD 推理：帧级概率 → 滑窗 → 状态机 → 候选段
    segments, self._in_cache = self._model.vad.infer_online(
        feats[None, ...], block[None, ...],
        in_cache=self._in_cache, is_final=False,
        max_end_sil=self._cfg.min_silence_ms,
    )

    # 翻译成上层事件
    for start_ms, end_ms in segments:
        if start_ms >= 0: events.append(VADEvent("speech_start", start_ms / 1000))
        if end_ms   >= 0: events.append(VADEvent("speech_end",   end_ms / 1000))
    return events
```

几个必须说清的设计点：

**(a) 为什么要 100ms 的最小积累（`_MIN_WAVE_SAMPLES = 1600`）**
FSMN 的 LFR 把 5 个 fbank 帧拼成一个 LFR 帧；音频 20ms 只能形成 ~2 个 fbank 帧，凑不出一个 LFR 帧，模型根本看不到输入。强行喂 20ms chunk 会让 `infer_online` 永远返回空 segment。100ms = 10 fbank 帧 = 2 LFR 帧，至少能推一次。

**(b) 为什么需要 `_carry` 缓冲**
这是我们踩过的最深的坑。vendored 的 `extract_feature` 每次都 `self.fbank_fn = knf.OnlineFbank(self.opts)` 重建一个新对象，每次调用会丢掉上一次在帧边界上的残留样本（fbank 窗口 25ms > 步长 10ms，有 15ms 是"跨窗共享"的）。如果不补偿，VAD 的累计 `frm_cnt` 会比真实音频时间**慢 20%**，最终 `segments` 里给出的 `start_ms / end_ms` 指向的是更早的音频。

`_carry` 的作用：记下本次调用没能形成完整 LFR 帧的尾部样本，下次 `block = concat(carry, new_audio)` 时补回。这样每次模型推理消耗的样本数和它吐出的帧数严格守恒，VAD 时间和 RingBuffer 时间对齐。

**(c) `_in_cache` 是什么**
FSMN 作为一种因果模型，每次推理需要带上"历史帧状态"作为输入。`infer_online` 返回 `(segments, new_cache)`，我们把 `new_cache` 存起来下次传回去，就实现了流式推理——等价于一次性喂全量音频。

### 3.4 FSMN 内部的状态机（在 `E2EVadModel` 里）

`infer_online` 内部是这样一条链：

```
LFR feats → FSMN encoder → 每帧 248 维输出
                          → 取 sil_pdf_ids 对应维 → 帧级 speech/silence 概率
                          → WindowDetector (200ms 滑窗多数投票)
                              → 帧状态：Sil / Speech
                              → 状态转换：Sil→Speech / Speech→Sil
                          → VadStateMachine
                              → kVadInStateStartPointNotDetected  (等开头)
                              → kVadInStateInSpeechSegment         (在一段里)
                              → kVadInStateEndPointDetected        (发出 end)
                          → 累积到 segments 列表，返回 (start_ms, end_ms)
```

关键阈值（来自 `fsmn-config.yaml` 的 `vadPostArgs` / `sil_to_speech_time_thres` 等）：
- `sil_to_speech_time_thres`：连续 Speech 帧达到该毫秒数才确认"开始说话"——抑制咳嗽、按键等瞬时噪声。
- `speech_to_sil_time_thres`：连续 Sil 帧达到该毫秒数才算"本窗内偏静音"——这是滑窗判决的阈值，不是最终断句阈值。
- `max_end_sil` / `min_silence_ms`：**断句阈值**。连续静音超过这个时间，状态机才正式吐 `end_ms`。我们把它设为 **1000ms**，对中文会议场景偏宽容——宁可把"嗯…"和后半句连在一起，也不要把一句话切两半。

### 3.5 事件时间戳到音频的映射

`start_ms / end_ms` 的参照是 **VAD 内部的 `frm_cnt * frame_shift_ms` 累计**。只要前述 `_carry` 修复正确，这个累计就等于"从 `reset()` 到现在，process_chunk 实际消费的音频时长"。由于 orchestrator 在 `start()` 时对 VAD 和 RingBuffer 一起 reset，两者从同一个零点起步，VAD 给出的 `ts`（秒）可以直接用 `self._ring.slice(ts_start, ts_end)` 切到正确的音频。

### 3.6 上层拿到事件后做什么

回到 `orchestrator._record_loop()`：

```python
for ev in vad_events:
    if ev.type == "speech_start":
        out = await self.asr.on_speech_start(ev.ts)   # 起一个新 utt，清空 HypothesisBuffer
        out["speaker"] = "prov_?"
        await self._emit(out)
    else:  # speech_end
        out = await self.asr.on_speech_end(ev.ts)     # 对 [ts_start, ts_end] 切片二次推理作为 final
        obs = await self.spk_worker.embed_utterance(utt_id, ts_start, ts_end)
        spk_id = self.diar.assign(utt_id, avg(obs), ev.ts)
        out["speaker"] = spk_id
        await self._emit(out)
```

- `speech_start`：ASRScheduler 开一个新话轮、清空 `HypothesisBuffer`；speaker 先用占位 `prov_?`。
- `speech_end`：
  1. 按 `[ts_start - 0.15, ts_end + 0.20]`（padding）切片做 final 推理，配合"退化守护"决定接受 final 还是回落到 partial。
  2. 对话轮区间做说话人子段嵌入（CAM++），在线聚类分配 `prov_N / spk_N`。
  3. 把带 speaker 的 final 事件 emit 出去。

同一 loop 里还按 `step_sec` 节奏调 `self.asr.step(ts_now)` 跑 partial（活着的话轮每秒增量更新显示）；这一条和 VAD 不直接相关，此处不展开。

---

## 四、配置与调参

`config/default.yaml` 里可直接调的项：

```yaml
vad:
  backend: onnx                     # onnx | stub
  onnx:
    model_path: models/sensevoice-rknn2/fsmnvad-offline.onnx
    min_silence_ms: 1000            # 断句阈值：连续静音超过该值判 speech_end
    min_speech_ms: 250              # (预留给未来 min_speech 过滤)
```

其余硬编码在 `fsmn_vad.py` 里，非必要不改：

| 常量 | 值 | 含义 |
|---|---|---|
| `_FRAME_SIZE_SAMPLES` | 160 | 10ms at 16kHz，fbank frame_shift |
| `_FRAME_LEN_SAMPLES` | 400 | 25ms at 16kHz，fbank frame_length |
| `_MIN_WAVE_SAMPLES` | 1600 | 至少积累 100ms 再喂 FSMN |

**调参建议**：
- 会议/自由对话偏保守，`min_silence_ms = 1000` 是我们目前的平衡点；语速更慢可以 1200-1500。
- 若有严重背景噪音（风扇、空调），增大 `sil_to_speech_time_thres` 可以减少噪声被判为语音。但这需要改 `fsmn-config.yaml` 且重新加载模型，非运行时参数。
- 不建议把 `min_silence_ms` 调到 < 500，会把"嗯、那么、然后"这类口头语切成独立话轮，后续摘要也会碎。

---

## 五、模块边界与替换

`VADBackend` 是纯接口（`interfaces/vad.py`），只要实现以下三个成员就能接入：

```python
class VADBackend(ABC):
    def process_chunk(self, audio_f32_16k: np.ndarray) -> list[VADEvent]: ...
    def reset(self) -> None: ...
    @property
    def frame_size_samples(self) -> int: ...
```

- **`StubVADBackend`**：能量阈值 + 定时窗口的玩具实现，仅用于没有 ONNX 模型时的烟囱测试。
- **`FSMNVadONNX`**：生产使用的实现（本文主角）。

未来若要接入 Silero VAD 或其它模型，只需在 `backends/` 下新增一个类并在 `factory.py` 里注册，其余链路无感知。

---

## 六、常见问题自查表

| 现象 | 最可能的位置 |
|---|---|
| `speech_start/end` 根本不触发 | `_MIN_WAVE_SAMPLES` 过大、mic 增益太低没过阈值；检查 `vad.reset()` 是否被多次调用 |
| 起点/终点时间偏早或偏晚 | `_carry` 逻辑；检查 `num_frames * FRAME_SIZE_SAMPLES` 是否和消费样本一致 |
| 会话间 VAD 时间线错乱 | `Orchestrator.start()` 里是否调了 `vad_be.reset()` 和 `ring.reset()` |
| 说话中途被切成多段 | `min_silence_ms` 太小；或 RingBuffer 容量不够大，切片被截断 |
| CPU 占用过高 | 改小 `_MIN_WAVE_SAMPLES` 会让 process_chunk 调用更频繁；保持 100ms 是较好的折中 |

---

附：本文档聚焦 VAD 的实现与数据流；与分段/说话人相关的历史故障见 [`troubleshooting-segmentation-and-speakers.md`](./troubleshooting-segmentation-and-speakers.md)。
