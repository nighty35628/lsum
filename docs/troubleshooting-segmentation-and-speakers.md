# 分段与说话人问题排查记录

本篇记录会议 ASR 从「基本跑得动」走到「可用」这条线上，在 **VAD 分段** 与 **说话人分离** 两个方向上遇到的典型故障以及对应的修复，目标是让后来人踩过的坑不再踩第二次。每条都给了 **症状 → 根因 → 修复点**。

> 相关目录：`meeting_asr/pipeline/`、`meeting_asr/backends/onnx/`、`meeting_asr/pipeline/streaming_asr.py`。

---

## 一、ASR / 分段问题

### 1. 语音结束后最终文本变成 "。"

**症状**：实时 partials 显示的内容是对的，但 speech_end 后生成的 final 退化成一个句号，之前的内容全部丢掉。

**根因**：`on_speech_end` 重新对整段音频做一次 SenseVoice 推理，并以此结果作为 final。SenseVoice 在输入紧贴边界、上下文不足时会返回退化结果（"。" 或前一两个字）；我们又用这个退化结果 `finalize` 了 HypothesisBuffer，把用户屏幕上已经看到的稳定文本覆盖掉。

**修复**（`pipeline/streaming_asr.py`）：
- 在 final 切片两端加 padding（当前 `_FINAL_PAD_PRE_SEC=0.15`、`_FINAL_PAD_POST_SEC=0.20`），给 SenseVoice 足够的前后静音上下文。
- 增加「退化守护」：比较 final 的内容字符数（去掉标点/空白）与 `last_partial_text` 的内容字符数，若 final 明显短得多就 **拒绝** 使用 final，转而把 partial 的最后一次显示文本作为 final 保留。
- 对比的是 `last_partial_text`（用户实际看到的）而不是 `buf.stable`（LocalAgreement 稳定区），因为 stable 总是滞后于屏幕显示。

### 2. final 被截断（"你好你好" → "你好"）

**症状**：短句的 final 只保留前一两个字。

**根因**：和上面是同一家族：VAD 把音频切得太紧 → SenseVoice 在没有静音尾部的音频上表现差。

**修复**：同上。padding + 退化守护一起解决。

### 3. 跨话轮"沾粘"：后一句 final 里混进前一句的尾部

**症状**：第二句话说完，它的 final 里能看到第一句话的一段尾巴。更极端的情况下，`utt_22` 的 final 甚至回显出 `utt_18` 的内容。

**这个坑最难找，详细说**：

通过给 ring buffer 和 VAD 时间戳加日志发现一个稳定的比例：`VAD 的 ts ≈ 0.79~0.80 × ring.end_ts`。也就是说 VAD 认为"当前时间"是 8 秒时，ring 里真实走到的是 10 秒。我们用 VAD 的 `ts_end` 去 `ring.slice(ts_start, ts_end)`，切到的其实是更早的音频。

**根因**：在 `backends/_vendor/sensevoice_rk.py:355`，`fbank()` 每次调用都 `self.fbank_fn = knf.OnlineFbank(self.opts)`，等于每次都 **丢掉上一次调用在帧边界上残留的样本**。fbank 窗口 25ms、步长 10ms，输入长度不能被步长整除时每次都会丢掉一小段尾巴——累计起来就是 ~20% 的时间漂移，VAD 的 `frm_cnt` 跑得比真实音频慢 20%。

**修复**（`backends/onnx/fsmn_vad.py`）：在我们的 VAD wrapper 里维护 `self._carry` 缓冲——把这次调用没能形成完整 LFR 输出的尾部样本 **带到下一次调用**。这样 fbank 产出的帧数与真实消耗的音频样本严格对齐，`frm_cnt` 和真实音频时间同步。

```python
consumed_samples = num_frames * self._FRAME_SIZE_SAMPLES
if block.size > consumed_samples:
    self._carry = block[consumed_samples:].copy()
else:
    self._carry = np.zeros(0, dtype=np.float32)
```

**经验**：供应商给的参考实现里常见"看似合理的每次重建"——碰到时间类 bug，先去看状态对象是不是被无意识重置了。

### 4. 停止再开始录制后，实时 partials 不再显示（但 final 能出）

**症状**：第一次录制 partials 正常；点停止再点开始后，新会话里只有 final 出现，没有 partial。

**根因**（在 `orchestrator.start()` → `_record_loop()`）：
- `t0 = time.time()` 在每轮 record loop 开始时重置 → `ts_now` 从 0 开始；
- 但 `vad_be`、`asr_be`、`ring` 是 Orchestrator 的实例字段，**没有跨会话重置**；
- 于是第二次 `on_speech_start` 带着 VAD 内部累计的 `ts=62.25`（上一次会话的时间线），而 `step()` 里 `ts_now` 才 ~10；
- `ring.slice(62.25, 10)` → 空切片 → `len(audio) < 4800` → `step()` 提前 return，partial 永远不 emit。
- Final 能出是因为 `on_speech_end` 用 `ring.slice(ts_start, ts_end)`，两个端点都来自 VAD 的时间线，VAD 内部自洽，所以能切到音频。

**修复**（`pipeline/orchestrator.py::start()`）：每次 `start()` 时统一重置
```python
self.ring.reset()
self.vad_be.reset()
self.asr_be.reset()
```
并给 `RingBuffer` 加了一个 `reset()` 方法（把 `_write` 指针归零、缓冲清空）。

**经验**：多状态组件共享一条时间线时，要么一起重置，要么都保留；部分重置是 bug 温床。

---

## 二、说话人问题

### 5. 一个人说话，被识别成多个说话人

**症状**：实际上只有一个人在讲，但界面显示多个说话人 bubble。

**根因**：`StubSpeakerEmbedder` 原本把音频能量哈希成桶，当作 embedding 返回。只要说话人音量波动（正常现象），就会映射到不同的桶 → diarizer 认为是不同说话人。

**修复**（`backends/stub/speaker.py`）：把 stub 改成 **常数单位向量**。真的说话人分离能力只能靠真实模型；stub 不该假装具备区分能力，否则 diarizer 被误导得更惨。

```python
class StubSpeakerEmbedder:
    def __init__(self):
        rng = np.random.default_rng(0)
        v = rng.standard_normal(192).astype(np.float32)
        v /= np.linalg.norm(v) + 1e-12
        self._vec = v
    def embed(self, audio_f32_16k):
        return self._vec.copy()
```

### 6. 完整落地 CAM++ ONNX

**切换**：`config/default.yaml` 中 `speaker.backend: stub` → `speaker.backend: onnx`，模型为 `models/campplus.onnx`（192 维 L2-normalized 向量，CPU 推理）。

**在线聚类参数**（`speaker.cluster`）调整后的默认值：
- `max_speakers: 8`
- `delta_new: 0.4`（余弦距离大于该阈值视为新说话人）
- `merge_cos_sim: 0.8`
- `min_members: 4`（重聚类时最少成员数，避免短促段被当作独立说话人）
- `observation_sec: 60.0`（开会前 60s 只打 `prov_*` 临时 ID，之后一次性重命名为 `spk_*`）
- `recluster_every_sec: 30.0`

### 7. 切换到 CAM++ 后 partials 在"第二次会话"里不显示

和 4 是同一个 bug，只是 CAM++ CPU embed 比 stub 慢、时间线漂移暴露得更明显。修复就是 4 里的跨会话重置。

---

## 三、关键参数表（当前可用状态）

| 组 | 参数 | 值 | 意义 |
|---|---|---|---|
| `asr.streaming` | `step_sec` | 1.0 | partial 生成间隔 |
| `asr.streaming` | `window_sec` | 10.0 | SenseVoice 静态输入最大 ~10s |
| `vad.onnx` | `min_silence_ms` | 1000 | 结束判定需要 1s 静音 |
| `vad.onnx` | `min_speech_ms` | 250 | 短于 250ms 不算语音 |
| `streaming_asr.py` | `_FINAL_PAD_PRE_SEC` | 0.15 | final 前端 padding |
| `streaming_asr.py` | `_FINAL_PAD_POST_SEC` | 0.20 | final 后端 padding |
| `fsmn_vad.py` | `_MIN_WAVE_SAMPLES` | 1600 | 至少积累 100ms 才喂给 FSMN |
| `speaker.subseg` | `dur_sec` / `step_sec` | 1.5 / 0.75 | 说话人子段窗口 |
| `speaker.cluster` | `delta_new` | 0.4 | 新说话人阈值 |
| `speaker.cluster` | `observation_sec` | 60 | prov_* → spk_* 观察期 |

---

## 四、排障思路小结

遇到类似问题时可以按下面的顺序查：

1. **先对齐时间线**：给 VAD / ring / record loop 都打时间戳，看三者是否同步。漂移往往意味着某个组件有隐藏的累计状态。
2. **关注跨会话状态**：`start()` / `stop()` 重新调用时所有"带内部时间"的组件（VAD、ASR encoder cache、ring）都要一起重置。
3. **Stub 不要伪装能力**：stub 宁可输出常数也不要模拟真实逻辑，否则上层会被带偏并难以复现。
4. **final 是二次推理，必须和 partial 对账**：用"用户屏幕看到过的东西" 作为退化守护基准，不要迷信 final。

---

附：涉及的核心文件
- `meeting_asr/pipeline/streaming_asr.py`
- `meeting_asr/pipeline/orchestrator.py`
- `meeting_asr/pipeline/ring_buffer.py`
- `meeting_asr/backends/onnx/fsmn_vad.py`
- `meeting_asr/backends/stub/speaker.py`
- `meeting_asr/config/default.yaml`
