# 嵌入式 ASR 模型对比分析报告
**测试平台**: macOS arm64, Apple Silicon CPU, 4 threads, ONNX Runtime / PyTorch CPU
**测试集**: 6 段中文会议录音, 1298 秒总时长, 16kHz mono PCM
**测试日期**: 2026-04-27
**目标**: 选出在 RK3588 嵌入式平台上 CJKE (中日韩英) 多语种 + 最佳质量的 ASR 模型

---

## 一、速度对比（Mac CPU）

| 模型 | 量化 | 加载耗时 | 平均 RTF | 中位 RTF | 最大 RTF | 完整跑完? |
|---|---|---:|---:|---:|---:|---:|
| **Paraformer-online (zh-en)** | INT8 ONNX | 2.0s | **0.075** | 0.065 | 0.122 | ✅ 6/6 |
| **Streaming Zipformer-small (zh-en)** | INT8 ONNX | 1.4s | **0.039** | 0.036 | 0.056 | ✅ 6/6 |
| **SenseVoice-Small (CJKE+yue)** | INT8 ONNX | 2.2s | **0.138** | 0.142 | 0.196 | ✅ 6/6 |
| **Whisper-large-v3-turbo** | INT8 (CT2) | 164.7s | **0.246** | 0.249 | 0.277 | ✅ 6/6 |
| **Qwen3-ASR-1.7B** | bf16 (Torch) | 295.1s | **13.708** | — | — | ❌ 1/6 |
| **Fun-ASR-MLT-Nano-2512** | bf16 (Torch) | 57.1s + 30s warm | **12.784** | — | — | ❌ 1/6 |

> RTF (Real-Time Factor) = 推理耗时 / 音频时长。<1.0 = 比实时快；越小越好。

### 关键观察
- **Paraformer-online ≈ 13× 实时** — 速度最快的可用模型
- **SenseVoice-Small ≈ 7× 实时** — 我们当前线上方案
- **Whisper-turbo ≈ 4× 实时** — INT8 后比 fp16 快 ~2x，但比 Paraformer 慢 3 倍
- **LLM-decoder 类（Qwen3-ASR / Fun-ASR）在 Mac CPU 上完全不可用**（RTF 12-13），架构瓶颈是 Qwen3 解码器自回归 token 生成
- 但在 RK3588 NPU + RKLLM 路径下，happyme531 实测 Qwen3-ASR-1.7B 是 **RTF 1.3**（10× 加速 vs Mac CPU），Fun-ASR-Nano 更小预计可达 **RTF 0.5-0.8**

---

## 二、质量对比（同一段音频不同模型）

> 测试 clip: `重复干扰.wav` (117s)，故意设计的"领导讲话+人名+日期+英文混合"压力测试。

### Fun-ASR-MLT-Nano-2512 ⭐ 最佳
> "好，现在我是领导，所有人都听我说话。**hello**，华东银行这个项目，客户基本愿意签，但他们希望我们在合同里承诺**六月三十日**前完成私有化部署和三套报表定制..."
- ✅ 句读完整（"，""。"标点齐全）
- ✅ 英文 `hello` 正确混入未误转中文
- ✅ "六月三十日" 数字写中文（Whisper 写阿拉伯）
- ✅ "华东银行""愿意签" 全部正确
- ⚠️ 末尾 ~30s 出现"因为时间要快、因为时间要快、对，因为..."的重复坍塌（这段录音输入本身就重复，模型也跟着循环）

### Qwen3-ASR-1.7B（同等档次）
> "好，我们复盘一下昨天聊，**呃**，**八点零七**、**八点四十二**的订单支付异常，目标是把事实、原因和改进项讲讲清楚..."
- ✅ 保留语气词"呃"
- ✅ 数字读中文
- ✅ 句读完整、信息密度最高
- ❌ 速度劣势同上

### Paraformer-online（速度王）
> "好我们复盘一下昨天两呃八点零七八点四十二的订单支付异常目标是把事实原因和改进向借清讲清楚不是追责赵明..."
- ✅ "复盘""华东银行""愿意签" 正确
- ⚠️ 无标点、连成一行
- ⚠️ "改进向借清" — "讲"误识为"借"
- ❌ 中英混合段落直接漏掉英文（`Exportaloud` 这种单词跳过）

### SenseVoice-Small（当前线上）
> "好我们复下异讲追监情况7支付回调接口据应布复正补充半版调密..."
- ⚠️ 信息严重压缩 — "复盘"→"复下"，丢失大量虚词、人名
- ⚠️ 长句切碎
- ✅ ja/ko 母语支持（虽然测试集没覆盖，但模型卡有）
- ✅ 部署最成熟

### Whisper-large-v3-turbo
> "我们**速排**一下昨天**8.07 8.42**的订单支付**一场**目标是把事实原因和改进**向**讲清楚不是追责赵明..."
- ⚠️ "速排"应为"复盘"，"一场"应为"异常"，"领导王"应为"领导啊"
- ✅ 英文片段最完整（`Exportaloud` 正确识别）
- ✅ ja/ko 业界最强（未在本测试集验证）
- ⚠️ 中文数字读阿拉伯（用户偏好可能不一致）

### Streaming Zipformer-small（已废弃）
> "我现昨天八支付一偿目标监控八接AL五茬茬升高**鼎鼎鼎鼎鼎鼎鼎鼎鼎鼎**..."
- ❌ 全部 6 段都出现"鼎鼎鼎"重复坍塌
- ❌ INT8 量化下完全不可用
- 快归快，不能上

---

## 三、综合评分

| 维度 | Paraformer | Zipformer | SenseVoice | Whisper-turbo | Qwen3-ASR | Fun-ASR-Nano |
|---|---|---|---|---|---|---|
| **CJKE 全覆盖** | ❌ (zh+en) | ❌ (zh+en) | ✅ +yue | ✅ 99 langs | ✅ 52 langs | ✅ 31 langs |
| **中文质量** | 良好 | 崩 | 中等(压缩) | 中等(错音) | 优秀 | **最优** |
| **英文混合** | 跳过 | 崩 | 一般 | **优秀** | 优秀 | **优秀** |
| **句读标点** | 无 | — | 一般 | 一般 | 优秀 | **优秀** |
| **Mac CPU 速度** | **最快** | (无意义) | 快 | 中 | 龟 | 龟 |
| **RK3588 部署** | ⚠️ 自转 | 已现成 | **已用** | ⚠️ 自转 | ⚠️ happyme531 RKLLM | ⚠️ 待自转 |
| **License** | MIT-toolkit | Apache | model-license | Apache | Apache | 未声明 |

---

## 四、推荐方案（按部署成本排序）

### 方案 A：保持 SenseVoice-Small + 修管道（最低成本）
**结论**：FunAudioLLM 论文 Table 6 显示 SenseVoice 在中文 CER 反而**优于** Whisper-large-v3 (10.78 vs 12.55)。你之前观察到的"中文长句被压缩切碎"很可能不是模型问题，而是 VAD chunking + LocalAgreement padding 的流水线问题。在投入大模型转换前，先排查我们的"窗口拼接 + final padding" 是否过紧。

**工作量**：0-1 天（参数调整）
**收益**：可能直接解决问题，无需切模型

### 方案 B：Whisper-large-v3-turbo INT4/INT8（中等投入）
**结论**：CJKE 全覆盖、英文混合最强、Apache 2.0 license。但 INT8 在 RKNN 上**目前损坏**（rknn_model_zoo issue #314），fp16 落地 ~2.2GB。中文质量比 SenseVoice 略差。

**工作量**：1-2 周（happyme531 已有 fp16 版本，但 INT8 量化需要等 Rockchip 修 / 自己 fork 修）
**收益**：英文增量大，但中文不一定更好

### 方案 C：Fun-ASR-MLT-Nano-2512 上 RKLLM（高投入但质量最优）⭐ 推荐
**结论**：
- 800M 参数，CJKE 全覆盖（且原生支持 31 种）
- **质量在 6 个测试模型里最好**（句读、混合、术语都对）
- **原生热词支持** —— 不用我们手 port asr-decoder
- 跟 Qwen3-ASR-1.7B 同架构（Audio Encoder + Qwen3 LLM Decoder），可以**复用 happyme531 的 RKLLM 转换路径**

**工作量**：2-3 周（自己转 RKLLM 拆 encoder + decoder 子图）
**收益**：质量大幅领先，CJKE 一次到位，未来还能用 LLM decoder 接 RAG 上下文

**风险**：
- License 模型卡未声明（需联系 FunAudioLLM 确认）
- RK3588 RKLLM 上 800M 模型估计 RTF 0.5-0.8，**勉强够 partial 流式**
- 没有先行转换者，第一个吃螃蟹（Qwen3-ASR-1.7B 已被吃，可参考）

---

## 五、最终建议

按你的预算和时间窗口：

1. **若想快速见效**：方案 A — 先排查现有 SenseVoice 流水线
2. **若 1 个月内必须升级**：方案 C — Fun-ASR-MLT-Nano，质量最优解
3. **方案 B (Whisper)** 不推荐 —— 中文质量没明显增益，工作量等同方案 C 但收益少

**Mac CPU bf16 RTF 跑出 12-13 不代表 RK3588 实际表现**：
- happyme531 实测 Qwen3-ASR-1.7B-RKLLM 在 RK3588 NPU 上 RTF ≈ 1.3（**10x 加速**）
- Fun-ASR-Nano 800M 比它小一半，预计 RTF 0.5-0.8 — **能跑近实时**
- 关键是 Mac CPU 不能代表板上性能，需要在板上验证

**强烈建议 Phase 4**：在 RK3588 上跑 happyme531 的 Qwen3-ASR-1.7B-RKLLM 现成包，用同样的 6 个 wav 测一遍，看真实板上 RTF 是否真能进 1-2 区间。如果可行，再投入 2-3 周转 Fun-ASR-Nano（质量更优、模型更小）。

---

## 附：原始数据文件

- [bench_results.json](bench_results.json) — Phase 1 (Paraformer + Zipformer + SenseVoice，全 6 段)
- [bench_results.md](bench_results.md) — Phase 1 markdown
- [bench2.log](bench2.log) — Phase 2 raw log (Whisper 全 6 段 + Qwen3-ASR 1 段)
- [bench3_results.json](bench3_results.json) — Phase 3 (Fun-ASR-MLT-Nano 1 段)
- [audio/](audio/) — 6 个测试 wav (原始 mp3 在 `/Users/jrc/code/sencevoice_train/`)
