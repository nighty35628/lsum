# 重刷系统后恢复手册：真实 ASR/VAD/摘要，不含说话人分离

这份手册记录当前做到“真实语音识别 + 真实 VAD + 真实 RKLLM 摘要”阶段的恢复步骤。范围刻意停在说话人分离之前：不要求安装或启用 `models/campplus.onnx`，也不验证 `speaker=onnx` 的 CAM++ 聚类链路。

目标板子：RK3588 / Orange Pi 5 Max 类设备。当前环境：Ubuntu 22.04，用户 `orangepi`，路径 `/home/orangepi/meeting-asr`，IP `192.168.1.69`。如果重刷后 IP 变化，把命令里的 `BOARD` 改掉即可。

## 0. 重刷后的第一件事

确认系统能正常启动、能 SSH、能联网。

```bash
ssh oem@<板子IP> 'hostname; date; uname -a; ip -4 addr'
```

不要一上来执行全量系统升级。之前脚本里特意避免 `pacman -Syu`，因为部分 RK3588 存量镜像全量升级后可能破坏 initramfs 或启动链。

如果是 Arch Linux ARM 镜像，先装基础包：

```bash
sudo pacman -S --needed --noconfirm \
  base-devel git curl wget pyenv \
  zlib bzip2 xz libffi tk openssl sqlite readline \
  libsndfile portaudio
```

如果是 Debian/Ubuntu 镜像（当前环境：Ubuntu 22.04）：

```bash
# Ubuntu 22.04 自带 Python 3.10，需要 3.12（ML wheels 仅编译了 cp312）
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt install -y python3.12 python3.12-venv python3.12-dev \
  build-essential git curl wget libsndfile1 portaudio19-dev
```

同时，系统自带的 librknnrt.so 和 librkllmrt.so 可能太旧（Ubuntu 镜像版本较老）。需要从 Mac 下载并推送到板子：

```bash
# 在 Mac 上执行：
curl -fsSL https://github.com/airockchip/rknn-toolkit2/raw/v2.3.2/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so -o /tmp/librknnrt.so
curl -fsSL https://github.com/airockchip/rknn-llm/raw/main/rkllm-runtime/Linux/librkllm_api/aarch64/librkllmrt.so -o /tmp/librkllmrt.so
rsync /tmp/librknnrt.so orangepi@192.168.1.69:/tmp/
rsync /tmp/librkllmrt.so orangepi@192.168.1.69:/tmp/
ssh orangepi@192.168.1.69 'sudo cp /tmp/librknnrt.so /usr/lib/librknnrt.so && sudo cp /tmp/librkllmrt.so /usr/lib/librkllmrt.so && sudo ldconfig'
```

验证：`ldconfig -p | grep -E "rknnrt|rkllmrt"` 两行都出现即可。

## 1. 同步项目代码

在本机仓库执行：

```bash
cd /Users/jrc/code/rk3588
export BOARD=oem@<板子IP>
export REMOTE_DIR=/home/oem/meeting-asr
rsync -avz --delete \
  --exclude='.git' \
  --exclude='.venv' \
  --exclude='venv' \
  --exclude='__pycache__' \
  --exclude='.pytest_cache' \
  --exclude='sessions' \
  --exclude='.token' \
  --exclude='models' \
  ./ "$BOARD:$REMOTE_DIR/"
```

当前代码里已经包含这次写好的真实后端：

- `meeting_asr/backends/rknn/sensevoice.py`：SenseVoice RKNN ASR adapter。
- `meeting_asr/backends/onnx/fsmn_vad.py`：FSMN-VAD ONNX adapter。
- `meeting_asr/backends/rkllm/qwen3.py`：Qwen3 RKLLM ctypes adapter。
- `meeting_asr/backends/_vendor/sensevoice_rk.py`：SenseVoice / FSMN-VAD 参考代码裁剪版。
- `meeting_asr/summarizer/final.py`：空转写时不再让 LLM 编造摘要。
- `meeting_asr/main.py`：`/health` 返回实际后端。

## 2. 创建 Python 3.12 虚拟环境

在板子上执行：

```bash
cd /home/orangepi/meeting-asr
python3.12 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install -e ".[dev]" -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install onnxruntime sentencepiece -i https://pypi.tuna.tsinghua.edu.cn/simple
```

如果系统没有 `python3.12`，Arch 环境可按原脚本用 `pyenv` 安装：

```bash
export PYENV_ROOT="$HOME/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"
pyenv install -s 3.12.7
$HOME/.pyenv/versions/3.12.7/bin/python3.12 -m venv .venv
```

## 3. 安装设备侧运行时

需要三类运行时：

- RKNN Runtime：给 SenseVoice `.rknn` 用，核心库是 `librknnrt.so`，Python 包通常是 `rknn-toolkit-lite2`。
- RKLLM Runtime：给 Qwen3 `.rkllm` 用，核心库是 `librkllmrt.so`，Python 包/系统库来自 Rockchip RKLLM runtime。
- ONNX Runtime：给 FSMN-VAD 用。

在板子虚拟环境里安装：

```bash
cd /home/orangepi/meeting-asr
. .venv/bin/activate
# rknn_toolkit_lite2 在 PyPI 有，走清华镜像即可（board 无 GitHub 访问）：
pip install rknn-toolkit-lite2==2.3.2 -i https://pypi.tuna.tsinghua.edu.cn/simple
# rkllm 只需 librkllmrt.so（ctypes 直接加载），无需 Python wheel
```

确认动态库能被系统找到：

```bash
ldconfig -p | grep -E 'librknnrt|librkllmrt' || true
python - <<'PY'
import ctypes
ctypes.CDLL("librknnrt.so")
ctypes.CDLL("librkllmrt.so")
print("runtime libs ok")
PY
```

如果 `librknnrt.so` 报错，重点检查它不是坏文件或截断文件。之前遇到过一份异常的 `librknnrt.so`，替换成有效 runtime 后模型才能加载。

## 4. 放置模型文件

板子上的目标目录：

```text
/home/oem/meeting-asr/models/
├── sensevoice-rknn2/
│   ├── sense-voice-encoder.rknn
│   ├── am.mvn
│   ├── embedding.npy
│   ├── chn_jpn_yue_eng_ko_spectok.bpe.model
│   ├── fsmnvad-offline.onnx
│   ├── fsmn-am.mvn
│   └── fsmn-config.yaml
└── qwen3-0.6b-rkllm/
    └── Qwen3-0.6B-rk3588-w8a8-opt-1-hybrid-ratio-0.5.rkllm
```

从本机同步（当前配置：`BOARD=orangepi@192.168.1.69`）：

```bash
cd /Users/jrc/code/rk3588
export BOARD=orangepi@192.168.1.69
export REMOTE_DIR=/home/orangepi/meeting-asr
ssh "$BOARD" "mkdir -p $REMOTE_DIR/models/sensevoice-rknn2 $REMOTE_DIR/models/qwen3-0.6b-rkllm"
rsync -avz models/sensevoice-rknn2/ "$BOARD:$REMOTE_DIR/models/sensevoice-rknn2/"
rsync -avz models/qwen3-0.6b-rkllm/Qwen3-0.6B-rk3588-w8a8-opt-1-hybrid-ratio-0.5.rkllm \
  "$BOARD:$REMOTE_DIR/models/qwen3-0.6b-rkllm/"
```

这个阶段不需要同步 `models/campplus.onnx`，那是说话人分离阶段用的。

## 5. 配置为真实 ASR/VAD/LLM，暂不启用真实说话人分离

编辑板子上的 `meeting_asr/config/default.yaml`。这个阶段建议：

```yaml
asr:
  backend: rknn
  rknn:
    model_path: models/sensevoice-rknn2/sense-voice-encoder.rknn
    feature_config: models/sensevoice-small.fbank.json
    core_mask: [0, 1]

vad:
  backend: onnx
  onnx:
    model_path: models/sensevoice-rknn2/fsmnvad-offline.onnx
    min_silence_ms: 500
    min_speech_ms: 250

speaker:
  backend: stub

llm:
  backend: rkllm
  rkllm:
    model_path: models/qwen3-0.6b-rkllm/Qwen3-0.6B-rk3588-w8a8-opt-1-hybrid-ratio-0.5.rkllm
    max_context: 4096
    enable_thinking: false
```

如果你直接用当前仓库的默认配置，它现在可能已经是 `speaker.backend: onnx`。重刷后要先停在说话人分离之前，就把它改回 `stub`，否则还会要求 `models/campplus.onnx`。

音频源先保持麦克风：

```yaml
audio:
  source: mic
  mic:
    device: default
    sample_rate_in: 48000
```

## 6. 摘要实现和 Prompt

摘要是 MapReduce 风格：

- 在线过程中，`RollingSummarizer` 每隔一段时间把最近 transcript 送给 LLM 生成阶段摘要。
- 停止会话时，`FinalSummarizer` 把阶段摘要和完整 transcript 拼起来，再请求 LLM 生成最终 Markdown 会议纪要。
- `meeting_asr/summarizer/parser.py` 把 Markdown 解析成前端结构：议题、决议、待办、未决问题、叙述。

滚动摘要 prompt：`prompts/rolling.zh.md`

```text
你是会议纪要助手。根据下方对话片段，输出**简短**的阶段摘要（150-300 字中文段落），然后列出不超过 5 条"重点"。不要输出任何其他内容。

输出格式：
<摘要段落>

重点：
- <要点 1>
- <要点 2>

对话片段：
{transcript}
```

最终摘要 prompt：`prompts/final.zh.md`

```text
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

如果摘要出现“stub LLM 输出的占位摘要”，说明运行中的服务仍然是 `llm.backend: stub`，或者板子跑的是旧代码/旧配置/旧进程。优先看 `/health`。

## 7. 启动服务

在板子前台启动，用于看模型加载日志：

```bash
cd /home/oem/meeting-asr
. .venv/bin/activate
python -m meeting_asr.main --config meeting_asr/config/default.yaml
```

看到模型加载无报错后，换成后台启动：

```bash
cd /home/oem/meeting-asr
pgrep -f '[m]eeting_asr.main' | xargs -r kill -9
(.venv/bin/python -m meeting_asr.main --config meeting_asr/config/default.yaml </dev/null >/tmp/lsum.log 2>&1 &)
```

验证：

```bash
curl -s http://127.0.0.1:8080/health
tail -n 200 /tmp/lsum.log
```

这个阶段期望 `/health` 类似：

```json
{"ok":true,"backends":{"asr":"rknn","vad":"onnx","speaker":"stub","llm":"rkllm"}}
```

如果你已经进入说话人分离阶段，才应该看到：

```json
{"ok":true,"backends":{"asr":"rknn","vad":"onnx","speaker":"onnx","llm":"rkllm"}}
```

## 8. 浏览器访问和快速验证

在同一局域网浏览器打开：

```text
http://<板子IP>:8080
```

先用麦克风模式：

1. 页面选择麦克风。
2. 点开始。
3. 说一两句话。
4. 点停止。
5. 看是否生成真实转写和真实摘要。

也可以用文件模式验证，先放一个 wav 到板子：

```bash
mkdir -p /home/oem/meeting-asr/audio
```

然后在网页切换文件模式，选择音频文件，开始并等待处理结束。

会话产物在：

```text
/home/oem/meeting-asr/sessions/<session_id>/
├── audio.wav
├── events.jsonl
└── summary.json
```

## 9. 常见故障判断

### `/health` 里 LLM 是 stub

检查板子实际配置：

```bash
grep -nA8 '^llm:' /home/oem/meeting-asr/meeting_asr/config/default.yaml
pgrep -af '[m]eeting_asr.main'
```

确认没有旧进程：

```bash
pgrep -f '[m]eeting_asr.main' | xargs -r kill -9
cd /home/oem/meeting-asr
(.venv/bin/python -m meeting_asr.main --config meeting_asr/config/default.yaml </dev/null >/tmp/lsum.log 2>&1 &)
```

### 页面显示占位摘要

只要最终摘要里有“stub LLM 输出的占位摘要”，就不是 prompt 问题，而是 `StubLLM` 被加载了。看 `/health` 和 `/tmp/lsum.log`。

### 麦克风没录入

先确认系统能看到麦克风：

```bash
python - <<'PY'
import sounddevice as sd
print(sd.query_devices())
PY
```

再确认服务日志有没有音频或 VAD 报错：

```bash
tail -n 300 /tmp/lsum.log
```

如果真实 FSMN-VAD 太严格导致一直不触发，可以临时把 `vad.backend` 改成 `stub` 做麦克风链路验证；但正式恢复真实 AI 阶段应回到 `onnx`。

### ASR 输出多余标点

当前 `SenseVoiceRKNN._clean_text` 已经做了清洗：

- 去掉 SenseVoice 控制 token，例如 `<|zh|>`。
- 把 `，。` 清成 `。`。
- 折叠连续重复标点，例如 `。。`。

如果重刷后又出现 `，。`，说明部署的不是当前代码。

## 10. 明确不包含的部分

本手册不包含说话人分离恢复。也就是暂时不做：

- 安装或导出 CAM++ speaker embedding。
- 同步 `models/campplus.onnx`。
- 启用 `speaker.backend: onnx`。
- 验证 `prov_1`、`prov_2`、`speaker_remap`、在线聚类。

等 ASR/VAD/RKLLM 摘要稳定后，再进入下一份手册恢复说话人分离。
