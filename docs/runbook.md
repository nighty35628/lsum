# Meeting ASR — Operator Runbook

**Target hardware:** Orange Pi 5 Max (RK3588, 16 GB LPDDR5, NVMe SSD)
**OS:** Arch Linux ARM (stock image)
**Service user:** `oem`
**Last updated:** 2026-04-22

---

> **WARNING: DO NOT RUN `pacman -Syu`**
>
> The stock Arch Linux ARM image on the Orange Pi 5 Max has a known issue where
> a full system upgrade (`pacman -Syu`) rebuilds or replaces the initramfs in a
> way that breaks boot. The board will fail to come up after a reboot. Package
> updates must be done selectively (`pacman -S <pkgname>`) or via the kernel
> rebuild procedure described in section 2. This restriction is baked into the
> bootstrap script and must be respected for any manual maintenance.

---

## 1. Hardware and Access

### Physical overview

| Component | Spec |
|-----------|------|
| SoC | Rockchip RK3588 (4x Cortex-A76 + 4x Cortex-A55) |
| RAM | 16 GB LPDDR5 |
| NPU | RKNPU2 3-core (6 TOPS total) |
| Storage | NVMe SSD via M.2 slot (on-board eMMC as fallback) |
| Audio | USB mic or 3.5 mm via onboard codec |

### SSH access

```bash
ssh oem@192.168.1.69
# password: oem
```

If the IP changes (DHCP lease), find the board on the LAN with:

```bash
arp-scan --localnet | grep -i "rockchip\|orange\|sinovoip"
# or check your router's DHCP table
```

### First-login checks

```bash
uname -r               # kernel version
free -h                # confirm ~14-15 GB usable RAM
df -h /                # check root filesystem; NVMe preferred over eMMC
lsblk                  # confirm which device is mounted at /
```

The NVMe should appear as `/dev/nvme0n1`. If the root is on eMMC (`/dev/mmcblk*`), the NVMe may not be flashed yet — consult the Orange Pi 5 Max flashing guide before proceeding.

### Sudo policy

The `oem` user has passwordless sudo on this image. Do not change this — the bootstrap and NPU scripts rely on it for `debugfs` access.

---

## 2. NPU Driver Check

The RKNPU2 driver must be version **0.9.8 or higher** for compatibility with
`rknn-toolkit-lite2` and `rkllm-runtime`. Check it immediately after first login
and after any kernel change.

### Check the version

```bash
sudo cat /sys/kernel/debug/rknpu/version
```

Expected output:

```
RKNPU driver: 0.9.8
```

The full check script covers driver version, render nodes, runtime libraries,
and Python availability:

```bash
bash scripts/check_npu.sh
```

### If the version is below 0.9.8

Do **not** use `pacman -Syu` to upgrade the kernel. The safe upgrade path is:

1. Download the correct kernel package for the board from the Orange Pi 5 Max
   official resources or the Rockchip BSP tree.
2. Install with `sudo pacman -U linux-opi5max-<version>.pkg.tar.xz` (local
   package install, not a full upgrade).
3. Regenerate initramfs with `sudo mkinitcpio -P` **before** rebooting.
4. Reboot and verify the RKNPU version again.

If in doubt, contact the image maintainer rather than running an unsupported
upgrade path.

### NPU load monitoring (runtime)

```bash
cat /sys/kernel/debug/rknpu/load
# Example output:  Core0: 45%, Core1: 12%, Core2: 3%
```

This is useful during inference to confirm the NPU is actually being used.

---

## 3. Python 3.12 via pyenv

### Why not the system Python?

The stock Arch Linux ARM image ships Python **3.14** (or whatever the current
Arch bleeding-edge is). The ML inference wheels — `rknn-toolkit-lite2`,
`rkllm-runtime`, and `onnxruntime` — are compiled for **CPython 3.12** only.
There are no pre-built aarch64 wheels for 3.13 or later as of this writing.

Using the system Python will cause `pip install` to fail with "no matching
distribution" when the Phase 2 wheels arrive.

### Install pyenv (handled by bootstrap)

If you are running the bootstrap script (section 4), pyenv is installed for
you. For a manual install:

```bash
sudo pacman -S --needed --noconfirm pyenv base-devel git curl
```

Add to `~/.bashrc` or `~/.zshrc`:

```bash
export PYENV_ROOT="$HOME/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init -)"
```

Reload: `source ~/.bashrc`

### Install Python 3.12.7

```bash
pyenv install -s 3.12.7
pyenv global 3.12.7
python --version   # must print Python 3.12.7
```

The `-s` flag skips the install if the version is already present.

### Build dependencies

`pyenv` compiles Python from source. If the build fails with missing headers,
install:

```bash
sudo pacman -S --needed --noconfirm \
    openssl zlib bzip2 readline sqlite xz tk libffi
```

Then retry `pyenv install 3.12.7`.

---

## 4. Bootstrap Walkthrough

The bootstrap script performs all first-time setup in a single run:

```bash
cd /home/oem/meeting-asr
bash scripts/bootstrap_board.sh
```

The script is idempotent — you can run it again if a step fails. It uses
`set -euo pipefail` so it stops on the first error.

### What each step does

**Step 1/7 — NPU driver check**

Calls `scripts/check_npu.sh`. A warning is printed if the version is below
0.9.8, but the script continues (`|| true`). Fix the driver before running
in production.

**Step 2/7 — Install system packages**

```bash
sudo pacman -S --needed --noconfirm \
    base-devel git curl wget \
    pyenv \
    libsndfile portaudio
```

Uses `--needed` (skip already-installed packages) and does **not** do a full
upgrade. If `pacman` fails because of a stale package database, run:

```bash
sudo pacman -Sy   # sync package lists only, no upgrade
```

then retry the bootstrap.

**Step 3/7 — Install Python 3.12 via pyenv**

Installs Python 3.12.7 and sets it as the global pyenv version. Skipped if
`python3.12` is already in `PATH`.

**Step 4/7 — Create virtualenv**

Creates `.venv/` in the project root using `python3.12 -m venv`. Activates
it and upgrades pip. All subsequent Python work uses this venv.

```bash
# To manually activate later:
source /home/oem/meeting-asr/.venv/bin/activate
```

**Step 5/7 — Install project in stub mode**

```bash
pip install -e .[dev]
```

Installs the `meeting-asr` package in editable mode plus all development
dependencies (pytest, etc.). No inference wheel is installed here. The
`backend: stub` setting in the config means all ML components use a
no-op stub.

**Step 6/7 — Device-specific wheels (Phase 2 placeholder)**

This step prints a message and exits successfully. When Phase 2 wheels arrive,
install them manually:

```bash
source .venv/bin/activate
pip install rknn-toolkit-lite2-*-cp312-cp312-linux_aarch64.whl
pip install rkllm-*-cp312-cp312-linux_aarch64.whl
pip install onnxruntime==1.16
```

**Step 7/7 — Smoke test**

```bash
pytest tests/unit -x
pytest tests/integration -x
```

All tests must pass in stub mode before declaring bootstrap complete.

### Retrying a failed step

If a step fails (e.g., network error during `pacman -S`), fix the underlying
issue and re-run the bootstrap. Because of `--needed` and `-s` flags, steps
that already completed are skipped automatically.

---

## 5. Directory Layout

```
/home/oem/meeting-asr/
├── meeting_asr/           # source package
│   └── config/
│       └── default.yaml   # main config file
├── models/                # drop model files here (user-managed)
│   ├── sensevoice-small.rknn
│   ├── sensevoice-small.fbank.json
│   ├── fsmn-vad.onnx
│   ├── campplus.onnx
│   └── qwen3-0_6b.rkllm
├── sessions/              # auto-created; grows over time
│   └── <session-id>/
│       ├── audio.wav      # raw recording (if keep_wav: true)
│       ├── transcript.jsonl
│       └── summary.md
├── prompts/               # editable Markdown prompt templates
│   ├── rolling.zh.md
│   └── final.zh.md
├── scripts/
│   ├── bootstrap_board.sh
│   ├── check_npu.sh
│   └── record_test_wav.py
├── tests/
├── .venv/                 # virtualenv (created by bootstrap)
└── .token                 # auth token (auto-generated; non-loopback only)
```

### `models/`

User-managed. The service does not download models. Drop `.rknn`, `.onnx`,
and `.rkllm` files here after obtaining them (see Phase 2 / model conversion
doc). The paths in `default.yaml` are relative to the project root.

### `sessions/`

Auto-created on first session start. Each session gets a UUID subdirectory.
Session artifacts include:

- `audio.wav` — raw 16 kHz mono WAV (present if `keep_wav: true` in config)
- `transcript.jsonl` — one JSON object per utterance, with timestamps and
  speaker labels
- `summary.md` — final LLM summary (written at session end)

**Rotation policy:** The `sessions/` directory is not auto-pruned. A
six-meeting day at 60 minutes each generates roughly 400-600 MB of WAV data.
Set up a cron job or systemd timer to prune old sessions:

```bash
# Delete sessions older than 30 days
find /home/oem/meeting-asr/sessions -mindepth 1 -maxdepth 1 -type d \
    -mtime +30 -exec rm -rf {} +
```

### `prompts/`

Markdown files consumed directly by the LLM summarizer. Edit them to change
summary style, language, or instructions. Changes take effect on the next
session start (no restart required).

---

## 6. Stub Mode (Development and Smoke Testing)

After bootstrap, the system runs in stub mode: all four ML backends (`asr`,
`vad`, `speaker`, `llm`) return plausible fake output. This lets you verify
the server, WebSocket, HTTP API, session lifecycle, and storage without any
model files or inference hardware.

### Verify tests pass

```bash
cd /home/oem/meeting-asr
source .venv/bin/activate
pytest tests/ -x
```

All unit and integration tests must pass before any further configuration.

### Launch the server in stub mode

```bash
cd /home/oem/meeting-asr
source .venv/bin/activate
meeting-asr --config meeting_asr/config/default.yaml
```

The server binds to `127.0.0.1:8080` (HTTP) and `127.0.0.1:8765` (WebSocket)
by default. Loopback binds do **not** require token authentication. You can
hit the health endpoint immediately:

```bash
curl http://127.0.0.1:8080/health
```

### Stub output characteristics

- ASR: returns empty transcript or a fixed placeholder string
- VAD: marks every audio chunk as speech (no silence detection)
- Speaker: assigns all speech to speaker `S0`
- LLM: returns a one-sentence placeholder summary

This is intentional — stub mode tests plumbing, not accuracy.

---

## 7. Production Mode (Phase 2)

When model files and inference wheels are available, switch from stub to real
backends by editing the config file. No code changes are needed.

### Edit `meeting_asr/config/default.yaml`

Change each `backend:` line from `stub` to the appropriate backend:

```yaml
asr:
  backend: rknn        # was: stub

vad:
  backend: onnx        # was: stub

speaker:
  backend: onnx        # was: stub

llm:
  backend: rkllm       # was: stub
```

Verify the model paths match what you have dropped in `models/`:

```yaml
asr:
  rknn:
    model_path: models/sensevoice-small.rknn
    feature_config: models/sensevoice-small.fbank.json

vad:
  onnx:
    model_path: models/fsmn-vad.onnx

speaker:
  onnx:
    model_path: models/campplus.onnx

llm:
  rkllm:
    model_path: models/qwen3-0_6b.rkllm
```

### Install inference wheels

```bash
source /home/oem/meeting-asr/.venv/bin/activate
pip install rknn-toolkit-lite2-*-cp312-cp312-linux_aarch64.whl
pip install rkllm-*-cp312-cp312-linux_aarch64.whl
pip install onnxruntime==1.16
```

### Restart the service

```bash
systemctl --user restart meeting-asr
journalctl --user -u meeting-asr -f
```

Watch the logs to confirm each backend loads without error. RKNN model loading
prints the input/output tensor shapes; RKLLM prints the model metadata.

### Non-loopback binding and token auth

If you want the service reachable from other machines on the LAN, change the
bind addresses in `default.yaml`:

```yaml
server:
  http:
    bind: 0.0.0.0
    port: 8080
  ws:
    bind: 0.0.0.0
    port: 8765
```

Any non-loopback bind **automatically enables token authentication**. A random
token is generated and written to `.token` on first start. Retrieve it:

```bash
cat /home/oem/meeting-asr/.token
```

All API requests must include `Authorization: Bearer <token>` (HTTP) or
`?token=<token>` (WebSocket URL). See section 10 for full examples.

---

## 8. systemd User Unit

Run the service as a systemd user unit under the `oem` account — no root
required. User units survive `loginctl enable-linger` without a logged-in
session.

### Enable linger (one-time)

```bash
sudo loginctl enable-linger oem
```

This allows the `oem` user's systemd session to start at boot without a
login.

### Create the unit file

```bash
mkdir -p ~/.config/systemd/user
```

Create `~/.config/systemd/user/meeting-asr.service` with the following
contents:

```ini
[Unit]
Description=Meeting ASR Service
After=network.target

[Service]
Type=simple
WorkingDirectory=/home/oem/meeting-asr
ExecStart=/home/oem/meeting-asr/.venv/bin/meeting-asr \
    --config /home/oem/meeting-asr/meeting_asr/config/default.yaml
Restart=on-failure
RestartSec=5
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=default.target
```

### Enable and start

```bash
systemctl --user daemon-reload
systemctl --user enable meeting-asr
systemctl --user start meeting-asr
systemctl --user status meeting-asr
```

### Stop and disable

```bash
systemctl --user stop meeting-asr
systemctl --user disable meeting-asr
```

### Auto-start note

With `loginctl enable-linger oem` set and `WantedBy=default.target`, the
service starts automatically at boot without any login session. Verify after
a reboot:

```bash
systemctl --user is-active meeting-asr
```

---

## 9. Logs

### Live log tail

```bash
journalctl --user -u meeting-asr -f
```

### Last 100 lines

```bash
journalctl --user -u meeting-asr -n 100
```

### Since last boot

```bash
journalctl --user -u meeting-asr -b
```

### Log format

The service emits structured log lines to stdout, which journald captures.
Each line follows the format:

```
2026-04-22T14:03:01.234Z INFO  [asr] loaded model sensevoice-small.rknn (cores 0,1)
2026-04-22T14:03:01.891Z INFO  [server] HTTP listening on 127.0.0.1:8080
2026-04-22T14:03:01.892Z INFO  [server] WS listening on 127.0.0.1:8765
2026-04-22T14:03:12.001Z INFO  [session] started 3f7a2c1d
2026-04-22T14:03:12.005Z DEBUG [vad] chunk 0 speech=True
```

Level keywords: `DEBUG`, `INFO`, `WARN`, `ERROR`. Filter to errors:

```bash
journalctl --user -u meeting-asr | grep ERROR
```

### Session artifact location

```
/home/oem/meeting-asr/sessions/<uuid>/
    audio.wav         # raw audio (16 kHz mono WAV)
    transcript.jsonl  # one JSON record per utterance
    summary.md        # LLM summary (appended incrementally)
```

The session UUID is printed in the log at session start and also returned in
the HTTP `POST /sessions` response body.

---

## 10. WebSocket Test

### Install websocat

```bash
sudo pacman -S --needed --noconfirm websocat
# or download a static binary:
# curl -Lo /usr/local/bin/websocat \
#   https://github.com/vi/websocat/releases/latest/download/websocat.aarch64-unknown-linux-musl
# chmod +x /usr/local/bin/websocat
```

### Loopback (no auth required)

```bash
# Start a session over HTTP
SESSION=$(curl -s -X POST http://127.0.0.1:8080/sessions | jq -r .id)
echo "Session: $SESSION"

# Connect to the WebSocket stream for that session
websocat "ws://127.0.0.1:8765/ws/$SESSION"
```

### Non-loopback (token auth required)

Retrieve the token:

```bash
TOKEN=$(cat /home/oem/meeting-asr/.token)
```

Start a session:

```bash
SESSION=$(curl -s \
    -H "Authorization: Bearer $TOKEN" \
    -X POST \
    http://192.168.1.69:8080/sessions | jq -r .id)
echo "Session: $SESSION"
```

Connect to the WebSocket:

```bash
websocat "ws://192.168.1.69:8765/ws/$SESSION?token=$TOKEN"
```

### List active sessions

```bash
curl -s -H "Authorization: Bearer $TOKEN" \
    http://192.168.1.69:8080/sessions | jq .
```

### End a session

```bash
curl -s -X DELETE \
    -H "Authorization: Bearer $TOKEN" \
    http://192.168.1.69:8080/sessions/$SESSION
```

### Mic probe (confirm audio capture before starting a session)

```bash
source /home/oem/meeting-asr/.venv/bin/activate
python scripts/record_test_wav.py
# Records 5 seconds to /tmp/test.wav; inspect with: aplay /tmp/test.wav
```

---

## 11. Troubleshooting

| Symptom | Diagnosis | Fix |
|---------|-----------|-----|
| **Mic not found on startup** | No audio device enumerated | Run `arecord -l` to list capture devices. If empty, the USB mic is not connected or not powered. Try `dmesg | tail -20` for USB errors. Set `audio.mic.device` in the config to the correct ALSA device string (e.g., `hw:1,0`). |
| **High NPU load, slow inference** | All three NPU cores pegged | Check `cat /sys/kernel/debug/rknpu/load`. If all cores are at 100%, the model is too large for real-time or another process is using the NPU. Kill competing processes. For ASR, only cores 0 and 1 are assigned (`core_mask: [0, 1]`); confirm config. |
| **RKLLM OOM / killed by kernel** | LLM model exceeds available RAM | `qwen3-0_6b.rkllm` requires ~1.2 GB RAM. If the board has other large processes running, free memory first. Check with `free -h`. If OOM-killer is hitting, check `dmesg | grep -i "oom\|killed"`. |
| **RKNN shape mismatch on load** | Wrong model file or wrong fbank config | Confirm `sensevoice-small.fbank.json` matches the `.rknn` file. The feature config defines input tensor shape; a mismatch causes a fatal error at load time. Re-export from the same checkpoint. |
| **Service hangs on boot (never reaches READY)** | Model load timeout or deadlock | Check `journalctl --user -u meeting-asr -b` for the last log line before the hang. If it is loading an RKNN model, the NPU driver may not be ready yet. Add `ExecStartPre=/bin/sleep 3` to the unit file to delay start until the NPU driver is fully up. |
| **pyenv install 3.12.7 fails (missing build deps)** | Compiler or headers missing | Run `sudo pacman -S --needed --noconfirm openssl zlib bzip2 readline sqlite xz tk libffi` then retry `pyenv install 3.12.7`. Check the full error — it names the missing library. |
| **PortAudio / ALSA errors on startup** | PortAudio can't open the default device | Run `python scripts/record_test_wav.py` standalone to isolate. Common causes: no mic connected, wrong ALSA device index, or `pipewire`/`pulseaudio` holding the device. Try setting `audio.mic.device: hw:0,0` or `hw:1,0` in config. |
| **`cat .token` is empty / no .token file** | Loopback bind — auth not enabled | Token auth is only activated when the bind address is not loopback (`127.0.0.1`/`::1`). Switch to `0.0.0.0` binding to generate a token. |
| **`pacman -S` fails with "database is locked"** | Another pacman process is running | Run `sudo rm /var/lib/pacman/db.lck` if you are sure no pacman process is active, then retry. |
| **NPU version reads 0.0.0 or file missing** | Kernel module not loaded | Run `sudo modprobe rknpu`. If the module is missing, the kernel does not include RKNPU support — a kernel rebuild is needed (see section 2). |

---

## 12. Backup and Restore

### What to back up

Critical data for recovery:

| Path | Contents | Priority |
|------|----------|----------|
| `sessions/` | Meeting recordings, transcripts, summaries | High |
| `prompts/` | Custom LLM prompt templates | Medium |
| `meeting_asr/config/default.yaml` | Config (incl. backend selection) | Medium |
| `.token` | Auth token | Low (regenerated on restart) |
| `models/` | Model files | Low (large; re-transfer from source) |

The `sessions/` directory is the only irreplaceable data — everything else
can be re-bootstrapped or re-transferred.

### Backup sessions to laptop

```bash
# From your laptop (not from the board):
rsync -av --progress \
    oem@192.168.1.69:/home/oem/meeting-asr/sessions/ \
    ~/backups/opi5max-sessions/
```

### Backup config and prompts

```bash
rsync -av --progress \
    oem@192.168.1.69:/home/oem/meeting-asr/meeting_asr/config/ \
    ~/backups/opi5max-config/

rsync -av --progress \
    oem@192.168.1.69:/home/oem/meeting-asr/prompts/ \
    ~/backups/opi5max-prompts/
```

### Restore sessions to a new board

Reverse the direction (laptop → board). Stop the service first to avoid
concurrent writes:

```bash
# On the board:
systemctl --user stop meeting-asr

# On your laptop:
rsync -av --progress \
    ~/backups/opi5max-sessions/ \
    oem@192.168.1.69:/home/oem/meeting-asr/sessions/

# On the board:
systemctl --user start meeting-asr
```

### Retention policy suggestion

Keeping all sessions indefinitely is the safest default during Phase 1. Once
you have confirmed the system is stable and summaries are reliable, adopt a
rolling retention:

- Keep WAV files for **7 days** (audio is large; summaries are the durable
  artifact)
- Keep `transcript.jsonl` and `summary.md` for **90 days**
- Archive older sessions to cold storage before deleting

Example cron entry (add with `crontab -e` on the board):

```cron
# Delete WAV files older than 7 days
0 3 * * * find /home/oem/meeting-asr/sessions -name "audio.wav" -mtime +7 -delete

# Delete entire session directories older than 90 days
0 4 * * 0 find /home/oem/meeting-asr/sessions -mindepth 1 -maxdepth 1 -type d -mtime +90 -exec rm -rf {} +
```

### Full board image backup (optional)

If you need a complete system snapshot (OS + project), use `dd` from another
machine with the board powered off and storage accessible via USB:

```bash
# Identify the NVMe device (usually /dev/nvme0n1)
sudo dd if=/dev/nvme0n1 bs=4M status=progress | gzip > opi5max-full-$(date +%Y%m%d).img.gz
```

This is a cold backup only — do it before major maintenance like kernel
updates.
