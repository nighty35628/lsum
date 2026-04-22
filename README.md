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
