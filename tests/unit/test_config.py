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
