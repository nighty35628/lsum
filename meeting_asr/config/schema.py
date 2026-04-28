from __future__ import annotations
from pathlib import Path
from typing import Literal, Optional
import yaml
from pydantic import BaseModel, Field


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


class DigestConfig(BaseModel):
    prompt: str = "prompts/digest.zh.md"
    max_output_tokens: int = 700


class SummarizerConfig(BaseModel):
    rolling: RollingSummarizerConfig = Field(default_factory=RollingSummarizerConfig)
    final: FinalSummarizerConfig = Field(default_factory=FinalSummarizerConfig)
    digest: DigestConfig = Field(default_factory=DigestConfig)


class BindConfig(BaseModel):
    bind: str = "127.0.0.1"
    port: int


class AuthConfig(BaseModel):
    token_file: str = ".token"
    required: Optional[bool] = None  # None = auto (True iff non-loopback bind)


class ServerConfig(BaseModel):
    http: BindConfig = Field(default_factory=lambda: BindConfig(port=8080))
    ws: BindConfig = Field(default_factory=lambda: BindConfig(port=8765))
    auth: AuthConfig = Field(default_factory=AuthConfig)


class MicConfig(BaseModel):
    device: str = "default"
    sample_rate_in: int = 48000
    gain: float = 1.0


class FileAudioConfig(BaseModel):
    path: Optional[str] = None
    dir: str = "./audio"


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
