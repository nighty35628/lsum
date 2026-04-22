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
