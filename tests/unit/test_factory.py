from meeting_asr.config.schema import Config
from meeting_asr.backends.factory import make_asr, make_vad, make_speaker, make_llm
from meeting_asr.interfaces.asr import ASRBackend
from meeting_asr.interfaces.vad import VADBackend
from meeting_asr.interfaces.speaker import SpeakerEmbedder
from meeting_asr.interfaces.llm import LLMBackend


def test_factory_builds_stubs_from_defaults():
    cfg = Config()
    assert isinstance(make_asr(cfg), ASRBackend)
    assert isinstance(make_vad(cfg), VADBackend)
    assert isinstance(make_speaker(cfg), SpeakerEmbedder)
    assert isinstance(make_llm(cfg), LLMBackend)
