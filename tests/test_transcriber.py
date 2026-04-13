import numpy as np
from transcriber import Transcriber


def test_transcriber_init():
    t = Transcriber(model="tiny", language="en")
    assert t.model_name == "tiny"
    assert t.language == "en"


def test_transcribe_silence():
    t = Transcriber(model="tiny", language="en")
    silence = np.zeros(16000, dtype=np.float32)  # 1 second of silence
    result = t.transcribe(silence)
    assert isinstance(result, str)
    # Silence should produce empty or near-empty transcription
    assert len(result.strip()) < 20
