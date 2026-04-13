from config import (
    WHISPER_MODEL, WHISPER_LANGUAGE, VOICE, CLAUDE_MODEL,
    SILENCE_THRESHOLD, SILENCE_DURATION, SAMPLE_RATE,
    MAX_HISTORY, CLAUDE_TIMEOUT, SYSTEM_PROMPT
)


def test_config_defaults():
    assert WHISPER_MODEL == "tiny"
    assert WHISPER_LANGUAGE == "en"
    assert VOICE == "Evan (Enhanced)"
    assert CLAUDE_MODEL == "haiku"
    assert SILENCE_THRESHOLD == 0.01
    assert SILENCE_DURATION == 1.5
    assert SAMPLE_RATE == 16000
    assert MAX_HISTORY == 10
    assert CLAUDE_TIMEOUT == 30
    assert "conversational" in SYSTEM_PROMPT.lower()
