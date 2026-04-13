from speaker import split_sentences, Speaker


def test_split_sentences_period():
    text = "Hello there. How are you today. I am fine."
    result = split_sentences(text)
    assert result == ["Hello there.", "How are you today.", "I am fine."]


def test_split_sentences_mixed_punctuation():
    text = "Hello! How are you? I'm great."
    result = split_sentences(text)
    assert result == ["Hello!", "How are you?", "I'm great."]


def test_split_sentences_single():
    text = "Just one sentence."
    result = split_sentences(text)
    assert result == ["Just one sentence."]


def test_split_sentences_empty():
    text = ""
    result = split_sentences(text)
    assert result == []


def test_split_sentences_no_trailing_period():
    text = "Hello there. No period at end"
    result = split_sentences(text)
    assert result == ["Hello there.", "No period at end"]


def test_speaker_init():
    s = Speaker(voice="Evan (Enhanced)")
    assert s.voice == "Evan (Enhanced)"
    assert s._process is None
