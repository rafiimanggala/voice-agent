import numpy as np
from recorder import is_silent, Recorder


def test_is_silent_with_silence():
    silence = np.zeros(1600, dtype=np.float32)
    assert is_silent(silence, threshold=0.01) is True


def test_is_silent_with_noise():
    noise = np.random.randn(1600).astype(np.float32)
    assert is_silent(noise, threshold=0.01) is False


def test_is_silent_with_quiet_noise():
    quiet = np.random.randn(1600).astype(np.float32) * 0.001
    assert is_silent(quiet, threshold=0.01) is True


def test_recorder_init():
    r = Recorder(sample_rate=16000, silence_threshold=0.01, silence_duration=1.5)
    assert r.sample_rate == 16000
    assert r.silence_threshold == 0.01
    assert r.silence_duration == 1.5
    assert r.is_recording is False
