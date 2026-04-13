import re
import subprocess


def split_sentences(text: str) -> list[str]:
    if not text.strip():
        return []
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return [p for p in parts if p.strip()]


class Speaker:
    def __init__(self, voice: str = "Evan (Enhanced)"):
        self.voice = voice
        self._process = None

    def speak(self, text: str) -> None:
        for sentence in split_sentences(text):
            self._speak_sentence(sentence)

    def speak_streaming(self, sentences: list[str]) -> None:
        for sentence in sentences:
            self._speak_sentence(sentence)

    def _speak_sentence(self, sentence: str) -> None:
        self._process = subprocess.Popen(
            ["say", "-v", self.voice, sentence],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._process.wait()
        self._process = None

    def stop(self) -> None:
        if self._process is not None:
            self._process.terminate()
            self._process = None
