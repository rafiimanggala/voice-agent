# main.py
import sys
import enum
import threading

from config import (
    WHISPER_MODEL, WHISPER_LANGUAGE, VOICE, CLAUDE_MODEL,
    SILENCE_THRESHOLD, SILENCE_DURATION, SAMPLE_RATE,
    MAX_HISTORY, SYSTEM_PROMPT,
)
from recorder import Recorder
from transcriber import Transcriber
from llm import LLMClient
from speaker import Speaker


class State(enum.Enum):
    IDLE = "idle"
    RECORDING = "recording"
    TRANSCRIBING = "transcribing"
    THINKING = "thinking"
    SPEAKING = "speaking"


def status_text(state: State) -> str:
    icons = {
        State.IDLE: "IDLE — [Space] talk | [Q] quit | [M] model | [L] lang",
        State.RECORDING: "RECORDING... (speak now, silence stops)",
        State.TRANSCRIBING: "TRANSCRIBING...",
        State.THINKING: "THINKING...",
        State.SPEAKING: "SPEAKING...",
    }
    return icons.get(state, "")


class VoiceAgent:
    def __init__(self):
        print("Loading whisper model... ", end="", flush=True)
        self.transcriber = Transcriber(model=WHISPER_MODEL, language=WHISPER_LANGUAGE)
        print("done.")

        self.recorder = Recorder(
            sample_rate=SAMPLE_RATE,
            silence_threshold=SILENCE_THRESHOLD,
            silence_duration=SILENCE_DURATION,
        )
        self.llm = LLMClient(
            model=CLAUDE_MODEL,
            system_prompt=SYSTEM_PROMPT,
            max_history=MAX_HISTORY,
        )
        self.speaker = Speaker(voice=VOICE)
        self.state = State.IDLE
        self.conversation_log: list[tuple[str, str]] = []
        self._running = True

    def run(self) -> None:
        self._print_header()
        self._print_status()

        while self._running:
            try:
                key = self._wait_for_key()
                self._handle_key(key)
            except KeyboardInterrupt:
                self._running = False

        print("\nGoodbye!")

    def _handle_key(self, key: str) -> None:
        if key == "q":
            self._running = False
        elif key == " " and self.state == State.IDLE:
            self._do_conversation_turn()
        elif key == " " and self.state == State.SPEAKING:
            self.speaker.stop()
            self.state = State.IDLE
            self._print_status()
        elif key == "m":
            self.llm.model = "sonnet" if self.llm.model == "haiku" else "haiku"
            print(f"  Model: {self.llm.model}")
            self._print_status()
        elif key == "l":
            langs = ["en", "id", "auto"]
            current = self.transcriber.language
            next_idx = (langs.index(current) + 1) % len(langs)
            self.transcriber.language = langs[next_idx]
            print(f"  Language: {self.transcriber.language}")
            self._print_status()

    def _do_conversation_turn(self) -> None:
        # Record
        self.state = State.RECORDING
        self._print_status()
        audio = self.recorder.record_until_silence()

        if len(audio) < self.recorder.sample_rate * 0.3:  # < 300ms = too short
            print("  (too short, ignored)")
            self.state = State.IDLE
            self._print_status()
            return

        # Transcribe
        self.state = State.TRANSCRIBING
        self._print_status()
        text = self.transcriber.transcribe(audio)

        if not text.strip():
            print("  (couldn't understand, try again)")
            self.state = State.IDLE
            self._print_status()
            return

        print(f"\nYou: {text}")

        # Think
        self.state = State.THINKING
        self._print_status()
        response = self.llm.chat(text)

        print(f"Agent: {response}")
        self.conversation_log.append((text, response))

        # Speak
        self.state = State.SPEAKING
        self._print_status()
        self.speaker.speak(response)

        self.state = State.IDLE
        self._print_status()

    def _print_header(self) -> None:
        print(f"Voice Agent v1.0 | {VOICE} | whisper-{WHISPER_MODEL} | {CLAUDE_MODEL}")
        print("─" * 55)

    def _print_status(self) -> None:
        print(f"\rStatus: {status_text(self.state)}", end="", flush=True)

    def _wait_for_key(self) -> str:
        import tty
        import termios
        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            ch = sys.stdin.read(1)
            return ch
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


if __name__ == "__main__":
    agent = VoiceAgent()
    agent.run()
