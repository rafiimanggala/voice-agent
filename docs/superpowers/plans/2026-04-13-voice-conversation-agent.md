# Voice Conversation Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a terminal CLI voice agent that uses mlx-whisper (local STT), Claude Code CLI (LLM), and macOS `say` (TTS) for real-time conversational practice in English/Indonesian.

**Architecture:** Python app with 5 modules — recorder captures mic audio with silence detection, transcriber runs mlx-whisper (cached in RAM), llm pipes text through Claude Code CLI, speaker splits response into sentences and plays them via macOS `say` for streaming TTS. Main loop manages state machine (IDLE→RECORDING→TRANSCRIBING→THINKING→SPEAKING).

**Tech Stack:** Python 3.14, sounddevice, numpy, mlx-whisper 0.4.3, Claude Code CLI, macOS `say`

---

## File Structure

```
~/projects/voice-agent/
├── config.py         # All constants and settings
├── recorder.py       # Mic capture + silence detection
├── transcriber.py    # mlx-whisper wrapper (model cached)
├── llm.py            # Claude CLI subprocess + history
├── speaker.py        # macOS say + sentence splitting
├── main.py           # Entry point, state machine, keyboard
└── tests/
    ├── test_config.py
    ├── test_recorder.py
    ├── test_transcriber.py
    ├── test_llm.py
    ├── test_speaker.py
    └── test_main.py
```

---

### Task 1: Project Setup & Config

**Files:**
- Create: `~/projects/voice-agent/config.py`
- Create: `~/projects/voice-agent/tests/test_config.py`

- [ ] **Step 1: Install dependencies**

```bash
cd ~/projects/voice-agent
pip install sounddevice numpy
```

Expected: Successfully installed sounddevice and numpy.

- [ ] **Step 2: Verify mlx-whisper is available**

```bash
python3 -c "import mlx_whisper; print('mlx-whisper OK')"
```

Expected: `mlx-whisper OK`

- [ ] **Step 3: Write config test**

```python
# tests/test_config.py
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
```

- [ ] **Step 4: Run test to verify it fails**

```bash
cd ~/projects/voice-agent && python3 -m pytest tests/test_config.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'config'`

- [ ] **Step 5: Write config.py**

```python
# config.py
WHISPER_MODEL = "tiny"
WHISPER_LANGUAGE = "en"
VOICE = "Evan (Enhanced)"
CLAUDE_MODEL = "haiku"
SILENCE_THRESHOLD = 0.01
SILENCE_DURATION = 1.5
SAMPLE_RATE = 16000
MAX_HISTORY = 10
CLAUDE_TIMEOUT = 30
SYSTEM_PROMPT = """You are a friendly conversational partner for language practice.
Respond in 1-3 sentences. Be natural and conversational.
Match the language the user speaks in (English or Indonesian)."""
```

- [ ] **Step 6: Run test to verify it passes**

```bash
cd ~/projects/voice-agent && python3 -m pytest tests/test_config.py -v
```

Expected: PASS

- [ ] **Step 7: Commit**

```bash
cd ~/projects/voice-agent
git add config.py tests/test_config.py
git commit -m "feat: add config module with all settings"
```

---

### Task 2: Speaker Module (macOS `say` wrapper)

**Files:**
- Create: `~/projects/voice-agent/speaker.py`
- Create: `~/projects/voice-agent/tests/test_speaker.py`

- [ ] **Step 1: Write speaker tests**

```python
# tests/test_speaker.py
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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd ~/projects/voice-agent && python3 -m pytest tests/test_speaker.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'speaker'`

- [ ] **Step 3: Write speaker.py**

```python
# speaker.py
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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd ~/projects/voice-agent && python3 -m pytest tests/test_speaker.py -v
```

Expected: PASS

- [ ] **Step 5: Manual test — hear it speak**

```bash
cd ~/projects/voice-agent && python3 -c "from speaker import Speaker; Speaker().speak('Hello! This is a test. How does it sound?')"
```

Expected: Hear 3 sentences from Evan Enhanced voice.

- [ ] **Step 6: Commit**

```bash
cd ~/projects/voice-agent
git add speaker.py tests/test_speaker.py
git commit -m "feat: add speaker module with sentence splitting and macOS say"
```

---

### Task 3: Transcriber Module (mlx-whisper wrapper)

**Files:**
- Create: `~/projects/voice-agent/transcriber.py`
- Create: `~/projects/voice-agent/tests/test_transcriber.py`

- [ ] **Step 1: Write transcriber tests**

```python
# tests/test_transcriber.py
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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd ~/projects/voice-agent && python3 -m pytest tests/test_transcriber.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'transcriber'`

- [ ] **Step 3: Write transcriber.py**

```python
# transcriber.py
import tempfile
import numpy as np

_MODEL_CACHE: dict[str, bool] = {}


def _model_id(name: str) -> str:
    sizes = {
        "tiny": "mlx-community/whisper-tiny-mlx",
        "base": "mlx-community/whisper-base-mlx-q4",
        "small": "mlx-community/whisper-small-mlx",
    }
    return sizes.get(name, sizes["tiny"])


class Transcriber:
    def __init__(self, model: str = "tiny", language: str = "en"):
        self.model_name = model
        self.language = language
        self._model_id = _model_id(model)
        self._warm_up()

    def _warm_up(self) -> None:
        if self._model_id in _MODEL_CACHE:
            return
        import mlx_whisper
        silence = np.zeros(16000, dtype=np.float32)
        self._run_transcription(silence)
        _MODEL_CACHE[self._model_id] = True

    def transcribe(self, audio: np.ndarray) -> str:
        result = self._run_transcription(audio)
        text = result.get("text", "").strip()
        return text

    def _run_transcription(self, audio: np.ndarray) -> dict:
        import mlx_whisper
        kwargs = {"path_or_hf_repo": self._model_id}
        if self.language != "auto":
            kwargs["language"] = self.language
        return mlx_whisper.transcribe(audio, **kwargs)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd ~/projects/voice-agent && python3 -m pytest tests/test_transcriber.py -v --timeout=60
```

Expected: PASS (first run may take ~10-30s to download tiny model)

- [ ] **Step 5: Commit**

```bash
cd ~/projects/voice-agent
git add transcriber.py tests/test_transcriber.py
git commit -m "feat: add transcriber module with mlx-whisper and model caching"
```

---

### Task 4: LLM Module (Claude CLI wrapper)

**Files:**
- Create: `~/projects/voice-agent/llm.py`
- Create: `~/projects/voice-agent/tests/test_llm.py`

- [ ] **Step 1: Write LLM tests**

```python
# tests/test_llm.py
from llm import LLMClient, format_prompt


def test_format_prompt_no_history():
    result = format_prompt(
        system="You are helpful.",
        history=[],
        user_message="Hello"
    )
    assert "You are helpful." in result
    assert "Hello" in result


def test_format_prompt_with_history():
    history = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
    ]
    result = format_prompt(
        system="Be nice.",
        history=history,
        user_message="How are you?"
    )
    assert "Hi" in result
    assert "Hello!" in result
    assert "How are you?" in result


def test_llm_client_init():
    client = LLMClient(model="haiku", system_prompt="Test.", max_history=5)
    assert client.model == "haiku"
    assert client.max_history == 5
    assert client.history == []


def test_llm_client_history_management():
    client = LLMClient(model="haiku", system_prompt="Test.", max_history=2)
    client.history = [
        {"role": "user", "content": "1"},
        {"role": "assistant", "content": "2"},
        {"role": "user", "content": "3"},
        {"role": "assistant", "content": "4"},
        {"role": "user", "content": "5"},
        {"role": "assistant", "content": "6"},
    ]
    client._trim_history()
    assert len(client.history) == 4  # 2 turns = 4 messages
    assert client.history[0]["content"] == "3"
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd ~/projects/voice-agent && python3 -m pytest tests/test_llm.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'llm'`

- [ ] **Step 3: Write llm.py**

```python
# llm.py
import subprocess
from config import CLAUDE_TIMEOUT


def format_prompt(system: str, history: list[dict], user_message: str) -> str:
    parts = [f"System: {system}", ""]
    for msg in history:
        role = "User" if msg["role"] == "user" else "Assistant"
        parts.append(f"{role}: {msg['content']}")
    parts.append(f"User: {user_message}")
    parts.append("")
    parts.append("Assistant:")
    return "\n".join(parts)


class LLMClient:
    def __init__(self, model: str = "haiku", system_prompt: str = "",
                 max_history: int = 10):
        self.model = model
        self.system_prompt = system_prompt
        self.max_history = max_history
        self.history: list[dict] = []

    def chat(self, user_message: str) -> str:
        prompt = format_prompt(self.system_prompt, self.history, user_message)
        response = self._call_claude(prompt)
        self.history.append({"role": "user", "content": user_message})
        self.history.append({"role": "assistant", "content": response})
        self._trim_history()
        return response

    def _call_claude(self, prompt: str) -> str:
        try:
            result = subprocess.run(
                ["claude", "--print", "--model", self.model, "-p", prompt],
                capture_output=True,
                text=True,
                timeout=CLAUDE_TIMEOUT,
            )
            if result.returncode != 0:
                return "Sorry, I had trouble thinking. Could you say that again?"
            return result.stdout.strip()
        except subprocess.TimeoutExpired:
            return "Sorry, I took too long to respond. Please try again."
        except FileNotFoundError:
            return "Claude CLI not found. Please install it first."

    def _trim_history(self) -> None:
        max_messages = self.max_history * 2
        if len(self.history) > max_messages:
            self.history = self.history[-max_messages:]
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd ~/projects/voice-agent && python3 -m pytest tests/test_llm.py -v
```

Expected: PASS

- [ ] **Step 5: Manual integration test with real Claude CLI**

```bash
cd ~/projects/voice-agent && python3 -c "
from llm import LLMClient
client = LLMClient(model='haiku', system_prompt='Respond in one sentence.')
print(client.chat('Hello, what is your name?'))
"
```

Expected: A one-sentence response from Claude.

- [ ] **Step 6: Commit**

```bash
cd ~/projects/voice-agent
git add llm.py tests/test_llm.py
git commit -m "feat: add LLM module with Claude CLI subprocess and history"
```

---

### Task 5: Recorder Module (mic capture + silence detection)

**Files:**
- Create: `~/projects/voice-agent/recorder.py`
- Create: `~/projects/voice-agent/tests/test_recorder.py`

- [ ] **Step 1: Write recorder tests**

```python
# tests/test_recorder.py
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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd ~/projects/voice-agent && python3 -m pytest tests/test_recorder.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'recorder'`

- [ ] **Step 3: Write recorder.py**

```python
# recorder.py
import numpy as np
import sounddevice as sd
import time


def is_silent(audio_chunk: np.ndarray, threshold: float = 0.01) -> bool:
    rms = np.sqrt(np.mean(audio_chunk.astype(np.float64) ** 2))
    return rms < threshold


class Recorder:
    def __init__(self, sample_rate: int = 16000,
                 silence_threshold: float = 0.01,
                 silence_duration: float = 1.5):
        self.sample_rate = sample_rate
        self.silence_threshold = silence_threshold
        self.silence_duration = silence_duration
        self.is_recording = False
        self._frames: list[np.ndarray] = []

    def record_until_silence(self) -> np.ndarray:
        self.is_recording = True
        self._frames = []
        silence_start = None
        chunk_size = int(self.sample_rate * 0.1)  # 100ms chunks

        with sd.InputStream(samplerate=self.sample_rate, channels=1,
                            dtype="float32", blocksize=chunk_size) as stream:
            while self.is_recording:
                audio_chunk, _ = stream.read(chunk_size)
                audio_chunk = audio_chunk.flatten()
                self._frames.append(audio_chunk)

                if is_silent(audio_chunk, self.silence_threshold):
                    if silence_start is None:
                        silence_start = time.time()
                    elif time.time() - silence_start >= self.silence_duration:
                        break
                else:
                    silence_start = None

                # Safety: max 30 seconds
                total_samples = sum(len(f) for f in self._frames)
                if total_samples >= self.sample_rate * 30:
                    break

        self.is_recording = False
        if not self._frames:
            return np.array([], dtype=np.float32)
        return np.concatenate(self._frames)

    def stop(self) -> None:
        self.is_recording = False
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd ~/projects/voice-agent && python3 -m pytest tests/test_recorder.py -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
cd ~/projects/voice-agent
git add recorder.py tests/test_recorder.py
git commit -m "feat: add recorder module with mic capture and silence detection"
```

---

### Task 6: Main Loop (state machine + keyboard + integration)

**Files:**
- Create: `~/projects/voice-agent/main.py`
- Create: `~/projects/voice-agent/tests/test_main.py`

- [ ] **Step 1: Write main tests**

```python
# tests/test_main.py
from main import State, VoiceAgent


def test_state_enum():
    assert State.IDLE.value == "idle"
    assert State.RECORDING.value == "recording"
    assert State.TRANSCRIBING.value == "transcribing"
    assert State.THINKING.value == "thinking"
    assert State.SPEAKING.value == "speaking"


def test_voice_agent_init():
    agent = VoiceAgent.__new__(VoiceAgent)
    agent.state = State.IDLE
    agent.conversation_log = []
    assert agent.state == State.IDLE
    assert agent.conversation_log == []


def test_status_line():
    from main import status_text
    assert "IDLE" in status_text(State.IDLE)
    assert "RECORDING" in status_text(State.RECORDING)
    assert "THINKING" in status_text(State.THINKING)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd ~/projects/voice-agent && python3 -m pytest tests/test_main.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'main'`

- [ ] **Step 3: Write main.py**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd ~/projects/voice-agent && python3 -m pytest tests/test_main.py -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
cd ~/projects/voice-agent
git add main.py tests/test_main.py
git commit -m "feat: add main module with state machine and keyboard input"
```

---

### Task 7: End-to-End Integration Test

**Files:**
- No new files — testing existing integration

- [ ] **Step 1: Run all unit tests**

```bash
cd ~/projects/voice-agent && python3 -m pytest tests/ -v
```

Expected: ALL PASS

- [ ] **Step 2: Manual end-to-end test**

```bash
cd ~/projects/voice-agent && python3 main.py
```

Test flow:
1. Wait for "Loading whisper model... done."
2. Press Space → speak "Hello, how are you?"
3. Wait for silence detection to kick in
4. Verify: transcription appears, Claude responds, voice speaks
5. Press Q to quit

Expected: Full conversation loop works.

- [ ] **Step 3: Test hotkeys**

In the running app:
1. Press M → verify model switches (haiku ↔ sonnet)
2. Press L → verify language cycles (en → id → auto)
3. Press Space during speech → verify speech stops

- [ ] **Step 4: Commit final state**

```bash
cd ~/projects/voice-agent
git add -A
git commit -m "feat: voice conversation agent MVP complete

Full pipeline: mic → mlx-whisper → Claude CLI → macOS say
Features: silence detection, streaming TTS, model/lang toggle"
```

---

### Task 8: Push to GitHub

**Files:**
- Create: `~/projects/voice-agent/.gitignore`

- [ ] **Step 1: Create .gitignore**

```
__pycache__/
*.pyc
.pytest_cache/
*.egg-info/
dist/
build/
```

- [ ] **Step 2: Push to GitHub**

```bash
cd ~/projects/voice-agent
git add .gitignore
git commit -m "chore: add gitignore"
gh repo create voice-agent --public --source=. --push
```

Expected: Repository created and pushed.
