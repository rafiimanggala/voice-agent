# Voice Conversation Agent — Design Spec

## Goal

Terminal CLI voice agent untuk conversational practice (EN/ID). Zero-cost voice pipeline, hanya bayar Claude subscription.

## Constraints

- LLM: Claude Code CLI (subscription only, no API key)
- STT: Local only (mlx-whisper, sudah terinstall)
- TTS: macOS `say` command (Evan Enhanced, sudah terinstall)
- Hardware: Mac Mini M4, 16GB RAM
- Budget: $0 untuk voice components

## Architecture

```
┌─────────────────────────────────────────────────┐
│              voice-agent (Python)                │
│                                                  │
│  ┌───────────┐  ┌──────────┐  ┌──────────────┐  │
│  │  Recorder  │→│ mlx-whis │→│  Claude CLI   │  │
│  │sounddevice │  │per(cached)│  │  subprocess  │  │
│  └───────────┘  └──────────┘  └──────┬───────┘  │
│       ▲                              │           │
│  [Space toggle]    ┌─────────────────▼────────┐  │
│                    │ say "Evan (Enhanced)"     │  │
│                    │ stream per sentence       │  │
│                    └──────────────────────────┘  │
└─────────────────────────────────────────────────┘
```

## Components

### 1. Audio Recorder (`recorder.py`)

- `sounddevice` library, 16kHz mono WAV capture
- Toggle via Space key (on/off)
- Silence detection via energy threshold (RMS < 0.01 for 1.5s = stop)
- Output: numpy array of audio samples
- Buffer: ring buffer, max 30 seconds per utterance

### 2. Transcriber (`transcriber.py`)

- mlx-whisper with model `tiny` (default) or `base` (flag)
- Model loaded once at startup, cached in RAM
- Language hint: `language="en"` (skip auto-detect, save ~0.3s)
- Configurable: `--lang en|id|auto`
- Input: numpy audio array
- Output: transcribed text string

### 3. LLM Client (`llm.py`)

- Claude Code CLI via subprocess: `claude --print --model haiku -p "prompt"`
- System prompt: conversational partner, 1-3 sentences max
- Conversation history: last 10 turns in-memory (user + assistant)
- Stream stdout line-by-line for early TTS
- Timeout: 30s, retry 1x on failure
- Format prompt: system + history + current user message

### 4. Speaker (`speaker.py`)

- macOS `say -v "Evan (Enhanced)"` via subprocess
- Split response by sentence boundaries (`. ` `! ` `? `)
- Speak first sentence immediately (don't wait for full response)
- Sequential sentence playback (wait for each `say` to finish before next)
- Interruptible: if user presses Space during speech, stop current `say`

### 5. Main Loop (`main.py`)

States:
- IDLE: waiting for Space press
- RECORDING: capturing mic audio
- TRANSCRIBING: running whisper
- THINKING: waiting for Claude
- SPEAKING: playing TTS

State machine flow:
```
IDLE → [Space] → RECORDING → [silence/Space] → TRANSCRIBING → THINKING → SPEAKING → IDLE
                                                                  ↑ [Space interrupt] → IDLE
```

### 6. Config (`config.py`)

```python
WHISPER_MODEL = "tiny"        # tiny|base|small
WHISPER_LANGUAGE = "en"       # en|id|auto
VOICE = "Evan (Enhanced)"    # macOS voice name
CLAUDE_MODEL = "haiku"       # haiku|sonnet
SILENCE_THRESHOLD = 0.01     # RMS threshold
SILENCE_DURATION = 1.5       # seconds of silence to stop
SAMPLE_RATE = 16000           # Hz
MAX_HISTORY = 10              # conversation turns to keep
CLAUDE_TIMEOUT = 30           # seconds
SYSTEM_PROMPT = """You are a friendly conversational partner for language practice.
Respond in 1-3 sentences. Be natural and conversational.
Match the language the user speaks in (English or Indonesian)."""
```

## Latency Optimizations

1. **Whisper tiny + language hint**: ~0.3s transcription (vs ~1s with base+auto)
2. **Claude Haiku**: ~1-1.5s generation (vs ~3-5s with Sonnet)
3. **Streaming TTS**: speak first sentence while Claude still generating rest
4. **Model pre-loading**: whisper model cached in RAM at startup
5. **Short response prompt**: 1-3 sentences = faster generation + faster TTS

Target: **~2-2.5s** from end of speech to first agent speech.

## Terminal UI

```
Voice Agent v1.0 | Evan (Enhanced) | whisper-tiny | haiku
──────────────────────────────────────────────────────
Status: IDLE — [Space] talk | [Q] quit | [M] model | [L] lang

You: Hello, how are you today?
Agent: I'm doing great! What would you like to talk about?

Status: IDLE — [Space] talk
```

Hotkeys:
- Space: toggle recording
- Q: quit
- M: cycle Claude model (haiku → sonnet)
- L: cycle whisper language (en → id → auto)

## Error Handling

- Mic unavailable: print error, exit gracefully
- Whisper transcription empty: "I didn't catch that, try again"
- Claude CLI timeout (30s): retry 1x, then apologize
- Claude CLI not found: print install instructions, exit
- `say` command fail: print text response instead (fallback)

## Dependencies

Required (install):
```
pip install sounddevice numpy
```

Already available:
- mlx-whisper 0.4.3
- ffmpeg
- Python 3.14.3
- macOS `say` command
- Claude Code CLI

## File Structure

```
~/projects/voice-agent/
├── main.py           # Entry point, state machine, keyboard handling
├── recorder.py       # Mic capture, silence detection
├── transcriber.py    # mlx-whisper wrapper
├── llm.py            # Claude CLI wrapper, history management
├── speaker.py        # macOS say wrapper, sentence splitting
├── config.py         # All settings/constants
└── docs/
    └── superpowers/
        └── specs/
            └── 2026-04-13-voice-conversation-agent-design.md
```

## Future Enhancements (NOT in MVP)

- Wake word detection ("Hey Agent")
- Global hotkey (Cmd+Shift+V from anywhere)
- Menu bar app with status indicator
- Conversation logging/export
- Multiple voice personas
- Web UI with waveform visualization
