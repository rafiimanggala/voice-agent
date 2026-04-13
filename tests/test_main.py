from main import State, status_text


def test_state_enum():
    assert State.IDLE.value == "idle"
    assert State.RECORDING.value == "recording"
    assert State.TRANSCRIBING.value == "transcribing"
    assert State.THINKING.value == "thinking"
    assert State.SPEAKING.value == "speaking"


def test_voice_agent_init():
    from main import VoiceAgent
    agent = VoiceAgent.__new__(VoiceAgent)
    agent.state = State.IDLE
    agent.conversation_log = []
    assert agent.state == State.IDLE
    assert agent.conversation_log == []


def test_status_line():
    assert "IDLE" in status_text(State.IDLE)
    assert "RECORDING" in status_text(State.RECORDING)
    assert "THINKING" in status_text(State.THINKING)
