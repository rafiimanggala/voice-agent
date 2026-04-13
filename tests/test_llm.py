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
