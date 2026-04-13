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
