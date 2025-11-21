"""Local Ollama LLM wrapper."""
from __future__ import annotations

from typing import Optional

import ollama


class LocalLLM:
    """Wrapper around the local Ollama runtime."""

    def __init__(self, model_name: str = "llama3.1") -> None:
        self.model_name = model_name
    # def __init__(self, model_name: str = "qwen2.5:1.5b") -> None:
    #     self.model_name = model_name

    def generate(self, prompt: str, system: Optional[str] = None) -> str:
        """Generate a completion from the local model."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = ollama.generate(
            model=self.model_name,
            prompt=self._build_prompt(messages),
        )
        return response.get("response", "").strip()

    @staticmethod
    def _build_prompt(messages: list[dict[str, str]]) -> str:
        """Flatten chat-style messages into a simple prompt string."""
        lines = []
        for message in messages:
            role = message["role"].upper()
            lines.append(f"[{role}] {message['content']}")
        lines.append("[ASSISTANT]")
        return "\n".join(lines)
