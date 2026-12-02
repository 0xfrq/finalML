"""Optional local quantized generator for the decomposition experiment."""

import json
from urllib.request import Request, urlopen

from .contracts import DecompositionError


class OllamaGenerator:
    def __init__(
        self,
        model: str,
        *,
        max_new_tokens: int,
        context_tokens: int = 2048,
        response_schema: dict | None = None,
    ) -> None:
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.context_tokens = context_tokens
        self.response_schema = response_schema

    def __call__(self, messages: list[dict[str, str]]) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0,
                "seed": 42,
                "num_ctx": self.context_tokens,
                "num_predict": self.max_new_tokens,
            },
        }
        if self.response_schema is not None:
            payload["format"] = self.response_schema
        request = Request(
            "http://127.0.0.1:11434/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=90) as response:
            result = json.load(response)
        content = result.get("message", {}).get("content")
        if not isinstance(content, str):
            raise DecompositionError("local Ollama did not return a message")
        return content
