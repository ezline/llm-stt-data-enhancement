"""
Insert punctuation into raw Korean STT output using an LLM.
"""
from .client import LLMClient, _load_prompt


class PunctInserter:
    def __init__(self, client: LLMClient = None, **client_kwargs):
        self._client = client or LLMClient(**client_kwargs)
        self._system = _load_prompt("punct_insertion")

    def insert(self, text: str) -> str:
        """Return the text with punctuation inserted."""
        return self._client.chat(system=self._system, user=text).strip()

    def batch(self, texts: list[str]) -> list[str]:
        return [self.insert(t) for t in texts]
