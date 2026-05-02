"""
Detect likely transcription errors in Korean STT output using an LLM.
"""
import json
import re
from .client import LLMClient, _load_prompt


class TypoDetector:
    def __init__(self, client: LLMClient = None, **client_kwargs):
        self._client = client or LLMClient(**client_kwargs)
        self._system = _load_prompt("typo_detection")

    def detect(self, text: str) -> list[dict]:
        """
        Returns a list of detected errors:
        [{"original": ..., "suggestion": ..., "reason": ...}, ...]
        """
        raw = self._client.chat(system=self._system, user=text)
        return self._parse(raw)

    def correct(self, text: str) -> str:
        """Apply all suggested corrections and return the corrected text."""
        errors = self.detect(text)
        for e in errors:
            text = text.replace(e["original"], e["suggestion"], 1)
        return text

    def batch_detect(self, texts: list[str]) -> list[list[dict]]:
        return [self.detect(t) for t in texts]

    @staticmethod
    def _parse(raw: str) -> list[dict]:
        # strip markdown code fences if present
        raw = re.sub(r"```(?:json)?|```", "", raw).strip()
        try:
            result = json.loads(raw)
            if isinstance(result, list):
                return result
        except json.JSONDecodeError:
            pass
        return []
