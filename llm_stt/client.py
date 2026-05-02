"""
Thin LLM client supporting OpenAI and Anthropic.
Provider is selected via the OPENAI_API_KEY or ANTHROPIC_API_KEY env var,
or passed explicitly.
"""
import os


def _load_prompt(name: str) -> str:
    base = os.path.join(os.path.dirname(__file__), "..", "prompts")
    path = os.path.join(base, f"{name}.txt")
    with open(path, encoding="utf-8") as f:
        return f.read().strip()


class LLMClient:
    def __init__(self, provider: str = "auto", model: str = None):
        """
        provider: "openai" | "anthropic" | "auto" (auto-detects from env)
        """
        if provider == "auto":
            if os.getenv("ANTHROPIC_API_KEY"):
                provider = "anthropic"
            elif os.getenv("OPENAI_API_KEY"):
                provider = "openai"
            else:
                raise EnvironmentError(
                    "Set ANTHROPIC_API_KEY or OPENAI_API_KEY environment variable."
                )
        self.provider = provider
        if provider == "anthropic":
            import anthropic
            self._client = anthropic.Anthropic()
            self.model = model or "claude-haiku-4-5-20251001"
        elif provider == "openai":
            import openai
            self._client = openai.OpenAI()
            self.model = model or "gpt-4o-mini"
        else:
            raise ValueError(f"Unknown provider: {provider}")

    def chat(self, system: str, user: str, max_tokens: int = 1024) -> str:
        if self.provider == "anthropic":
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            return resp.content[0].text
        else:
            resp = self._client.chat.completions.create(
                model=self.model,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            return resp.choices[0].message.content
