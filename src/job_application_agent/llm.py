"""LLM interface: Google Gemini (free tier) or a deterministic MockLLM.

MockLLM is a test double, not real AI output. It is labelled as such
everywhere it is used: in its class name and docstring, in the
drafting result metadata (llm_used), in CLI output, and in eval
reports. Tests and evals run with NO API key because of it.
"""

from __future__ import annotations

import os
import re
from typing import Protocol


class LLMClient(Protocol):
    is_mock: bool

    def generate(self, prompt: str) -> str:
        ...


def _parse_prompt(prompt: str) -> tuple[str, str, list[str]]:
    role = "this role"
    company = "your team"
    facts: list[str] = []
    in_facts = False
    for line in prompt.splitlines():
        stripped = line.strip()
        if stripped.startswith("ROLE:"):
            role = stripped.split(":", 1)[1].strip()
        elif stripped.startswith("COMPANY:"):
            company = stripped.split(":", 1)[1].strip()
        elif stripped.startswith("FACTS:"):
            in_facts = True
        elif in_facts and stripped.startswith("- "):
            facts.append(stripped[2:].strip())
        elif in_facts and stripped and not stripped.startswith("- "):
            in_facts = False
    return role, company, facts


class MockLLM:
    """Deterministic test double for the LLM. NOT real AI output.

    Builds a note only from the FACTS lines in the prompt, which the
    drafting step already grounded in profile.yaml. Use it for tests
    and evals. Never present its output as Gemini output.
    """

    is_mock = True
    label = "mock (test double - not real AI output)"

    def generate(self, prompt: str) -> str:
        role, company, facts = _parse_prompt(prompt)
        parts: list[str] = []
        parts.append(
            f"Dear {company} hiring team, I am applying for the {role} role. "
            "I am a B.Sc Artificial Intelligence and Machine Learning student at "
            "Islamic University of Science and Technology, Pulwama, and I build and "
            "ship working AI systems, not only coursework."
        )
        if facts:
            shown = facts
            parts.append("My relevant experience includes: " + "; ".join(shown) + ".")
        else:
            parts.append(
                "My background is in applied AI and machine learning, and I have "
                "shipped several working projects as public code and live demos."
            )
        parts.append(
            "I focus on work I can show: retrieval systems, evaluation harnesses, "
            "and image classification, each built end to end and deployed."
        )
        parts.append(
            "I would welcome the chance to discuss how my shipped projects fit "
            "this role. Thank you for your time and consideration. Yawar Nazir"
        )
        return " ".join(parts)


class GeminiLLM:
    """Google Gemini free tier, via google-generativeai.

    Requires GOOGLE_API_KEY in the environment. Raises a clear error
    when the key is missing or the package is not installed.
    """

    is_mock = False
    label = "gemini"

    def __init__(self, api_key: str | None = None, model: str = "gemini-1.5-flash"):
        self.api_key = api_key or os.environ.get("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Gemini needs GOOGLE_API_KEY. Set it in the environment or a .env file, "
                "or run with --llm mock."
            )
        try:
            import google.generativeai as genai
        except ImportError as exc:
            raise ImportError(
                "google-generativeai is not installed. Run pip install -r requirements.txt."
            ) from exc
        genai.configure(api_key=self.api_key)
        self._model = genai.GenerativeModel(model)

    def generate(self, prompt: str) -> str:
        response = self._model.generate_content(prompt)
        text = (response.text or "").strip()
        if not text:
            raise ValueError("Gemini returned an empty response")
        return text


def build_llm(kind: str, api_key: str | None = None) -> LLMClient:
    """Build an LLM client by name: 'mock' or 'gemini'."""
    kind = (kind or "mock").lower()
    if kind == "mock":
        return MockLLM()
    if kind == "gemini":
        return GeminiLLM(api_key=api_key)
    raise ValueError(f"Unknown LLM kind: {kind}. Use mock or gemini.")
