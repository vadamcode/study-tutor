"""Builds system prompts from persona/*.md, prompts/*.md and skill files."""
from __future__ import annotations

from functools import lru_cache

from .config import ROOT


@lru_cache(maxsize=None)
def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8").strip()


def prompt(name: str, **kwargs) -> str:
    text = read(f"prompts/{name}.md")
    return text.format(**kwargs) if kwargs else text


def system_prompt(agent_prompt: str, skill_body: str | None = None, extra: str | None = None) -> str:
    """SOUL (identity + values) + the agent's role prompt + optional skill + dynamic context.

    Only SOUL.md is injected at runtime: the other persona files document the system for
    humans and would cost CPU-seconds of prompt processing on every call.
    """
    parts = [read("persona/SOUL.md"), agent_prompt]
    if skill_body:
        parts.append("## Active skill\n" + skill_body)
    if extra:
        parts.append(extra)
    return "\n\n".join(parts)
