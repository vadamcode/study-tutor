from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import yaml

from .config import ROOT


@dataclass
class Skill:
    name: str
    description: str
    body: str
    agents: list[str] = field(default_factory=list)


@lru_cache(maxsize=1)
def load_skills() -> dict[str, Skill]:
    skills = {}
    for path in sorted((ROOT / "skills").glob("*/SKILL.md")):
        text = path.read_text(encoding="utf-8")
        if not text.startswith("---"):
            continue
        _, front, body = text.split("---", 2)
        meta = yaml.safe_load(front)
        skills[meta["name"]] = Skill(meta["name"], meta["description"], body.strip(), meta.get("agents", []))
    return skills


def catalog() -> str:
    return "\n".join(f"- {s.name}: {s.description}" for s in load_skills().values())


def body_for(name: str | None, agent: str) -> str | None:
    """Skill text if `name` exists and is meant for `agent`; else the agent's default skill."""
    skills = load_skills()
    s = skills.get(name or "")
    if s and agent in s.agents:
        return s.body
    defaults = {"quiz": "quiz-generation", "grader": "answer-grading", "planner": "study-planning"}
    d = skills.get(defaults.get(agent, ""))
    return d.body if d else None
