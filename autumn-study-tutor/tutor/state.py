"""Shared graph state (the blackboard all agents read and write) and runtime handles."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages

from .config import Settings


class TutorState(TypedDict, total=False):
    # persistent across turns (checkpointed per thread)
    messages: Annotated[list[AnyMessage], add_messages]
    user_id: str
    thread_id: str
    summary: str                 # rolling summary of older messages (short-term memory)
    pending_quiz: dict | None    # question waiting for the learner's answer
    # per turn
    intent: str
    topic: str
    complexity: str
    skill: str
    route_source: str            # rule | llm
    learner_context: str
    context: str                 # study-material excerpts with [S#] tags
    sources: list[str]
    producer: str                # which agent wrote the draft
    draft: str
    model: str
    new_quiz: dict | None        # set by quiz master, committed after verification
    grade: dict | None           # set by grader, committed after verification
    verdict: dict
    feedback: str                # verifier -> producer revision instructions
    revisions: int


PER_TURN_RESET: dict[str, Any] = dict(intent="", topic="", complexity="simple", skill="none", route_source="",
                                      learner_context="", context="", sources=[], producer="", draft="", model="",
                                      new_quiz=None, grade=None, verdict={}, feedback="", revisions=0)


@dataclass
class Runtime:
    settings: Settings
    store: Any   # MemoryStore
    kb: Any      # KnowledgeIndex


def last_user_text(state: TutorState) -> str:
    for m in reversed(state.get("messages", [])):
        if isinstance(m, HumanMessage):
            return m.content if isinstance(m.content, str) else str(m.content)
    return ""
