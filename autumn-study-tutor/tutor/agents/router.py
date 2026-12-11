"""Router: hybrid routing. Cheap regex rules first, the fast LLM only when rules are unsure.

Also does *model routing*: complex explanations go to the strong tier, everything else
stays on the fast tier. That is the main cost lever on a CPU-only machine.
"""
from __future__ import annotations

import re
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from .. import llm, skills
from ..persona import prompt
from ..state import Runtime, TutorState, last_user_text

Intent = Literal["explain", "quiz", "answer", "plan", "progress", "chat"]


class Route(BaseModel):
    intent: Intent = "explain"
    topic: str = ""
    complexity: Literal["simple", "complex"] = "simple"
    skill: str = "none"


QUIZ = re.compile(r"\b(quiz|test me|practi[cs]e|ask me|another (one|question)|next question)\b")
PLAN = re.compile(r"\b(study plan|plan for|make a plan|schedule|what should i (study|learn|revise)|prepare for)\b")
PROGRESS = re.compile(r"\b(my progress|how am i doing|my scores?|my mastery|what have i learned)\b")
CHAT = re.compile(r"^(hi|hello|hey|thanks|thank you|thx|ok|okay|bye|good (morning|night|evening)|merhaba|selam|teşekkür\w*|привет|спасибо)\b")
NEW_REQUEST = re.compile(r"^(explain|what is|what are|why|how (do|does|can)|can you|tell me)\b")
COMPLEX = re.compile(r"\b(compare|difference|derive|prove|step by step|in detail|why does|how does|analy[sz]e|relationship)\b")


def topic_from(text: str) -> str:
    m = re.search(r"\b(?:on|about|in|for)\s+([\w\s\-']{2,40})", text.lower())
    return m.group(1).strip(" ?.!") if m else ""


def rule_route(text: str, pending: bool) -> Route | None:
    t = text.lower().strip()
    if pending and not (QUIZ.search(t) or PLAN.search(t) or PROGRESS.search(t) or NEW_REQUEST.search(t)):
        return Route(intent="answer", skill="answer-grading")
    if QUIZ.search(t):
        return Route(intent="quiz", topic=topic_from(t), skill="quiz-generation")
    if PLAN.search(t):
        return Route(intent="plan", topic=topic_from(t), skill="study-planning")
    if PROGRESS.search(t):
        return Route(intent="progress")
    if len(t) < 30 and CHAT.search(t):
        return Route(intent="chat")
    return None


def make_router(rt: Runtime):
    def router(state: TutorState) -> dict:
        text = last_user_text(state)
        pending = bool(state.get("pending_quiz"))
        route, source = rule_route(text, pending), "rule"
        if route is None:
            source = "llm"
            sys = prompt("router", skills=skills.catalog(), pending_quiz="yes" if pending else "no")
            route = llm.call_structured("router", Route, [SystemMessage(sys), HumanMessage(text)],
                                        default=Route(intent="explain", topic=topic_from(text)))
            if route.intent == "answer" and not pending:   # can't answer a question nobody asked
                route.intent = "explain"
            if COMPLEX.search(text.lower()) or len(text) > 300:
                route.complexity = "complex"
        if not route.topic and route.intent in ("quiz", "answer") and state.get("pending_quiz"):
            route.topic = state["pending_quiz"].get("topic", "")
        return {"intent": route.intent, "topic": route.topic.strip(), "complexity": route.complexity,
                "skill": route.skill, "route_source": source}
    return router
