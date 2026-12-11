"""Planner (LLM, fast tier) and progress report (no LLM at all: cheapest possible path)."""
from __future__ import annotations

from datetime import date

from langchain_core.messages import HumanMessage, SystemMessage

from .. import llm, skills
from ..persona import prompt, system_prompt
from ..state import Runtime, TutorState, last_user_text


def make_planner(rt: Runtime):
    def planner(state: TutorState) -> dict:
        user = state.get("user_id", "default")
        facts = rt.store.current_facts(user, 8)
        mastery = rt.store.mastery(user)
        role = prompt("planner",
                      facts="; ".join(f["content"] for f in facts) or "none yet",
                      mastery="; ".join(f"{m['topic']} {m['level']}/5 (review {m['due'][:10]})" for m in mastery) or "no quizzes yet",
                      due=", ".join(m["topic"] for m in rt.store.due_reviews(user)) or "none",
                      topics=", ".join(rt.kb.topics(15)) or "no materials yet",
                      today=date.today().isoformat())
        extra = f"## Reviewer feedback (fix these)\n{state['feedback']}" if state.get("feedback") else None
        msgs = [SystemMessage(system_prompt(role, skills.body_for("study-planning", "planner"), extra)),
                HumanMessage(last_user_text(state))]
        text, model = llm.call_text("planner", msgs)
        return {"draft": text, "producer": "planner", "model": model}
    return planner


def make_progress(rt: Runtime):
    def progress(state: TutorState) -> dict:
        user = state.get("user_id", "default")
        m = rt.store.mastery(user)
        if not m:
            return {"draft": "We haven't done any quizzes yet, so I have no scores for you. Say *quiz me on <topic>* to start!",
                    "producer": "progress", "model": "none"}
        rows = "\n".join(f"| {x['topic']} | {x['level']}/5 | {x['reps']} | {x['due'][:10]} |" for x in m)
        due = rt.store.due_reviews(user)
        tail = f"\n\nDue for review now: **{', '.join(d['topic'] for d in due)}**." if due else "\n\nNothing is due right now."
        return {"draft": f"| Topic | Level | Streak | Next review |\n|---|---|---|---|\n{rows}{tail}",
                "producer": "progress", "model": "none"}
    return progress
