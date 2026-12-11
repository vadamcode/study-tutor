"""Context nodes: load what we know about the learner, and navigate the study materials."""
from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from .. import llm
from .. import observability as obs
from ..memory.knowledge import Pick
from ..persona import prompt
from ..state import PER_TURN_RESET, Runtime, TutorState, last_user_text


def make_load_context(rt: Runtime):
    def load_context(state: TutorState) -> dict:
        user = state.get("user_id", "default")
        text = last_user_text(state)
        facts = {f["id"]: f for f in rt.store.search_facts(user, text, 3)}
        for f in rt.store.current_facts(user, 5):
            facts.setdefault(f["id"], f)
        lines = [f"- ({f['kind']}) {f['content']}" for f in facts.values()]
        due = rt.store.due_reviews(user)
        if due:
            lines.append("- reviews due: " + ", ".join(d["topic"] for d in due[:5]))
        eps = rt.store.recent_episodes(user, 1, exclude_thread=state.get("thread_id"))
        if eps:
            lines.append(f"- last session: {eps[0]['summary'][:300]}")
        ctx = "## What you know about the learner\n" + "\n".join(lines) if lines else ""
        return {**PER_TURN_RESET, "learner_context": ctx}
    return load_context


def make_retrieve(rt: Runtime):
    def navigator(question: str, outline: str, k: int) -> Pick:
        msgs = [SystemMessage(prompt("navigator", question=question, outline=outline, k=k)),
                HumanMessage("Pick the sections.")]
        return llm.call_structured("navigator", Pick, msgs, default=Pick())

    def retrieve(state: TutorState) -> dict:
        text = last_user_text(state)
        topic = state.get("topic", "")
        if state.get("intent") == "quiz":
            if not topic:  # quiz on the most overdue topic, else whatever the materials start with
                due = rt.store.due_reviews(state.get("user_id", "default"))
                topic = due[0]["topic"] if due else (rt.kb.topics(3) or [""])[-1]
            query = topic
        else:
            query = f"{text} {topic}".strip()
        nav = navigator if rt.settings.navigator == "llm" else None
        ctx, sources = rt.kb.retrieve(query, k=2, navigator=nav, char_budget=rt.settings.context_char_budget)
        obs.RETRIEVAL_HITS.observe(len(sources))
        return {"context": ctx, "sources": sources, "topic": topic}
    return retrieve
