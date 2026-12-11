"""Commit (verified writes), memory extraction and short-term memory compaction."""
from __future__ import annotations

import re
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage
from pydantic import BaseModel, Field

from .. import llm
from .. import observability as obs
from ..persona import prompt
from ..state import Runtime, TutorState, last_user_text

FIRST_PERSON = re.compile(r"\b(i|i'm|im|i've|my|me|mine|ben|benim|я|мне|мой|моя)\b", re.I)
LASTING = re.compile(r"\b(exam|test|deadline|goal|want|prefer|like|hate|struggl|confus|hard|level|year|grade|"
                     r"class|course|language|speak|always|never|weak|strong|sınav|экзамен)\w*", re.I)


class Fact(BaseModel):
    kind: Literal["goal", "preference", "struggle", "profile"]
    content: str


class Facts(BaseModel):
    facts: list[Fact] = Field(default_factory=list)


def make_commit(rt: Runtime):
    def commit(state: TutorState) -> dict:
        """Apply side effects only after verification, then publish the reply."""
        user = state.get("user_id", "default")
        draft = state.get("draft", "")
        v = state.get("verdict", {})
        if v.get("verdict") == "revise":  # still failing after the revision budget
            draft += "\n\n_(Note: my self-check wasn't fully satisfied with this answer. Please double-check it against your notes.)_"
        out: dict = {"messages": [AIMessage(content=draft, name="autumn")]}
        if state.get("new_quiz"):
            out["pending_quiz"] = state["new_quiz"]
        g = state.get("grade")
        if g and state.get("pending_quiz"):
            q = state["pending_quiz"]
            rt.store.record_score(user, q.get("topic", "general"), g["score"], q.get("question", ""), g.get("answer", ""))
            if g.get("misconception"):
                rt.store.upsert_fact(user, "struggle", f"{q.get('topic', '')}: {g['misconception']}", source="grader")
            out["pending_quiz"] = None
            levels = [m["level"] for m in rt.store.mastery(user)]
            obs.MASTERY.labels(user).set(sum(levels) / len(levels) if levels else 0)
        return out
    return commit


def make_memory_writer(rt: Runtime):
    def memory_writer(state: TutorState) -> dict:
        text = last_user_text(state)
        # Cheap gate: only spend an LLM call on messages that look like they say something
        # lasting about the learner. Most turns skip this entirely.
        if state.get("intent") == "answer" or len(text) < 15 or not (FIRST_PERSON.search(text) and LASTING.search(text)):
            return {}
        facts = llm.call_structured("memory", Facts, [SystemMessage(prompt("memory", message=text)),
                                                     HumanMessage("Extract facts.")], default=Facts())
        for f in facts.facts[:3]:
            if 5 < len(f.content) < 200:
                rt.store.upsert_fact(state.get("user_id", "default"), f.kind, f.content)
                obs.event("fact_saved", kind=f.kind, content=f.content)
        return {}
    return memory_writer


def summarize(rt: Runtime, previous: str, msgs: list) -> str:
    convo = "\n".join(f"{'Learner' if isinstance(m, HumanMessage) else 'Tutor'}: {str(m.content)[:600]}" for m in msgs)
    text, _ = llm.call_text("summarizer", [SystemMessage(prompt("summarizer", summary=previous or "none",
                                                                 conversation=convo)),
                                           HumanMessage("Write the summary.")])
    return text.strip()


def make_compact(rt: Runtime):
    def compact(state: TutorState) -> dict:
        """Keep the working context small: fold old messages into a rolling summary."""
        msgs = state.get("messages", [])
        if len(msgs) <= rt.settings.summarize_after:
            return {}
        old = msgs[: -rt.settings.history_window]
        summary = summarize(rt, state.get("summary", ""), old)
        rt.store.add_episode(state.get("user_id", "default"), state.get("thread_id", ""), summary)
        obs.event("compacted", removed=len(old))
        return {"summary": summary, "messages": [RemoveMessage(id=m.id) for m in old if m.id]}
    return compact
