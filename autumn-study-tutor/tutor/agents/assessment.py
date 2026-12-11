"""Quiz master and grader. Neither writes to memory directly: they put a proposal in the
state, and the commit node writes it only after the verifier has passed it."""
from __future__ import annotations

from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from .. import llm, skills
from ..persona import prompt, system_prompt
from ..state import Runtime, TutorState, last_user_text


class QuizItem(BaseModel):
    question: str
    kind: Literal["short", "mcq"] = "short"
    options: list[str] = Field(default_factory=list)
    answer_key: str
    topic: str = ""


class Grade(BaseModel):
    score: int = Field(ge=0, le=5)
    correct: bool
    feedback: str
    misconception: str = ""


def render_quiz(q: QuizItem) -> str:
    text = f"**Quiz ({q.topic or 'practice'})**\n\n{q.question}"
    if q.kind == "mcq" and q.options:
        text += "\n\n" + "\n".join(f"{chr(65 + i)}) {o}" for i, o in enumerate(q.options[:5]))
    return text + "\n\n_Answer in your own words, or say \"skip\"._"


def make_quiz(rt: Runtime):
    def quiz(state: TutorState) -> dict:
        user, topic = state.get("user_id", "default"), state.get("topic", "") or "general"
        if not state.get("context"):
            return {"draft": f"I couldn't find anything about **{topic}** in your study materials yet. "
                             "Add your notes to the materials folder (or the Materials tab) and ask again, "
                             "or name another topic.", "producer": "quiz", "model": "none"}
        level = rt.store.topic_level(user, topic)
        role = prompt("quiz", mastery="new topic" if level is None else f"{level}/5",
                      recent="; ".join(rt.store.recent_questions(user, topic)) or "none")
        extra = state.get("learner_context", "") + "\n\n## Study material excerpts\n" + state["context"]
        if state.get("feedback"):
            extra += "\n\n## Reviewer feedback on your previous question (fix these)\n" + state["feedback"]
        msgs = [SystemMessage(system_prompt(role, skills.body_for("quiz-generation", "quiz"), extra)),
                HumanMessage(f"Write one quiz question about: {topic}")]
        item = llm.call_structured("quiz", QuizItem, msgs)
        item.topic = (item.topic or topic).lower()
        return {"draft": render_quiz(item), "new_quiz": item.model_dump(), "producer": "quiz",
                "model": rt.settings.model_for("quiz"), "topic": item.topic}
    return quiz


def make_grader(rt: Runtime):
    def grader(state: TutorState) -> dict:
        q = state.get("pending_quiz") or {}
        answer = last_user_text(state)
        if answer.strip().lower() in {"skip", "i don't know", "idk", "pass", "no idea", "bilmiyorum"}:
            g = Grade(score=0, correct=False, feedback="No problem, skipping is part of learning.")
        else:
            role = prompt("grader", question=q.get("question", ""), answer_key=q.get("answer_key", ""), answer=answer)
            extra = ""
            if state.get("feedback"):
                extra = "## Reviewer feedback on your previous grading (fix these)\n" + state["feedback"]
            msgs = [SystemMessage(system_prompt(role, skills.body_for("answer-grading", "grader"), extra)),
                    HumanMessage("Grade the answer.")]
            g = llm.call_structured("grader", Grade, msgs)
        g.correct = g.score >= 4
        mark = "✅" if g.correct else ("🟡" if g.score >= 2 else "❌")
        text = (f"{mark} **{g.score}/5**. {g.feedback}\n\n**Answer key:** {q.get('answer_key', '')}\n\n"
                "Say *quiz me* for another question, or ask me about anything that's unclear.")
        return {"draft": text, "grade": {**g.model_dump(), "answer": answer}, "producer": "grader",
                "model": rt.settings.model_for("grader"), "topic": q.get("topic", "")}
    return grader
