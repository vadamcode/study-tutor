"""Verifier: the validation layer every draft passes before the learner sees it.

Stage 1, rule checks (free): empty / too long / leaked chain-of-thought / citations that
don't exist / a quiz that reveals its own answer / grade that contradicts its score.
Stage 2, LLM-as-a-judge (judge tier = a different model family than the writer, to avoid
self-preference bias): grounded? correct? pedagogically sound?
On failure the draft goes back to its producer once with concrete fix instructions.
"""
from __future__ import annotations

import re

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from .. import llm
from .. import observability as obs
from ..persona import prompt
from ..state import Runtime, TutorState, last_user_text


class Verdict(BaseModel):
    verdict: str = "pass"   # pass | revise
    grounded: bool = True
    correct: bool = True
    pedagogical: bool = True
    issues: str = ""


def _norm(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


def rule_checks(state: TutorState) -> list[str]:
    draft, producer = state.get("draft", ""), state.get("producer", "")
    issues = []
    if not draft.strip():
        issues.append("The reply is empty.")
    if len(draft) > 3000:
        issues.append("Too long: keep it under ~250 words.")
    if "<think>" in draft:
        issues.append("Remove internal reasoning tags.")
    n_sources = len(state.get("sources", []))
    for n in set(re.findall(r"\[S(\d+)\]", draft)):
        if int(n) > n_sources:
            issues.append(f"Citation [S{n}] does not exist; only cite the excerpts provided.")
    quiz = state.get("new_quiz")
    if producer == "quiz" and quiz:
        key = _norm(quiz.get("answer_key", "").split(".")[0])
        q = _norm(quiz.get("question", ""))
        if len(key) > 12 and key in q:
            issues.append("The question gives away its own answer; rephrase it.")
        if quiz.get("kind") == "mcq" and len(quiz.get("options", [])) < 3:
            issues.append("A multiple-choice question needs 3-4 options.")
    grade = state.get("grade")
    if producer == "grader" and grade and grade.get("score", 0) >= 4 and grade.get("misconception"):
        if len(grade["misconception"]) > 40:
            issues.append("A score of 4-5 conflicts with a major misconception; make score and feedback consistent.")
    return issues


def needs_judge(state: TutorState, mode: str) -> bool:
    if mode == "off" or state.get("producer") in ("progress",) or state.get("model") == "none":
        return False
    if mode == "always":
        return True
    # smart: judge content that can be factually wrong; skip small talk and plans
    return state.get("producer") in ("tutor", "quiz", "grader") and state.get("intent") != "chat"


def make_verifier(rt: Runtime):
    def verifier(state: TutorState) -> dict:
        issues = rule_checks(state)
        stage = "rules"
        verdict = Verdict(verdict="revise" if issues else "pass", issues=" ".join(issues))
        if not issues and needs_judge(state, rt.settings.verify_mode):
            stage = "judge"
            draft = state.get("draft", "")
            if state.get("new_quiz"):
                draft += f"\n(hidden answer key: {state['new_quiz'].get('answer_key', '')})"
            sys = prompt("verifier", question=last_user_text(state),
                         context=state.get("context") or "(no excerpts: general knowledge only)", draft=draft)
            verdict = llm.call_structured("verifier", Verdict, [SystemMessage(sys), HumanMessage("Verify the draft.")],
                                          default=Verdict(verdict="pass", issues="judge unavailable"))
            if verdict.verdict not in ("pass", "revise"):
                verdict.verdict = "pass" if (verdict.grounded and verdict.correct) else "revise"
        obs.VERDICTS.labels(verdict.verdict, stage).inc()
        obs.event("verdict", producer=state.get("producer"), stage=stage, **verdict.model_dump())
        send_back = verdict.verdict == "revise" and state.get("revisions", 0) < rt.settings.max_revisions
        out = {"verdict": {**verdict.model_dump(), "stage": stage, "send_back": send_back}}
        if send_back:
            obs.REVISIONS.labels(state.get("producer", "?")).inc()
            out.update(feedback=verdict.issues or "Improve accuracy and clarity.",
                       revisions=state.get("revisions", 0) + 1)
        return out
    return verifier


def after_verify(state: TutorState) -> str:
    """Send the draft back to the agent that wrote it, or move on to commit."""
    if state.get("verdict", {}).get("send_back"):
        return state.get("producer", "tutor")
    return "commit"
