from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .agents.assessment import make_grader, make_quiz
from .agents.context import make_load_context, make_retrieve
from .agents.memory_keeper import make_commit, make_compact, make_memory_writer
from .agents.planning import make_planner, make_progress
from .agents.router import make_router
from .agents.teacher import make_tutor
from .agents.verifier import after_verify, make_verifier
from .state import Runtime, TutorState


def after_router(state: TutorState) -> str:
    return {"explain": "retrieve", "quiz": "retrieve", "chat": "tutor", "answer": "grader",
            "plan": "planner", "progress": "progress"}.get(state.get("intent", "explain"), "retrieve")


def after_retrieve(state: TutorState) -> str:
    return "quiz" if state.get("intent") == "quiz" else "tutor"


def build_graph(rt: Runtime) -> StateGraph:
    g = StateGraph(TutorState)
    g.add_node("load_context", make_load_context(rt))
    g.add_node("router", make_router(rt))
    g.add_node("retrieve", make_retrieve(rt))
    g.add_node("tutor", make_tutor(rt))
    g.add_node("quiz", make_quiz(rt))
    g.add_node("grader", make_grader(rt))
    g.add_node("planner", make_planner(rt))
    g.add_node("progress", make_progress(rt))
    g.add_node("verifier", make_verifier(rt))
    g.add_node("commit", make_commit(rt))
    g.add_node("memory", make_memory_writer(rt))
    g.add_node("compact", make_compact(rt))

    g.add_edge(START, "load_context")
    g.add_edge("load_context", "router")
    g.add_conditional_edges("router", after_router, ["retrieve", "tutor", "grader", "planner", "progress"])
    g.add_conditional_edges("retrieve", after_retrieve, ["tutor", "quiz"])
    for producer in ("tutor", "quiz", "grader", "planner", "progress"):
        g.add_edge(producer, "verifier")
    g.add_conditional_edges("verifier", after_verify, ["tutor", "quiz", "grader", "planner", "progress", "commit"])
    g.add_edge("commit", "memory")
    g.add_edge("memory", "compact")
    g.add_edge("compact", END)
    return g
