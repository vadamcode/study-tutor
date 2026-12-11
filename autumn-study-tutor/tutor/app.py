"""TutorApp: the one entry point used by the CLI, the web UI and the evals."""
from __future__ import annotations

import sqlite3
import time
import uuid
from dataclasses import dataclass, field

import httpx
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from . import llm
from . import observability as obs
from .agents.memory_keeper import summarize
from .config import Settings, get_settings
from .graph import build_graph
from .memory.knowledge import KnowledgeIndex
from .memory.store import MemoryStore
from .state import Runtime


@dataclass
class TurnResult:
    answer: str
    intent: str
    route_source: str
    model: str
    verdict: dict
    sources: list[str] = field(default_factory=list)
    revisions: int = 0
    seconds: float = 0.0
    topic: str = ""


class TutorApp:
    def __init__(self, settings: Settings | None = None, serve_metrics: bool = True, data_dir=None):
        self.settings = settings or get_settings()
        if data_dir is not None:
            self.settings.data_dir = data_dir
        obs.setup(self.settings, serve_metrics=serve_metrics)
        llm.configure(self.settings)
        d = self.settings.data_dir
        self.store = MemoryStore(d / "memory.sqlite")
        self.kb = KnowledgeIndex(d / "knowledge.sqlite")
        if self.kb.stats()["nodes"] == 0 and self.settings.materials_dir.exists():
            self.kb.ingest_path(self.settings.materials_dir)
        self._conn = sqlite3.connect(str(d / "checkpoints.sqlite"), check_same_thread=False)
        self.rt = Runtime(self.settings, self.store, self.kb)
        self.graph = build_graph(self.rt).compile(checkpointer=SqliteSaver(self._conn))

    def ask(self, text: str, user_id: str = "default", thread_id: str = "main") -> TurnResult:
        start = time.perf_counter()
        config = {"configurable": {"thread_id": f"{user_id}:{thread_id}"},
                  "recursion_limit": 30, "metadata": {"user_id": user_id}}
        try:
            state = self.graph.invoke({"messages": [HumanMessage(text)], "user_id": user_id,
                                       "thread_id": thread_id}, config)
        except Exception as e:
            obs.ERRORS.labels("graph").inc()
            obs.log.exception("turn_failed")
            hint = " Is Ollama running? Try `python -m tutor doctor`." if "connect" in str(e).lower() else ""
            return TurnResult(f"Sorry, something went wrong: {e}.{hint}", "error", "", "", {}, seconds=time.perf_counter() - start)
        seconds = time.perf_counter() - start
        intent = state.get("intent", "")
        obs.TURNS.labels(intent, state.get("route_source", "")).inc()
        obs.TURN_LATENCY.labels(intent).observe(seconds)
        obs.event("turn", user=user_id, intent=intent, seconds=round(seconds, 2), model=state.get("model"),
                  verdict=state.get("verdict", {}).get("verdict"), revisions=state.get("revisions", 0))
        return TurnResult(state["messages"][-1].content, intent, state.get("route_source", ""), state.get("model", ""),
                          state.get("verdict", {}), state.get("sources", []), state.get("revisions", 0), seconds,
                          state.get("topic", ""))

    def end_session(self, user_id: str = "default", thread_id: str = "main") -> str:
        """Write an episode summary for long-term memory."""
        snap = self.graph.get_state({"configurable": {"thread_id": f"{user_id}:{thread_id}"}})
        msgs = snap.values.get("messages", []) if snap else []
        if len(msgs) < 2:
            return ""
        summary = summarize(self.rt, snap.values.get("summary", ""), msgs[-12:])
        self.store.add_episode(user_id, thread_id, summary)
        return summary

    @staticmethod
    def new_thread() -> str:
        return uuid.uuid4().hex[:8]

    def feedback(self, rating: str) -> None:
        obs.FEEDBACK.labels(rating).inc()
        obs.event("feedback", rating=rating)

    def health(self) -> dict:
        """Is Ollama up, and are the configured models pulled?"""
        needed = sorted({t.model for t in self.settings.tiers.values()})
        try:
            r = httpx.get(f"{self.settings.ollama_base_url}/api/tags", timeout=5)
            r.raise_for_status()
            have = {m["name"] for m in r.json().get("models", [])}
            have |= {n.removesuffix(":latest") for n in have}
            obs.OLLAMA_UP.set(1)
            return {"ollama": True, "url": self.settings.ollama_base_url,
                    "models": {m: (m in have) for m in needed}, "knowledge": self.kb.stats()}
        except Exception as e:
            obs.OLLAMA_UP.set(0)
            return {"ollama": False, "url": self.settings.ollama_base_url, "error": str(e),
                    "models": {m: False for m in needed}, "knowledge": self.kb.stats()}
