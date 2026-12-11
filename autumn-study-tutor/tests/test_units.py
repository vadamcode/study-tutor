import pytest

from tutor.agents.router import rule_route
from tutor.memory.knowledge import KnowledgeIndex
from tutor.memory.store import MemoryStore
from tutor.tools import safe_calc
from tutor.config import ROOT


def test_calculator():
    assert safe_calc("(3.5*2)^2/7") == "7.0"
    with pytest.raises(ValueError):
        safe_calc("__import__('os').system('x')")


def test_sm2_schedule(tmp_path):
    s = MemoryStore(tmp_path / "m.sqlite")
    r1 = s.record_score("u", "Loops", 5)
    r2 = s.record_score("u", "loops", 5)
    assert (r1["interval_days"], r2["interval_days"]) == (1, 6)
    r3 = s.record_score("u", "loops", 1)
    assert r3["interval_days"] < 1 and r3["easiness"] < r2["easiness"]
    assert s.mastery("u")[0]["topic"] == "loops"


def test_facts_are_superseded_not_deleted(tmp_path):
    s = MemoryStore(tmp_path / "m.sqlite")
    s.upsert_fact("u", "goal", "Biology exam on 20 January")
    s.upsert_fact("u", "goal", "Biology exam moved to 27 January")
    current = s.current_facts("u")
    assert [f["content"] for f in current] == ["Biology exam moved to 27 January"]
    assert len(s.fact_history("u")) == 2
    assert s.search_facts("u", "when is my exam")[0]["content"].endswith("27 January")


def test_knowledge_tree_and_retrieval(tmp_path):
    kb = KnowledgeIndex(tmp_path / "k.sqlite")
    kb.ingest_path(ROOT / "materials")
    ctx, sources = kb.retrieve("where does the oxygen in photosynthesis come from", k=2)
    assert "[S1]" in ctx and "biology_photosynthesis.md" in sources[0]
    assert any("water" in c.text.lower() for c in kb.shortlist("oxygen photosynthesis water"))
    # tree paths keep the hierarchy (PageIndex-style)
    assert any(" > " in c.path for c in kb.shortlist("for loops iterate"))


@pytest.mark.parametrize("text,pending,intent", [
    ("quiz me on loops", False, "quiz"),
    ("make a plan for my exam", False, "plan"),
    ("how am I doing?", False, "progress"),
    ("thanks!", False, "chat"),
    ("it comes from water", True, "answer"),
    ("explain the calvin cycle", True, None),   # new request overrides pending quiz -> LLM decides
    ("explain the calvin cycle", False, None),
])
def test_rule_router(text, pending, intent):
    r = rule_route(text, pending)
    assert (r.intent if r else None) == intent
