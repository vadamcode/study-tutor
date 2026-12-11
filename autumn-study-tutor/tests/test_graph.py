from fakes import FakeChat


def test_explain_flow_is_grounded_and_verified(app):
    r = app.ask("Explain photosynthesis to me", "u1", "t1")
    assert r.intent == "explain" and r.route_source == "llm"
    assert "[S1]" in r.answer and r.sources
    assert r.verdict["verdict"] == "pass" and r.verdict["stage"] == "judge"
    assert "router" in FakeChat.calls and "verifier" in FakeChat.calls


def test_quiz_then_answer_updates_mastery(app):
    q = app.ask("quiz me on photosynthesis", "u1", "t1")
    assert q.intent == "quiz" and "oxygen" in q.answer.lower()
    assert "splitting water" not in q.answer.lower()          # answer key stays hidden
    a = app.ask("it comes from splitting water", "u1", "t1")
    assert a.intent == "answer" and "5/5" in a.answer
    m = app.store.mastery("u1")
    assert m and m[0]["topic"] == "photosynthesis" and m[0]["last_score"] == 5


def test_wrong_answer_records_struggle(app):
    app.ask("quiz me on photosynthesis", "u2", "t")
    app.ask("from the carbon dioxide", "u2", "t")
    facts = app.store.current_facts("u2")
    assert any(f["kind"] == "struggle" for f in facts)


def test_verifier_sends_bad_draft_back_once(app):
    FakeChat.bad_first_draft = True
    r = app.ask("Explain photosynthesis please", "u3", "t")
    assert r.revisions == 1 and r.answer.startswith("Fixed")
    assert FakeChat.calls.count("tutor") == 2


def test_progress_needs_no_llm(app):
    FakeChat.calls.clear()
    r = app.ask("how am I doing?", "u4", "t")
    assert r.intent == "progress" and FakeChat.calls == []


def test_memory_and_plan(app):
    app.ask("I have a biology exam on 20 January and I struggle with the Calvin cycle", "u5", "t")
    assert any("exam" in f["content"].lower() for f in app.store.current_facts("u5"))
    r = app.ask("make a plan for my exam", "u5", "t")
    assert r.intent == "plan" and "25 min" in r.answer


def test_compaction_keeps_context_small(app):
    for i in range(9):
        app.ask(f"Explain photosynthesis part {i}", "u6", "t")
    snap = app.graph.get_state({"configurable": {"thread_id": "u6:t"}})
    assert len(snap.values["messages"]) <= app.settings.summarize_after
    assert snap.values.get("summary")


def test_tutor_tool_loop(app):
    FakeChat.use_tool = True
    try:
        r = app.ask("Explain what 6 times 7 is", "u7", "t")
    finally:
        FakeChat.use_tool = False
    assert "42" in r.answer
