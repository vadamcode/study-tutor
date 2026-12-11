import mock_ollama


def test_real_client_against_mock_server(tmp_path, monkeypatch):
    srv, url = mock_ollama.start()
    monkeypatch.setenv("OLLAMA_BASE_URL", url)
    monkeypatch.setenv("TUTOR_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("METRICS_PORT", "0")
    from tutor import llm
    from tutor.app import TutorApp
    from tutor.config import load_settings
    llm.set_llm_factory(None)
    app = TutorApp(settings=load_settings(), serve_metrics=False)
    try:
        assert app.health()["models"] == {"qwen3.5:2b": True, "qwen3.5:4b": True, "phi4-mini": True}
        r = app.ask("Explain photosynthesis to me", "u", "t")
        assert r.intent == "explain" and "[S1]" in r.answer, r.answer
        q = app.ask("quiz me on photosynthesis", "u", "t")
        a = app.ask("from splitting water", "u", "t")
        assert "5/5" in a.answer, a.answer
        chats = [x for x in mock_ollama.REQUESTS if "messages" in x]
        router_req = next(x for x in chats if "ROUTER" in x["messages"][0]["content"])
        assert router_req["model"] == "qwen3.5:2b"
        assert isinstance(router_req.get("format"), dict)          # JSON-schema constrained decoding
        assert router_req.get("think") is False                    # thinking off on CPU
        assert router_req["options"]["num_ctx"] == 4096
        judge = next(x for x in chats if "VERIFIER" in x["messages"][0]["content"])
        assert judge["model"] == "phi4-mini" and "think" not in judge
        tutor_req = next(x for x in chats if "ROLE: TUTOR" in x["messages"][0]["content"])
        assert {t["function"]["name"] for t in tutor_req.get("tools", [])} >= {"calculator", "search_materials"}
    finally:
        srv.shutdown()
