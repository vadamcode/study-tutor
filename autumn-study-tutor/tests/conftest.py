import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("TUTOR_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("METRICS_PORT", "0")
    monkeypatch.setenv("TUTOR_VERIFY_MODE", "smart")
    from fakes import FakeChat, factory
    from tutor import llm
    from tutor.app import TutorApp
    from tutor.config import load_settings
    FakeChat.calls = []
    FakeChat.bad_first_draft = False
    llm.set_llm_factory(factory)
    yield TutorApp(settings=load_settings(), serve_metrics=False)
    llm.set_llm_factory(None)
