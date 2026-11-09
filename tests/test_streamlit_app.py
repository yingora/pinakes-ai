import importlib
from pathlib import Path

import pytest


def test_entry_point_import_does_not_start_streamlit(monkeypatch) -> None:
    import pinakes.web

    calls: list[str] = []
    monkeypatch.setattr(pinakes.web, "run_app", lambda: calls.append("run"))

    module = importlib.import_module("streamlit_app")

    assert calls == []
    assert callable(module.main)


def test_entry_point_main_delegates_to_web_app(monkeypatch) -> None:
    module = importlib.import_module("streamlit_app")
    calls: list[str] = []
    monkeypatch.setattr(module, "run_app", lambda: calls.append("run"))

    module.main()

    assert calls == ["run"]


def test_streamlit_app_smoke_renders_without_a_server() -> None:
    testing = pytest.importorskip("streamlit.testing.v1")

    app = testing.AppTest.from_file(
        Path(__file__).resolve().parents[1] / "streamlit_app.py",
        default_timeout=15,
    ).run()

    assert list(app.exception) == []
    assert [title.value for title in app.title] == ["Pinakes AI"]
    assert len(app.chat_input) == 1
    assert len(app.text_input) == 0
    assert len(app.number_input) == 0
    assert list(app.radio[0].options) == ["Ask", "Admin / Setup"]
