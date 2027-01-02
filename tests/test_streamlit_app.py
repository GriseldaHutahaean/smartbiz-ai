"""Smoke and adapter tests for the Streamlit chat entry point."""
from __future__ import annotations

import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent_core import GeminiModel  # noqa: E402


def test_streamlit_app_loads_chat_and_session_history():
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
    assert not app.exception
    assert app.get("chat_input")
    assert app.session_state["chats"]
    assert app.session_state["active_chat_id"] in app.session_state["chats"]


def test_gemini_answer_stream_yields_sdk_chunks_as_they_arrive():
    class FakeModels:
        def __init__(self):
            self.call = None

        def generate_content_stream(self, **kwargs):
            self.call = kwargs
            return iter([
                SimpleNamespace(text="SmartBiz AI merupakan sistem "),
                SimpleNamespace(text="kecerdasan buatan."),
            ])

    async def collect(stream):
        return [part async for part in stream]

    models = FakeModels()
    model = GeminiModel.__new__(GeminiModel)
    model._client = SimpleNamespace(models=models)
    chunks = asyncio.run(collect(model.stream_answer("Apa itu SmartBiz AI?", [])))

    assert chunks == ["SmartBiz AI merupakan sistem ", "kecerdasan buatan."]
    assert models.call["model"]
