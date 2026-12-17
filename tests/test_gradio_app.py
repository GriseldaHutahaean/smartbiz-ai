"""Stability and integration tests for the Milestone 5 Gradio app."""

from __future__ import annotations

import asyncio
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import gradio as gr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_core import AgentConfigurationError, AgentCore, MCPConnection  # noqa: E402
from app import (  # noqa: E402
    build_demo,
    clear_session,
    format_assistant_reply,
    handle_chat_submit,
    run_smartbiz_query,
)
from scripts.evaluate_agent import ScriptedModel  # noqa: E402


def test_build_demo_creates_gradio_blocks():
    app_demo = build_demo()
    assert isinstance(app_demo, gr.Blocks)


def test_empty_input_is_handled_safely():
    async def run() -> None:
        result = await run_smartbiz_query("   ")
        assert result["status"] == "invalid_input"
        assert "kosong" in result["answer"].lower()

        msg, history, state, status_md, citations_md, trace = await handle_chat_submit(
            "   ",
            [],
        )
        assert msg == ""
        assert history == []
        assert state["status"] == "invalid_input"
        assert "invalid_input" in status_md
        assert "Belum ada sitasi" in citations_md
        assert trace == []

    asyncio.run(run())


def test_configuration_error_is_handled_without_crash():
    class MissingKeyCore:
        def __init__(self) -> None:
            raise AgentConfigurationError("GEMINI_API_KEY belum dikonfigurasi.")

    async def run() -> None:
        result = await run_smartbiz_query(
            "Berapa stok Kopi Susu Gula Aren?",
            core_factory=MissingKeyCore,
        )
        assert result["status"] == "configuration_error"
        assert "GEMINI_API_KEY" in result["answer"]
        assert format_assistant_reply(result).startswith("[CONFIGURATION_ERROR]")

    asyncio.run(run())


def test_timeout_and_unexpected_exception_are_handled_safely():
    class SlowCore:
        async def run(self, query: str, mcp: Any) -> dict[str, Any]:
            await asyncio.sleep(0.2)
            return {}

    class BrokenCore:
        async def run(self, query: str, mcp: Any) -> dict[str, Any]:
            raise RuntimeError("Simulasi kegagalan koneksi")

    @asynccontextmanager
    async def fake_mcp():
        yield object()

    async def run() -> None:
        timeout_res = await run_smartbiz_query(
            "Cek stok",
            core_factory=SlowCore,
            mcp_context_factory=fake_mcp,
            timeout_seconds=0.01,
        )
        assert timeout_res["status"] == "timeout"

        error_res = await run_smartbiz_query(
            "Cek stok",
            core_factory=BrokenCore,
            mcp_context_factory=fake_mcp,
        )
        assert error_res["status"] == "error"
        assert "Simulasi kegagalan koneksi" in error_res["answer"]

    asyncio.run(run())


def test_gradio_backend_integration_with_real_mcp_and_rag():
    def scripted_core_factory() -> AgentCore:
        model = ScriptedModel([
            {
                "action": "call_tool",
                "tool_name": "get_product_stock",
                "arguments": {"product": "P001"},
            },
            {"action": "answer"},
        ])
        return AgentCore(model=model)

    async def run() -> None:
        result = await run_smartbiz_query(
            "Berapa stok Kopi Susu Gula Aren saat ini?",
            core_factory=scripted_core_factory,
            mcp_context_factory=MCPConnection,
        )
        assert result["status"] == "complete"
        assert result["sources"][0]["tool"] == "get_product_stock"

    asyncio.run(run())


def test_clear_session_resets_outputs():
    msg, history, state, status_md, citations_md, trace = clear_session()
    assert msg == ""
    assert history == []
    assert state == {}
    assert "Menunggu" in status_md
    assert "Belum ada sitasi" in citations_md
    assert trace == []