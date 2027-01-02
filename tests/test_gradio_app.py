"""Stability, streaming, transparency, and integration tests for the Milestone 5 Gradio app."""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import gradio as gr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_core import AgentConfigurationError, AgentCore  # noqa: E402
from app import (  # noqa: E402
    SUGGESTED_QUESTIONS,
    build_citation_choices,
    build_demo,
    clear_session,
    connected_mcp,
    format_assistant_reply,
    format_mcp_status_summary,
    format_react_trace_summary,
    handle_chat_submit,
    inspect_citation,
    run_smartbiz_query,
    stream_chat_response,
    stream_smartbiz_query,
)
from rag_pipeline import RAGPipeline  # noqa: E402
from scripts.evaluate_agent import ScriptedModel  # noqa: E402


async def _collect_frames(async_iter: Any) -> list[Any]:
    return [frame async for frame in async_iter]


def test_activity_is_visible_while_tool_pending_and_never_renders_model_text():
    async def run():
        release = asyncio.Event()

        async def pending(query, **kwargs):
            yield {"type": "decision", "iteration": 1, "action": "call_tool",
                   "thought": "PRIVATE_SENTINEL", "arguments": {"token": "SECRET_SENTINEL"}}
            await release.wait()
            yield {"type": "result", "result": {"status": "complete", "answer": "Selesai.",
                                                "trace": [], "sources": [], "citations": []}}

        stream = stream_chat_response("Cek stok", [], query_stream_fn=pending)
        first = await anext(stream)
        live = await anext(stream)
        assert "Permintaan diterima" in first[7]
        assert "Memilih eksekusi MCP" in live[7]
        assert live[2] == {} and live[1][-1] == first[1][-1]
        assert "SENTINEL" not in str(live)
        release.set()
        final = (await _collect_frames(stream))[-1]
        assert live[7] in final[7] and final[7] == final[2]["activity_markdown"]
        assert final[1][-1]["content"] == "Selesai."

    asyncio.run(run())


def test_build_demo_creates_gradio_blocks_and_exposes_components():
    app_demo = build_demo()
    assert isinstance(app_demo, gr.Blocks)
    components = getattr(app_demo, "smartbiz_components", None)
    assert isinstance(components, dict)
    expected_keys = {
        "msg_input",
        "chatbot",
        "send_btn",
        "clear_btn",
        "last_result_state",
        "status_panel",
        "citations_panel",
        "citation_selector",
        "citation_detail_panel",
        "trace_summary_panel",
        "trace_panel",
        "outputs",
        "workspace_sidebar",
        "sidebar_toggle",
    }
    assert expected_keys <= set(components.keys())
    assert len(components["outputs"]) == 9


def test_sidebar_toggle_collapses_and_restores_navigation():
    app_demo = build_demo()
    components = app_demo.smartbiz_components
    callback = next(
        function.fn
        for function in app_demo.fns.values()
        if any(
            target_id == components["sidebar_toggle"]._id and event == "click"
            for target_id, event in function.targets
        )
    )

    collapsed, sidebar_update, button_label = callback(False)
    assert collapsed is True
    assert sidebar_update["visible"] is False
    assert button_label == "Show sidebar"

    expanded, sidebar_update, button_label = callback(collapsed)
    assert expanded is False
    assert sidebar_update["visible"] is True
    assert button_label == "Collapse sidebar"


def test_suggested_question_callbacks_match_their_labels_and_queries():
    app_demo = build_demo()
    components = app_demo.smartbiz_components
    assert components["suggestion_queries"] == {
        key: query for key, _, query in SUGGESTED_QUESTIONS
    }

    for key, _, expected_query in SUGGESTED_QUESTIONS:
        button = components["suggestion_buttons"][key]
        callback = next(
            function.fn
            for function in app_demo.fns.values()
            if any(
                target_id == button._id and event == "click"
                for target_id, event in function.targets
            )
        )
        assert callback() == expected_query


def test_suggested_query_shown_in_chat_is_exactly_the_agent_query():
    async def run() -> None:
        expected_query = next(
            query for key, _, query in SUGGESTED_QUESTIONS if key == "sop"
        )
        received_queries: list[str] = []
        received_histories: list[list[dict[str, str]] | None] = []

        async def fake_query_stream(
            query: str,
            *,
            conversation_history: list[dict[str, str]] | None = None,
        ):
            received_queries.append(query)
            received_histories.append(conversation_history)
            yield {
                "type": "result",
                "result": {
                    "status": "complete",
                    "answer": "Prosedur tersedia pada sumber yang terverifikasi.",
                    "citations": [],
                    "sources": [],
                    "trace": [],
                    "metrics": {},
                },
            }

        frames = await _collect_frames(
            stream_chat_response(
                expected_query,
                [
                    {"role": "user", "content": "Berapa harga Kopi Susu Gula Aren?"},
                    {"role": "assistant", "content": "Harganya Rp15.000."},
                ],
                query_stream_fn=fake_query_stream,
                chunk_delay_seconds=0,
            )
        )
        final_history = frames[-1][1]
        assert received_queries == [expected_query]
        assert received_histories == [[
            {"role": "user", "content": "Berapa harga Kopi Susu Gula Aren?"},
            {"role": "assistant", "content": "Harganya Rp15.000."},
        ]]
        assert final_history[-2] == {
            "role": "user",
            "content": expected_query,
        }

    asyncio.run(run())


def test_transparency_summary_includes_actual_mcp_observation_and_latency():
    summary = format_mcp_status_summary(
        {
            "status": "complete",
            "metrics": {"latency_ms": 24.5, "tool_calls": 1},
            "sources": [
                {
                    "tool": "get_product_price",
                    "source": "data/smartbiz_json/products.json",
                }
            ],
            "trace": [
                {
                    "action": "call_tool",
                    "tool": "get_product_price",
                    "status": "ok",
                    "latency_ms": 4.2,
                    "observation": {
                        "selling_price_idr": 25000,
                        "source": "data/smartbiz_json/products.json",
                    },
                }
            ],
        }
    )
    assert "`get_product_price` -> `ok` (4 ms)" in summary
    assert '"selling_price_idr": 25000' in summary
    assert "data/smartbiz_json/products.json" in summary


def test_assistant_presentation_formats_money_but_preserves_stock_units():
    assert format_assistant_reply(
        {
            "status": "complete",
            "answer": "Harga jual 25000; stok saat ini 14 unit.",
        }
    ) == "Harga jual Rp25.000; stok saat ini 14 unit."


def test_empty_input_is_handled_safely():
    async def run() -> None:
        result = await run_smartbiz_query("   ")
        assert result["status"] == "invalid_input"
        assert "kosong" in result["answer"].lower()

        stream_events = await _collect_frames(stream_smartbiz_query("   "))
        assert len(stream_events) == 1
        assert stream_events[0]["type"] == "result"
        assert stream_events[0]["result"]["status"] == "invalid_input"

        frames = await _collect_frames(handle_chat_submit("   ", []))
        assert len(frames) == 1
        (
            msg,
            history,
            state,
            status_md,
            citations_md,
            selector_update,
            detail_md,
            trace_md,
            trace_json,
        ) = frames[0]
        assert msg == ""
        assert history == []
        assert state["status"] == "invalid_input"
        assert "invalid_input" in status_md
        assert "Belum ada sitasi" in citations_md
        assert selector_update["choices"] == []
        assert "Pilih sitasi" in detail_md
        assert "Belum ada jejak" in trace_md
        assert trace_json == []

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

        events = await _collect_frames(
            stream_smartbiz_query(
                "Berapa stok Kopi Susu Gula Aren?",
                core_factory=MissingKeyCore,
            )
        )
        assert events[-1]["result"]["status"] == "configuration_error"

    asyncio.run(run())


def test_timeout_and_unexpected_exception_are_handled_safely():
    class SlowCore:
        async def run(self, query: str, mcp: Any) -> dict[str, Any]:
            await asyncio.sleep(0.2)
            return {}

    class SlowStreamingCore:
        async def stream_run(self, query: str, mcp: Any):
            yield {"type": "stage", "stage": "thinking", "message": "Mulai..."}
            await asyncio.sleep(0.2)
            yield {"type": "result", "result": {}}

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

        stream_timeout_events = await _collect_frames(
            stream_smartbiz_query(
                "Cek stok",
                core_factory=SlowStreamingCore,
                mcp_context_factory=fake_mcp,
                timeout_seconds=0.02,
            )
        )
        assert stream_timeout_events[-1]["result"]["status"] == "timeout"

        error_res = await run_smartbiz_query(
            "Cek stok",
            core_factory=BrokenCore,
            mcp_context_factory=fake_mcp,
        )
        assert error_res["status"] == "error"
        assert "Simulasi kegagalan koneksi" not in error_res["answer"]
        assert "coba kembali" in error_res["answer"]

    asyncio.run(run())


def test_streaming_mcp_only_with_real_mcp_and_actual_status():
    def scripted_core_factory() -> AgentCore:
        model = ScriptedModel(
            [
                {
                    "action": "call_tool",
                    "decision_summary": "Memeriksa stok Kopi Susu Gula Aren lewat MCP.",
                    "tool_name": "get_product_stock",
                    "arguments": {"product": "P001"},
                },
                {"action": "answer"},
            ],
            answer="Stok Kopi Susu Gula Aren saat ini adalah 14 unit berdasarkan data operasional SmartBiz.",
        )
        return AgentCore(model=model, rag=object())

    async def run() -> None:
        frames = await _collect_frames(
            stream_chat_response(
                "Berapa stok Kopi Susu Gula Aren saat ini?",
                [],
                query_stream_fn=lambda q, **kwargs: stream_smartbiz_query(
                    q,
                    conversation_history=kwargs.get("conversation_history"),
                    core_factory=scripted_core_factory,
                    mcp_context_factory=connected_mcp,
                ),
                chunk_delay_seconds=0.0,
            )
        )
        assert len(frames) >= 4
        final_frame = frames[-1]
        (
            msg,
            history,
            state,
            status_md,
            citations_md,
            selector_update,
            detail_md,
            trace_md,
            trace_json,
        ) = final_frame
        assert msg == ""
        assert history[0]["role"] == "user"
        assert history[-1]["role"] == "assistant"
        assert "14 unit" in history[-1]["content"]
        assert state["status"] == "complete"
        assert state["sources"][0]["tool"] == "get_product_stock"
        assert "eksekusi tool aktif" in status_md
        assert "`get_product_stock` -> `ok`" in status_md
        assert "Belum ada sitasi dokumen RAG" in citations_md
        assert selector_update["choices"] == []
        assert "Belum ada sitasi RAG" in detail_md
        assert "get_product_stock" in trace_md
        assert "Evidence dan referensi tersedia" in trace_md
        assert "decision_summary" not in trace_md
        assert "thought" not in trace_md.lower()
        assert any(step.get("tool") == "get_product_stock" for step in trace_json)
        assert all("arguments" not in step and "observation" not in step for step in trace_json)

    asyncio.run(run())


def test_streaming_rag_only_and_interactive_citations_with_real_chroma():
    def scripted_core_factory() -> AgentCore:
        model = ScriptedModel(
            [
                {
                    "action": "retrieve",
                    "decision_summary": "Mencari prosedur pencatatan transaksi keuangan di knowledge base.",
                    "retrieval_query": "Bagaimana prosedur pencatatan transaksi keuangan usaha kecil?",
                },
                {"action": "answer"},
            ],
            answer=(
                "Berdasarkan pedoman SIAPIK dan SOP pencatatan keuangan, setiap transaksi "
                "penerimaan dan pengeluaran dicatat secara kronologis dengan bukti transaksi."
            ),
        )
        return AgentCore(model=model, rag=RAGPipeline())

    async def run() -> None:
        frames = await _collect_frames(
            stream_chat_response(
                "Bagaimana prosedur pencatatan transaksi keuangan usaha kecil?",
                [],
                query_stream_fn=lambda q, **kwargs: stream_smartbiz_query(
                    q,
                    conversation_history=kwargs.get("conversation_history"),
                    core_factory=scripted_core_factory,
                    mcp_context_factory=connected_mcp,
                ),
                chunk_delay_seconds=0.0,
            )
        )
        assert len(frames) >= 4
        # Ensure answer streamed progressively across chunks before final frame.
        assistant_snapshots = [frame[1][-1]["content"] for frame in frames]
        assert any("Berdasarkan pedoman" in snap for snap in assistant_snapshots[:-1])

        _, history, state, status_md, citations_md, selector_update, detail_md, trace_md, _ = frames[-1]
        assert state["status"] == "complete", f"Unexpected state: {state}"
        assert state["citations"]
        assert "tidak ada tool MCP yang dipanggil" in status_md
        assert "chunk_" in citations_md
        assert len(selector_update["choices"]) == len(state["citations"])
        assert selector_update["value"] == selector_update["choices"][0]
        assert "Terverifikasi di `data/raw/" in detail_md
        assert "retrieve" in trace_md

        # Callback inspect_citation works for any selected citation choice.
        choices = build_citation_choices(state)
        picked = choices[-1]
        inspected = inspect_citation(picked, state)
        assert state["citations"][-1]["chunk_id"] in inspected

    asyncio.run(run())


def test_streaming_rag_plus_mcp_combination_with_real_backends():
    product = next(
        row
        for row in json.loads(
            (ROOT / "data" / "smartbiz_json" / "products.json").read_text(encoding="utf-8")
        )
        if row["product_name"] == "Kopi Susu Gula Aren"
    )
    expected_price = f"Rp{int(product['selling_price']):,}".replace(",", ".")

    def scripted_core_factory() -> AgentCore:
        model = ScriptedModel(
            [
                {
                    "action": "call_tool",
                    "decision_summary": "Mengambil harga Kopi Susu Gula Aren melalui MCP.",
                    "tool_name": "get_product_price",
                    "arguments": {"product": "Kopi Susu Gula Aren"},
                },
                {
                    "action": "retrieve",
                    "decision_summary": "Mencari pedoman pencatatan transaksi penjualan pada dokumen.",
                    "retrieval_query": "pedoman pencatatan transaksi penjualan",
                },
                {"action": "answer"},
            ],
            answer=(
                f"Harga jual Kopi Susu Gula Aren adalah {expected_price}. "
                "Berdasarkan pedoman SIAPIK, transaksi penjualan dicatat sesuai bukti penerimaan kas."
            ),
        )
        return AgentCore(model=model, rag=RAGPipeline())

    async def run() -> None:
        frames = await _collect_frames(
            stream_chat_response(
                "Berapa harga Kopi Susu Gula Aren dan bagaimana prosedur pencatatan transaksi penjualannya berdasarkan pedoman SIAPIK?",
                [],
                query_stream_fn=lambda q, **kwargs: stream_smartbiz_query(
                    q,
                    conversation_history=kwargs.get("conversation_history"),
                    core_factory=scripted_core_factory,
                    mcp_context_factory=connected_mcp,
                ),
                chunk_delay_seconds=0.0,
            )
        )
        _, history, state, status_md, citations_md, selector_update, detail_md, trace_md, _ = frames[-1]
        assert state["status"] == "complete", f"Unexpected state: {state}"
        assert expected_price in history[-1]["content"]
        assert state["sources"][0]["tool"] == "get_product_price"
        assert state["citations"]
        assert all(c["source_file"].lower().endswith(".pdf") for c in state["citations"])
        assert "`get_product_price` -> `ok`" in status_md
        assert "data/smartbiz_json/products.json" in status_md
        assert selector_update["choices"]
        assert "Terverifikasi di `data/raw/" in detail_md
        assert "get_product_price" in trace_md
        assert "retrieve" in trace_md

    asyncio.run(run())


def test_streaming_preserves_grounding_when_validation_fails():
    class LeakAttemptModel(ScriptedModel):
        async def draft_answer(self, query: str, evidence: list[dict[str, Any]]) -> dict[str, Any]:
            return {
                "answer": "Harga rahasia tidak berdasar Rp999.000.",
                "evidence_ids": [item["id"] for item in evidence],
            }

    class GroundedRAGFixture:
        def retrieve(self, query: str, *, top_k: int, similarity_threshold: float) -> dict[str, Any]:
            item = {
                "id": "SOP-15_Pencatatan-Keuangan-dan-Tutup-Buku-Bulanan-BUMDes.pdf__chunk_test",
                "text": "Pencatatan transaksi penjualan dilakukan berdasarkan bukti transaksi.",
                "source_file": "SOP-15_Pencatatan-Keuangan-dan-Tutup-Buku-Bulanan-BUMDes.pdf",
                "section": "Prosedur",
                "similarity": 0.9,
            }
            return {"status": "accepted", "top_similarity": 0.9,
                    "evidence": [item], "candidates": [item]}

    def scripted_core_factory() -> AgentCore:
        model = LeakAttemptModel(
            [
                {
                    "action": "call_tool",
                    "tool_name": "get_product_price",
                    "arguments": {"product": "P001"},
                },
                {"action": "retrieve", "retrieval_query": "prosedur pencatatan transaksi penjualan"},
                {"action": "answer"},
            ]
        )
        return AgentCore(model=model, rag=GroundedRAGFixture())

    async def run() -> None:
        frames = await _collect_frames(
            stream_chat_response(
                "Berapa harga Kopi Susu Gula Aren dan bagaimana prosedur pencatatan transaksi penjualan berdasarkan pedoman?",
                [],
                query_stream_fn=lambda q, **kwargs: stream_smartbiz_query(
                    q,
                    conversation_history=kwargs.get("conversation_history"),
                    core_factory=scripted_core_factory,
                    mcp_context_factory=connected_mcp,
                ),
                chunk_delay_seconds=0.0,
            )
        )
        # Ungrounded draft text must never appear in any streamed frame.
        for frame in frames:
            assert "999.000" not in frame[1][-1]["content"]
        final_state = frames[-1][2]
        assert final_state["status"] == "refused"
        assert frames[-1][1][-1]["content"].startswith("[REFUSED]")

    asyncio.run(run())


def test_formatters_and_clear_session_reset_all_outputs():
    empty_status = format_mcp_status_summary({"status": "idle", "trace": [], "sources": [], "metrics": {}})
    assert "Tidak dipanggil" in empty_status
    assert "Belum ada jejak" in format_react_trace_summary([])

    (
        msg,
        history,
        state,
        status_md,
        citations_md,
        selector_update,
        detail_md,
        trace_md,
        trace_json,
    ) = clear_session()
    assert msg == ""
    assert history == []
    assert state == {}
    assert "Menunggu" in status_md
    assert "Belum ada sitasi" in citations_md
    assert selector_update["choices"] == []
    assert selector_update["value"] is None
    assert "Pilih sitasi RAG" in detail_md
    assert "Belum ada jejak" in trace_md
    assert trace_json == []
