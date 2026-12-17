"""Gradio web interface for the SmartBiz AI agent pipeline (Milestone 5)."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import gradio as gr
from dotenv import load_dotenv

from agent_core import AgentConfigurationError, AgentCore, MCPConnection

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
REQUEST_TIMEOUT_SECONDS = 90.0
GRADIO_MCP_TIMEOUT_SECONDS = 20.0
STREAM_CHUNK_SIZE_WORDS = 8
STREAM_CHUNK_DELAY_SECONDS = 0.015


@asynccontextmanager
async def connected_mcp() -> AsyncIterator[MCPConnection]:
    """Open an MCP stdio connection with a startup timeout suited for Gradio."""
    async with MCPConnection(timeout=GRADIO_MCP_TIMEOUT_SECONDS) as connection:
        yield connection


def _error_result(status: str, message: str) -> dict[str, Any]:
    """Build a standardized fallback result when execution cannot complete."""
    return {
        "status": status,
        "answer": message,
        "citations": [],
        "sources": [],
        "trace": [],
        "metrics": {
            "iterations": 0,
            "tool_calls": 0,
            "tool_failures": 0,
            "retry_count": 0,
            "latency_ms": 0.0,
        },
    }


def _close_core_rag(core: Any) -> None:
    """Release Chroma resources when the core instance owns a RAGPipeline."""
    rag = getattr(core, "rag", None)
    close_fn = getattr(rag, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:  # noqa: BLE001 - Jangan memutus fallback error UI
            pass


async def run_smartbiz_query(
    query: str,
    *,
    core_factory: Callable[[], Any] = AgentCore,
    mcp_context_factory: Any = connected_mcp,
    timeout_seconds: float = REQUEST_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Execute one user query against AgentCore + MCP + RAG with safe error handling."""
    cleaned_query = query.strip() if isinstance(query, str) else ""
    if not cleaned_query:
        return _error_result(
            "invalid_input",
            "Pertanyaan tidak boleh kosong. Silakan masukkan pertanyaan bisnis SmartBiz.",
        )

    core = None
    try:
        core = core_factory()
        async with mcp_context_factory() as mcp:
            return await asyncio.wait_for(
                core.run(cleaned_query, mcp),
                timeout=timeout_seconds,
            )
    except AgentConfigurationError as error:
        return _error_result("configuration_error", str(error))
    except (TimeoutError, asyncio.TimeoutError):
        return _error_result(
            "timeout",
            "Permintaan melebihi batas waktu pemrosesan. Silakan coba kembali.",
        )
    except (OSError, RuntimeError, ValueError) as error:
        return _error_result(
            "error",
            f"Permintaan belum dapat diproses: {error}",
        )
    except Exception as error:  # noqa: BLE001 - Guard agar UI Gradio tidak pernah crash
        return _error_result(
            "error",
            f"Terjadi kesalahan sistem yang tidak terduga: {error}",
        )
    finally:
        if core is not None:
            _close_core_rag(core)


async def stream_smartbiz_query(
    query: str,
    *,
    core_factory: Callable[[], Any] = AgentCore,
    mcp_context_factory: Any = connected_mcp,
    timeout_seconds: float = REQUEST_TIMEOUT_SECONDS,
) -> AsyncIterator[dict[str, Any]]:
    """Stream ReAct execution events and finish with the validated AgentCore result."""
    cleaned_query = query.strip() if isinstance(query, str) else ""
    if not cleaned_query:
        yield {
            "type": "result",
            "result": _error_result(
                "invalid_input",
                "Pertanyaan tidak boleh kosong. Silakan masukkan pertanyaan bisnis SmartBiz.",
            ),
        }
        return

    core = None
    try:
        core = core_factory()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_seconds

        async with mcp_context_factory() as mcp:
            stream_fn = getattr(core, "stream_run", None)
            if callable(stream_fn):
                iterator = stream_fn(cleaned_query, mcp)
                try:
                    while True:
                        remaining = deadline - loop.time()
                        if remaining <= 0:
                            raise asyncio.TimeoutError
                        try:
                            event = await asyncio.wait_for(
                                iterator.__anext__(),
                                timeout=remaining,
                            )
                        except StopAsyncIteration:
                            break
                        yield event
                finally:
                    aclose = getattr(iterator, "aclose", None)
                    if callable(aclose):
                        await aclose()
            else:
                result = await asyncio.wait_for(
                    core.run(cleaned_query, mcp),
                    timeout=timeout_seconds,
                )
                yield {"type": "result", "result": result}
    except AgentConfigurationError as error:
        yield {"type": "result", "result": _error_result("configuration_error", str(error))}
    except (TimeoutError, asyncio.TimeoutError):
        yield {
            "type": "result",
            "result": _error_result(
                "timeout",
                "Permintaan melebihi batas waktu pemrosesan. Silakan coba kembali.",
            ),
        }
    except (OSError, RuntimeError, ValueError) as error:
        yield {
            "type": "result",
            "result": _error_result(
                "error",
                f"Permintaan belum dapat diproses: {error}",
            ),
        }
    except Exception as error:  # noqa: BLE001 - Guard agar UI Gradio tidak pernah crash
        yield {
            "type": "result",
            "result": _error_result(
                "error",
                f"Terjadi kesalahan sistem yang tidak terduga: {error}",
            ),
        }
    finally:
        if core is not None:
            _close_core_rag(core)


def format_mcp_status_summary(
    result: dict[str, Any],
    *,
    mcp_connected: bool | None = None,
    live_tools: list[str] | None = None,
    stage_message: str | None = None,
) -> str:
    """Format actual MCP connection, tool calls, and execution telemetry."""
    status = result.get("status", "unknown")
    metrics = result.get("metrics") or {}
    sources = result.get("sources") or []
    trace = result.get("trace") or []

    mcp_steps = [
        step
        for step in trace
        if isinstance(step, dict)
        and (step.get("action") == "call_tool" or "tool" in step)
    ]

    if status == "running":
        connection_label = (
            f"Terhubung (`{len(live_tools)}` tool siap)"
            if mcp_connected and live_tools is not None
            else "Menghubungkan ke server MCP..."
        )
    elif status in {"timeout", "error", "configuration_error"} and not mcp_steps:
        connection_label = (
            "Terhubung sebelum gangguan terjadi"
            if mcp_connected
            else "Tidak terhubung / terhenti karena error"
        )
    elif mcp_steps:
        ok_count = sum(step.get("status") == "ok" for step in mcp_steps)
        if ok_count > 0:
            connection_label = "Terhubung — eksekusi tool aktif (stdio FastMCP -> SQLite)"
        else:
            connection_label = "Terhubung — pemanggilan tool tidak mengembalikan status `ok`"
    elif mcp_connected:
        connection_label = "Terhubung (siap; tidak ada tool MCP yang dipanggil)"
    else:
        connection_label = "Tidak dipanggil pada permintaan ini"

    lines = [
        f"- **Status Eksekusi:** `{status}`",
        f"- **Koneksi MCP:** {connection_label}",
        f"- **Latensi:** {metrics.get('latency_ms', 0):.0f} ms",
        (
            f"- **Tool Calls:** {metrics.get('tool_calls', len(mcp_steps))} "
            f"(Gagal: {metrics.get('tool_failures', 0)}, "
            f"Retry: {metrics.get('retry_count', 0)})"
        ),
    ]

    if stage_message:
        lines.append(f"- **Tahap Aktif:** {stage_message}")

    if mcp_steps:
        lines.append("- **Log Pemanggilan MCP Aktual:**")
        for step in mcp_steps:
            tool_name = step.get("tool", "-")
            step_status = step.get("status", "unknown")
            latency = step.get("latency_ms")
            latency_text = f" ({latency:.0f} ms)" if isinstance(latency, (int, float)) else ""
            retry_note = " [retry]" if step.get("retry_allowed") else ""
            lines.append(f"  - `{tool_name}` -> `{step_status}`{latency_text}{retry_note}")

    if sources:
        source_items = ", ".join(
            f"`{src.get('tool', '-')}` (`{src.get('source', '-')}`)"
            for src in sources
        )
        lines.append(f"- **Sumber Data Terverifikasi:** {source_items}")
    else:
        lines.append("- **Sumber Data MCP:** Tidak ada sumber MCP pada respons akhir")

    return "\n".join(lines)


def format_status_summary(result: dict[str, Any]) -> str:
    """Backward-compatible wrapper for formatting execution and MCP status."""
    return format_mcp_status_summary(result)


def citation_choice_label(citation: dict[str, Any], index: int) -> str:
    """Build a unique human-readable selector label for one citation."""
    source_file = citation.get("source_file") or "Dokumen tidak diketahui"
    chunk_id = citation.get("chunk_id") or "-"
    return f"{index}. {source_file} ({chunk_id})"


def build_citation_choices(result: dict[str, Any]) -> list[str]:
    """Return selectable dropdown choices from validated RAG citations."""
    citations = result.get("citations") or []
    return [
        citation_choice_label(item, index)
        for index, item in enumerate(citations, start=1)
        if isinstance(item, dict)
    ]


def format_citation_detail(
    citation: dict[str, Any] | None,
    *,
    raw_data_dir: Path = RAW_DATA_DIR,
) -> str:
    """Render verifiable metadata and snippet for a selected RAG citation."""
    if not citation:
        return "_Pilih sitasi RAG untuk melihat detail dokumen, chunk ID, dan verifikasi sumber._"

    source_file = str(citation.get("source_file") or "Dokumen tidak diketahui")
    chunk_id = str(citation.get("chunk_id") or "-")
    section = citation.get("section") or "Tidak tercantum pada metadata chunk"
    snippet = str(citation.get("snippet") or "").strip() or "_Potongan teks tidak tersedia._"

    safe_filename = Path(source_file).name
    raw_path = raw_data_dir / safe_filename
    if safe_filename and raw_path.is_file():
        size_kb = max(1, round(raw_path.stat().st_size / 1024))
        file_status = f"Terverifikasi di `data/raw/{safe_filename}` ({size_kb} KB)"
    else:
        file_status = "File sumber lokal tidak ditemukan di `data/raw/`"

    return (
        f"- **Dokumen:** `{source_file}`\n"
        f"- **Chunk ID:** `{chunk_id}`\n"
        f"- **Section:** `{section}`\n"
        f"- **Verifikasi File:** {file_status}\n"
        f"- **Kutipan Chunk:**\n\n> {snippet}"
    )


def inspect_citation(
    selected_label: str | None,
    result_state: dict[str, Any] | None,
    *,
    raw_data_dir: Path = RAW_DATA_DIR,
) -> str:
    """Callback to open and verify one RAG citation from the latest response state."""
    citations = [
        item
        for item in ((result_state or {}).get("citations") or [])
        if isinstance(item, dict)
    ]
    if not citations:
        return "_Belum ada sitasi RAG yang dapat diverifikasi pada respons terakhir._"

    if selected_label:
        for index, item in enumerate(citations, start=1):
            if citation_choice_label(item, index) == selected_label:
                return format_citation_detail(item, raw_data_dir=raw_data_dir)

    return format_citation_detail(citations[0], raw_data_dir=raw_data_dir)


def format_citations_summary(result: dict[str, Any]) -> str:
    """Format RAG document citations for the grounded sources panel."""
    citations = result.get("citations") or []
    if not citations:
        return "_Belum ada sitasi dokumen RAG pada respons terakhir._"

    lines: list[str] = []
    for index, item in enumerate(citations, start=1):
        source_file = item.get("source_file", "Dokumen tidak diketahui")
        chunk_id = item.get("chunk_id", "-")
        section = item.get("section")
        snippet = item.get("snippet", "")
        header = f"{index}. **`{source_file}`** (`{chunk_id}`)"
        if section:
            header += f" — section `{section}`"
        lines.append(header)
        if snippet:
            lines.append(f"   > {snippet}")
    return "\n".join(lines)


def _compact_observation_text(observation: Any, limit: int = 240) -> str:
    """Format a step observation concisely for the ReAct accordion."""
    if observation is None:
        return "-"
    if isinstance(observation, str):
        collapsed = " ".join(observation.split())
    else:
        try:
            collapsed = json.dumps(observation, ensure_ascii=False)
        except TypeError:
            collapsed = str(observation)
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 1].rstrip() + "…"


def format_react_trace_summary(trace: list[dict[str, Any]] | None) -> str:
    """Format ReAct steps (decision, tool call/retrieval, observation) for the accordion."""
    steps = [step for step in (trace or []) if isinstance(step, dict)]
    if not steps:
        return "_Belum ada jejak eksekusi ReAct._"

    lines: list[str] = []
    for idx, step in enumerate(steps, start=1):
        iteration = step.get("iteration", "-")
        action = step.get("action") or "guard/status"
        status = step.get("status", "unknown")
        lines.append(f"**Langkah {idx} (Iterasi {iteration} | `{action}` | `{status}`)**")

        thought = step.get("thought")
        decision_summary = step.get("decision_summary")
        if thought:
            lines.append(f"- **Keputusan (Thought):** {thought}")
        if decision_summary and decision_summary != thought:
            lines.append(f"- **Ringkasan Aksi:** {decision_summary}")

        if step.get("tool"):
            args_text = json.dumps(step.get("arguments") or {}, ensure_ascii=False)
            latency = step.get("latency_ms")
            latency_text = f" | {latency:.0f} ms" if isinstance(latency, (int, float)) else ""
            lines.append(f"- **Tool Call:** `{step['tool']}({args_text})`{latency_text}")

        if "observation" in step:
            lines.append(f"- **Observation:** `{_compact_observation_text(step.get('observation'))}`")
        elif step.get("error"):
            lines.append(f"- **Error:** `{_compact_observation_text(step.get('error'))}`")

        lines.append("")

    return "\n".join(lines).strip()


def format_assistant_reply(result: dict[str, Any]) -> str:
    """Format assistant reply so non-complete statuses are shown clearly to users."""
    status = result.get("status", "error")
    answer = (result.get("answer") or "").strip() or "Tidak ada jawaban yang dihasilkan."
    if status == "complete":
        return answer
    return f"[{status.upper()}] {answer}"


def _chunk_text_for_stream(text: str, words_per_chunk: int = STREAM_CHUNK_SIZE_WORDS) -> list[str]:
    """Split a validated reply into progressive word-boundary slices."""
    words = text.split(" ")
    if len(words) <= words_per_chunk:
        return [text]
    return [
        " ".join(words[: end])
        for end in range(words_per_chunk, len(words) + words_per_chunk, words_per_chunk)
    ]


def _format_live_progress(event: dict[str, Any]) -> str:
    """Render an interim progress line while keeping unvalidated drafts hidden."""
    event_type = event.get("type")
    if event_type == "stage":
        return f"_{event.get('message', 'Memproses permintaan...')}_"
    if event_type == "mcp_ready":
        tools = event.get("tools") or []
        return f"_Server MCP siap ({len(tools)} tools). Menganalisis pertanyaan..._"
    if event_type == "decision":
        action = event.get("action") or "-"
        thought = event.get("thought")
        detail = f" — {thought}" if thought else ""
        return f"_Iterasi {event.get('iteration', '-')}: aksi `{action}`{detail}_"
    if event_type == "step":
        action = event.get("action")
        if action == "retrieve":
            obs = (event.get("step") or {}).get("observation") or {}
            return f"_Retrieval RAG selesai (`{obs.get('status', 'unknown')}`)._"
        if action == "call_tool":
            return f"_Tool `{event.get('tool', '-')}` -> `{event.get('status', 'unknown')}`._"
    return "_Memproses permintaan SmartBiz AI..._"


async def stream_chat_response(
    user_message: str,
    chat_history: list[dict[str, str]] | None,
    *,
    query_stream_fn: Callable[[str], AsyncIterator[dict[str, Any]]] = stream_smartbiz_query,
    chunk_delay_seconds: float = STREAM_CHUNK_DELAY_SECONDS,
    raw_data_dir: Path = RAW_DATA_DIR,
) -> AsyncIterator[
    tuple[
        str,
        list[dict[str, str]],
        dict[str, Any],
        str,
        str,
        Any,
        str,
        str,
        list[dict[str, Any]],
    ]
]:
    """Stream agent progress and validated grounded output for the Gradio UI."""
    history = list(chat_history or [])
    cleaned = user_message.strip() if isinstance(user_message, str) else ""

    if not cleaned:
        empty_result = _error_result(
            "invalid_input",
            "Silakan ketik pertanyaan terlebih dahulu.",
        )
        yield (
            "",
            history,
            empty_result,
            format_mcp_status_summary(empty_result),
            format_citations_summary(empty_result),
            gr.update(choices=[], value=None),
            format_citation_detail(None, raw_data_dir=raw_data_dir),
            format_react_trace_summary([]),
            [],
        )
        return

    history.append({"role": "user", "content": cleaned})
    history.append({"role": "assistant", "content": "_Memproses pertanyaan SmartBiz AI..._"})

    live_trace: list[dict[str, Any]] = []
    live_tools: list[str] = []
    mcp_connected = False
    stage_message = "Menginisialisasi agen..."

    yield (
        "",
        list(history),
        {},
        format_mcp_status_summary(
            {"status": "running", "trace": [], "sources": [], "metrics": {}},
            mcp_connected=False,
            stage_message=stage_message,
        ),
        "_Menunggu hasil retrieval RAG..._",
        gr.update(choices=[], value=None),
        "_Menunggu sitasi terverifikasi..._",
        format_react_trace_summary([]),
        [],
    )

    final_result: dict[str, Any] | None = None
    query_stream = query_stream_fn(cleaned)
    try:
        async for event in query_stream:
            event_type = event.get("type")
            if event_type == "result":
                final_result = event.get("result")
                continue

            if event_type == "mcp_ready":
                mcp_connected = True
                live_tools = list(event.get("tools") or [])
            if "trace" in event and isinstance(event["trace"], list):
                live_trace = list(event["trace"])

            progress_text = _format_live_progress(event)
            stage_message = progress_text.strip("_")
            history[-1] = {"role": "assistant", "content": progress_text}

            yield (
                "",
                list(history),
                {},
                format_mcp_status_summary(
                    {
                        "status": "running",
                        "trace": live_trace,
                        "sources": [],
                        "metrics": {
                            "tool_calls": sum(
                                step.get("action") == "call_tool" for step in live_trace
                            ),
                            "tool_failures": sum(
                                step.get("action") == "call_tool" and step.get("status") != "ok"
                                for step in live_trace
                            ),
                            "retry_count": sum(
                                bool(step.get("retry_allowed")) for step in live_trace
                            ),
                            "latency_ms": 0.0,
                        },
                    },
                    mcp_connected=mcp_connected,
                    live_tools=live_tools,
                    stage_message=stage_message,
                ),
                "_Menunggu verifikasi bukti..._",
                gr.update(choices=[], value=None),
                "_Menunggu sitasi terverifikasi..._",
                format_react_trace_summary(live_trace),
                live_trace,
            )
    finally:
        aclose = getattr(query_stream, "aclose", None)
        if callable(aclose):
            await aclose()

    if final_result is None:
        final_result = _error_result(
            "error",
            "Eksekusi agen berakhir tanpa hasil yang valid.",
        )

    full_reply = format_assistant_reply(final_result)
    choices = build_citation_choices(final_result)
    selected_choice = choices[0] if choices else None
    citations_md = format_citations_summary(final_result)
    citation_detail_md = inspect_citation(
        selected_choice,
        final_result,
        raw_data_dir=raw_data_dir,
    )
    status_md = format_mcp_status_summary(final_result, mcp_connected=mcp_connected)
    final_trace = final_result.get("trace") or []
    trace_md = format_react_trace_summary(final_trace)

    chunks = _chunk_text_for_stream(full_reply)
    for idx, partial_text in enumerate(chunks):
        is_last = idx == len(chunks) - 1
        history[-1] = {"role": "assistant", "content": partial_text}
        yield (
            "",
            list(history),
            final_result if is_last else {},
            status_md,
            citations_md,
            gr.update(choices=choices, value=selected_choice),
            citation_detail_md,
            trace_md,
            final_trace,
        )
        if not is_last and chunk_delay_seconds > 0:
            await asyncio.sleep(chunk_delay_seconds)


async def handle_chat_submit(
    user_message: str,
    chat_history: list[dict[str, str]] | None,
) -> AsyncIterator[
    tuple[
        str,
        list[dict[str, str]],
        dict[str, Any],
        str,
        str,
        Any,
        str,
        str,
        list[dict[str, Any]],
    ]
]:
    """Gradio submit callback that streams agent progress and grounded answers."""
    async for frame in stream_chat_response(user_message, chat_history):
        yield frame


def clear_session() -> tuple[
    str,
    list[dict[str, str]],
    dict[str, Any],
    str,
    str,
    Any,
    str,
    str,
    list[dict[str, Any]],
]:
    """Reset chat history and all transparency panels."""
    return (
        "",
        [],
        {},
        "_Menunggu pertanyaan pengguna..._",
        "_Belum ada sitasi dokumen RAG._",
        gr.update(choices=[], value=None),
        "_Pilih sitasi RAG untuk melihat detail dokumen, chunk ID, dan verifikasi sumber._",
        "_Belum ada jejak eksekusi ReAct._",
        [],
    )


def build_demo() -> gr.Blocks:
    """Create the Gradio Blocks application interface with transparent AI panels."""
    with gr.Blocks(title="SmartBiz AI - Asisten Usaha Cerdas") as demo:
        gr.Markdown(
            "# SmartBiz AI\n"
            "Asisten pendukung keputusan usaha berbasis **Knowledge Base (RAG)** "
            "dan **Data Operasional SmartBiz (MCP)**."
        )

        last_result_state = gr.State(value={})

        with gr.Row():
            with gr.Column(scale=2):
                chatbot = gr.Chatbot(
                    label="Percakapan SmartBiz AI",
                    type="messages",
                    height=460,
                )
                with gr.Row():
                    msg_input = gr.Textbox(
                        label="Pertanyaan Anda",
                        placeholder="Contoh: Berapa stok Kopi Susu Gula Aren saat ini?",
                        scale=4,
                    )
                    send_btn = gr.Button("Kirim", variant="primary", scale=1)
                    clear_btn = gr.Button("Reset", scale=1)

            with gr.Column(scale=1):
                gr.Markdown("### Status Sistem & MCP Aktual")
                status_panel = gr.Markdown("_Menunggu pertanyaan pengguna..._")

                gr.Markdown("### Sumber Knowledge Base (RAG)")
                citations_panel = gr.Markdown("_Belum ada sitasi dokumen RAG._")
                citation_selector = gr.Dropdown(
                    label="Buka & Verifikasi Sitasi",
                    choices=[],
                    value=None,
                    interactive=True,
                )
                citation_detail_panel = gr.Markdown(
                    "_Pilih sitasi RAG untuk melihat detail dokumen, chunk ID, dan verifikasi sumber._"
                )

                with gr.Accordion("Ringkasan Eksekusi ReAct (Trace)", open=False) as react_accordion:
                    trace_summary_panel = gr.Markdown("_Belum ada jejak eksekusi ReAct._")
                    with gr.Accordion("Data Trace JSON (Audit)", open=False):
                        trace_panel = gr.JSON(label="Execution Trace")

        outputs = [
            msg_input,
            chatbot,
            last_result_state,
            status_panel,
            citations_panel,
            citation_selector,
            citation_detail_panel,
            trace_summary_panel,
            trace_panel,
        ]

        send_btn.click(
            fn=handle_chat_submit,
            inputs=[msg_input, chatbot],
            outputs=outputs,
        )
        msg_input.submit(
            fn=handle_chat_submit,
            inputs=[msg_input, chatbot],
            outputs=outputs,
        )
        citation_selector.change(
            fn=inspect_citation,
            inputs=[citation_selector, last_result_state],
            outputs=[citation_detail_panel],
        )
        clear_btn.click(
            fn=clear_session,
            inputs=None,
            outputs=outputs,
        )

        # Exposed for Sequence 03 UI/UX & multi-turn integration without rewriting callbacks.
        demo.smartbiz_components = {
            "msg_input": msg_input,
            "chatbot": chatbot,
            "send_btn": send_btn,
            "clear_btn": clear_btn,
            "last_result_state": last_result_state,
            "status_panel": status_panel,
            "citations_panel": citations_panel,
            "citation_selector": citation_selector,
            "citation_detail_panel": citation_detail_panel,
            "react_accordion": react_accordion,
            "trace_summary_panel": trace_summary_panel,
            "trace_panel": trace_panel,
            "outputs": outputs,
        }

    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", server_port=7860)
