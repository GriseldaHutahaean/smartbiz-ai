"""Gradio web interface for the SmartBiz AI agent pipeline (Milestone 5)."""

from __future__ import annotations

import asyncio
from typing import Any

import gradio as gr
from dotenv import load_dotenv

from agent_core import AgentConfigurationError, AgentCore, connected_mcp

load_dotenv()

REQUEST_TIMEOUT_SECONDS = 90.0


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


async def run_smartbiz_query(
    query: str,
    *,
    core_factory: type[AgentCore] = AgentCore,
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

    try:
        core = core_factory()
        async with mcp_context_factory() as mcp:
            result = await asyncio.wait_for(
                core.run(cleaned_query, mcp),
                timeout=timeout_seconds,
            )
            return result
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


def format_status_summary(result: dict[str, Any]) -> str:
    """Format execution status and MCP tool summary for the transparency panel."""
    status = result.get("status", "unknown")
    metrics = result.get("metrics") or {}
    sources = result.get("sources") or []
    tools_text = (
        ", ".join(f"`{src.get('tool', '-')}`" for src in sources)
        if sources
        else "Tidak ada tool MCP yang dipanggil"
    )
    return (
        f"- **Status:** `{status}`\n"
        f"- **Latensi:** {metrics.get('latency_ms', 0):.0f} ms\n"
        f"- **Tool Calls:** {metrics.get('tool_calls', 0)} "
        f"(Retry: {metrics.get('retry_count', 0)})\n"
        f"- **Sumber MCP:** {tools_text}"
    )


def format_citations_summary(result: dict[str, Any]) -> str:
    """Format RAG document citations for the grounded sources panel."""
    citations = result.get("citations") or []
    if not citations:
        return "_Belum ada sitasi dokumen RAG pada respons terakhir._"

    lines: list[str] = []
    for item in citations:
        source_file = item.get("source_file", "Dokumen tidak diketahui")
        chunk_id = item.get("chunk_id", "-")
        section = item.get("section")
        snippet = item.get("snippet", "")
        header = f"- **`{source_file}`** (`{chunk_id}`)"
        if section:
            header += f" — section `{section}`"
        lines.append(header)
        if snippet:
            lines.append(f"  > {snippet}")
    return "\n".join(lines)


def format_assistant_reply(result: dict[str, Any]) -> str:
    """Format assistant reply so non-complete statuses are shown clearly to users."""
    status = result.get("status", "error")
    answer = (result.get("answer") or "").strip() or "Tidak ada jawaban yang dihasilkan."
    if status == "complete":
        return answer
    return f"[{status.upper()}] {answer}"


async def handle_chat_submit(
    user_message: str,
    chat_history: list[dict[str, str]] | None,
) -> tuple[str, list[dict[str, str]], dict[str, Any], str, str, list[dict[str, Any]]]:
    """Handle chat submission from Gradio UI and return updated UI components."""
    history = list(chat_history or [])
    cleaned = user_message.strip() if isinstance(user_message, str) else ""

    if not cleaned:
        empty_result = _error_result(
            "invalid_input",
            "Silakan ketik pertanyaan terlebih dahulu.",
        )
        return (
            "",
            history,
            empty_result,
            format_status_summary(empty_result),
            format_citations_summary(empty_result),
            [],
        )

    history.append({"role": "user", "content": cleaned})
    result = await run_smartbiz_query(cleaned)
    history.append({"role": "assistant", "content": format_assistant_reply(result)})

    return (
        "",
        history,
        result,
        format_status_summary(result),
        format_citations_summary(result),
        result.get("trace") or [],
    )


def clear_session() -> tuple[str, list[dict[str, str]], dict[str, Any], str, str, list[dict[str, Any]]]:
    """Reset chat history and transparency panels."""
    return (
        "",
        [],
        {},
        "_Menunggu pertanyaan pengguna..._",
        "_Belum ada sitasi dokumen RAG._",
        [],
    )


def build_demo() -> gr.Blocks:
    """Create the Gradio Blocks application interface."""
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
                gr.Markdown("### Status Sistem & MCP")
                status_panel = gr.Markdown("_Menunggu pertanyaan pengguna..._")

                gr.Markdown("### Sumber Knowledge Base (RAG)")
                citations_panel = gr.Markdown("_Belum ada sitasi dokumen RAG._")

                with gr.Accordion("Jejak Penalaran ReAct (Trace)", open=False):
                    trace_panel = gr.JSON(label="Execution Trace")

        outputs = [
            msg_input,
            chatbot,
            last_result_state,
            status_panel,
            citations_panel,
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
        clear_btn.click(
            fn=clear_session,
            inputs=None,
            outputs=outputs,
        )

    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)