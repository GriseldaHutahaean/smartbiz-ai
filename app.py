"""Streamlit and Gradio interfaces for the SmartBiz AI agent pipeline."""

from __future__ import annotations

import asyncio
import json
import re
from html import escape
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import gradio as gr
from dotenv import load_dotenv

from agent_core import AgentConfigurationError, AgentCore, MCPConnection
from currency import format_currency_in_text

# Callbacks import shared formatters from `app`. When launched as a script,
# reuse this module instead of rebuilding Blocks inside a running callback.
if __name__ == "__main__":
    sys.modules["app"] = sys.modules[__name__]

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
REQUEST_TIMEOUT_SECONDS = 55.0
GRADIO_MCP_TIMEOUT_SECONDS = 20.0
STREAM_CHUNK_SIZE_WORDS = 2
STREAM_CHUNK_DELAY_SECONDS = 0.0
SUGGESTED_QUESTIONS = (
    (
        "sop",
        "Business SOPs",
        "Bagaimana prosedur penerimaan dan penyimpanan bahan baku?",
    ),
    (
        "price",
        "Product Pricing",
        "Berapa harga Kopi Susu Gula Aren?",
    ),
    (
        "stock",
        "Inventory",
        "Berapa stok Kopi Susu Gula Aren saat ini?",
    ),
    (
        "sales",
        "Sales Insights",
        "Tampilkan ringkasan penjualan usaha saya.",
    ),
    (
        "discount",
        "Calculate Discounts",
        "Berapa harga Kopi Susu Gula Aren setelah diskon 10%?",
    ),
    (
        "records",
        "Business Records",
        "Bagaimana prosedur pencatatan transaksi penjualan barang tunai di SIAPIK?",
    ),
)


def public_payload(value: Any) -> Any:
    """Remove raw exception details and credential fields before rendering/storing telemetry."""
    if isinstance(value, list):
        return [public_payload(item) for item in value]
    if isinstance(value, dict):
        output = {}
        for key, item in value.items():
            if key.lower() in {"thought", "decision_summary", "system_prompt", "api_key",
                               "authorization", "credential", "password", "secret", "token"}:
                continue
            if key == "error" and item:
                output[key] = {"code": item.get("code", "error"), "message": "Operasi tidak berhasil."} if isinstance(item, dict) else "Operasi tidak berhasil."
            else:
                output[key] = public_payload(item)
        return output
    return value


@asynccontextmanager
async def connected_mcp() -> AsyncIterator[MCPConnection]:
    """Open an MCP stdio connection with a startup timeout suited for Gradio."""
    async with MCPConnection(timeout=GRADIO_MCP_TIMEOUT_SECONDS) as connection:
        yield connection


class _DashboardMCP:
    """One stdio owner task per dashboard event loop; only transport is shared."""
    def __init__(self):
        self.requests = asyncio.Queue()
        self.worker = None

    async def _serve(self):
        current = None
        try:
            async with connected_mcp() as connection:
                while True:
                    current = await asyncio.wait_for(self.requests.get(), 120)
                    method, args, result = current
                    if not result.cancelled():
                        try:
                            value = await getattr(connection, method)(*args)
                        except Exception as exc:
                            if not result.done():
                                result.set_exception(exc)
                            return
                        if not result.done():
                            result.set_result(value)
                    current = None
        finally:
            # No caller is left waiting if connection startup or shutdown fails.
            while current or not self.requests.empty():
                _, _, result = current or self.requests.get_nowait()
                current = None
                if not result.done():
                    result.set_exception(RuntimeError("Koneksi MCP terputus."))

    async def request(self, method, *args):
        result = asyncio.get_running_loop().create_future()
        self.requests.put_nowait((method, args, result))
        if self.worker is None or self.worker.done():
            self.worker = asyncio.create_task(self._serve())
            self.worker.add_done_callback(lambda t: None if t.cancelled() else t.exception())
        return await asyncio.wait_for(result, GRADIO_MCP_TIMEOUT_SECONDS)

    async def list_tools(self):
        return await self.request("list_tools")

    async def call_tool(self, name, arguments):
        return await self.request("call_tool", name, arguments)


@asynccontextmanager
async def dashboard_mcp():
    loop = asyncio.get_running_loop()
    if not hasattr(loop, "_smartbiz_mcp"):
        loop._smartbiz_mcp = _DashboardMCP()
    yield loop._smartbiz_mcp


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
    conversation_history: list[dict[str, str]] | None = None,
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
        core = await asyncio.to_thread(core_factory)
        async with mcp_context_factory() as mcp:
            return await asyncio.wait_for(
                core.run(cleaned_query, mcp, **({"conversation_history": conversation_history} if conversation_history else {})),
                timeout=timeout_seconds,
            )
    except AgentConfigurationError as error:
        return _error_result("configuration_error", "Konfigurasi GEMINI_API_KEY atau layanan belum tersedia. Hubungi pengelola workspace.")
    except (TimeoutError, asyncio.TimeoutError):
        return _error_result(
            "timeout",
            "Permintaan melebihi batas waktu pemrosesan. Silakan coba kembali.",
        )
    except (OSError, RuntimeError, ValueError) as error:
        return _error_result(
            "error",
            "Permintaan belum dapat diproses. Silakan coba kembali.",
        )
    except Exception as error:  # noqa: BLE001 - Guard agar UI Gradio tidak pernah crash
        return _error_result(
            "error",
            "Terjadi gangguan sistem. Silakan coba kembali.",
        )
    finally:
        if core is not None:
            _close_core_rag(core)


async def stream_smartbiz_query(
    query: str,
    *,
    conversation_history: list[dict[str, str]] | None = None,
    core_factory: Callable[[], Any] = AgentCore,
    mcp_context_factory: Any = dashboard_mcp,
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
        core = await asyncio.to_thread(core_factory)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_seconds

        async with mcp_context_factory() as mcp:
            stream_fn = getattr(core, "stream_run", None)
            if callable(stream_fn):
                iterator = stream_fn(cleaned_query, mcp, **({"conversation_history": conversation_history} if conversation_history else {}))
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
                    core.run(cleaned_query, mcp, **({"conversation_history": conversation_history} if conversation_history else {})),
                    timeout=timeout_seconds,
                )
                yield {"type": "result", "result": result}
    except AgentConfigurationError as error:
        yield {"type": "result", "result": _error_result("configuration_error", "Konfigurasi GEMINI_API_KEY atau layanan belum tersedia. Hubungi pengelola workspace.")}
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
                "Permintaan belum dapat diproses. Silakan coba kembali.",
            ),
        }
    except Exception as error:  # noqa: BLE001 - Guard agar UI Gradio tidak pernah crash
        yield {
            "type": "result",
            "result": _error_result(
                "error",
                "Terjadi gangguan sistem. Silakan coba kembali.",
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
    if isinstance(metrics.get("ttft_ms"), (int, float)):
        lines.append(f"- **TTFT (progress awal):** {metrics['ttft_ms']:.0f} ms")
    if isinstance(metrics.get("validated_ttft_ms"), (int, float)):
        lines.append(
            f"- **Konten tervalidasi pertama:** {metrics['validated_ttft_ms']:.0f} ms"
        )
    stage_latencies = metrics.get("stage_latencies_ms")
    if isinstance(stage_latencies, dict):
        stage_summary = ", ".join(
            f"{name} {value:.0f} ms"
            for name, value in stage_latencies.items()
            if isinstance(value, (int, float))
        )
        if stage_summary:
            lines.append(f"- **Rincian tahap:** {stage_summary}")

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
            observation = step.get("observation")
            if step_status == "ok" and isinstance(observation, dict):
                fields = {k: observation[k] for k in ("selling_price_idr", "current_stock",
                          "original_price_idr", "discount_amount_idr", "final_price_idr")
                          if type(observation.get(k)) in (int, float)}
                if fields:
                    lines.append(f"    - Bukti numerik: `{json.dumps(fields)}`")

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
    """Render a safe execution summary without private reasoning or raw payloads."""
    steps = [step for step in (trace or []) if isinstance(step, dict)]
    if not steps:
        return "_Belum ada jejak eksekusi ReAct._"

    lines: list[str] = []
    for idx, step in enumerate(steps, start=1):
        action = step.get("action") or "guard/status"
        status = step.get("status", "unknown")
        lines.append(f"**Langkah {idx} · `{action}` · `{status}`**")

        if step.get("tool"):
            latency = step.get("latency_ms")
            latency_text = f" | {latency:.0f} ms" if isinstance(latency, (int, float)) else ""
            lines.append(f"- **Sumber:** `{step['tool']}`{latency_text}")

        if step.get("action") in {"call_tool", "retrieve"}:
            lines.append("- Evidence dan referensi tersedia pada panel sumber di atas.")

        lines.append("")

    return "\n".join(lines).strip()


def format_assistant_reply(result: dict[str, Any]) -> str:
    """Format assistant reply so non-complete statuses are shown clearly to users."""
    status = result.get("status", "error")
    answer = (
        format_currency_in_text((result.get("answer") or "").strip())
        or "Tidak ada jawaban yang dihasilkan."
    )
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
    """Format a safe, informative live progress message for the Gradio chat stream."""
    event_type = event.get("type")
    if event_type == "stage":
        message = str(event.get("message") or "").strip()
        if message:
            return f"_{message}_"
    elif event_type == "mcp_ready":
        tool_count = len(event.get("tools") or [])
        return f"_MCP terhubung ({tool_count} tool siap). Menyusun langkah agen..._"
    elif event_type == "decision":
        iteration = event.get("iteration", "-")
        action = event.get("action") or "-"
        return f"_Iterasi {iteration}: menentukan aksi `{action}`..._"
    elif event_type == "step":
        action = event.get("action")
        if action == "call_tool":
            tool_name = event.get("tool") or "-"
            status = event.get("status") or "running"
            return f"_Menjalankan tool MCP `{tool_name}` ({status})..._"
        if action == "retrieve":
            return "_Mengambil dokumen pengetahuan (RAG)..._"
    elif event_type == "answer_chunk" and event.get("text"):
        return "_Menyusun jawaban terverifikasi..._"
    return "_Sedang menyiapkan jawaban dari sumber bisnis terverifikasi..._"


def _safe_react_trace(trace: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Expose only operational metadata, never thoughts, args, or observations."""
    safe_keys = ("iteration", "action", "tool", "status", "latency_ms", "retry_allowed")
    return [
        {key: step[key] for key in safe_keys if key in step}
        for step in (trace or [])
        if isinstance(step, dict)
    ]


def _activity_event(event, tools):
    """Render operational event fields only, never model text or tool payloads."""
    kind = event.get("type")
    action = event.get("action")
    tool = event.get("tool")
    tool_label = f" · {tool}" if isinstance(tool, str) and tool in tools and tool.isidentifier() else ""
    if kind == "stage":
        return {
            "validate": "Memeriksa pertanyaan",
            "mcp_connect": "Menghubungkan MCP",
            "thinking": f"ReAct · merencanakan iterasi {event['iteration']}" if isinstance(event.get("iteration"), int) else "ReAct · merencanakan aksi",
            "drafting": "Menyusun jawaban dari bukti",
            "direct_route": "Direct Tool Execution · rute deterministik",
            "mcp_start": "Menjalankan MCP" + tool_label,
            "rag_start": "Mencari dokumen SKORPUS di ChromaDB",
            "grounding": "Memvalidasi jawaban terhadap bukti",
            "error": "Operasi gagal",
        }.get(event.get("stage"))
    if kind == "mcp_ready":
        return "✓ MCP terhubung"
    if kind == "decision":
        return {"retrieve": "Memilih pencarian dokumen", "call_tool": "Memilih eksekusi MCP",
                "answer": "Menyiapkan jawaban", "clarify": "Memerlukan klarifikasi"}.get(action)
    if kind == "step":
        step = event.get("step") or {}
        status = event.get("status") or step.get("status")
        label = "MCP" + tool_label if action == "call_tool" else "RAG · retrieve"
        return ("✓ " if status in {"ok", "success", "complete"} else "• ") + label + (
            " · berhasil" if status in {"ok", "success", "complete"} else " · " +
            (status if status in {"not_found", "empty", "timeout", "error", "failed"} else "selesai"))
    return None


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
    prior_history = list(chat_history or [])
    history = list(prior_history)
    request_started = time.perf_counter()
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
    history.append({"role": "assistant", "content": ""})

    live_trace: list[dict[str, Any]] = []
    live_tools: list[str] = []
    mcp_connected = False
    stage_message = "Menginisialisasi agen..."
    activity = []

    def activity_summary():
        return "\n\n".join(activity)

    def record_activity(label, state="processing"):
        elapsed = time.perf_counter() - request_started
        activity.append(f'<p class="activity-row activity-{state}">'
                        f'<small>{elapsed:.2f} s</small> · {escape(label)}</p>')

    record_activity("Permintaan diterima", "success")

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
        activity_summary(),
        [],
    )

    final_result: dict[str, Any] | None = None
    progress_ttft_ms = (time.perf_counter() - request_started) * 1000
    query_stream = query_stream_fn(cleaned, conversation_history=prior_history)
    try:
        async for event in query_stream:
            event = public_payload(event)
            event_type = event.get("type")
            if event_type == "result":
                final_result = event.get("result")
                if isinstance(final_result, dict):
                    metrics = final_result.setdefault("metrics", {})
                    metrics["ttft_ms"] = round(progress_ttft_ms, 2)
                    metrics["validated_ttft_ms"] = round(
                        (time.perf_counter() - request_started) * 1000,
                        2,
                    )
                    metrics["streaming_ms"] = 0.0
                continue

            if event_type == "mcp_ready":
                mcp_connected = True
                live_tools = list(event.get("tools") or [])
            if "trace" in event and isinstance(event["trace"], list):
                live_trace = list(event["trace"])

            progress_text = _format_live_progress(event)
            stage_message = progress_text.strip("_")
            label = _activity_event(event, live_tools)
            if label:
                state = "success" if label.startswith("✓") else "processing"
                if event.get("stage") == "error" or event.get("status") in {"failed", "error", "timeout"}:
                    state = "failed"
                record_activity(label, state)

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
                activity_summary(),
                _safe_react_trace(live_trace),
            )
    except Exception:
        final_result = _error_result("error", "Respons terhenti. Silakan kirim ulang pertanyaan Anda.")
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
    terminal = final_result.get("status")
    record_activity({"complete": "✓ Selesai", "refused": "Jawaban ditahan",
                     "clarification": "Perlu klarifikasi", "timeout": "Permintaan melewati batas waktu"
                     }.get(terminal, "Permintaan tidak selesai"),
                    "success" if terminal == "complete" else
                    "warning" if terminal in {"refused", "clarification"} else "failed")
    trace_md = activity_summary()
    if final_result.get("sources") or final_result.get("citations"):
        trace_md += "\n\n_Evidence dan referensi tersedia di Sources & transparency._"
    final_result["activity_markdown"] = trace_md
    final_result["activity_steps"] = len(activity)
    final_result["activity_seconds"] = round(time.perf_counter() - request_started, 2)

    chunks = _chunk_text_for_stream(full_reply)
    validated_at = time.perf_counter()
    for idx, partial_text in enumerate(chunks):
        is_last = idx == len(chunks) - 1
        if is_last:
            metrics = final_result.setdefault("metrics", {})
            metrics["streaming_ms"] = round(
                (time.perf_counter() - validated_at) * 1000,
                2,
            )
            metrics["total_ui_latency_ms"] = round(
                (time.perf_counter() - request_started) * 1000,
                2,
            )
            status_md = format_mcp_status_summary(
                final_result,
                mcp_connected=mcp_connected,
            )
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
            _safe_react_trace(final_trace),
        )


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
    """Build the session-scoped workspace, retaining the nine evidence outputs."""
    from workspace_ui import (
        create_workspace, submit_workspace, new_chat, clear_chat, switch_chat, search_chats,
    )

    css = (PROJECT_ROOT / "assets" / "styles.css").read_text(encoding="utf-8")
    theme = gr.themes.Soft(primary_hue="green", neutral_hue="gray").set(
        body_background_fill="#FFFFFF", body_background_fill_dark="#FFFFFF",
        body_text_color="#171C19", body_text_color_dark="#171C19",
        button_primary_background_fill="#36DDB0", button_primary_background_fill_dark="#36DDB0",
        button_primary_text_color="#171C19", button_primary_text_color_dark="#171C19",
    )
    with gr.Blocks(
        title="SmartBiz AI | Your business workspace",
        theme=theme,
        css=css,
        fill_height=True,
        fill_width=True,
    ) as demo:
        # Initialize in the load callback: Gradio 5 can pass a callable State
        # value through before its generated initializer has completed.
        workspace = gr.State(value=None)
        last_result_state = gr.State(value={})
        sidebar_collapsed = gr.State(value=False)
        with gr.Row(elem_id="workspace-topbar"):
            gr.HTML(
                '<header class="workspace-brand"><span class="brand-mark" aria-hidden="true">S</span>'
                '<strong>SmartBiz AI</strong><span class="brand-caption">AI business workspace</span></header>',
                elem_id="workspace-brand",
                padding=True,
            )
            sidebar_toggle = gr.Button(
                "Collapse sidebar", elem_id="sidebar-toggle", scale=0
            )
        with gr.Row(elem_id="workspace-layout"):
            with gr.Column(
                scale=1, min_width=230, elem_id="workspace-sidebar"
            ) as workspace_sidebar:
                gr.Markdown("WORKSPACE", elem_classes=["sidebar-title"])
                new_btn = gr.Button("＋  New Chat", variant="primary", elem_id="new-chat")
                search = gr.Textbox(
                    label="Search conversations",
                    show_label=False,
                    placeholder="Search conversations…",
                    lines=1,
                    max_lines=1,
                    elem_id="history-search",
                )
                conversation = gr.Dropdown(
                    label="Conversation history",
                    show_label=False,
                    choices=[],
                    value=None,
                    interactive=True,
                    elem_id="conversation-history",
                )
                gr.Markdown("QUICK ACCESS", elem_classes=["sidebar-title", "sidebar-section-title"])
                sidebar_shortcuts = {
                    key: gr.Button(label, elem_classes=["sidebar-shortcut"])
                    for key, label, _ in SUGGESTED_QUESTIONS
                }
                clear_btn = gr.Button("Clear conversation", elem_id="clear-conversation")
                gr.Markdown(
                    "Demo workspace · SmartBiz Coffee & Eatery",
                    elem_classes=["quiet-note"],
                )
            with gr.Column(scale=4, min_width=300, elem_id="workspace-main"):
                with gr.Column(elem_id="main-content"):
                    with gr.Column(elem_id="welcome", visible=True) as welcome:
                        gr.HTML('<section class="welcome-copy">'
                                '<div class="welcome-logo" aria-hidden="true"><span class="brand-mark">S</span></div>'
                                '<span class="eyebrow">YOUR BUSINESS, WITH MORE CLARITY</span>'
                                '<h1>Hey, I\'m <span class="mint-word">SmartBiz.</span> How can I help your business today?</h1>'
                                '<p>Your intelligent companion for smarter business decisions.</p></section>',
                                elem_id="welcome-copy-frame",
                                padding=True)
                        with gr.Row(elem_id="prompt-suggestions"):
                            suggestion_buttons = {
                                key: gr.Button(label, elem_classes=["suggestion-pill"])
                                for key, label, _ in SUGGESTED_QUESTIONS
                            }
                    chatbot = gr.Chatbot(label="Conversation", type="messages", height=380,
                                         show_label=False, elem_id="workspace-chat",
                                         allow_tags=False, visible=False)
                    gr.HTML('<span role="status" class="sb-thinking">Permintaan diterima</span>',
                            elem_id="submission-receipt", padding=False)
                    retry_btn = gr.Button("Coba lagi", visible=False, size="sm", elem_id="retry-answer")
                    with gr.Row(elem_id="workspace-composer"):
                        msg_input = gr.Textbox(label="Your message", show_label=False,
                                               placeholder="Ask anything about your business...", lines=2, max_lines=6,
                                               scale=8, elem_id="message-input")
                        send_btn = gr.Button("↑", variant="primary", scale=1, min_width=52, elem_id="send-message")
                    gr.Markdown("Grounded in your business data. Review sources below.",
                                elem_classes=["quiet-note"])
                    trace_summary_panel = gr.State("")
                    trace_panel = gr.State([])
                    with gr.Accordion("Sources & transparency", open=False, elem_id="transparency") as transparency_accordion:
                        with gr.Accordion("System & live tool status", open=True):
                            status_panel = gr.Markdown("_Menunggu pertanyaan pengguna..._")
                        with gr.Accordion("Knowledge sources & citations", open=True):
                            citations_panel = gr.Markdown("_Belum ada sitasi dokumen RAG._")
                            citation_selector = gr.Dropdown(label="Inspect a citation", choices=[], value=None,
                                                           interactive=True, elem_id="citation-selector")
                            citation_detail_panel = gr.Markdown(
                                "_Pilih sitasi RAG untuk melihat detail dokumen, chunk ID, dan verifikasi sumber._")

        outputs = [msg_input, chatbot, last_result_state, status_panel, citations_panel,
                   citation_selector, citation_detail_panel, trace_summary_panel, trace_panel]
        workspace_outputs = [*outputs, workspace, conversation, welcome, retry_btn]
        controls = [send_btn, new_btn, clear_btn, conversation, search, msg_input,
                    *suggestion_buttons.values(), *sidebar_shortcuts.values()]

        def set_controls(interactive):
            return [gr.update(interactive=interactive) for _ in controls]

        def visible_chat(frame):
            frame = list(frame)
            messages = [dict(m) for m in frame[1]]
            state = frame[9]
            saved = state["conversations"][state["active_id"]].get("activities", [])
            current = frame[7].partition("<details>")[0]
            traces = list(saved)
            if messages and not frame[2]:
                traces.append(current)
            assistants = [m for m in messages if m["role"] == "assistant"]
            for message, trace in zip(reversed(assistants), reversed(traces)):
                rows = re.findall(r"<small>([\d.]+) s</small> · ([^<]+)</p>", trace)
                if not rows:
                    continue
                duration, label = rows[-1]
                if not message["content"]:
                    message["content"] = f'<span class="sb-thinking">{label}</span>'
                else:
                    details = "<br>".join(row[1] for row in rows)
                    cursor = '<span class="sb-cursor">▌</span>' if message is assistants[-1] and not frame[2] else ""
                    message["content"] = (f"<details><summary>Diproses dalam {duration} dtk</summary>"
                                          f"{details}</details>\n\n{message['content']}{cursor}")
            frame[1] = gr.update(value=messages, visible=bool(messages))
            frame.append(gr.update(visible=frame[2].get("status") in {"error", "timeout"}))
            return frame

        async def submit_visible(message, state):
            async for frame in submit_workspace(message, state):
                yield visible_chat(frame)

        def new_visible(state):
            return visible_chat(new_chat(state))

        def clear_visible(state):
            return visible_chat(clear_chat(state))

        def switch_visible(selected, state):
            return visible_chat(switch_chat(selected, state))

        def toggle_sidebar(collapsed):
            collapsed = not bool(collapsed)
            label = "Show sidebar" if collapsed else "Collapse sidebar"
            return collapsed, gr.update(visible=not collapsed), label

        # Acknowledge the local click, not a backend stage. Hand over to the
        # assistant message on the first real frame; don't wait for a round trip.
        receipt_js = """() => {
          const receipt = document.getElementById('submission-receipt');
          const chat = document.getElementById('workspace-chat');
          if (receipt && chat && !receipt.hasAttribute('data-active')) {
            receipt.setAttribute('data-active', '');
            const observer = new MutationObserver(() => {
              if (chat.querySelector('.sb-thinking') || chat.querySelector('.sb-cursor')) {
                receipt.removeAttribute('data-active');
                observer.disconnect();
              }
            });
            observer.observe(chat, {subtree:true, childList:true, characterData:true});
            receipt._release = () => { receipt.removeAttribute('data-active'); observer.disconnect(); };
          }
          return [];
        }"""
        manual = gr.on(
            triggers=[send_btn.click, msg_input.submit], fn=lambda: set_controls(False),
            inputs=None, outputs=controls, queue=False, api_name=None, js=receipt_js,
        )
        def bind_submission(trigger):
            submission = trigger.then(fn=submit_visible, inputs=[msg_input, workspace],
                                      outputs=workspace_outputs, concurrency_id="workspace-mutations",
                                      concurrency_limit=1, api_name=None, stream_every=0.02, show_progress="hidden")
            submission.then(fn=lambda: set_controls(True), inputs=None, outputs=controls,
                            queue=False, api_name=None,
                            js="() => {document.getElementById('submission-receipt')?._release?.(); return [];}")

        bind_submission(manual)
        async def retry_visible(state):
            from copy import deepcopy
            state = deepcopy(state)
            conversation_state = state["conversations"][state["active_id"]]
            messages = conversation_state["messages"]
            if (conversation_state["result"].get("status") not in {"error", "timeout"}
                    or len(messages) < 2 or messages[-2]["role"] != "user"):
                yield switch_visible(state["active_id"], state)
                return
            query = messages[-2]["content"]
            del messages[-2:]
            if conversation_state["result"].get("activity_markdown") and conversation_state.get("activities"):
                conversation_state["activities"].pop()
            conversation_state["result"] = {}
            async for frame in submit_visible(query, state):
                yield frame

        retry_btn.click(fn=retry_visible, inputs=workspace, outputs=workspace_outputs,
                        concurrency_id="workspace-mutations", concurrency_limit=1,
                        show_progress="hidden", stream_every=0.02, api_name=None)
        for key, _, prompt in SUGGESTED_QUESTIONS:
            for button in (suggestion_buttons[key], sidebar_shortcuts[key]):
                shortcut = button.click(fn=lambda text=prompt: text, inputs=None, outputs=msg_input,
                                        queue=False, api_name=None, js=receipt_js)
                bind_submission(shortcut.then(fn=lambda: set_controls(False), inputs=None,
                                              outputs=controls, queue=False, api_name=None))
        for trigger, callback, inputs in [
            (new_btn.click, new_visible, [workspace]),
            (clear_btn.click, clear_visible, [workspace]),
            (conversation.input, switch_visible, [conversation, workspace]),
        ]:
            trigger(fn=callback, inputs=inputs, outputs=workspace_outputs,
                    concurrency_id="workspace-mutations", concurrency_limit=1, api_name=None)
        sidebar_toggle.click(
            fn=toggle_sidebar,
            inputs=sidebar_collapsed,
            outputs=[sidebar_collapsed, workspace_sidebar, sidebar_toggle],
            queue=False,
            api_name=None,
        )
        search.input(fn=search_chats, inputs=[search, workspace], outputs=conversation,
                     concurrency_id="workspace-mutations", concurrency_limit=1, api_name=None)
        demo.load(fn=lambda state: switch_visible(None, state), inputs=workspace, outputs=workspace_outputs,
                  concurrency_id="workspace-mutations", concurrency_limit=1, api_name=None)
        async def warm_transport():
            # Start the read-only tool server while the user reads the welcome screen.
            # A failed warm-up is retried normally on the next actual request.
            async with dashboard_mcp() as transport:
                if transport.worker is None or transport.worker.done():
                    try:
                        await transport.list_tools()
                    except (RuntimeError, TimeoutError):
                        pass
        demo.load(fn=warm_transport, inputs=None, outputs=None, queue=False,
                  show_progress="hidden", api_name=False)
        citation_selector.change(fn=inspect_citation, inputs=[citation_selector, last_result_state],
                                 outputs=citation_detail_panel, api_name=None)
        demo.smartbiz_components = {
            "msg_input": msg_input, "chatbot": chatbot, "send_btn": send_btn,
            "clear_btn": clear_btn, "last_result_state": last_result_state,
            "status_panel": status_panel, "citations_panel": citations_panel,
            "citation_selector": citation_selector, "citation_detail_panel": citation_detail_panel,
            "trace_summary_panel": trace_summary_panel,
            "trace_panel": trace_panel, "outputs": outputs, "workspace_state": workspace,
            "conversation_dropdown": conversation, "welcome": welcome, "new_btn": new_btn,
            "search_input": search, "workspace_outputs": workspace_outputs,
            "workspace_sidebar": workspace_sidebar, "sidebar_toggle": sidebar_toggle,
            "suggestion_buttons": suggestion_buttons,
            "suggestion_queries": {
                key: query for key, _, query in SUGGESTED_QUESTIONS
            },
            "sidebar_shortcuts": sidebar_shortcuts,
        }
    return demo


def _running_inside_streamlit() -> bool:
    """Distinguish Streamlit's script runner from direct Python execution."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
    except ImportError:
        return False
    return get_script_run_ctx(suppress_warning=True) is not None


if __name__ == "__main__" and _running_inside_streamlit():
    from streamlit_ui import render_streamlit_app

    render_streamlit_app()
else:
    demo = build_demo()
    if __name__ == "__main__":
        demo.queue().launch(server_name="127.0.0.1", server_port=7860)
