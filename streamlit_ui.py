"""Streamlit chat interface for the grounded SmartBiz ReAct agent."""
from __future__ import annotations

import logging
import queue
import threading
from uuid import uuid4
from typing import Any, Iterator

import streamlit as st

from app import (
    _error_result,
    format_assistant_reply,
    format_citations_summary,
    format_mcp_status_summary,
    format_react_trace_summary,
    public_payload,
    stream_smartbiz_query,
)

logger = logging.getLogger(__name__)


SUGGESTIONS = {
    "Product pricing": "Berapa harga Kopi Susu Gula Aren?",
    "Product stock": "Berapa stok Kopi Susu Gula Aren saat ini?",
    "Sales summary": "Tampilkan ringkasan penjualan usaha saya.",
    "Sales procedure": "Bagaimana prosedur pencatatan transaksi penjualan?",
}


def _new_chat() -> None:
    chat_id = uuid4().hex
    st.session_state.chats[chat_id] = {"title": "Percakapan baru", "messages": []}
    st.session_state.active_chat_id = chat_id
    if "active_chat_selector" in st.session_state:
        st.session_state.active_chat_selector = chat_id


def _select_suggestion(query: str) -> None:
    st.session_state.pending_prompt = query


def _iter_agent_events(
    query: str,
    history: list[dict[str, str]],
    status: Any,
    result_holder: dict[str, Any],
) -> Iterator[str]:
    """Bridge async ReAct events to a sync generator without blocking token delivery."""
    incoming: queue.Queue[Any] = queue.Queue()

    async def pump_events() -> None:
        async for event in stream_smartbiz_query(
            query,
            conversation_history=history,
        ):
            incoming.put(event)

    def run_agent() -> None:
        try:
            import asyncio

            asyncio.run(pump_events())
        except Exception:  # noqa: BLE001 - Log details server-side, return safe UI error.
            logger.exception("SmartBiz agent stream failed")
            incoming.put({
                "type": "result",
                "result": _error_result(
                    "error", "Permintaan belum dapat diproses. Silakan coba kembali."
                ),
            })
        finally:
            incoming.put(None)

    worker = threading.Thread(target=run_agent, name="smartbiz-agent-stream", daemon=True)
    worker.start()
    while True:
        event = incoming.get()
        if event is None:
            break
        event = public_payload(event)
        event_type = event.get("type")

        if event_type == "stage":
            status.update(
                label=str(event.get("message") or "Memproses permintaan..."),
                state="running",
            )
        elif event_type == "mcp_ready":
            status.write(f"MCP siap: {len(event.get('tools') or [])} tool tersedia.")
        elif event_type == "decision":
            status.write(
                f"Iterasi {event.get('iteration', '-')}: aksi `{event.get('action', '-')}`."
            )
        elif event_type == "step":
            step = event.get("step") or {}
            action = event.get("action")
            if action == "call_tool":
                status.write(
                    f"MCP `{event.get('tool', '-')}`: `{event.get('status', 'unknown')}`."
                )
            elif action == "retrieve":
                observation = step.get("observation") or {}
                status.write(f"RAG: `{observation.get('status', 'unknown')}`.")
        elif event_type == "answer_chunk":
            part = event.get("text")
            if isinstance(part, str) and part:
                yield part
        elif event_type == "result":
            result_holder["result"] = event.get("result")
    worker.join()


def _show_transparency(result: dict[str, Any]) -> None:
    with st.expander("Sources & transparency"):
        st.markdown("**Status dan aktivitas MCP**")
        st.markdown(format_mcp_status_summary(result))
        st.markdown("**Sumber RAG**")
        st.markdown(format_citations_summary(result))
        st.markdown("**Jejak ReAct**")
        st.markdown(format_react_trace_summary(result.get("trace") or []))


def render_streamlit_app() -> None:
    st.set_page_config(page_title="SmartBiz AI", page_icon=":material/storefront:")
    st.title("SmartBiz AI")
    st.caption("Jawaban berbasis data usaha, dengan sumber dan aktivitas agent yang dapat diperiksa.")

    st.session_state.setdefault("chats", {})
    st.session_state.setdefault("active_chat_id", "")
    st.session_state.setdefault("pending_prompt", None)
    if not st.session_state.chats:
        _new_chat()
    if st.session_state.active_chat_id not in st.session_state.chats:
        st.session_state.active_chat_id = next(iter(st.session_state.chats))

    with st.sidebar:
        st.subheader("Percakapan")
        st.button("Percakapan baru", icon=":material/add:", on_click=_new_chat, width="stretch")
        chat_ids = list(reversed(list(st.session_state.chats)))
        selected_chat_id = st.selectbox(
            "Riwayat percakapan",
            chat_ids,
            index=chat_ids.index(st.session_state.active_chat_id),
            format_func=lambda key: st.session_state.chats[key]["title"],
            key="active_chat_selector",
        )
        st.session_state.active_chat_id = selected_chat_id
        if st.button("Hapus percakapan", icon=":material/delete:", width="stretch"):
            st.session_state.chats[selected_chat_id]["messages"].clear()
            st.session_state.chats[selected_chat_id]["title"] = "Percakapan baru"
            st.rerun()

    chat = st.session_state.chats[selected_chat_id]
    messages = chat["messages"]
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("result"):
                _show_transparency(message["result"])

    if not messages:
        st.caption("Mulai dengan pertanyaan atau pilih akses cepat.")
        with st.container(horizontal=True):
            for label, query in SUGGESTIONS.items():
                st.button(
                    label,
                    key=f"suggest_{selected_chat_id}_{label}",
                    on_click=_select_suggestion,
                    args=(query,),
                )

    prompt = st.chat_input("Tanyakan harga, stok, penjualan, atau prosedur usaha…")
    if prompt is None:
        prompt = st.session_state.pop("pending_prompt", None)
    if not prompt:
        return

    cleaned = str(prompt).strip()
    if not cleaned:
        st.warning("Silakan ketik pertanyaan terlebih dahulu.")
        return
    if len(cleaned) > 2000:
        st.error("Pertanyaan maksimal 2000 karakter.")
        return

    prior_history = [
        {"role": item["role"], "content": item["content"]}
        for item in messages
        if item.get("role") in {"user", "assistant"}
        and isinstance(item.get("content"), str)
    ]
    messages.append({"role": "user", "content": cleaned})
    if chat["title"] == "Percakapan baru":
        chat["title"] = cleaned[:60]

    with st.chat_message("user"):
        st.markdown(cleaned)

    with st.chat_message("assistant"):
        result_holder: dict[str, Any] = {}
        answer_slot = st.empty()
        with st.status("Menyiapkan data dan memeriksa sumber…", expanded=True) as status:
            streamed_text = answer_slot.write_stream(
                _iter_agent_events(cleaned, prior_history, status, result_holder),
                cursor="▍",
            )
            status.update(label="Pemrosesan selesai", state="complete", expanded=False)

        result = result_holder.get("result") or _error_result(
            "error", "Eksekusi agent berakhir tanpa hasil yang valid."
        )
        final_answer = format_assistant_reply(result)
        # Replace the stream in the same placeholder with the validated final text;
        # this also prevents duplicate output if normalization changed the wording.
        if final_answer != streamed_text:
            answer_slot.markdown(final_answer)
        messages.append(
            {"role": "assistant", "content": final_answer, "result": result}
        )
        _show_transparency(result)
