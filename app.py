"""Additive Streamlit chat UI for the SmartBiz AI agent pipeline."""

from __future__ import annotations

import asyncio
import streamlit as st
from dotenv import load_dotenv

from agent_core import AgentConfigurationError, AgentCore, connected_mcp


load_dotenv()
st.set_page_config(page_title="SmartBiz AI Agent", page_icon=":bar_chart:", layout="wide")
st.title("SmartBiz AI")
st.caption("Asisten usaha berbasis knowledge base dan data operasional SmartBiz.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def render_citations(citations: list[dict]) -> None:
    """Tampilkan sitasi dokumen beserta kutipan teks chunk agar dapat diverifikasi."""
    st.markdown("**Sumber knowledge base**")
    for citation in citations:
        source_line = f"- `{citation['source_file']}` — chunk `{citation['chunk_id']}`"
        if citation.get("section"):
            source_line += f", section `{citation['section']}`"
        st.markdown(source_line)
        if citation.get("snippet"):
            st.caption(f"Kutipan: “{citation['snippet']}”")


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("citations"):
            render_citations(message["citations"])
        if message.get("sources"):
            st.markdown("**Sumber data bisnis**")
            for source in message["sources"]:
                st.markdown(f"- MCP tool `{source['tool']}` — `{source.get('source') or 'SmartBiz data'}`")
        if message.get("trace"):
            with st.expander("Ringkasan aktivitas agent dan tool execution"):
                st.json(message["trace"])
                st.caption(
                    f"Status: {message['status']} · "
                    f"Latensi: {message['metrics'].get('latency_ms', 0):.0f} ms · "
                    f"Pemanggilan tool: {message['metrics'].get('tool_calls', 0)} · "
                    f"Retry: {message['metrics'].get('retry_count', 0)}"
                )

query = st.chat_input("Tanyakan tentang stok, harga, penjualan, atau pedoman usaha")
if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    try:
        core = AgentCore()
        with st.spinner("SmartBiz AI sedang memeriksa sumber data..."):
            async def answer() -> dict:
                async with connected_mcp() as mcp:
                    return await core.run(query, mcp)

            result = asyncio.run(answer())
    except AgentConfigurationError as error:
        result = {
            "status": "configuration_error",
            "answer": str(error),
            "citations": [],
            "sources": [],
            "trace": [],
            "metrics": {"latency_ms": 0, "tool_calls": 0, "retry_count": 0},
        }
    except (OSError, RuntimeError, ValueError) as error:
        result = {
            "status": "error",
            "answer": f"Permintaan belum dapat diproses: {error}",
            "citations": [],
            "sources": [],
            "trace": [],
            "metrics": {"latency_ms": 0, "tool_calls": 0, "retry_count": 0},
        }

    assistant_message = {
        "role": "assistant",
        "content": result["answer"],
        "citations": result.get("citations", []),
        "sources": result.get("sources", []),
        "trace": result.get("trace", []),
        "status": result["status"],
        "metrics": result.get("metrics", {}),
    }
    st.session_state.messages.append(assistant_message)
    with st.chat_message("assistant"):
        st.markdown(result["answer"])
        st.caption(f"Status: {result['status']}")
        if result.get("citations"):
            render_citations(result["citations"])
        if result.get("sources"):
            st.markdown("**Sumber data bisnis**")
            for source in result["sources"]:
                st.markdown(f"- MCP tool `{source['tool']}` — `{source.get('source') or 'SmartBiz data'}`")
        if result.get("trace"):
            with st.expander("Ringkasan aktivitas agent dan tool execution"):
                st.json(result["trace"])
                st.caption(
                    f"Latensi: {result['metrics'].get('latency_ms', 0):.0f} ms · "
                    f"Pemanggilan tool: {result['metrics'].get('tool_calls', 0)} · "
                    f"Retry: {result['metrics'].get('retry_count', 0)}"
                )
