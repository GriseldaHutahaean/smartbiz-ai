"""Gradio callbacks keeping conversation state separate from verified evidence."""
from __future__ import annotations

import gradio as gr

from session_manager import (
    active_conversation, add_conversation, clear_conversation, conversation_choices,
    create_workspace, save_turn, select_conversation,
)


def _extra(workspace):
    return (workspace, gr.update(choices=conversation_choices(workspace), value=workspace["active_id"]),
            gr.update(visible=not bool(active_conversation(workspace)["messages"])))


def _restore(workspace):
    from app import (clear_session, format_mcp_status_summary, format_citations_summary,
                     build_citation_choices, inspect_citation, format_react_trace_summary,
                     _safe_react_trace)
    conversation = active_conversation(workspace)
    result = conversation["result"]
    if not result:
        frame = list(clear_session())
        frame[1] = conversation["messages"]
    else:
        choices = build_citation_choices(result)
        choice = choices[0] if choices else None
        frame = ["", conversation["messages"], result, format_mcp_status_summary(result),
                 format_citations_summary(result), gr.update(choices=choices, value=choice),
                 inspect_citation(choice, result),
                 result.get("activity_markdown") or format_react_trace_summary(result.get("trace")),
                 _safe_react_trace(result.get("trace"))]
    frame[7] = _with_history(frame[7], conversation, result)
    return (*frame, *_extra(workspace))


def _with_history(current, conversation, result):
    activities = conversation.get("activities", [])
    previous = activities[:-1] if result.get("activity_markdown") else activities
    summaries = [
        f"<details><summary>Pertanyaan {index}</summary>\n\n{activity}\n\n</details>"
        for index, activity in enumerate(previous, start=1)
    ]
    return "\n\n".join([current, *summaries])


def new_chat(workspace):
    return _restore(add_conversation(workspace or create_workspace()))


def clear_chat(workspace):
    return _restore(clear_conversation(workspace or create_workspace()))


def switch_chat(conversation_id, workspace):
    return _restore(select_conversation(workspace or create_workspace(), conversation_id))


def search_chats(search, workspace):
    workspace = workspace or create_workspace()
    choices = conversation_choices(workspace, search or "")
    value = workspace["active_id"] if any(key == workspace["active_id"] for _, key in choices) else None
    return gr.update(choices=choices, value=value)


async def submit_workspace(message, workspace, *, query_stream_fn=None):
    from app import stream_chat_response, stream_smartbiz_query, _error_result, format_assistant_reply
    workspace = workspace or create_workspace()
    history = active_conversation(workspace)["messages"]
    async def contextual_stream(query, *, conversation_history=None):
        fn = query_stream_fn or stream_smartbiz_query
        async for event in fn(
            query,
            conversation_history=(
                history if conversation_history is None else conversation_history
            ),
        ):
            yield event
    try:
        async for frame in stream_chat_response(message, history, query_stream_fn=contextual_stream):
            # Persist every frame, including a terminal result, to survive subsequent callbacks.
            # Interim messages remain visible but are never sent as successful evidence.
            workspace = save_turn(workspace, frame[1], frame[2])
            frame = list(frame)
            frame[7] = _with_history(frame[7], active_conversation(workspace), frame[2])
            yield (*frame, *_extra(workspace))
    except Exception:
        result = _error_result("error", "Respons terhenti. Silakan kirim ulang pertanyaan Anda.")
        messages = list(active_conversation(workspace)["messages"])
        if messages and messages[-1]["role"] == "assistant":
            messages[-1] = {"role": "assistant", "content": format_assistant_reply(result)}
        workspace = save_turn(workspace, messages, result)
        yield _restore(workspace)
